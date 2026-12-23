"""Benchmark items T1-T5 from the confirmed gold DB, leak checks and the dev/test split.

A model sees only an item's input and must give the commission's answer:
- T1 the applied articles, T2 the violation period with its bases, T3L1 gravity and base rate from the
  facts, T3L2 the same from the facts plus the 부과기준율 passage with grade words, rates and amounts
  masked, T4 the three adjustment lists from the adjustment passages with rates, directions, amounts
  and 고시 clause numbers masked, T5 the penalty steps from the numbers.
- Facts = mask_facts(basic_facts + found_facts): never the 주문, 위법성 판단, 처분 or 결론 sections, which
  state the answers (the 주문 words the 호 of the article, e.g. "납품가격을 공동으로 결정").
- R13: an item is built only when every answer field it needs is in the confirmed DB; a field absent
  from the DB is unknown, while a confirmed [] is a valid "no adjustment" answer.
- T5 (R28, R29, R31, R32): the rules are ruleset_for(decision_date, violation_end=<confirmed end>), and
  the stated rounding unit when confirmed; the 고시 번호 and law regime are part of the input. Without a
  confirmed end the steps are computed under every version the 부칙 could pick
  (calculator.candidate_rulesets); the item is built only when all give the same steps
  (meta.version_ambiguous_same), else skipped ('skip_version_ambiguous'). It states the latest candidate
  of the decision's confirmed law_regime (R31a), else the decision-date one with meta.regime_conflict.
  T5orig (real numbers: disclosed sales, or a 정액 base) is kept only where compute_penalty reproduces
  the decision's final amount exactly. T5syn stays synthetic: seeded log-uniform sales (1억-1조 원) for a rate, or a
  synthetic 정액 base (1천만-50억 원); it skips a respondent whose own penalty passage has bid-rigging
  cut cues (``own_passage``).
- T2 (R30): the end may show in the facts as the day after it (the commission's "전날" convention);
  such items carry meta.t2_end_derived = True. When the decision takes the first execution as the start
  because the agreement date cannot be fixed - the sentence of the start or start_basis quote (read whole
  in the decision text, across a page break, inside a footnote when the quote is there) says the
  agreement date is unclear (and, for the gold '기타', takes the first 투찰·입찰·실행), or a table quote says
  '최초 투찰일, 합의일 특정 곤란' - answer.start_basis_alt = [the other of 실행개시일/기타]: both are
  correct (design choice). Where the reason is in an earlier paragraph the sentence rule
  cannot read (the paragraph pointing at the period table, or the sentence a '다만' sentence adapts),
  data/rules/T2_복수정답.json names the respondents (independent review; manifest t2_start_basis_alt_designated).
  The end basis likewise (label audit before release, ``end_basis_alt``): a gold '실행종료일' whose end or
  end-basis quote says the end is a bid date also takes '기타' (the eval prompt's 기타: "… 입찰 실시일이나
  공고일 등을 대신 쓰거나 …"); a gold '기타' whose quote says the agreement was broken in fact or announced broken also
  takes '합의파기일' (manifest t2_end_basis_alt, by the accepted basis and split).
- T3: the gold grade is the grade of the rate the decision applied (design choice). The
  applied 고시 version(s) come from the evidence, never from the gold grade (audit_t3.applied_versions:
  data/rules/고시_적용판_지정.json, else the confirmed end like T5, else every candidate version), and a
  grade's band is the overlap of its bands in them (audit_t3.band_for). A rate outside the stated grade's
  band but inside exactly one other grade's band changes the grade (meta.stated_gravity,
  meta.gravity_from_rate); otherwise the grade is kept and the item has no band (meta.rate_band_none:
  'off_table' with meta.rate_off_table when no version has the rate in a grade, 'versions_disagree' when
  the open versions disagree, 'no_rules').
  An association's rate is not a cartel rate: a respondent whose gold articles have 26-1-x / 51-1-x, or
  whose rate is above 20% and inside no grade band of any version, gets no T3 item (t3_exclusion;
  skipped 'association_article' / 'association_rate', and t3_rate_band[...]['excluded'] by split).
  meta.rate_band = {version, low, high, high_inclusive, basis} (meta.band_ambiguous when it is the
  overlap of versions whose bands differ) is what the grader's in-band score uses; it is never part of
  the answer. Without a band the grader falls back to the exact rate.
- T4 (widened by the label audit before release): where one adjustment sentence gives two codebook reasons,
  data/rules/T4_복수정답.json (development decisions, committed) or T4_복수정답_시험.json (test decisions,
  local) names the respondent, the step and the codes; answer['<step>_alt'] then lists the gold list recoded
  to the other code(s), and the grader takes either (the shared classifier keeps its order).
- Leaks: every input goes through leak.leak_findings and leak.answer_findings; an item with findings
  keeps meta.leak = [...] and is counted, not dropped (design choice). Unmasked natural-person
  respondents are masked as ○○ in every input.
- Split (R34-R36, R38, R39): frozen once over the whole corpus in data/splits/v0.json (``kab split
  --freeze``): by split unit and year, 20% of the decisions in dev. A unit joins numbers that are one
  document (same date and 주문; items built once, under the smallest number, with meta.group), documents
  of one 사건번호, decisions whose facts share half of either side's 40-character shingles, and
  decisions with an identical item input. Decisions whose facts or answers appear in committed test code
  are pinned to dev (PINNED_DEV). A DB decision missing from the frozen file is an error. Items with an
  identical input in several decisions and one answer are emitted once (cross_decision_duplicates).
- Siblings (R37c'): items of one decision with the same input apart from the respondent and different
  answers - T1/T2/T3L1 are marked meta.sibling_diff_answer; T3L2/T4 are kept only when the passage
  names the respondent by its full name or a short name defined next to it, else skipped
  (skip_identical_input_diff_answer). T3L2 also adds the 부과기준율 paragraphs whose subject is the
  respondent.
"""
import bisect
import hashlib
import json
import math
import random
import re
import statistics
import zlib
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable, Mapping

from . import paths
from .calculator import bid_cut_cues, candidate_rulesets, compute_penalty, ruleset_for
from .codebook import map_article
from .leak import (answer_findings, answerable_t2, count_names, leak_findings, mask_adjustments,
                   mask_amounts, mask_facts, mask_rate_passage, natural_person_names, t2_end_derived)
from .reconcile import FinalField, _loose_key, name_key, parse_value
from .schema import Adj
from .sections import defined_short_names, plain_respondent as _plain
from .sections import PAGE_RE, split_sections, squash

ITEMS_DIR = paths.DATA / 'items' / 'v0'
TASKS = ('T1', 'T2', 'T3L1', 'T3L2', 'T4', 'T5syn', 'T5orig')
SEED = 20261123
DEV_FRAC = 0.2
SPLIT_PATH = paths.DATA / 'splits' / 'v0.json'     # frozen split, committed (no answers in it)
# R36, R38: decisions whose answer values or respondent-specific facts appear in committed test code or
# fixtures go to dev (the reason is why each is pinned).
PINNED_DEV = {
    '의결2017-317': 'fixture D2017-317.txt; its gold values in test_items, test_calculator, verdicts_sample',
    '의결2026-002': 'fixture D2026-002.txt; its gold values in conftest, test_items, llm_out_D2026-002.json',
    '의결2016-083': 'test_leak: its T2 start/end dates and 파기 date',
    '의결2018-149': 'test_leak: a fact line (para 19, 조달청) with its article 19-1-8',
    '의결2020-176': 'test_leak: same comment as 의결2018-149',
    '의결2020-185': 'test_leak: same comment as 의결2018-149',
    '의결2025-137': 'kept pinned so the frozen split reproduces (its sentence left test_leak)',
    '의결2019-222': 'test_calculator: its bid-cut cues (들러리, Ⅳ.1.다.(1)(마))',
    '의결2024-048': 'test_calculator: its bid-cut cues',
    '의결2020-091': 'test_calculator: its bid-cut cues (탈락자)',
    '의결2017-152': 'test_calculator: its bid-cut cues (공동수급)',
    '의결2020-171': "test_calculator: no bid cut for its respondents; a respondent's sales row",
    '의결2025-033': 'test_calculator comment: its violation end date and 고시 version',
    '의결2021-181': "test_items: its respondents' rate paragraphs (T3L2)",
    '의결2023-070': "test_items comment: a respondent's adjustment sentence",
    '의결2022-094': 'fixtures/listing_sample.jsonl: case name (conduct, number of respondents)',
    '의결2024-170': 'fixtures/listing_sample.jsonl: case name',
    '의결2025-205': 'fixtures/listing_sample.jsonl: case name',
    '의결2026-205': 'fixtures/listing_sample.jsonl: case name',
}
SHINGLE = 40                         # R39: facts overlap on 40-character shingles (whitespace removed)
OVERLAP = 0.5                        # join when the shared share of either side's shingles reaches this
_SAMPLE_MASK = 15                    # keep shingles whose crc32 & 15 == 0 (1 in 16, the same in every text)
_MIN_SHINGLES = 20                   # sampled shingles a facts text needs to be compared
LONG_CHARS = 60_000                   # meta.long above this (cutting is decided on cost)
SYN_SALES_LOG10 = (8.0, 12.0)         # synthetic related sales: log-uniform, 1억 ~ 1조 원
SYN_FIXED_LOG10 = (7.0, math.log10(5e9))  # synthetic 정액 base (R32): log-uniform, 1천만 ~ 50억 원
ADJ = ('adj1', 'adj2', 'final_adj')
_T3 = ('T3L1', 'T3L2')
NEEDS = {'T1': ('articles',), 'T2': ('start', 'start_basis', 'end', 'end_basis'),
         'T3L1': ('gravity', 'base_rate_pct'), 'T3L2': ('gravity', 'base_rate_pct'), 'T4': ADJ}
OWN_QUOTE_FIELDS = ('base_rate_pct', 'base_fixed_krw', 'related_sales_krw', 'adj1', 'adj2', 'final_adj',
                    'final_amount_krw')


@dataclass
class Item:
    item_id: str                 # e.g. 'T3L1-2026-002-r01' (r = respondent number in the 주문)
    task: str                    # one of TASKS
    decision_no: str
    decision_date: str
    respondent: str              # DB label (not shown to the model; the input has a masked copy)
    input: dict
    answer: dict
    meta: dict = field(default_factory=dict)   # regime, split, source_pages, facts_chars, input_chars, ...


def item_review_keys(item: Item) -> set[str]:
    """DB cells contributing to the assessed problem."""
    if item.task in NEEDS:
        fields = NEEDS[item.task]
        decision_fields = ()
    else:
        fields = [*ADJ, 'end']
        fields += [k for k in ('base_rate_pct', 'related_sales_krw', 'base_fixed_krw')
                   if item.input.get(k) is not None and
                   (not item.meta.get('synthetic_sales') or k != 'related_sales_krw') and
                   (not item.meta.get('synthetic_base_fixed') or k != 'base_fixed_krw')]
        if item.task == 'T5orig':
            fields.append('final_amount_krw')
        decision_fields = ('rounding_unit_krw', 'law_regime')
    return {f'{item.decision_no}|{item.respondent}|{k}' for k in fields} | {
        f'{item.decision_no}||{k}' for k in decision_fields}


def to_adj(rows: list[dict]) -> list[Adj]:
    """Adjustments of an item input ({"code","direction","pct","text"}) as calculator Adj."""
    return [Adj(r.get('text', ''), r.get('code', ''), r['direction'], float(r['pct'])) for r in rows or []]


# ---------------------------------------------------------------- split

def _year(decision_no: str) -> str:
    m = re.search(r'(\d{4})-', decision_no)
    return m.group(1) if m else ''


def assign_split(decision_nos: list[str], dev_frac: float = DEV_FRAC, seed: int = SEED,
                 pinned_dev: Iterable[str] = (), sizes: Mapping[str, int] | None = None) -> dict[str, str]:
    """'dev' or 'test' per number, stratified by year. A number may stand for a split unit of `sizes[no]`
    decisions (default 1). In each year the pinned numbers go to dev, then the others in the order of
    sha256(seed|number) while the year's dev decisions stay within round(decisions x dev_frac); with
    every size 1 that is exactly the first round(n x dev_frac). Independent of input order."""
    pinned, size = set(pinned_dev), (lambda n: (sizes or {}).get(n, 1))
    by_year: dict[str, list[str]] = defaultdict(list)
    for no in sorted(set(decision_nos)):
        by_year[_year(no)].append(no)
    out = {}
    for nos in by_year.values():
        ranked = sorted(nos, key=lambda n: (n not in pinned, hashlib.sha256(f'{seed}|{n}'.encode('utf-8')).hexdigest()))
        quota, dev = int(sum(size(n) for n in nos) * dev_frac + 0.5), 0
        for no in ranked:
            if no in pinned or dev + size(no) <= quota:
                out[no], dev = 'dev', dev + size(no)
            else:
                out[no] = 'test'
    return dict(sorted(out.items()))


def _unions(nos: list[str], keys: Iterable[tuple[str, object]], parent: dict | None = None) -> dict:
    """Union-find parents after joining the numbers that share a key ((number, key) pairs)."""
    parent = dict(parent) if parent else {n: n for n in nos}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    first: dict = {}
    for no, key in keys:
        if key in first:
            a, b = find(no), find(first[key])
            parent[max(a, b)] = min(a, b)
        else:
            first[key] = no
    return {n: find(n) for n in parent}


def _groups(parent: dict) -> list[list[str]]:
    g: dict[str, list[str]] = defaultdict(list)
    for n, r in parent.items():
        g[r].append(n)
    return sorted(sorted(v) for v in g.values() if len(v) > 1)


def facts_shingles(text: str) -> set[int]:
    """Sampled 40-character shingles of a decision's facts (basic + found facts, whitespace removed):
    crc32 values with the low 4 bits 0, so two texts keep the same shingles wherever they share them."""
    sec = split_sections(text)
    f = squash(sec.basic_facts + sec.found_facts)
    out = set()
    for i in range(0, max(0, len(f) - SHINGLE + 1)):
        h = zlib.crc32(f[i:i + SHINGLE].encode('utf-8'))
        if not h & _SAMPLE_MASK:
            out.add(h)
    return out


def facts_overlaps(shingles: Mapping[str, set], least: float = OVERLAP) -> list[tuple[str, str, float]]:
    """(a, b, overlap) for pairs whose shared shingles are at least `least` of either side's (a < b)."""
    index: dict[int, list[str]] = defaultdict(list)
    for no, sh in shingles.items():
        if len(sh) >= _MIN_SHINGLES:
            for h in sh:
                index[h].append(no)
    shared: Counter = Counter()
    for nos in index.values():
        if len(nos) < 50:                       # a shingle in 50+ decisions is boilerplate, not overlap
            for i, a in enumerate(nos):
                for b in nos[i + 1:]:
                    shared[(min(a, b), max(a, b))] += 1
    out = []
    for (a, b), n in shared.items():
        v = n / min(len(shingles[a]), len(shingles[b]))
        if v >= least:
            out.append((a, b, round(v, 3)))
    return sorted(out)


_BID_ROUND = re.compile(r'(?:제)?(\d{1,3})차[)）]?(?:재공고|재)?입찰|입찰[(（]?(?:제)?(\d{1,3})차')
_CASE_NO = re.compile(r'(?<!\d)\d{4}[가-힣]{1,6}\d{3,8}(?!\d)')
_PROJECT = re.compile(r'^(.+?(?:공사|공구|용역|사업))(?:[^.]{0,25}?)(?:입찰|발주)')


def serial_bid_links(decisions: Iterable) -> list[list[str]]:
    """Find the same project retendered and direct references between bid decisions."""
    projects, cases, facts_by_no, references_by_no = defaultdict(dict), defaultdict(set), {}, {}
    for dec in decisions:
        title = squash(dec.title)
        sec = split_sections(dec.text)
        facts = squash(sec.basic_facts + sec.found_facts) or squash(dec.text)
        if '입찰' not in title and '입찰' not in facts:
            continue
        no = dec.decision_no
        for case in dec.case_nos:
            cases[squash(case)].add(no)
        facts_by_no[no] = facts
        references_by_no[no] = facts + ' ' + squash(sec.illegality)
        round_match = _BID_ROUND.search(title)
        project = _PROJECT.match(title)
        if project and round_match:
            key = project[1].rstrip('-(·')
            if len(key) >= 6:
                projects[key][no] = int(round_match[1] or round_match[2])
    links = set()

    def join(a, b, why):
        if a != b:
            links.add((min(a, b), max(a, b), why))

    for project, members in projects.items():
        for a, round_a in members.items():
            for b, round_b in members.items():
                if a < b and round_a != round_b:
                    join(a, b, 'same_project')
        # Other titles may omit the project. Its full name and round must be together in the text.
        reference = re.compile(re.escape(project) + r'[^.!?]{0,30}?(?:' + _BID_ROUND.pattern + ')')
        for no, facts in facts_by_no.items():
            for m in reference.finditer(facts):
                mentioned_round = int(m[1] or m[2])
                for other, round_no in members.items():
                    if mentioned_round == round_no:
                        join(no, other, 'round_reference')
    for no, text in references_by_no.items():
        for match in _CASE_NO.finditer(text):
            for other in cases.get(match[0], ()):
                join(no, other, 'case_reference')
    return [list(link) for link in sorted(links)]


def make_split(decisions: Iterable, pinned_dev: Iterable[str] = PINNED_DEV, seed: int = SEED,
               dev_frac: float = DEV_FRAC, links: Iterable[tuple[str, str]] = ()) -> dict:
    """The dev/test split of a set of corpus.Decision, by split unit (R34-R36, R38, R39).

    - documents: numbers that are one document (same decision date and same whitespace-free 주문); its
      items are built once, under the smallest number.
    - same_case: different documents that share the header 사건번호 set (a case decided in parts).
    - near_duplicates: [a, b, 'facts', overlap] for decisions whose facts share at least half of either
      side's shingles, and [a, b, 'input', 1.0] for the given `links` (decisions with an identical item
      input, found by `kab split --freeze` from the confirmed DB).
    - units: every split unit of 2+ numbers; all its numbers have one split.
    The split is drawn on the smallest number of each unit with assign_split; pinned numbers (and their
    units) go to dev. No answers are in it."""
    decs = sorted(decisions, key=lambda d: d.decision_no)
    nos = [d.decision_no for d in decs]
    order = {d.decision_no: squash(split_sections(d.text).order) for d in decs}
    doc = _unions(nos, [(d.decision_no, (d.date, hashlib.sha256(order[d.decision_no].encode('utf-8')).hexdigest()))
                        for d in decs if order[d.decision_no]])
    case = _unions(nos, [(d.decision_no, frozenset(d.case_nos)) for d in decs if d.case_nos], parent=doc)
    near = [[a, b, 'facts', v] for a, b, v in facts_overlaps({d.decision_no: facts_shingles(d.text) for d in decs})
            if doc[a] != doc[b]]
    near += [[min(a, b), max(a, b), 'input', 1.0] for a, b in sorted(set(links))
             if a in doc and b in doc and doc[a] != doc[b]]
    bids = [row for row in serial_bid_links(decs) if doc[row[0]] != doc[row[1]]]
    unit = _unions(nos, [(n, ('link', i)) for i, (a, b, *_) in enumerate(near + bids) for n in (a, b)], parent=case)
    rep_pinned = {unit[p] for p in pinned_dev if p in unit}
    sizes = Counter(unit.values())
    rep_split = assign_split(sorted(sizes), dev_frac, seed, pinned_dev=rep_pinned, sizes=sizes)
    documents = _groups(doc)
    return {'version': 'v0', 'seed': seed, 'dev_frac': dev_frac, 'decisions': len(nos),
            'pinned_dev': sorted(p for p in pinned_dev if p in unit),
            'documents': documents,
            'same_case': [g for g in _groups(case) if g not in documents],
            'near_duplicates': sorted(near), 'serial_bids': bids,
            'units': _groups(unit),
            'split': {n: rep_split[unit[n]] for n in nos}}


def freeze_split(decisions: Iterable, path: Path = SPLIT_PATH, force: bool = False,
                 links: Iterable[tuple[str, str]] = ()) -> dict:
    """Write make_split(decisions, links=links) to `path` (R35: the split is frozen once over the whole
    corpus); refuses to overwrite an existing file unless force."""
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f'{path} exists; pass force=True (kab split --freeze --force) to redraw it')
    sp = make_split(decisions, links=links)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sp, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return sp


def load_split(path: Path = SPLIT_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


# ---------------------------------------------------------------- confirmed DB

def load_db(final_path: Path, results: Iterable[Path] = (), queue_path: Path | None = None,
            *, texts=None) -> tuple[list[FinalField], dict]:
    """Read the common DB with optional review files overlaid for this item build."""
    from . import review
    from .corrections import documents_for, load_final
    extra, errors = [], {'unmatched': 0, 'unparsed': 0}
    if results:
        rev = Path(queue_path).parent if queue_path else Path(final_path).parent.parent / 'review'
        queue = Path(queue_path) if queue_path else rev / 'queue.jsonl'
        audit = rev / review.AUDIT_SAMPLE
        audit_resolved = rev / review.RESOLVED_SAMPLE
        extra, errors = review.resolve_reviews(results, review.review_queue(queue),
                                              review.load_rows(audit, FinalField) if audit.is_file() else [],
                                              documents_for(final_path), texts,
                                              audit_resolved=review.load_rows(audit_resolved, FinalField)
                                              if audit_resolved.is_file() else [])
    db, stats = load_final(final_path, human_rows=extra)
    return db, {**stats, **errors}


# ---------------------------------------------------------------- text helpers

_KL = '가나다라마바사아자차카타파하'
# A heading marker followed by another clause token is a wrapped clause number ('Ⅳ. 4. 바. 규정에',
# '2) 가) 나)의'), not a heading.
_NOT_CLAUSE = rf'(?![ \t]*(?:\d{{1,2}}[ \t]*[.)]|[{_KL}][ \t]*[.)]|\([ \t]*(?:\d{{1,2}}|[{_KL}])[ \t]*\)))'
_MARK = (rf'^[ \t]*(?:\(\s*(?:\d{{1,2}}|[{_KL}])\s*\)|(?:\d{{1,2}}|[{_KL}])\)|[{_KL}]\s*\.|\d{{1,2}}\s*\.(?!\s*\d)'
         rf'|[①-⑳]|[ⅠⅡⅢⅣⅤ]\s*\.){_NOT_CLAUSE}(?=[ \t]*\S)')
_MARK_HEAD = re.compile(_MARK, re.M)                # list-marker headings ('나) 부과기준율', '3. 처분')
_HEADING = re.compile(rf'{_MARK}|^[ \t]*\d{{1,3}}[ \t]+(?=[가-힣「『‘“(<\[])|^[ \t]*<\s*표', re.M)
_DA = re.compile(r'[ \t]*다[ \t]*\.')
_HANGUL_END = re.compile(r'[가-힣][ \t]*$')
_RATE_HEAD = re.compile(rf'^[ \t]*(?:\(\s*(?:\d{{1,2}}|[{_KL}])\s*\)|(?:\d{{1,2}}|[{_KL}])\)|[{_KL}]\s*\.|\d{{1,2}}\s*\.)'
                        r'[ \t]*[^\n]{0,6}부\s*과\s*기\s*준\s*율', re.M)


def _wrapped_da(prev: str, line: str) -> bool:
    """R37(a): a line starting '다.' after a line that ends in a Hangul syllable is the end of a wrapped
    sentence ('…계약이 체결된' / '다. 따라서'), not the heading '다.'."""
    return bool(_DA.match(line)) and bool(_HANGUL_END.search(prev))


def _is_heading(lines: list[str], j: int) -> bool:
    return bool(_HEADING.match(lines[j])) and not _wrapped_da(lines[j - 1] if j else '', lines[j])
_NOTE = re.compile(r'[ \t]*(\d{1,3})\)[ \t]*\S')
_FOOTER = re.compile(r'[ \t]*-\s*\d+\s*-[ \t]*$')
_PAGE_LINE = re.compile(r'[ \t]*=== p\.\d+ ===[ \t]*$')
_ADJ_HEAD = re.compile(rf'^[ \t]*(?:\(?\d{{1,2}}\)|\(?[{_KL}]\)|[{_KL}]\.|\d{{1,2}}\.)\s*[^\n]{{0,6}}'
                       r'(?:1\s*차\s*조\s*정|2\s*차\s*조\s*정|1\s*[·ㆍ,]\s*2\s*차\s*조\s*정|부\s*과\s*과\s*징\s*금\s*(?:의\s*)?결\s*정)', re.M)
_CAP = 4000                       # a passage window never reaches further than this from its quote
_CORP = r'(?:주식회사|\(주\)|㈜|（주）)'


def _footnote_blocks(text: str) -> list[tuple[int, int]]:
    """Footnote blocks at page bottoms: walking up from a page footer ('- 39 -'), consecutive footnote
    starts '92)', '91)', ... (number 10 or more, or a long line) until a heading or body paragraph."""
    lines, offs, pos = text.split('\n'), [], 0
    for ln in lines:
        offs.append(pos)
        pos += len(ln) + 1
    blocks, prev = [], -1
    for i, ln in enumerate(lines):
        if not _FOOTER.match(ln):
            continue
        start, last, j = None, None, i - 1
        while j > prev:
            m = _NOTE.match(lines[j])
            if m:
                n = int(m.group(1))
                if (last is None or n == last - 1) and (n >= 10 or len(lines[j].strip()) > 25):
                    start, last = j, n
                else:
                    break
            elif _is_heading(lines, j) or _PAGE_LINE.match(lines[j]):
                break
            j -= 1
        if start is not None:
            blocks.append((offs[start], offs[i]))
        prev = i
    return blocks


class _Doc:
    """One decision text: quote positions (whitespace-free match), paragraph windows bounded by
    headings and numbered paragraphs (footnote blocks are neither bounds nor kept), pages."""

    def __init__(self, text: str):
        self.text = text
        chars, idx = [], []
        for i, c in enumerate(text):
            if not c.isspace():
                chars.append(c)
                idx.append(i)
        self.sq, self.idx = ''.join(chars), idx
        self.notes = _footnote_blocks(text)
        starts = [a for a, _ in self.notes]
        self.bounds = [m.start() for m in _HEADING.finditer(text)
                       if not self._in_note(m.start(), starts) and not self._wrapped(m.start())]
        self.pages = [(m.start(), int(m.group(1))) for m in PAGE_RE.finditer(text)]

    def _wrapped(self, x: int) -> bool:
        """The heading match at line start x is a wrapped sentence end (R37(a))."""
        if x == 0:
            return False
        e = self.text.find('\n', x)
        line = self.text[x:e if e >= 0 else len(self.text)]
        return _wrapped_da(self.text[self.text.rfind('\n', 0, x - 1) + 1:x - 1], line)

    def _in_note(self, x: int, starts: list[int]) -> bool:
        k = bisect.bisect_right(starts, x) - 1
        return k >= 0 and x < self.notes[k][1]

    def spans(self, quote: str | None) -> list[tuple[int, int]]:
        q = squash(quote or '')
        out, p = [], self.sq.find(q) if q else -1
        while p >= 0:
            out.append((self.idx[p], self.idx[p + len(q) - 1] + 1))
            p = self.sq.find(q, p + 1)
        return out

    def line(self, a: int, b: int) -> tuple[int, int]:
        e = self.text.find('\n', b)
        return self.text.rfind('\n', 0, a) + 1, len(self.text) if e < 0 else e

    def para(self, a: int, b: int) -> tuple[int, int]:
        i = bisect.bisect_right(self.bounds, a) - 1
        j = bisect.bisect_left(self.bounds, b)
        s = self.bounds[i] if i >= 0 else 0
        e = self.bounds[j] if j < len(self.bounds) else len(self.text)
        if a - s > _CAP:
            s = self.line(a - _CAP, a - _CAP)[0]
        if e - b > _CAP:
            e = self.line(b + _CAP, b + _CAP)[1]
        return s, e

    def note_at(self, x: int) -> tuple[int, int] | None:
        """The footnote block holding offset x, if any."""
        k = bisect.bisect_right([a for a, _ in self.notes], x) - 1
        return self.notes[k] if k >= 0 and x < self.notes[k][1] else None

    def clean(self, s: int, e: int, *, keep_notes: bool = False) -> str:
        """text[s:e] without footnote blocks (kept with keep_notes), page footers and page markers."""
        pieces, pos = [], s
        for a, b in () if keep_notes else self.notes:
            if b <= s or a >= e:
                continue
            pieces.append(self.text[pos:max(pos, a)])
            pos = max(pos, b)
        pieces.append(self.text[pos:max(pos, e)])
        kept = [ln for ln in ''.join(pieces).split('\n') if not (_FOOTER.match(ln) or _PAGE_LINE.match(ln))]
        return '\n'.join(kept).strip('\n')

    def passage(self, quotes: Iterable[str], lo: int = 0,
                extra: Iterable[tuple[int, int]] = ()) -> tuple[str, list[tuple[int, int]]]:
        """The paragraphs holding the quotes (occurrences after `lo` preferred) and the `extra` windows,
        merged, in text order."""
        occ = [sp for q in quotes for sp in self.spans(q)]
        occ = [sp for sp in occ if sp[0] >= lo] or occ
        merged: list[list[int]] = []
        for s, e in sorted({self.para(a, b) for a, b in occ} | set(extra)):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        wins = [(s, e) for s, e in merged]
        return '\n…\n'.join(self.clean(s, e) for s, e in wins), wins

    def page_at(self, off: int) -> int:
        k = bisect.bisect_right([p for p, _ in self.pages], off) - 1
        return self.pages[k][1] if k >= 0 else 1

    def page_list(self, wins: Iterable[tuple[int, int]]) -> list[int]:
        out = set()
        for s, e in wins:
            out.update(range(self.page_at(s), self.page_at(max(s, e - 1)) + 1))
        return sorted(out)


def _base(label: str) -> str:
    return re.sub(r'\s*#\d+$', '', label or '')


def _named(seg: str, who: str) -> bool:
    k = name_key(_base(who)) or _loose_key(_base(who))
    return bool(k) and k in squash(seg)


_TOPIC = r'(?:은|는|의경우|에대하여|에대해서|에대해|에대한|에게는)'


def _respondent_names(labels: list[str], text_sq: str, *, list_aliases=False) -> dict[str, list[str]]:
    """Strings that name each respondent in _plain text (R37c'): its full name without legal-form words
    (with '피심인' before it when that is 1-2 letters, so '대상 주식회사' is not the word 대상), and the
    short names the decision defines for it next to the full name. '피심인들', letter subsequences and
    undefined short names never count."""
    out = {}
    for w in labels:
        base = _base(w)
        core = _plain(base)
        names = [core] if len(core) >= 3 else ([f'피심인{core}'] if core else [])
        names += sorted({_plain(x) for x in defined_short_names(base, text_sq, list_aliases=list_aliases)} - {''})
        out[w] = names
    return out


def _mentions(text: str, names: list[str]) -> bool:
    sq = _plain(text)
    return any(n in sq for n in names)


def _rate_paragraphs(doc: _Doc, penalty: str, names: list[str]) -> list[tuple[int, int]]:
    """R37(b): the paragraphs of the penalty section's 부과기준율 subsection (from its heading to the next
    list-marker heading) that have the respondent as their subject ('다만 피심인 남부조합의 경우 …')."""
    p0 = doc.text.find(penalty) if penalty else -1
    m = _RATE_HEAD.search(penalty) if p0 >= 0 else None
    if not m:
        return []
    a = p0 + m.start()
    line_end = doc.text.find('\n', a)
    e = next((x for x in doc.bounds if x > line_end and _MARK_HEAD.match(doc.text, x)), p0 + len(penalty))
    cuts = sorted({a, e, *[x for x in doc.bounds if a < x < e]})
    pat = re.compile('|'.join(re.escape(n) + _TOPIC for n in names)) if names else None
    return [(s, t) for s, t in zip(cuts, cuts[1:]) if pat and pat.search(_plain(doc.text[s:t]))]


def own_passage(doc: _Doc, penalty: str, who: str, fields: Mapping[str, FinalField]) -> str:
    """The respondent's own penalty passage (R28): the lines holding its confirmed quotes (widened to
    the paragraph when that paragraph names it), the paragraphs of the 산정기준 part of the penalty
    section (before the first adjustment heading) that name it, and the penalty-section lines that name
    it (table rows). Never the whole decision: narrative and other respondents' paragraphs stay out."""
    text, parts = doc.text, []
    for k in OWN_QUOTE_FIELDS:
        if k not in fields:
            continue
        quotes = [fields[k].quote]
        if k in ADJ and isinstance(fields[k].value, list):
            quotes += [a.get('reason_text', '') for a in fields[k].value if isinstance(a, dict)]
        for q in quotes:
            for a, b in doc.spans(q):
                s, e = doc.para(a, b)
                if not _named(text[s:e], who):
                    s, e = doc.line(a, b)
                parts.append(doc.clean(s, e))
    p0 = text.find(penalty) if penalty else -1
    if p0 >= 0:
        m = _ADJ_HEAD.search(penalty)
        base_end = p0 + (m.start() if m else len(penalty))
        cuts = sorted({p0, base_end, *[x for x in doc.bounds if p0 < x < base_end]})
        parts += [doc.clean(a, b) for a, b in zip(cuts, cuts[1:]) if _named(text[a:b], who)]
        parts += [ln for ln in penalty.split('\n') if _named(ln, who)]
    return '\n'.join(parts)


_PER_BID = re.compile(
    r'(?:입찰|합의|공동행위)(?:건)?(?:별(?:로)?|마다).{0,24}?(?:산정기준|조정금액|부과과징금)'
    r'|(?:입찰|합의)(?:건)?(?:별(?:로)?|마다)(?:따로|각각)?(?:산정|계산).{0,20}?(?:기준|과징금|합산|총합)'
    r'|(?:입찰|합의)(?:별(?:로)?|마다)(?:따로|별도로)(?:산정|계산)'
    r'|(?:각각|별도로)(?:산정|계산)(?:한|하여).{0,30}?(?:합산|합계|총합)'
)
_ASSOCIATION = re.compile(r'협회|협동조합|조합|연합회|사업자단체')
_BUDGET = re.compile(r'연간예산(?:액)?|(?:예산(?:액)?|회비).{0,40}?(?:기준|산정|부과기준율)'
                     r'|(?:기준|산정).{0,24}?(?:예산(?:액)?|회비)')
_TABLE_TITLE = re.compile(r'^[ \t]*<\s*표\s*[^>\n]+>', re.M)


def _shared_calculation(penalty: str, names: list[str], all_names: list[str]) -> str:
    """Named calculation sentences and table header/row pairs, including defined short names."""
    chunks = []
    starts = [m.start() for m in _TABLE_TITLE.finditer(penalty)]
    pos = 0
    for start, stop in zip(starts, [*starts[1:], len(penalty)]):
        chunks.extend(part for part in re.split(r'(?<=[가-힣])\.\s+|\n(?=\d+\s+[가-힣])', penalty[pos:start])
                      if _mentions(part, names))
        block = penalty[start:stop]
        # The first numbered prose paragraph or section after the caption ends the table.
        boundary = re.search(r'\n(?=(?:\d{1,4}\s+(?:피심인|이에|위|따라서|이상)|'
                             r'(?:\d|[가-하])\)\s+(?:산정기준|부과과징금|[12]차\s*조정)))', block)
        pos = start + boundary.start() if boundary else stop
        header, rows, in_rows = [], [], False
        for line in penalty[start:pos].splitlines():
            if _mentions(line, all_names):
                in_rows = True
                if _mentions(line, names):
                    rows.append(line)
            elif not in_rows and (not re.search(r'\d{1,3}(?:,\d{3})+|\d{4,}', line) or line.startswith('<')):
                header.append(line)
        chunks.extend('\n'.join([*header, row]) for row in rows)
    chunks.extend(part for part in re.split(r'(?<=[가-힣])\.\s+|\n(?=\d+\s+[가-힣])', penalty[pos:])
                  if _mentions(part, names))
    return '\n'.join(chunks)


def synthetic_exclusion(who: str, own: str, shared: str, penalty: str) -> str | None:
    """Return the first applicable exclusion reason for a synthetic calculation."""
    if _ASSOCIATION.search(who) or _BUDGET.search(squash(own + '\n' + shared)):
        return 'association_budget'
    if _PER_BID.search(squash(penalty)):
        return 'per_bid_calculation'
    if bid_cut_cues(own):
        return 'bid_cut_cues'
    if bid_cut_cues(shared):
        return 'bid_cut_shared'
    return None


def _resp_numbers(labels: list[str], order: str, text: str) -> dict[str, int]:
    """Respondent numbers: 'N)' of the 주문 amount line 'N) 이름 : 금액원' when every respondent has a
    distinct one; else 1..n by (that number, first position in the text, label)."""
    osq, tsq = squash(order), squash(text)
    found, rank_key = {}, {}
    for lab in labels:
        key = name_key(_base(lab))
        k = int(m.group(1)) if (m := re.search(r'#(\d+)$', lab)) else 1
        hits = list(re.finditer(rf'(\d{{1,3}})\){_CORP}?{re.escape(key)}{_CORP}?[:：]', osq)) if key else []
        if len(hits) >= k:
            found[lab] = int(hits[k - 1].group(1))
        p = tsq.find(key) if key else -1
        rank_key[lab] = (found.get(lab, 10 ** 6), p if p >= 0 else 10 ** 9, lab)
    if len(found) == len(labels) and len(set(found.values())) == len(found):
        return found
    return {lab: i for i, lab in enumerate(sorted(labels, key=rank_key.get), 1)}


def _rules(decision_date: str, end: str | None, unit: int | None) -> tuple[list, str]:
    """([RuleSet, ...], basis) for T5; ([], reason) when there is none. R29: a confirmed end picks the
    고시 version and law (one RuleSet). R31: without it, every version the 부칙 could pick
    (calculator.candidate_rulesets, the decision-date one first). The stated rounding unit applies."""
    try:
        if end:
            cands, basis = [ruleset_for(decision_date, violation_end=end)], 'violation_end'
        else:
            cands, basis = candidate_rulesets(decision_date), 'decision_date'
    except ValueError:
        return [], 'no_rules'
    if unit:
        cands = [replace(r, rounding_unit_krw=int(unit)) for r in cands]
    return cands, basis


# 합의일이 분명하지 않아 최초 실행일(투찰·입찰)을 시기로 삼는 문장(검토로 넓힘). 공백을 없애고
# 날짜('2022.10.31.', '21.5.17.')를 '#'로 바꾼 한 문장에 건다(날짜 속 마침표가 [^.]를 끊지 않게).
# _AGREE_UNCLEAR: 합의한 날을 특정할 수 없다는 말. 합의를 가리키는 말 뒤 40자 안에 '실행'이 오면(합의일과 실행개시일을
# 모두 특정 못 함) 걸지 않는다. 두 번째 꼴은 '합의는 … 성립된 것으로 보이나, 구체적인 날짜를 특정하기 어려우므로'.
_NOT_SURE = r'(?:않|아니|어려|어렵|곤란|없|불가)'
_AGREE_UNCLEAR = re.compile(
    r'합의(?:일|일자|시점|시기|한날|를한날|가이루어진날|가성립한날)(?:(?!실행)[^.]){0,40}?(?:명확|분명|특정|확정)'
    rf'[^.]{{0,20}}?{_NOT_SURE}'
    r'|합의(?:는|가|를|한사실이|한사실은)(?:(?!실행)[^.]){0,80}?(?:나|으나|지만|는데),?'
    rf'구체적(?:인|으로)?(?:날짜|일자|일시|시기|시점|날)(?:를|을|까지)?(?:특정|확정)하기{_NOT_SURE}')
_FIRST_ACT_WORD = r'(?:최초[^.]{0,30}?(?:실행|투찰|입찰)|실행개시일|실행일|투찰일|입찰일)'
_FIRST_ACT = re.compile(rf'(?:{_AGREE_UNCLEAR.pattern})[^.]{{0,60}}?{_FIRST_ACT_WORD}')
# 표 칸·표 머리의 꼴: '2014. 3. 24.(최초 투찰일, 합의일 특정 곤란)', '시기 (각 피심인별 합의에 따른 최초 입찰일, 합의일
# 특정 곤란)'. 표는 행마다 근거가 다를 수 있어 문장이 아니라 인용 자체에서만 찾는다.
_FIRST_ACT_TABLE = re.compile(
    r'최초[^.]{0,8}?(?:실행|투찰|입찰)일[,·]?합의(?:일|시점)(?:을|이)?(?:특정|확정)(?:곤란|불가|불능|어려움)')
_SENTENCE_DATE = re.compile(r'\d{1,4}\.\d{1,2}\.(?:\d{1,2}\.)?')
_START_BASIS_ALT = {'실행개시일': '기타', '기타': '실행개시일'}


def _quote_sentence(doc: '_Doc', a: int, b: int, reach: int = 600) -> str:
    """The squashed sentence holding text[a:b]: back to the previous '다.', on to the next one (page
    footers and markers dropped, so a sentence split by a page break reads whole). A quote inside a page
    footnote is read inside that footnote (the body around it is another sentence)."""
    note = doc.note_at(a)
    lo, hi = note if note else (0, len(doc.text))
    read = (lambda x, y: doc.clean(x, y, keep_notes=True)) if note else doc.clean
    before = squash(read(max(lo, a - reach), a))
    mid = squash(read(a, b))
    after = '' if mid.endswith('다.') else squash(read(b, min(hi, b + reach)))
    k, e = before.rfind('다.'), after.find('다.')
    return (before[k + 2:] if k >= 0 else before) + mid + (after[:e + 2] if e >= 0 else after)


def start_basis_alt(doc: '_Doc', quotes: Iterable[str | None], basis: str) -> list[str]:
    """[the other accepted start basis] when the decision takes the first execution as the start because
    the agreement date cannot be fixed (design choice); [] otherwise. A table quote that says so itself
    ('최초 투찰일, 합의일 특정 곤란') counts for either basis. In a quote's sentence: for the gold
    '실행개시일' (the start is the execution, by the gold) the sentence must say the agreement date is
    unclear; for '기타' it must also take the first execution (투찰·입찰·실행) after saying so."""
    other = _START_BASIS_ALT.get(basis)
    if other is None:
        return []
    pattern = _AGREE_UNCLEAR if basis == '실행개시일' else _FIRST_ACT
    for quote in quotes:
        if not quote:
            continue
        if _FIRST_ACT_TABLE.search(squash(quote)):
            return [other]
        if any(pattern.search(_SENTENCE_DATE.sub('#', _quote_sentence(doc, a, b))) for a, b in doc.spans(quote)):
            return [other]
    return []


# 공개 전 정답 감사: 종기 근거의 복수 정답. 평가 지시문(prompts/eval/T2.md)은 '기타'를 "입찰 실시일이나 공고일 등을
# 대신 쓰는 경우", '합의파기일'을 "합의를 깨거나 … 탈퇴한 사실"로 적는다. 추출 코드북은 마지막 투찰·입찰을 '실행종료일'로,
# 발주 방식 변경 등으로 사실상 파기된 날을 '기타'로 적으므로 두 근거 모두 맞는 문항이 생긴다. 인용 자체에서만 찾는다
# (공백을 지운 꼴; 표 칸·표 머리, '종기는 … 마지막 입찰참가일이라고 봄이 타당하다' 같은 근거 문장).
# 종기가 입찰일인 꼴: '(입찰 종료일)', '(마지막 투찰일)', '마지막 입찰참가일', '마지막으로 입찰에 참여하여 투찰한',
# '투찰일인', '합의대로 투찰하였으므로', '입찰일인', '입찰에서 마감일인', '입찰에서 … 견적서를 제출'. 시기 칸의 '최초 입찰일'·
# '최초 투찰일'은 빼고, 입찰 '계약'의 종료일·수주활동보고일·납품일은 걸리지 않는다.
_END_BID = re.compile(r'(?:마지막|최종)(?:으로)?(?:입찰|투찰)|(?<!최초)입찰(?:종료|참가|참여|마감)?일'
                      r'|(?<!최초)투찰(?:일|한|하였)|입찰에서마감일|입찰에서.{0,40}?견적서를?제출')
# 합의가 깨진 날이 종기인 꼴: '공동행위가 사실상 파기되어', '합의가 사실상 소멸되었다고', '합의 파기를 공표하기 전날'.
# '합의를 파기하는 등의 사실이 없으므로'(파기가 없다는 말)는 걸리지 않는다. 바로 뒤가 부정이면 뺀다:
# '사실상 파기되었다고 보기 어렵다', '… 볼 수 없', '사실상 파기되지 않았', '파기를 공표한 사실이 없'. '파기되어 더 이상
# 유지되지 않게'의 '않'은 파기를 부정하지 않으므로 뒤쪽 짧은 창(공백 지운 꼴 12자)에서 부정 꼴만 본다.
_END_BREAK = re.compile(r'사실상파기|사실상소멸|합의파기를?(?:공표|선언|통보)')
_END_BREAK_DENIED = re.compile(r'(?:되|하)지(?:않|아니|못)'
                               r'|[^.]{0,12}?(?:보기(?:는|도)?(?:어렵|힘들)|볼수(?:는|도)?없|할수(?:는|도)?없'
                               r'|단정하기(?:는|도)?어렵|인정하기(?:는|도)?어렵|사실(?:이|은|도)?없)')
_END_BASIS_ALT = {'실행종료일': ('기타', _END_BID, None), '기타': ('합의파기일', _END_BREAK, _END_BREAK_DENIED)}


def _says(pattern: re.Pattern, denied: re.Pattern | None, text: str) -> bool:
    """`pattern` occurs in `text` at least once not followed (right after it) by a `denied` form."""
    return any(denied is None or not denied.match(text, m.end()) for m in pattern.finditer(text))


def end_basis_alt(quotes: Iterable[str | None], basis: str) -> list[str]:
    """[the other accepted end basis] (label audit before release), [] otherwise: for the gold '실행종료일'
    when the end or end-basis quote says the end is a bid date ('기타' also correct: the eval prompt's 기타 reads
    "… 입찰 실시일이나 공고일 등을 대신 쓰거나 …"); for the gold '기타' when a quote says the agreement was broken in
    fact or announced broken, not denying it ('합의파기일' also correct)."""
    other, pattern, denied = _END_BASIS_ALT.get(basis, (None, None, None))
    if other is None:
        return []
    return [other] if any(q and _says(pattern, denied, squash(q)) for q in quotes) else []


T2_ALT_PATH = paths.DATA / 'rules' / 'T2_복수정답.json'


@cache
def load_t2_alts(path=None) -> dict[tuple[str, str], tuple[str, ...]]:
    """{(decision_no, respondent): bases} from data/rules/T2_복수정답.json (independent review): the design choice holds
    for that respondent but its quote's sentence does not say so (the reason is in an earlier paragraph: one
    pointing at the period table, or the sentence a '다만' sentence adapts), so the sentence rule cannot read
    it. Only the pair 실행개시일·기타 of that design choice."""
    path = T2_ALT_PATH if path is None else Path(path)
    if not path.is_file():
        return {}
    out: dict = {}
    for row in json.loads(path.read_text(encoding='utf-8'))['entries']:
        bases = tuple(row['bases'])
        if (set(bases) != set(_START_BASIS_ALT) or len(bases) != len(set(bases)) or not row['respondents']
                or not row.get('evidence', '').strip()):
            raise ValueError(f"T2 복수 정답 지정을 읽을 수 없습니다: {row.get('decision_no')} {bases}")
        for who in row['respondents']:
            if (row['decision_no'], who) in out:
                raise ValueError(f"T2 복수 정답 지정이 겹칩니다: {row['decision_no']} {who}")
            out[(row['decision_no'], who)] = bases
    return out


def t2_designated_alt(bases: tuple[str, ...], basis: str, label: str = '') -> list[str]:
    """The designated bases other than the gold one. A gold basis outside the designation is stale: ValueError."""
    if basis not in bases:
        raise ValueError(f'T2 복수 정답 지정이 정답과 맞지 않습니다: {label} {basis} / {bases}')
    return [b for b in bases if b != basis]


T4_ALT_PATH = paths.DATA / 'rules' / 'T4_복수정답.json'              # development decisions only (committed)
T4_ALT_TEST_PATH = paths.DATA / 'rules' / 'T4_복수정답_시험.json'    # test decisions (local, git-ignored)


def _t4_rows(paths_: Iterable[Path]) -> list[dict]:
    rows = []
    for path in paths_:
        if path.is_file():
            rows += json.loads(path.read_text(encoding='utf-8'))['entries']
    return rows


@cache
def load_t4_alts(path=None) -> dict[tuple[str, str], tuple[tuple[str, tuple[str, ...]], ...]]:
    """{(decision_no, respondent): ((step, codes), ...)} from data/rules/T4_복수정답.json (development
    decisions, committed) and T4_복수정답_시험.json (test decisions, kept local: a designation shows the gold
    code), or from `path` alone: in that step, a gold adjustment coded with one of `codes` is also right
    with another of them (widened by the label audit before release). One respondent and step designated
    twice is an error."""
    rows = _t4_rows([T4_ALT_PATH, T4_ALT_TEST_PATH] if path is None else [Path(path)])
    out: dict = {}
    for row in rows:
        step, codes = row['step'], tuple(row['codes'])
        if (step not in ADJ or len(set(codes)) < 2 or len(codes) != len(set(codes)) or not row['respondents']
                or not row.get('evidence', '').strip()):
            raise ValueError(f"T4 복수 정답 지정을 읽을 수 없습니다: {row.get('decision_no')} {step} {codes}")
        for who in row['respondents']:
            have = out.get((row['decision_no'], who), ())
            if any(s == step for s, _ in have):
                raise ValueError(f"T4 복수 정답 지정이 겹칩니다: {row['decision_no']} {who} {step}")
            out[(row['decision_no'], who)] = have + ((step, codes),)
    return out


def t4_answer_alts(answer: dict, alts, label: str = '') -> dict[str, list[list[dict]]]:
    """{'<step>_alt': [adjustment list, ...]}: the gold list of a designated step with each adjustment whose
    code is in the designated codes recoded to the others (every combination; the gold list itself left
    out). A designation whose step has none of its codes is stale: ValueError."""
    out: dict[str, list] = {}
    for step, codes in alts:
        rows = answer[step]
        if not any(r['code'] in codes for r in rows):
            raise ValueError(f'T4 복수 정답 지정이 정답과 맞지 않습니다: {label} {step} {codes} / {rows}')
        choices = [codes if r['code'] in codes else (r['code'],) for r in rows]
        for combo in product(*choices):
            alt = [dict(r, code=c) for r, c in zip(rows, combo)]
            if alt != rows and alt not in out.setdefault(f'{step}_alt', []):
                out[f'{step}_alt'].append(alt)
    return out


# 사업자단체 금지행위(구법 제26조 제1항·현행법 제51조 제1항)의 조문. 그 기준율(연간예산액 기준)은 부당한 공동행위의
# 고시 등급 구간과 맞지 않는다. _ASSOCIATION(이름)은 공동행위에 참가한 협동조합도 걸려 T3에는 쓰지 않는다.
_ASSOCIATION_ARTICLE = re.compile(r'(?:26|51)-1-')
_CARTEL_RATE_MAX = 20                     # 공동행위 고시 구간의 가장 높은 상한(제2021-50호 이후 매우중대 20% 이하)


def t3_exclusion(articles, rate) -> str | None:
    """Why a respondent gets no T3 item , or None. 'association_article': a gold article of
    the association prohibition (26-1-x / 51-1-x); 'association_rate': a rate above 20% that no grade band
    of any 고시 version holds (an association rate whose articles are not confirmed)."""
    from . import audit_t3              # audit_t3 -> refs -> items: import here, not at module load
    if any(isinstance(a, str) and _ASSOCIATION_ARTICLE.match(a) for a in articles or ()):
        return 'association_article'
    if rate is not None and float(rate) > _CARTEL_RATE_MAX and not audit_t3.in_any_band(rate):
        return 'association_rate'
    return None


def _t3_gold(no: str, who: str, decision_date: str, end: str | None, gravity: str, rate) -> tuple[dict, dict]:
    """(answer, meta) of a T3 item: the grade of the applied rate and the gold grade's band.

    The versions come from the evidence (audit_t3.applied_versions), never from the gold grade. A grade's
    band is the overlap of its bands in those versions. The stated grade is kept when its band holds the
    rate; else the one other grade whose band holds it becomes the gold grade (meta.stated_gravity,
    meta.gravity_from_rate). Without a band, meta.rate_band_none says why: 'no_rules' (no version),
    'off_table' (no grade holds the rate in any of the versions; meta.rate_off_table), 'versions_disagree'
    (the versions the evidence leaves open put the rate in different grades or none, so no overlap holds
    it); the grader then needs the exact rate."""
    from . import audit_t3              # audit_t3 -> refs -> items: import here, not at module load
    versions, basis = audit_t3.applied_versions(no, who, decision_date, end)
    meta: dict = {}
    got = audit_t3.band_for(gravity, rate, versions)
    if got is None and versions:
        others = [g for g in audit_t3.GRADES if g != gravity and audit_t3.band_for(g, rate, versions)]
        if len(others) == 1:
            meta.update(stated_gravity=gravity, gravity_from_rate=True)
            gravity = others[0]
            got = audit_t3.band_for(gravity, rate, versions)
        elif others:                    # cannot happen: one version's grade bands do not overlap
            meta.update(rate_grade_ambiguous=others, rate_band_none='grade_ambiguous')
        elif not any(audit_t3.grade_of_rate(rate, versions).values()):
            meta.update(rate_off_table=True, rate_band_none='off_table')
        else:
            meta['rate_band_none'] = 'versions_disagree'
    if got is not None:
        band, used, ambiguous = got
        meta['rate_band'] = {'version': ', '.join(used), 'low': float(band.low), 'high': float(band.high),
                             'high_inclusive': band.high_inclusive, 'basis': basis}
        if ambiguous:
            meta['band_ambiguous'] = True
    elif not versions:
        meta['rate_band_none'] = basis
    return {'gravity': gravity, 'base_rate_pct': rate}, meta


def _texts(x) -> list[str]:
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        return [t for v in x.values() for t in _texts(v)]
    if isinstance(x, list):
        return [t for v in x for t in _texts(v)]
    return []


def _leaks(task: str, inp: dict, answer: dict) -> list[str]:
    out = []
    for k, v in inp.items():
        pats = 'T3L1' if (k == 'facts' and task == 'T3L2') else task
        for t in _texts(v):
            out += leak_findings(t, pats)
    out += answer_findings('\n'.join(_texts(inp)), task, answer)
    return list(dict.fromkeys(out))


class _Masker:
    """mask_facts with the decision's natural-person names; counts the names replaced, once per text."""

    def __init__(self, names: list[str]):
        self.names, self.seen, self.occ, self.hit = names, set(), 0, set()

    def __call__(self, text: str) -> str:
        if self.names and text not in self.seen:
            self.seen.add(text)
            for n in self.names:
                c = count_names(text, [n])
                self.occ += c
                if c:
                    self.hit.add(n)
        return mask_facts(text, self.names)


# ---------------------------------------------------------------- items

def _new_stats() -> dict:
    return {'skipped': defaultdict(Counter), 'leak': Counter(), 'long': Counter(), 'masked_names': {},
            'regime_conflict': Counter(), 'version_ambiguous_same': Counter(), 't2_end_derived': 0,
            'no_text': [], 'split': {}, 'documents': {'groups': 0, 'numbers': 0, 'duplicate_items_avoided': 0},
            'split_file': None, 'sibling_diff_answer': Counter(), 'cross_decision_duplicates': 0,
            'identical_inputs': [], 't3_rate_band': {}, 't2_start_basis_alt': Counter(),
            't2_start_basis_alt_designated': Counter(), 't2_end_basis_alt': defaultdict(Counter),
            't4_answer_alt': Counter()}


_EVIDENCE = {'T3L2': ('reasoning',), 'T4': ('adj1_passage', 'adj2_passage', 'final_adj_passage')}


def _answer_key(it: Item) -> str:
    """The gold answer without the also-accepted alternatives (*_alt): those widen the grading of one item
    and do not make its gold differ from a sibling's."""
    return json.dumps({k: v for k, v in it.answer.items() if not k.endswith('_alt')}, ensure_ascii=False,
                      sort_keys=True)


def _sibling_rules(keyed: list[tuple], names: Mapping[str, list[str]], st: dict) -> list[tuple]:
    """R37c': siblings of one decision with the same input (T1/T2/T3L1: everything but the respondent;
    T3L2: the reasoning; T4: the three passages) and different answers. T1/T2/T3L1 items are kept and
    marked meta.sibling_diff_answer. A T3L2/T4 item is kept only when its passage names its respondent
    (full name or a short name defined next to it); otherwise it is counted and not emitted."""
    groups: dict[tuple, list] = defaultdict(list)
    for k, it in keyed:
        if it.task in _EVIDENCE:
            key = [it.input.get(x) for x in _EVIDENCE[it.task]]
        else:
            key = {x: v for x, v in it.input.items() if x != 'respondent'}
        groups[(it.task, json.dumps(key, ensure_ascii=False, sort_keys=True))].append((k, it))
    keep = []
    for (task, _), members in groups.items():
        if len({_answer_key(it) for _, it in members}) == 1:
            keep += members
            continue
        for k, it in members:
            if task in _EVIDENCE:
                passage = '\n'.join(t for x in _EVIDENCE[task] for t in _texts(it.input.get(x)))
                if _mentions(passage, names[it.respondent]):
                    keep.append((k, it))
                else:
                    st['skipped'][task]['skip_identical_input_diff_answer'] += 1
            else:
                it.meta['sibling_diff_answer'] = True
                keep.append((k, it))
    return keep


def _across_decisions(keyed: list[tuple], st: dict) -> list[tuple]:
    """R39: items with an identical input in several decisions. Same answer: emitted once, under the
    smallest 의결번호 (cross_decision_duplicates). Different answers: T3L2/T4 items are dropped
    (skip_identical_input_diff_answer), the others kept and marked sibling_diff_answer. The decision
    groups are kept in st['identical_inputs'] (kab split --freeze joins them into one split unit)."""
    groups: dict[tuple, list] = defaultdict(list)
    for k, it in keyed:
        groups[(it.task, json.dumps(it.input, ensure_ascii=False, sort_keys=True))].append((k, it))
    keep = []
    for (task, _), members in groups.items():
        nos = sorted({it.decision_no for _, it in members})
        if len(nos) == 1:
            keep += members
            continue
        st['identical_inputs'].append(nos)
        if len({_answer_key(it) for _, it in members}) == 1:
            first = [(k, it) for k, it in members if it.decision_no == nos[0]]
            keep += first
            st['cross_decision_duplicates'] += len(members) - len(first)
        elif task in _EVIDENCE:
            st['skipped'][task]['skip_identical_input_diff_answer'] += len(members)
        else:
            for k, it in members:
                it.meta['sibling_diff_answer'] = True
                keep.append((k, it))
    return keep


def _count(keyed: list[tuple], st: dict) -> None:
    for _, it in keyed:
        m, t = it.meta, it.task
        st['leak'][t] += bool(m.get('leak'))
        st['long'][t] += bool(m.get('long'))
        st['t2_end_derived'] += bool(m.get('t2_end_derived'))
        if t == 'T2' and it.answer.get('start_basis_alt'):
            st['t2_start_basis_alt'][m.get('split')] += 1
            if (it.decision_no, it.respondent) in load_t2_alts():
                st['t2_start_basis_alt_designated'][m.get('split')] += 1
        if t == 'T2':
            for alt in it.answer.get('end_basis_alt') or ():
                st['t2_end_basis_alt'][alt][m.get('split')] += 1
        if t == 'T4' and any(k.endswith('_alt') for k in it.answer):
            st['t4_answer_alt'][m.get('split')] += 1
        st['version_ambiguous_same'][t] += bool(m.get('version_ambiguous_same'))
        st['regime_conflict'][t] += bool(m.get('regime_conflict'))
        st['sibling_diff_answer'][t] += bool(m.get('sibling_diff_answer'))
        if t in _T3:
            c = st['t3_rate_band'].setdefault(t, {}).setdefault(m.get('split'), Counter())
            c['items'] += 1
            c['band' if 'rate_band' in m else 'no_band'] += 1
            for key in ('band_ambiguous', 'gravity_from_rate', 'rate_off_table', 'rate_grade_ambiguous'):
                c[key] += bool(m.get(key))
            if 'rate_band' in m:
                c[f"band_basis:{m['rate_band']['basis']}"] += 1
            elif m.get('rate_band_none'):
                c[f"no_band_reason:{m['rate_band_none']}"] += 1


def _decision_items(no: str, fields: dict, dec, split: str, seed: int, st: dict,
                    group: list[str] | None = None) -> list[tuple]:
    text = dec.text
    sec = split_sections(text)
    doc = _Doc(text)
    dfs = fields.get('', {})
    regime = dfs['law_regime'].value if 'law_regime' in dfs else None
    unit = dfs['rounding_unit_krw'].value if 'rounding_unit_krw' in dfs else None
    labels = [k for k in fields if k]
    nums = _resp_numbers(labels, sec.order, text)
    persons = natural_person_names(labels, text)
    mask = _Masker(persons)
    lo = text.find(sec.disposition) if sec.disposition else 0
    fact_parts = [(text.find(x), x) for x in (sec.basic_facts, sec.found_facts) if x.strip()]
    facts = mask('\n'.join(x for _, x in fact_parts)) if fact_parts else ''
    fact_pages = doc.page_list([(a, a + len(x)) for a, x in fact_parts])
    names = _respondent_names(labels, doc.sq)
    t2_alts = load_t2_alts()
    unknown = sorted(w for n, w in t2_alts if n == no and w not in labels)
    if unknown:
        raise ValueError(f'T2 복수 정답 지정의 피심인이 확정 DB의 {no} 피심인이 아닙니다: {unknown}')
    out = []

    def add(task, who, inp, ans, pages, **extra):
        meta = {'regime': regime, 'split': split, 'group': list(group or [no]), 'source_pages': pages,
                'facts_chars': len(inp.get('facts', '')), 'input_chars': sum(len(t) for t in _texts(inp))}
        meta.update(extra)
        leak = _leaks(task, inp, ans)
        if leak:
            meta['leak'] = leak
        if meta['input_chars'] > LONG_CHARS:
            meta['long'] = True
        n = nums[who]
        item = Item(f'{task}-{no.replace("의결", "")}-r{n:02d}', task, no, dec.date, who, inp, ans, meta)
        out.append(((TASKS.index(task), no, n), item))

    uses_shared_calculation = bid_cut_cues(sec.penalty) or _BUDGET.search(squash(sec.penalty))
    calculation_names = _respondent_names(labels, doc.sq, list_aliases=True) if uses_shared_calculation else names
    all_names = list({name for known in calculation_names.values() for name in known})
    for who in sorted(labels, key=nums.get):
        f = fields[who]
        shown = mask_facts(_base(who), persons)
        head = {'decision_date': dec.date, 'respondent': shown}

        def need(task):
            """R13: every answer field of `task` confirmed and readable (an adjustment list parse_value
            cannot read is unknown, R37(d)); for the facts tasks, facts to show."""
            if any(k not in f or (k in ADJ and parse_value(k, f[k].value, respondent=who) is None)
                   for k in NEEDS[task]):
                st['skipped'][task]['not_confirmed'] += 1
                return False
            if task != 'T4' and not facts:
                st['skipped'][task]['no_facts'] += 1
                return False
            return True

        if need('T1'):
            arts = f['articles'].value
            add('T1', who, {**head, 'facts': facts}, {'articles': arts}, fact_pages,
                articles_new40=[map_article(a) for a in arts])
        if need('T2'):
            ans = {k: f[k].value for k in NEEDS['T2']}
            others = {name for label in labels if label != who for name in names[label]}
            scope = {'names': names[who], 'other_names': others}
            if answerable_t2(facts, ans['start'], ans['end'], ans['end_basis'], **scope):
                derived = t2_end_derived(facts, ans['end'], ans['end_basis'], **scope)
                alt = start_basis_alt(doc, [f['start_basis'].quote, f['start'].quote], ans['start_basis'])
                if bases := t2_alts.get((no, who)):
                    alt += [b for b in t2_designated_alt(bases, ans['start_basis'], f'{no} {who}') if b not in alt]
                if alt:
                    ans['start_basis_alt'] = alt
                if end_alt := end_basis_alt([f['end'].quote, f['end_basis'].quote], ans['end_basis']):
                    ans['end_basis_alt'] = end_alt
                add('T2', who, {**head, 'facts': facts}, ans, fact_pages, t2_end_derived=derived)
            else:
                st['skipped']['T2']['underdetermined'] += 1
        end = f['end'].value if 'end' in f else None
        for task in ('T3L1', 'T3L2'):
            if not need(task):
                continue
            why = t3_exclusion(f['articles'].value if 'articles' in f else None, f['base_rate_pct'].value)
            if why:
                st['skipped'][task][why] += 1
                st['t3_rate_band'].setdefault(task, {}).setdefault(split, Counter())[f'excluded:{why}'] += 1
                continue
            ans, t3_meta = _t3_gold(no, who, dec.date, end, f['gravity'].value, f['base_rate_pct'].value)
            if task == 'T3L1':
                add(task, who, {**head, 'facts': facts}, ans, fact_pages, **t3_meta)
                continue
            raw, wins = doc.passage([f['gravity'].quote, f['base_rate_pct'].quote], lo,
                                    extra=_rate_paragraphs(doc, sec.penalty, names[who]))
            if not raw:
                st['skipped'][task]['passage_not_found'] += 1
                continue
            add(task, who, {**head, 'facts': facts, 'reasoning': mask_rate_passage(mask(raw))}, ans,
                sorted(set(fact_pages) | set(doc.page_list(wins))), **t3_meta)

        rules = _rules(dec.date, end, unit)
        if need('T4'):
            version = rules[0][0].version if len(rules[0]) == 1 else None     # None: the end would decide
            inp, pages, found = {**head, 'rules_version': version}, set(), True
            for k in ADJ:
                quotes = [f[k].quote] + [a.get('reason_text', '') for a in f[k].value or [] if isinstance(a, dict)]
                raw, wins = doc.passage(quotes, lo)
                found = found and bool(raw)
                inp[f'{k}_passage'] = mask_adjustments(mask(raw))
                pages |= set(doc.page_list(wins))
            if not found:
                st['skipped']['T4']['passage_not_found'] += 1
            else:
                ans = {k: [{'code': a['reason_code'], 'direction': a['direction'], 'pct': a['pct']}
                           for a in parse_value(k, f[k].value, respondent=who)] for k in ADJ}
                if alts := load_t4_alts().get((no, who)):
                    ans.update(t4_answer_alts(ans, alts, f'{no} {who}'))
                add('T4', who, inp, ans, sorted(pages))
        _t5(no, who, f, dec, doc, sec, rules, end, regime, mask, seed, st, add, calculation_names[who], all_names)
    if mask.occ:
        st['masked_names'][no] = {'names': len(mask.hit), 'occurrences': mask.occ}
    return _sibling_rules(out, names, st)


def _t5(no, who, f, dec, doc, sec, rules, end, regime, mask, seed, st, add, names, all_names):
    """T5 items of one respondent. Rate with disclosed sales -> T5orig (real numbers); rate without
    sales -> T5syn (synthetic sales); 정액 -> T5syn with a synthetic fixed base and T5orig with the real
    one (R32). T5orig only when it reproduces the decision; T5syn not when its own passage has bid-cut
    cues (R28); with an unknown end, only when every candidate 고시 version gives the same steps (R31)."""
    sales = f['related_sales_krw'].value if 'related_sales_krw' in f else None
    rate = f['base_rate_pct'].value if 'base_rate_pct' in f else None
    fixed = f['base_fixed_krw'].value if 'base_fixed_krw' in f and rate is None else None
    draw = random.Random(f'{seed}|{no}|{who}').uniform
    if rate is not None and sales is not None:
        jobs = [('T5orig', sales, rate, None, '')]
    elif rate is not None:
        jobs = [('T5syn', int(10 ** draw(*SYN_SALES_LOG10)), rate, None, 'sales')]
    elif fixed is not None:
        jobs = [('T5syn', None, None, int(10 ** draw(*SYN_FIXED_LOG10)), 'base_fixed'),
                ('T5orig', None, None, fixed, '')]
    else:
        st['skipped']['T5syn' if sales is None else 'T5orig']['not_confirmed'] += 1
        return
    cands, basis = rules
    missing = any(k not in f or parse_value(k, f[k].value, respondent=who) is None for k in ADJ)  # R13 / R37(d)
    if missing or not cands:
        for task, *_ in jobs:
            st['skipped'][task]['not_confirmed' if missing else basis] += 1
        return
    adjs = {k: parse_value(k, f[k].value, respondent=who) for k in ADJ}
    calc_adjs = [[Adj(a['reason_text'], a['reason_code'], a['direction'], a['pct']) for a in adjs[k]] for k in ADJ]
    own = own_passage(doc, sec.penalty, who, f)
    cues = bid_cut_cues(own)
    syn_reason = (synthetic_exclusion(who, own, _shared_calculation(sec.penalty, names, all_names), sec.penalty)
                  if any(task == 'T5syn' for task, *_ in jobs) else None)
    for task, s_krw, r_pct, fx_krw, synthetic in jobs:
        if task == 'T5orig' and 'final_amount_krw' not in f:
            st['skipped'][task]['final_unknown'] += 1
            continue
        if task == 'T5syn' and syn_reason:
            st['skipped'][task][syn_reason] += 1
            continue
        try:
            each = [compute_penalty(s_krw, r_pct, fx_krw, *calc_adjs, rs) for rs in cands]
        except ValueError:
            st['skipped'][task]['calc_error'] += 1
            continue
        if any(x != each[0] for x in each[1:]):
            st['skipped'][task]['skip_version_ambiguous'] += 1
            continue
        steps, rs = each[0], cands[0]
        if len(cands) > 1:          # R31a: the latest candidate of the decision's own law, if any
            rs = next((r for r in cands if r.law_regime == regime), cands[0])
        if task == 'T5orig' and steps.final != f['final_amount_krw'].value:
            st['skipped'][task]['bid_cut_cues' if cues else 'no_reproduce'] += 1
            continue
        inp = {'decision_date': dec.date, 'rules_version': rs.version, 'law_regime': rs.law_regime,
               'rounding_unit_krw': rs.rounding_unit_krw,
               'related_sales_krw': s_krw, 'base_rate_pct': r_pct, 'base_fixed_krw': fx_krw}
        for k in ADJ:
            inp[k] = [{'code': a['reason_code'], 'direction': a['direction'], 'pct': a['pct'],
                       'text': mask(mask_amounts(a['reason_text']))} for a in adjs[k]]
        ans = {'base': steps.base, 'after_adj1': steps.after_adj1, 'after_adj2': steps.after_adj2,
               'final': steps.final}
        extra = {'violation_end': end, 'rules_basis': basis, 'synthetic_sales': synthetic == 'sales',
                 'synthetic_base_fixed': synthetic == 'base_fixed'}
        if len(cands) > 1:
            extra['version_ambiguous_same'] = True
        if (regime and regime != rs.law_regime) or (len(cands) > 1 and not regime):
            extra['regime_conflict'] = True                 # stated law differs from, or cannot be
            extra['confirmed_law_regime'] = regime          # checked against, the decision's own
        quotes = [f[k].quote for k in (*ADJ, 'base_rate_pct', 'base_fixed_krw', 'related_sales_krw') if k in f]
        add(task, who, inp, ans, doc.page_list(doc.passage(quotes)[1]), **extra)


def build_items(db: Iterable[FinalField], decisions_by_no: Mapping, seed: int = SEED,
                split: Mapping | None = None, *, item_reviews=()) -> tuple[list[Item], dict]:
    """Items of every task and the counts behind the manifest (skips by task and reason, leaks, masked
    names, split map). `decisions_by_no` maps decision_no -> corpus.Decision (date and text).

    `split` is a make_split() dict; by default the frozen data/splits/v0.json (R35). A DB decision that
    is not in it is an error, never a fresh draw. Numbers that are one document (split['documents'],
    R34) give their items once, under the smallest number, from the fields of all of them (the
    smallest number's field first) and with meta.group = all the numbers."""
    from_file = split is None
    split = load_split() if from_file else split
    smap = split['split']
    doc_of = {n: sorted(g) for g in split.get('documents', []) for n in g}
    db = sorted(db, key=lambda f: f.decision_no)
    missing = sorted({f.decision_no for f in db} - set(smap))
    if missing:
        raise ValueError(f'{len(missing)} decisions are not in the frozen split ({", ".join(missing[:5])}'
                         f'{" …" if len(missing) > 5 else ""}); refreeze it with `kab split --freeze --force`')
    own: dict[str, dict] = defaultdict(lambda: defaultdict(dict))
    by: dict[str, dict] = defaultdict(lambda: defaultdict(dict))
    for f in db:
        own[f.decision_no][f.respondent][f.field] = f
        by[doc_of.get(f.decision_no, [f.decision_no])[0]][f.respondent].setdefault(f.field, f)
    st = _new_stats()
    if from_file:
        st['split_file'] = {'path': SPLIT_PATH.relative_to(paths.REPO).as_posix(),
                            'sha256': hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest()}

    def text_of(no):
        return next((decisions_by_no[n] for n in doc_of.get(no, [no]) if n in decisions_by_no), None)

    st['no_text'] = sorted(no for no in by if text_of(no) is None)
    keyed = []
    for no in sorted(no for no in by if text_of(no) is not None):
        group = doc_of.get(no, [no])
        st['split'][no] = smap[no]
        keyed += _decision_items(no, by[no], text_of(no), smap[no], seed, st, group)
        if len(group) > 1:                  # what the other numbers of the document would have repeated
            st['documents']['groups'] += 1
            st['documents']['numbers'] += len(group)
            for other in group[1:]:
                if other in own and other in decisions_by_no:
                    st['documents']['duplicate_items_avoided'] += len(_decision_items(
                        other, own[other], decisions_by_no[other], smap[other], seed, _new_stats()))
    keyed = _across_decisions(keyed, st)
    exclusions = defaultdict(list)
    for row in item_reviews:
        exclusions[row['key']].append(row)
    for _, item in keyed:
        codes = {r['code'] for key in item_review_keys(item) for r in exclusions.get(key, [])
                 if not r['item_id'] or r['item_id'] == item.item_id}
        if codes:
            item.meta['excluded_by_review'] = sorted(codes)
    _count(keyed, st)
    return [it for _, it in sorted(keyed, key=lambda x: x[0])], st


def make_items(db, decisions_by_no, seed: int = SEED, split: Mapping | None = None) -> list[Item]:
    return build_items(db, decisions_by_no, seed, split)[0]


# ---------------------------------------------------------------- output

def _dist(xs: list[int]) -> dict:
    if not xs:
        return {'min': 0, 'p50': 0, 'p90': 0, 'max': 0, 'mean': 0}
    s = sorted(xs)
    return {'min': s[0], 'p50': s[len(s) // 2], 'p90': s[min(len(s) - 1, int(len(s) * 0.9))], 'max': s[-1],
            'mean': round(statistics.mean(s))}


def manifest(items: list[Item], stats: dict, db_stats: dict, seed: int = SEED) -> dict:
    tasks = {}
    for t in TASKS:
        its = [i for i in items if i.task == t]
        tasks[t] = {'items': len(its), 'excluded_by_review': sum(bool(i.meta.get('excluded_by_review')) for i in its),
                    'decisions': len({i.decision_no for i in its}),
                    'split': {s: sum(i.meta['split'] == s for i in its) for s in ('dev', 'test')},
                    'leak_flagged': stats['leak'][t], 'long': stats['long'][t],
                    'unique_inputs': len({json.dumps(i.input, ensure_ascii=False, sort_keys=True) for i in its}),
                    'input_chars': _dist([i.meta['input_chars'] for i in its])}
    split = stats['split']
    return {'version': 'v0', 'seed': seed, 'dev_frac': DEV_FRAC, 'db': {k: v for k, v in db_stats.items() if k not in ('item_reviews', 'correction_unknown_keys')}, 'tasks': tasks,
            'skipped': {t: dict(sorted(stats['skipped'][t].items())) for t in TASKS if stats['skipped'].get(t)},
            't2_underdetermined': stats['skipped']['T2']['underdetermined'],
            't2_end_derived': stats['t2_end_derived'],
            't2_start_basis_alt': dict(sorted(stats.get('t2_start_basis_alt', {}).items(), key=lambda kv: str(kv[0]))),
            't2_start_basis_alt_designated': dict(sorted(stats.get('t2_start_basis_alt_designated', {}).items(),
                                                         key=lambda kv: str(kv[0]))),
            't2_end_basis_alt': {alt: dict(sorted(c.items(), key=lambda kv: str(kv[0])))
                                 for alt, c in sorted(stats.get('t2_end_basis_alt', {}).items())},
            't4_answer_alt': dict(sorted(stats.get('t4_answer_alt', {}).items(), key=lambda kv: str(kv[0]))),
            'version_ambiguous_same': {t: n for t, n in stats['version_ambiguous_same'].items()},
            'leak_flagged': {t: stats['leak'][t] for t in TASKS}, 'leak_dropped': 0,
            'regime_conflict': {t: n for t, n in stats['regime_conflict'].items()},
            'masked_names': dict(stats['masked_names']), 'no_text_decisions': list(stats['no_text']),
            'documents': dict(stats['documents']), 'split_file': stats['split_file'],
            'sibling_diff_answer': {t: stats['sibling_diff_answer'][t] for t in TASKS},
            'cross_decision_duplicates': stats['cross_decision_duplicates'],
            'identical_input_groups': len(stats['identical_inputs']),
            't3_rate_band': _t3_band_counts(stats.get('t3_rate_band', {})),
            'cross_split_identical_inputs': sum(len({split.get(n) for n in g}) > 1 for g in stats['identical_inputs']),
            'split_counts': {s: sum(v == s for v in split.values()) for s in ('dev', 'test')}, 'split': dict(split)}


def _t3_band_counts(raw: dict) -> dict:
    """{task: {split: counts}} with the band basis counts nested under 'band_basis'."""
    keys = ('items', 'band', 'no_band', 'band_ambiguous', 'gravity_from_rate', 'rate_off_table', 'rate_grade_ambiguous')
    out = {}
    for task in _T3:
        for split, c in sorted(raw.get(task, {}).items(), key=lambda kv: str(kv[0])):
            row = {k: c[k] for k in keys}
            row['band_basis'] = {k.split(':', 1)[1]: v for k, v in sorted(c.items()) if k.startswith('band_basis:')}
            row['no_band_reason'] = {k.split(':', 1)[1]: v for k, v in sorted(c.items())
                                     if k.startswith('no_band_reason:')}
            row['excluded'] = {k.split(':', 1)[1]: v for k, v in sorted(c.items()) if k.startswith('excluded:')}
            out.setdefault(task, {})[split] = row
    return out


def write_items(items: list[Item], stats: dict, db_stats: dict, out_dir: Path = ITEMS_DIR,
                seed: int = SEED) -> dict:
    """<out_dir>/<task>.jsonl for every task and manifest.json; returns the manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for t in TASKS:
        with open(out / f'{t}.jsonl', 'w', encoding='utf-8') as fo:
            for it in items:
                if it.task == t:
                    fo.write(json.dumps(asdict(it), ensure_ascii=False) + '\n')
    man = manifest(items, stats, db_stats, seed)
    (out / 'manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding='utf-8')
    return man
