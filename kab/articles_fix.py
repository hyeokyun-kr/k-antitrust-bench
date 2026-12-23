"""R43: re-decide the applied articles of respondents with mixed or conflicting confirmed law versions.

The first pass read ``articles`` from the decision's shared conclusion sentence ("법 제40조 … 또는
구법 제19조 …"), which covers all respondents together, so a respondent the commission judged under one
Act only got both. The Act that applies to each respondent is settled elsewhere: a footnote or
sentence naming it, a per-respondent period / applied-law table (in the text or an attachment), or
its violation end against the rule "the law in force when the violation ended".

Each decision with such cells is read twice, blind and independently, over the same parts
(``source_parts``): by Claude (``prompts/articles_fix_v1.md``, ``gold_llm.run_claude``, cached) and by a
fresh codex session (``prompts/articles_verify_v2.md``, ``verify_codex.ask_codex``: empty folder,
read-only, log scan, cached by prompt hash). Neither sees the current DB value nor the other's answer.
Code compares the two answers (``agreed``): a cell takes the agreed article set only when both give the
same set and every quote of both is in the source; otherwise it becomes unknown (removed from the
confirmed DB through the corrections layer, ``corrections.py``, and appended to the review overflow).
"""
import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from . import gold_llm, paths, verify_codex
from .corpus import Decision
from .evidence import quote_in_squashed
from .gold_llm import DATE_SQ, PERIOD_WORDS
from .gold_rules import NEW_LAW_DATE
from .reconcile import MIN_QUOTE_CHARS, SEED, FinalField, QueueItem, canonical, name_key, parse_value, same_value, to_row
from .sections import REASON_HEAD, split_sections, squash

FIELD = 'articles'
PROMPT_FILE = Path(__file__).parent / 'prompts' / 'articles_fix_v1.md'
VERIFY_PROMPT_FILE = Path(__file__).parent / 'prompts' / 'articles_verify_v2.md'
PROMPT_VERSION = 'articles_fix_v1'
VERIFY_PROMPT_VERSION = 'articles_verify_v2'
MODEL = 'opus'
NAME = 'articles_mixed_v2'
CORRECTIONS_PATH = paths.DATA / 'gold' / 'corrections' / f'{NAME}.jsonl'
OVERFLOW_PATH = paths.DATA / 'review' / 'overflow.jsonl'
WORK_DIR = paths.DATA / 'verify' / NAME
LLM_RETRIES = 2
GAP = '\n[…]\n'

PART_TITLES = ('위법성 판단', '처분', '결론', '그 밖의 곳 중 적용 법·위반기간·약칭을 적은 문장과 각주',
               '별지 중 피심인별 시기·종기·적용법령')
# law-version wording, on whitespace-free text (the shared '법 제40조 … 또는 구법 제19조' is not it)
LAW_WORDS = re.compile(r'개정되기전의것|개정된것|시행된것|시행되기전의것|적용(?:법령|법률|할법령)|구법.{0,12}적용'
                       r'|[을를](?:각각?)?적용한다')
ALIAS_WORDS = re.compile(r'약칭|(?:이하|이를)[‘\'"“「]')      # short names the text uses for respondents
BEFORE, AFTER, MAX_TABLE = 2, 3, 40          # context lines around a matching line; dated rows after it
ATTACH_HEAD = re.compile(r'^[ \t]*<\s*별\s*지\s*\d*\s*>', re.M)
ATTACH_KEEP = re.compile(r'적용법령|공동행위기간|위반기간|시기.{0,8}종기')


# ---------------------------------------------------------------- the cells

def is_mixed(value) -> bool:
    arts = parse_value(FIELD, value) or []
    return any(a.startswith('19-') for a in arts) and any(a.startswith('40-') for a in arts)


def mixed_cells(final: list[FinalField]) -> list[FinalField]:
    """Auto-confirmed articles cells that hold both a 19-* and a 40-* article, in DB order."""
    return [f for f in final if f.field == FIELD and f.source == 'auto' and is_mixed(f.value)]


_LAW_TABLE = re.compile(r'<(?:표|별지)\d+>[^<>]{0,80}?적용법(?:령|률)?')
_TABLE_END = re.compile(r'<(?:표|별지)\d+>|공정거래위원회는위와같이')
_OLD_LAW = re.compile(r'구(?:공정거래)?법|제19조|제17799호로(?:전부)?개정되기전')
_NEW_LAW = re.compile(r'현행(?:공정거래)?법|제40조|제17799호로(?:전부)?개정(?:된|되어)')
_LAW_NUMBER = re.compile(r'(?<!\d)(?:제)?(15694|17290|17799|18661)(?!\d)(?:호)?(로(?:전부)?개정되기전)?')
_TABLE_DATE = re.compile(DATE_SQ.pattern + r'|\d{4}-\d{1,2}-\d{1,2}|\d{4}년\d{1,2}월\d{1,2}일')


def _table_laws(text: str, names: set[str]) -> dict[str, set[str]]:
    """Collect explicit law versions in named, dated rows of applied-law tables."""
    text = name_key(text)
    tables = list(_LAW_TABLE.finditer(text))
    if not tables:
        return {}
    prefixes = '|'.join(re.escape(n) for n in sorted(names, key=lambda n: (-len(n), n)) if len(n) >= 2)
    if not prefixes:
        return {}
    row = re.compile(rf'(?P<name>{prefixes})(?:\d{{1,2}}\))?[:：(|]?(?={_TABLE_DATE.pattern})')
    out = {}
    for table in tables:
        boundary = _TABLE_END.search(text, table.end())
        block = text[table.end():min(boundary.start() if boundary else len(text), table.end() + 12_000)]
        entries = list(row.finditer(block))
        for i, m in enumerate(entries):
            end = entries[i + 1].start() if i + 1 < len(entries) else len(block)
            dates = list(_TABLE_DATE.finditer(block, m.end(), end))
            if len(dates) < 2:
                continue
            law = block[dates[1].end():min(end, dates[1].end() + 130)]
            versions = {v for rx, v in ((_OLD_LAW, '19'), (_NEW_LAW, '40')) if rx.search(law)}
            if not versions:
                versions = {'19' if int(m[1]) < 17799 or (m[1] == '17799' and m[2]) else '40'
                            for m in _LAW_NUMBER.finditer(law)}
            if versions:
                out.setdefault(m['name'], set()).update(versions)
    return out


def target_cells(final: list[FinalField], decisions: Mapping[str, Decision]) -> list[FinalField]:
    """R43/R45 candidates, including single-law cells contradicted by end date or a law table."""
    ends = {(f.decision_no, name_key(f.respondent)): f.value for f in final if f.field == 'end'}
    names: dict[str, set[str]] = {}
    for f in final:
        if f.field == FIELD:
            names.setdefault(f.decision_no, set()).add(name_key(f.respondent))
    tables = {no: _table_laws(decisions[no].text, labels) for no, labels in names.items() if no in decisions}
    selected = []
    for f in final:
        if f.field != FIELD or f.source != 'auto':
            continue
        laws = {a.split('-')[0] for a in parse_value(FIELD, f.value) or []}
        if laws == {'19', '40'}:
            selected.append(f)
        elif laws in ({'19'}, {'40'}):
            name = name_key(f.respondent)
            end = ends.get((f.decision_no, name))
            dated = {'19' if end < NEW_LAW_DATE else '40'} if end else set()
            stated = tables.get(f.decision_no, {}).get(name, set())
            if dated - laws or stated - laws:
                selected.append(f)
    return selected


# ---------------------------------------------------------------- what both readers see

def _span(text: str, part: str) -> tuple[int, int] | None:
    if not part.strip():
        return None
    a = text.find(part)
    return (a, a + len(part)) if a >= 0 else None


def _other_lines(text: str, lo: int, hi: int, skip: list[tuple[int, int]]) -> str:
    """Lines in text[lo:hi] outside `skip` that state an applied law version, a dated period or a short
    name, with BEFORE / AFTER lines of context and the dated table rows that follow (footnotes included:
    they are lines like any other)."""
    lines, off = [], lo
    for line in text[lo:hi].splitlines(keepends=True):
        lines.append((off, line))
        off += len(line)

    def free(k: int) -> bool:
        return not any(a <= lines[k][0] < b for a, b in skip)

    keep = [False] * len(lines)
    for i, (_, line) in enumerate(lines):
        if not free(i):
            continue
        two = squash(line + (lines[i + 1][1] if i + 1 < len(lines) else ''))
        if not (LAW_WORDS.search(two) or ALIAS_WORDS.search(squash(line))
                or PERIOD_WORDS.search(two) and DATE_SQ.search(two)):
            continue
        end = min(len(lines), i + AFTER + 1)
        while end < len(lines) and end - i < MAX_TABLE and DATE_SQ.search(squash(lines[end][1])):
            end += 1
        for k in range(max(0, i - BEFORE), end):
            keep[k] = keep[k] or free(k)
    runs, cur = [], []
    for k, (_, line) in enumerate(lines):
        if keep[k]:
            cur.append(line)
        elif cur:
            runs.append(''.join(cur).strip('\n'))
            cur = []
    if cur:
        runs.append(''.join(cur).strip('\n'))
    return GAP.join(r for r in runs if r.strip())


def _attachments(text: str, start: int) -> str:
    """Attachments (별지) after `start` whose heading names per-respondent periods or applied laws."""
    heads = [m.start() for m in ATTACH_HEAD.finditer(text, start)]
    out = []
    for k, a in enumerate(heads):
        block = text[a:heads[k + 1] if k + 1 < len(heads) else len(text)]
        if ATTACH_KEEP.search(squash(block[:300])):
            out.append(block.strip('\n'))
    return GAP.join(out)


def source_parts(dec: Decision) -> dict[str, str]:
    """The parts both readers see, by title: the legal analysis, the 처분, the 결론, then -- from the
    reasons before the 결론, outside those parts -- the lines that state an applied law version, a dated
    violation period or a short name (footnotes included), and the attachments that list per-respondent periods
    or applied laws. The 주문 is left out."""
    text = dec.text
    sec = split_sections(text)
    conc = _span(text, sec.conclusion)
    m = REASON_HEAD.search(text)
    lo = m.end() if m else (_span(text, sec.order) or (0, 0))[1]
    hi = conc[0] if conc else len(text)
    skip = [s for s in (_span(text, sec.illegality), _span(text, sec.disposition)) if s]
    return dict(zip(PART_TITLES, (
        sec.illegality.strip() or '(위법성 판단 절을 찾지 못함)',
        sec.disposition.strip() or '(처분 절을 찾지 못함)',
        sec.conclusion.strip() or '(결론 절을 찾지 못함)',
        _other_lines(text, lo, hi, skip) or '(해당 부분 없음)',
        _attachments(text, conc[1] if conc else len(text)) or '(해당 별지 없음)')))


def build_prompt(dec: Decision, cells: list[FinalField], verifier: bool = False,
                 parts: Mapping[str, str] | None = None) -> str:
    """The prompt for one decision. Only the respondent labels of `cells` are used (r1, r2, … in
    order): no reader sees a current value."""
    parts = parts if parts is not None else source_parts(dec)
    fill = {'DECISION_NO': dec.decision_no, 'DATE': dec.date,
            'RESPONDENTS': '\n'.join(f'- r{k}: {c.respondent}' for k, c in enumerate(cells, 1)),
            'PARTS': '\n\n'.join(f'### {t}\n\n{x}' for t, x in parts.items())}
    template = (VERIFY_PROMPT_FILE if verifier else PROMPT_FILE).read_text(encoding='utf-8')
    return re.sub(r'\{\{([A-Z_]+)\}\}', lambda m: fill[m.group(1)], template)


# ---------------------------------------------------------------- the answers

@dataclass
class Reading:
    articles: list[str] | None          # standard form (sorted), None = the reader could not settle it
    quotes: list[str]
    why: str = ''


def parse_readings(raw: str, n: int) -> dict[str, Reading]:
    """Readings by id ('r1' … 'r<n>') from a JSONL answer; the first answer to an id counts, other ids
    and non-JSON lines are ignored."""
    rows, _ = verify_codex.read_jsonl(raw)
    want, out = {f'r{k}' for k in range(1, n + 1)}, {}
    for r in rows:
        rid = r.get('id')
        if rid not in want or rid in out:
            continue
        q = r.get('quotes')
        quotes = [q] if isinstance(q, str) else [x for x in q if isinstance(x, str)] if isinstance(q, list) else []
        why = r.get('why') if isinstance(r.get('why'), str) else ''
        out[rid] = Reading(parse_value(FIELD, r.get('articles')), [x for x in quotes if x.strip()], why)
    return out


def _quotes_ok(reading: Reading, squashed: str) -> bool:
    return bool(reading.quotes) and all(len(squash(q)) >= MIN_QUOTE_CHARS and quote_in_squashed(q, squashed)
                                        for q in reading.quotes)


def agreed(llm: Reading | None, ver: Reading | None, squashed: str) -> tuple[list[str] | None, str]:
    """(the agreed article set, 'agree') when both readers give the same set and every quote of both
    is in the source (whitespace removed, at least MIN_QUOTE_CHARS long); else (None, reason)."""
    llm_none, ver_none = llm is None or llm.articles is None, ver is None or ver.articles is None
    if llm_none or ver_none:
        return None, 'both_null' if llm_none and ver_none else 'llm_null' if llm_none else 'verifier_null'
    if not same_value(FIELD, llm.articles, ver.articles):
        return None, 'disagree'
    if not (_quotes_ok(llm, squashed) and _quotes_ok(ver, squashed)):
        return None, 'quote_not_in_source'
    return parse_value(FIELD, ver.articles), 'agree'


@dataclass
class Correction:
    decision_no: str
    respondent: str
    field: str
    action: str                         # 'replace' | 'keep' | 'unknown'
    old_value: Any
    new_value: Any                      # None for 'unknown'
    quote: str                          # the quote the corrected field keeps (the verifier's first)
    reason: str                         # agree | both_null | llm_null | verifier_null | disagree | quote_not_in_source
    llm_value: Any = None
    llm_quotes: list[str] = field(default_factory=list)
    verifier_value: Any = None
    verifier_quotes: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f'{self.decision_no}|{self.respondent}|{self.field}'


def decide(cell: FinalField, llm: Reading | None, ver: Reading | None, squashed: str) -> Correction:
    value, reason = agreed(llm, ver, squashed)
    old = parse_value(FIELD, cell.value)
    if value is None:
        action, quote = 'unknown', ''
    else:
        action, quote = ('keep' if same_value(FIELD, value, old) else 'replace'), ver.quotes[0]
    return Correction(cell.decision_no, cell.respondent, FIELD, action, old, value, quote, reason,
                      None if llm is None else llm.articles, [] if llm is None else llm.quotes,
                      None if ver is None else ver.articles, [] if ver is None else ver.quotes)


def overflow_item(c: Correction, squashed: str | None = None) -> QueueItem:
    """An unknown cell in the review-queue shape: both readers' values as candidates (deduplicated,
    shuffled with a fixed seed, no source names) and their quotes that are in the source."""
    cands, seen = [], set()
    for v in (c.llm_value, c.verifier_value):
        k = canonical(FIELD, v)
        if k is not None and k not in seen:
            seen.add(k)
            cands.append(parse_value(FIELD, v))
    quotes = [q for q in dict.fromkeys(c.llm_quotes + c.verifier_quotes)
              if squashed is None or quote_in_squashed(q, squashed)]
    rng = random.Random(f'{SEED}|{NAME}|{c.key}')
    rng.shuffle(cands)
    rng.shuffle(quotes)
    return QueueItem(c.decision_no, c.respondent, FIELD, cands, quotes)


# ---------------------------------------------------------------- the two readers

@dataclass
class DecisionRun:
    decision_no: str
    llm: dict[str, Reading] | None = None
    verifier: dict[str, Reading] | None = None
    llm_error: str = ''
    verifier_error: str = ''
    llm_attempts: int = 0
    llm_usage: dict = field(default_factory=dict)
    verifier_from_cache: bool | None = None
    prompt_chars: int = 0


def read_llm(prompt: str, n: int, model: str = MODEL, retries: int = LLM_RETRIES) -> tuple[dict | None, str, int]:
    """(readings, error, attempts). An answer missing some ids, or none at all, is asked again (not
    from the cache); the last answer is kept if it has any reading."""
    got, err = None, ''
    for attempt in range(1, retries + 2):
        try:
            raw = gold_llm.run_claude(prompt, model)
        except Exception as e:                       # network, refusal, cut-off
            err = f'{type(e).__name__}: {e}'
            if attempt <= retries:
                time.sleep(gold_llm.RETRY_WAIT_S * attempt)
            continue
        got = parse_readings(raw, n)
        if len(got) == n:
            return got, '', attempt
        err = f'answer has {len(got)} of {n} respondents'
        if attempt <= retries:
            gold_llm.discard_cached(prompt, model)
    return (got or None), err, retries + 1


def read_verifier(prompt: str, n: int, work_dir: Path, name: str) -> tuple[dict | None, str, bool | None]:
    """(readings, error, from_cache) from one isolated codex run (verify_codex.ask_codex)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    fp = work_dir / f'{name}.md'
    fp.write_text(prompt, encoding='utf-8')
    try:
        raw, from_cache = verify_codex.ask_codex(fp, work_dir / f'{name}.log.txt', version=VERIFY_PROMPT_VERSION)
    except verify_codex.CodexError as e:
        return None, str(e), None
    got = parse_readings(raw, n)
    return got, ('' if len(got) == n else f'answer has {len(got)} of {n} respondents'), from_cache


def read_all(cells_by_no: Mapping[str, list[FinalField]], decisions: Mapping[str, Decision], work_dir: Path,
             on_done=None) -> dict[str, DecisionRun]:
    """Both readers over every decision (LLM 3 at once, codex at most 2 at once, both at the same time)."""
    runs = {no: DecisionRun(no) for no in cells_by_no}
    prompts = {}
    for no, cells in cells_by_no.items():
        parts = source_parts(decisions[no])
        prompts[no] = (build_prompt(decisions[no], cells, parts=parts),
                       build_prompt(decisions[no], cells, verifier=True, parts=parts))
        runs[no].prompt_chars = len(prompts[no][0])
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / f'{no}.llm.md').write_text(prompts[no][0], encoding='utf-8')

    def llm(no):
        r = runs[no]
        r.llm, r.llm_error, r.llm_attempts = read_llm(prompts[no][0], len(cells_by_no[no]))
        r.llm_usage = gold_llm.call_usage(prompts[no][0], MODEL)
        if on_done:
            on_done('llm', r)

    def ver(no):
        r = runs[no]
        r.verifier, r.verifier_error, r.verifier_from_cache = read_verifier(
            prompts[no][1], len(cells_by_no[no]), work_dir, f'{no}.verify')
        if on_done:
            on_done('verify', r)

    def pool(fn, workers):
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(fn, list(cells_by_no)))

    with ThreadPoolExecutor(max_workers=2) as ex:
        for f in [ex.submit(pool, llm, gold_llm.WORKERS), ex.submit(pool, ver, verify_codex.MAX_WORKERS)]:
            f.result()
    return runs


# ---------------------------------------------------------------- decide and write

def write_outputs(corrections: list[Correction], checked_keys: set[str], corrections_path: Path,
                  overflow_path: Path, squashed_by_no: Mapping[str, str]) -> None:
    """The corrections file (rewritten whole) and the overflow file: rows of earlier runs of this fix
    (any checked key) are replaced by this run's unknown cells, every other overflow row is kept."""
    corrections_path.parent.mkdir(parents=True, exist_ok=True)
    corrections_path.write_text(''.join(json.dumps({'key': c.key, **asdict(c),
                                                    'overflow_quotes': overflow_item(c, squashed_by_no.get(c.decision_no)).quotes
                                                    if c.action == 'unknown' else []}, ensure_ascii=False) + '\n'
                                        for c in corrections), encoding='utf-8')
    kept = [l for l in (overflow_path.read_text(encoding='utf-8').splitlines() if overflow_path.exists() else [])
            if l.strip() and json.loads(l)['key'] not in checked_keys]
    new = [json.dumps(to_row(overflow_item(c, squashed_by_no.get(c.decision_no))), ensure_ascii=False)
           for c in corrections if c.action == 'unknown']
    overflow_path.parent.mkdir(parents=True, exist_ok=True)
    overflow_path.write_text(''.join(l + '\n' for l in kept + new), encoding='utf-8')


def summarize(corrections: list[Correction], runs: Mapping[str, DecisionRun]) -> dict:
    usage = {'input_tokens': sum(r.llm_usage.get('input_tokens', 0) for r in runs.values()),
             'output_tokens': sum(r.llm_usage.get('output_tokens', 0) for r in runs.values()),
             'calls': sum(r.llm_usage.get('calls', 0) for r in runs.values())}
    return {'name': NAME, 'model': gold_llm.model_id(MODEL), 'prompt_version': PROMPT_VERSION,
            'verify_prompt_version': VERIFY_PROMPT_VERSION, 'cells': len(corrections),
            'decisions': len({c.decision_no for c in corrections}),
            'actions': dict(Counter(c.action for c in corrections)),
            'reasons': dict(Counter(c.reason for c in corrections)),
            'not_subset': sum(c.action == 'replace' and not set(c.new_value) <= set(c.old_value) for c in corrections),
            'llm_usage': usage, 'llm_usd': round(gold_llm.usd(usage, MODEL), 2),
            'llm_attempts': sum(r.llm_attempts for r in runs.values()),
            'codex_from_cache': sum(bool(r.verifier_from_cache) for r in runs.values()),
            'prompt_chars': sum(r.prompt_chars for r in runs.values())}


def run_fix(final: list[FinalField], decisions: Mapping[str, Decision], corrections_path: Path = CORRECTIONS_PATH,
            overflow_path: Path = OVERFLOW_PATH, work_dir: Path = WORK_DIR, only: set[str] | None = None,
            on_done=None) -> tuple[list[Correction], dict]:
    """Select the mixed cells of the (pre-correction) confirmed DB, read every decision with both
    readers, decide each cell and write the corrections, the overflow rows and a run summary
    (<corrections>.run.json). Nothing is written when a reader failed on a decision."""
    cells = [c for c in target_cells(final, decisions) if only is None or c.decision_no in only]
    by_no: dict[str, list[FinalField]] = {}
    single: dict[str, list[FinalField]] = {}
    for c in cells:
        (by_no if is_mixed(c.value) else single).setdefault(c.decision_no, []).append(c)
    groups = [(by_no, read_all(by_no, decisions, Path(work_dir), on_done=on_done)),
              (single, read_all(single, decisions, Path(work_dir) / 'single', on_done=on_done))]
    runs = {f'{idx}|{no}': run for idx, (_, batch) in enumerate(groups) for no, run in batch.items()}
    failed = {no: (r.llm_error, r.verifier_error) for no, r in runs.items()
              if r.llm is None or r.verifier is None}
    if failed:
        raise RuntimeError(f'reader failed on {len(failed)} decisions, nothing written: {failed}')
    squashed = {no: squash(decisions[no].text) for no in by_no.keys() | single.keys()}
    out = []
    for group, readers in groups:
        for no, cs in group.items():
            r = readers[no]
            for k, c in enumerate(cs, 1):
                out.append(decide(c, r.llm.get(f'r{k}'), r.verifier.get(f'r{k}'), squashed[no]))
    write_outputs(out, {c.key for c in cells}, Path(corrections_path), Path(overflow_path), squashed)
    stats = summarize(out, runs)
    stats['partial_answers'] = {no: [e for e in (r.llm_error, r.verifier_error) if e]
                                for no, r in runs.items() if r.llm_error or r.verifier_error}
    Path(corrections_path).with_suffix('.run.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                                               encoding='utf-8')
    return out, stats
