"""Label audit of the development set: a reproducible sample, the packets two blind AI auditors read,
and the summary of their verdicts, with the method, input defects, underdetermined items
and the labels fixed after it in docs/label_audit.md.

Auditors see no model answers. They compare the gold with the decision text and give one of four verdicts.
The report shows aggregates only: no decision numbers, respondent names or values.
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

from . import paths
from .eval_prompts import build_prompt
from .eval_report import unit_of
from .items import T4_ALT_PATH, T4_ALT_TEST_PATH, TASKS, Item, item_review_keys, load_split
from .report import wilson
from .sections import PAGE_RE

VERDICTS = ('ok', 'extract_error', 'underdetermined', 'multiple_answers')
PER_UNIT = 3
SEED = '20261221'
DERIVATION_KEYS = ('stated_gravity', 'gravity_from_rate', 'synthetic_sales', 'synthetic_base_fixed', 't2_end_derived')


def sample_items(items: list[Item], per_task: int = 30, seed: str = SEED, drop=frozenset(),
                 split_file: dict | None = None) -> list[Item]:
    """Dev items per task, random but reproducible; at most PER_UNIT items of one decision unit per task."""
    split_file = load_split() if split_file is None else split_file
    out = []
    for task in TASKS:
        pool = sorted((i for i in items if i.task == task and i.meta.get('split') == 'dev'
                       and i.decision_no not in drop), key=lambda i: i.item_id)
        random.Random(f'{seed}|{task}').shuffle(pool)
        used, picked = Counter(), []
        for item in pool:
            unit = unit_of(item.decision_no, split_file)
            if used[unit] >= PER_UNIT:
                continue
            used[unit] += 1
            picked.append(item)
            if len(picked) == per_task:
                break
        out.extend(sorted(picked, key=lambda i: i.item_id))
    return out


def _squash(text: str) -> tuple[str, list[int]]:
    chars, idx = [], []
    for i, ch in enumerate(text):
        if not ch.isspace():
            chars.append(ch)
            idx.append(i)
    return ''.join(chars), idx


def quote_page(text: str, quote) -> int | None:
    """Page (=== p.N ===) of the first occurrence of the quote, whitespace ignored; None if absent."""
    if not isinstance(quote, str) or not quote.strip():
        return None
    sq, idx = _squash(text)
    pos = sq.find(''.join(quote.split()))
    if pos < 0:
        return None
    pages = PAGE_RE.findall(text[:idx[pos]])
    return int(pages[-1]) if pages else 1


def _text(decision) -> str:
    return decision if isinstance(decision, str) else decision.text


def _derivation(item: Item) -> dict:
    d = {k: item.meta[k] for k in DERIVATION_KEYS if item.meta.get(k)}
    if item.task.startswith('T3') and item.meta.get('rate_band'):
        d['rate_band'] = item.meta['rate_band']
    return d


def write_packets(sample: list[Item], decisions_by_no: dict, final_fields, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    by_key = final_fields if isinstance(final_fields, dict) else {f.key: f for f in final_fields}
    for sub in ('inputs', 'texts', 'batches', 'results/claude', 'results/codex'):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    for item in sample:
        text = _text(decisions_by_no[item.decision_no])
        evidence = []
        for key in sorted(item_review_keys(item)):
            ff = by_key.get(key)
            if ff is None or not ff.quote:
                continue
            evidence.append({'field': key.split('|', 2)[2], 'value': ff.value,
                             'quote': ff.quote, 'page': quote_page(text, ff.quote)})
        rows.append({'item_id': item.item_id, 'task': item.task, 'decision_no': item.decision_no,
                     'decision_date': item.decision_date, 'respondent': item.respondent, 'gold': {k: v for k, v in item.answer.items() if not k.endswith('_alt')},
                     'accepted_alternatives': {k: v for k, v in item.answer.items() if k.endswith('_alt')},
                     'derivation': _derivation(item),
                     'gold_evidence': evidence, 'source_pages': item.meta.get('source_pages'),
                     'input_file': f'inputs/{item.item_id}.txt', 'decision_text_file': f'texts/{item.decision_no}.txt'})
        p = build_prompt(item, 'A', 'closed')
        (out_dir / 'inputs' / f'{item.item_id}.txt').write_text(
            f'##### system\n{p.system}\n\n##### prefix\n{p.cached_prefix}\n\n##### question\n{p.question}\n',
            encoding='utf-8')
        (out_dir / 'texts' / f'{item.decision_no}.txt').write_text(text, encoding='utf-8')
    (out_dir / 'packets.jsonl').write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    for n, task in enumerate(TASKS, 1):
        ids = [i.item_id for i in sample if i.task == task]
        if ids:
            (out_dir / 'batches' / f'B{n}.txt').write_text('\n'.join(ids) + '\n', encoding='utf-8')


def read_results(folder: Path) -> list[dict]:
    rows = []
    for path in sorted(Path(folder).glob('*.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _check(rows: list[dict], who: str, known) -> dict[str, dict]:
    """Rows by item_id; ValueError for a verdict outside VERDICTS, an unknown item_id or a duplicate."""
    out = {}
    for r in rows:
        i = r.get('item_id')
        if r.get('verdict') not in VERDICTS:
            raise ValueError(f"{who}: {i}의 판정 '{r.get('verdict')}'은 {', '.join(VERDICTS)} 중 하나여야 합니다.")
        if r['verdict'] == 'extract_error':
            q = r.get('quote')
            if not r.get('field') or r.get('correct_value') is None or not isinstance(r.get('page'), int) \
                    or isinstance(r.get('page'), bool) or not isinstance(q, str) or not 30 <= len(q) <= 200:
                raise ValueError(f'{who}: {i}는 extract_error인데 field·correct_value·page(정수)·quote(30~200자)가 갖춰지지 않았습니다.')
        if known is not None and i not in known:
            raise ValueError(f'{who}: 묶음에 없는 item_id {i}')
        if i in out:
            raise ValueError(f'{who}: item_id {i}가 두 번 있습니다.')
        out[i] = r
    return out


def _task(row: dict) -> str:
    return row.get('task') or row['item_id'].split('-')[0]


def summarize(claude: list[dict], codex: list[dict], adjudicated: list[dict], packets=()) -> dict:
    """Per task: n, verdict counts, pending, extract_rate with Wilson 95, agreement of the two auditors.
    Final verdict of an item = adjudicated row, else the common verdict, else pending."""
    known = {r['item_id'] for r in packets} if packets else None
    c = _check(claude, 'claude', known)
    x = _check(codex, 'codex', known)
    adj = _check(adjudicated, 'adjudicated', known)
    tasks = {r['item_id']: _task(r) for r in packets}
    for r in [*claude, *codex, *adjudicated]:
        tasks.setdefault(r['item_id'], _task(r))
    out = {}
    for task in TASKS:
        ids = sorted(i for i, t in tasks.items() if t == task)
        if not ids:
            continue
        counts, both, same = Counter(), 0, 0
        for i in ids:
            a, b = c.get(i), x.get(i)
            if a and b:
                both += 1
                same += a['verdict'] == b['verdict']
            if i in adj:
                final = adj[i]['verdict']
            elif a and b and a['verdict'] == b['verdict']:
                final = a['verdict']
            else:
                final = 'pending'
            counts[final] += 1
        n, k = len(ids), counts['extract_error']
        out[task] = {'n': n, 'ok': counts['ok'], 'extract_error': k, 'underdetermined': counts['underdetermined'],
                     'multiple': counts['multiple_answers'], 'pending': counts['pending'],
                     'extract_rate': k / n, 'extract_wilson95': wilson(k, n),
                     'agreement': same / both if both else None, 'both': both}
    return out


def _pct(x) -> str:
    return '-' if x is None else f'{x * 100:.1f}%'


def report_markdown(summary: dict, details: dict | None = None) -> str:
    lines = ['# 정답 감사 요약', '',
             '개발 세트에서 과제별로 무작위로 뽑은 문항을 AI 감사자 둘이 서로 모르게 원문과 대조했다. '
             '둘의 판정이 다르거나 하나라도 정답 추출 오류로 본 문항은 AI 모델이 원문을 다시 읽어 최종 판정했다. '
             '아래는 집계 숫자만이다. 아직 판정이 끝나지 않은 문항은 보류로 센다.', '',
             '| 과제 | 문항 | 공개판에 남음 | 정상 | 추출 오류 | 안 정해짐 | 답 여럿 | 보류 | 추출 오류율 | 95% 구간 | '
             '두 감사자 일치율 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |']
    kept = (details or {}).get('kept')
    tot = Counter()
    for task, s in summary.items():
        lo, hi = s['extract_wilson95']
        left = '—' if kept is None else kept.get(task, 0)
        lines.append(f"| {task} | {s['n']} | {left} | {s['ok']} | {s['extract_error']} | {s['underdetermined']} | "
                     f"{s['multiple']} | {s['pending']} | {_pct(s['extract_rate'])} | {_pct(lo)}~{_pct(hi)} | "
                     f"{_pct(s['agreement'])} |")
        for k in ('n', 'ok', 'extract_error', 'underdetermined', 'multiple', 'pending'):
            tot[k] += s[k]
        tot['kept'] += 0 if kept is None else kept.get(task, 0)
    if tot['n']:
        left = '—' if kept is None else tot['kept']
        lines.append(f"| 전체 | {tot['n']} | {left} | {tot['ok']} | {tot['extract_error']} | {tot['underdetermined']} | "
                     f"{tot['multiple']} | {tot['pending']} | {_pct(tot['extract_error'] / tot['n'])} | — | |")
    if tot['pending']:
        lines += ['', f"> 주의: 보류 {tot['pending']}문항이 남아 있어 이 숫자는 최종이 아니다."]
    claims = (details or {}).get('method', {}).get('extract_error_claims')
    first = ('' if claims is None else f' 처음에 두 감사자 가운데 하나라도 정답 추출 오류로 본 문항은 {claims}개이고, '
             f"최종 판정에서 추출 오류로 남은 것은 {tot['extract_error']}개다.")
    lines += ['', '- 추출 오류 열은 최종 판정이다(두 감사자의 판정이 같으면 그 판정, 갈렸거나 하나라도 추출 오류로 봤으면 다시 '
              '읽은 판정).' + first,
              '- 추출 오류율 = 추출 오류 문항 수 / 문항 수. 이것은 정답을 고치기 전의 오류율이다.',
              '- 안 정해짐은 입력에 판단에 쓴 사실이 없거나 가려진 문항이고, 추출 오류율에 넣지 않는다.',
              '- 95% 구간은 과제별 Wilson 구간이고, 문항을 서로 독립으로 본다. 한 의결 묶음에서 뽑은 문항(과제마다 한 묶음에서 '
              f'{PER_UNIT}개까지)끼리의 상관은 반영하지 않는다. 또 이 구간은 두 AI 감사자가 찾는 오류에 대한 것이라, 두 감사자가 '
              '함께 놓친 오류는 반영하지 않는다. 과제마다 문항 수에 대한 표본 비율이 달라 전체 문항을 하나의 '
              '단순 무작위 표본으로 볼 수 없으므로 전체 행에는 구간을 붙이지 않는다.']
    if kept is not None:
        lines.append(f"- 공개판에 남음: 감사한 문항 가운데 이 공개판에 있는 문항이다. 감사 뒤 사람 이름 때문에 뺀 의결서의 문항 "
                     f"{tot['n'] - tot['kept']}개는 공개판에 없고, 판정 집계에는 그대로 넣었다.")
    lines.append('')
    if details:
        lines += _details_markdown(summary, details)
    return '\n'.join(lines)


def summary_line(summary: dict) -> str:
    n = sum(s['n'] for s in summary.values())
    k = sum(s['extract_error'] for s in summary.values())
    p = sum(s['pending'] for s in summary.values())
    return f'정답 감사 · 문항 {n} · 추출 오류 {k} · 보류 {p}'


# ---------------------------------------------------------------- report details

AUDITORS = ('Claude Opus 5.5(하위 에이전트 7개, 과제 묶음마다 하나)',
            'OpenAI gpt-6.2-astra(codex CLI, reasoning xhigh, 읽기 전용)')
T4_ORIGIN = 'release_audit_v1'          # origin of the T4 designations added after this audit
FIX_CAUSES = {
    'A': 'T2 종기가 입찰일(마지막 투찰·입찰참가·입찰 종료일 등)인데 정답 근거가 실행종료일. 평가 지시문의 기타 정의'
         '("… 입찰 실시일이나 공고일 등을 대신 쓰거나 …")로도 맞아 기타도 정답으로 받음(규칙)',
    'B': 'T2 종기가 합의의 사실상 파기·소멸 또는 파기 공표인데 정답 근거가 기타. 평가 지시문의 합의파기일 정의'
         '("합의를 깨거나 …")로도 맞아 합의파기일도 정답으로 받음(규칙)',
    'C': 'T4 부과과징금 단계의 한 문단이 두 사유(시장·경제여건 악화, 현실적 부담능력 또는 비주도와 부당이득이 작음)를 '
         '함께 듦. 부당이득미미도 정답으로 받음(지정 목록)',
}
# 과징금 고시 판 가운데 계산기 판(calculator.VERSIONS) 앞의 것: data/rules/2010-10-20_과징금고시.txt
EARLIER_VERSIONS = ('제2010-9호',)
_GOSI_DEFINED = re.compile(r'고시\s*제\s*(\d{4})\s*-\s*(\d+)\s*호로?\s*(?:개정|제정)된\s*것[^‘’\'"“”]{0,30}?'
                           r'이하\s*[‘\'"“]?\s*과징금\s*고시')


def method_counts(claude: list[dict], codex: list[dict], adjudicated: list[dict]) -> dict:
    """Items, the auditors' disagreements, items that either called extract_error, the items to read again
    (both), the adjudicated items, and the ones to read again that have no adjudicated row."""
    c, x = ({r['item_id']: r['verdict'] for r in rows} for rows in (claude, codex))
    disagree = {i for i in c.keys() & x.keys() if c[i] != x[i]}
    claims = {i for i in c.keys() | x.keys() if 'extract_error' in (c.get(i), x.get(i))}
    adj = {r['item_id'] for r in adjudicated}
    reread = disagree | claims
    return {'items': len(c.keys() | x.keys()), 'disagreements': len(disagree), 'extract_error_claims': len(claims),
            'reread': len(reread), 'adjudicated': len(adj), 'reread_not_adjudicated': len(reread - adj)}


def defect_counts(rows: list[dict]) -> dict[str, int]:
    """Input defects by field."""
    return dict(sorted(Counter(r['field'] for r in rows).items()))


def version_defects_same_steps(rows: list[dict], items) -> tuple[int, int, int]:
    """(rules_version defects whose item has the same steps under the version the decision states, those
    whose version the calculator does not have, those defects): the auditors' 'no effect' recomputed."""
    by_id = {i.item_id: i for i in items}
    found = [_same_steps(by_id[r['item_id']], (r['text_value'],)) for r in rows
             if r['field'] == 'rules_version' and r['item_id'] in by_id]
    return sum(x is True for x in found), sum(x is None for x in found), len(found)


def fix_cause(item: Item, t4_designated) -> str | None:
    """The cause (FIX_CAUSES) that widened this item's answer after the audit, or None."""
    a = item.answer
    if item.task == 'T2':
        alt = a.get('end_basis_alt') or ()
        if a.get('end_basis') == '실행종료일' and '기타' in alt:
            return 'A'
        if a.get('end_basis') == '기타' and '합의파기일' in alt:
            return 'B'
    if item.task == 'T4' and a.get('final_adj_alt') and (item.decision_no, item.respondent) in t4_designated:
        return 'C'
    return None


def fix_counts(items, sample_ids, t4_designated) -> dict[str, dict[str, int]]:
    """{cause: {in_sample, dev_outside, test}}: items whose answer a cause widened."""
    out = {cause: Counter(in_sample=0, dev_outside=0, test=0) for cause in FIX_CAUSES}
    for item in items:
        cause = fix_cause(item, t4_designated)
        if cause:
            where = ('in_sample' if item.item_id in sample_ids else
                     'test' if item.meta.get('split') == 'test' else 'dev_outside')
            out[cause][where] += 1
    return {cause: dict(c) for cause, c in out.items()}


def t4_release_designations(paths_=(T4_ALT_PATH, T4_ALT_TEST_PATH)) -> set[tuple[str, str]]:
    """(decision_no, respondent) of the T4 designations added after this audit (origin T4_ORIGIN)."""
    out = set()
    for path in paths_:
        if Path(path).is_file():
            for row in json.loads(Path(path).read_text(encoding='utf-8'))['entries']:
                if row.get('origin') == T4_ORIGIN:
                    out |= {(row['decision_no'], who) for who in row['respondents']}
    return out


def decision_versions(text: str) -> set[str]:
    """The 고시 versions the decision defines as its '과징금(  )고시' (stored versions only; a misprinted
    number is not a version)."""
    from .calculator import VERSIONS
    known = {v.version for v in VERSIONS} | set(EARLIER_VERSIONS)
    return {f'제{y}-{n}호' for y, n in _GOSI_DEFINED.findall(text or '')} & known


def _same_steps(item: Item, versions) -> bool | None:
    """Whether the item's steps are the same under each of `versions` as under its stated rules_version
    (same law regime and rounding unit: only the 고시 rules change); None when the calculator lacks one of
    `versions` (e.g. EARLIER_VERSIONS) and the steps cannot be recomputed."""
    from .calculator import VERSIONS, Adj, RuleSet, compute_penalty
    by_no = {v.version: v for v in VERSIONS}
    inp = item.input
    cap = (20.0, 4_000_000_000) if inp['law_regime'] == 'new40' else (10.0, 2_000_000_000)

    def steps(version):
        v = by_no[version]
        rules = RuleSet(v.version, v.effective_from, 'sum', inp['rounding_unit_krw'], *cap, inp['law_regime'],
                        v.adj1_limit_pct, 50.0)
        adjs = [[Adj('', a['code'], a['direction'], a['pct']) for a in inp[k]] for k in ('adj1', 'adj2', 'final_adj')]
        return compute_penalty(inp['related_sales_krw'], inp['base_rate_pct'], inp['base_fixed_krw'], *adjs, rules)
    if not versions or any(v not in by_no for v in (inp['rules_version'], *versions)):
        return None
    stated = steps(inp['rules_version'])
    return all(steps(v) == stated for v in versions)


def t5_version_counts(items, listed, texts) -> dict[str, dict[str, int]]:
    """By split: T5 items, those whose applied version is known from data/rules/고시_적용판_지정.json
    (respondent row, else decision row) or else from the decision's own '이하 과징금고시' definition naming one
    stored version, those whose stated rules_version is not that version, and of these the ones whose steps
    are the same under that version and the ones the calculator cannot recompute (with those versions)."""
    out: dict = {}
    missing: dict = {}
    for item in items:
        if not item.task.startswith('T5'):
            continue
        split = item.meta.get('split')
        c = out.setdefault(split, Counter(items=0, known_listed=0, known_text=0, differs=0, differs_same_steps=0,
                                          differs_uncomputable=0))
        missing.setdefault(split, set())
        c['items'] += 1
        versions = listed.get((item.decision_no, item.respondent)) or listed.get((item.decision_no, ''))
        if versions:
            c['known_listed'] += 1
        else:
            found = decision_versions(texts.get(item.decision_no, ''))
            versions = tuple(found) if len(found) == 1 else None
            c['known_text'] += bool(versions)
        if versions and item.input.get('rules_version') not in versions:
            c['differs'] += 1
            same = _same_steps(item, versions)
            if same is None:
                c['differs_uncomputable'] += 1
                missing[split] |= set(versions) - _calculator_versions()
            else:
                c['differs_same_steps'] += same
    return {split: dict(c, uncomputable_versions=sorted(missing[split])) for split, c in sorted(out.items())}


def _calculator_versions() -> set[str]:
    from .calculator import VERSIONS
    return {v.version for v in VERSIONS}


def _report_items(items_dir: Path) -> list[Item]:
    from . import grader
    return list(grader.iter_items(items_dir, tasks=TASKS, include_excluded=True))


def _decision_texts(nos) -> dict[str, str]:
    from .corpus import load_working_copy
    path = paths.DATA / 'work' / 'decisions.jsonl'
    return {d.decision_no: d.text for d in load_working_copy(path, set(nos))} if path.is_file() else {}


RATE_FIELDS = ('base_rate_pct',)


def underdetermined_split(claude, codex, adjudicated, items, task: str = 'T3L1') -> dict:
    """The underdetermined items of `task` by what is left open (counts only): 'rate_only' when every verdict row
    behind the final verdict (the adjudicated row, else both auditors' rows) names the rate field and the item is
    scored by the gold grade and its band (the exact rate is not scored); 'scored' otherwise (the grade, or the rate
    of an item without a band, which the grader then needs). 'adjudicated' and 'agreed' say where the verdicts come
    from."""
    adj = {r['item_id']: r for r in adjudicated}
    c, x = {r['item_id']: r for r in claude}, {r['item_id']: r for r in codex}
    by_id = {item.item_id: item for item in items}
    out = Counter(rate_only=0, scored=0, adjudicated=0, agreed=0, disagreements=0, disagreements_ok=0,
                  disagreements_rate_only=0)
    for i in sorted(set(c) | set(x) | set(adj)):
        if not i.startswith(f'{task}-'):
            continue
        disagree = i in c and i in x and c[i]['verdict'] != x[i]['verdict']
        if disagree:
            out['disagreements'] += 1
            out['disagreements_ok'] += adj.get(i, {}).get('verdict') == 'ok'
        if i in adj:
            rows, source = [adj[i]], 'adjudicated'
        elif c.get(i, {}).get('verdict') == x.get(i, {}).get('verdict'):
            rows, source = [c[i], x[i]], 'agreed'
        else:
            continue
        if rows[0]['verdict'] != 'underdetermined':
            continue
        out[source] += 1
        item = by_id.get(i)
        banded = item is not None and 'rate_band' in item.meta
        kind = 'rate_only' if banded and all(r.get('field') in RATE_FIELDS for r in rows) else 'scored'
        out[kind] += 1
        out['disagreements_rate_only'] += disagree and kind == 'rate_only'
    return dict(out)


VERDICT_KO = {'ok': '정상', 'extract_error': '추출 오류', 'underdetermined': '안 정해짐', 'multiple_answers': '답 여럿'}
# The reason of a row of the per-item table, from the final verdict and the item (no free text of an auditor).
ROW_REASONS = {
    'fix': '다른 답도 평가 지시문의 정의에 맞아 함께 정답으로 받음(원인 {cause}, 아래 "고친 것")',
    'multiple': '다른 답도 맞음(받는 답을 넓히지 않음)',
    'rules_version': '정답 금액은 원문과 맞음. 입력의 고시 판이 의결서가 정의한 판과 다름(입력 결함으로 셈, 아래 "입력 결함")',
    'rate_only': '등급은 입력으로 정해지고 정답은 원문과 맞음. 구간 안의 정확한 율을 정한 사실이 입력에 없음(정확한 율은 채점하지 '
                 '않음)',
    'underdetermined': '판단에 쓴 사실이 입력에 없음',
    'ok': '정답이 원문과 맞고, 판단에 쓴 사실이 입력에 있음',
    'extract_error': '정답이 원문과 다름',
}


def verdict_rows(claude, codex, adjudicated, items, *, drop=frozenset(), t4_designated=frozenset()) -> list[dict]:
    """One row per item with a third-pass verdict whose decision is still published (not in `drop`): the field, both
    auditors' verdicts, the final verdict and a reason from ROW_REASONS."""
    c, x = {r['item_id']: r for r in claude}, {r['item_id']: r for r in codex}
    by_id = {item.item_id: item for item in items}
    rows = []
    for r in sorted(adjudicated, key=lambda r: r['item_id']):
        item = by_id.get(r['item_id'])
        if item is None or item.decision_no in drop or item.meta.get('split') != 'dev':
            continue
        final = r['verdict']
        field = r.get('field') or c.get(item.item_id, {}).get('field') or x.get(item.item_id, {}).get('field') or '—'
        if final == 'multiple_answers':
            cause = fix_cause(item, t4_designated)
            reason = ROW_REASONS['fix'].format(cause=cause) if cause else ROW_REASONS['multiple']
        elif final == 'ok' and r.get('field') == 'rules_version':
            reason = ROW_REASONS['rules_version']
        elif final == 'underdetermined':
            banded = 'rate_band' in item.meta and r.get('field') in RATE_FIELDS
            reason = ROW_REASONS['rate_only' if banded else 'underdetermined']
        else:
            reason = ROW_REASONS[final]
        rows.append({'item_id': item.item_id, 'field': field,
                     'claude': VERDICT_KO.get(c.get(item.item_id, {}).get('verdict'), '—'),
                     'codex': VERDICT_KO.get(x.get(item.item_id, {}).get('verdict'), '—'),
                     'final': VERDICT_KO[final], 'reason': reason})
    return rows


def verdict_table_markdown(rows) -> list[str]:
    if not rows:
        return []
    lines = ['| 문항 | 칸 | Claude 감사자 | codex 감사자 | 최종 판정 | 이유 |', '| --- | --- | --- | --- | --- | --- |']
    lines += [f"| {r['item_id']} | {r['field']} | {r['claude']} | {r['codex']} | {r['final']} | {r['reason']} |"
              for r in rows]
    return lines


def kept_by_task(packets, drop) -> dict[str, int]:
    """Audited items per task whose decision is still in the release (not in `drop`)."""
    return dict(Counter(_task(r) for r in packets if r.get('decision_no') not in drop))


def report_details(claude, codex, adjudicated, packets, defects, items, drop=frozenset()) -> dict:
    """The aggregates of the report sections after the table (none names a decision), the audited items per task
    still in the release, and the per-item rows of the third-pass items still in it (development item IDs only)."""
    from .audit_t3 import load_listed
    t5 = [i for i in items if i.task.startswith('T5')]
    return {'method': method_counts(claude, codex, adjudicated), 'defects': defect_counts(defects),
            'version_defects_same_steps': version_defects_same_steps(defects, t5),
            't5_versions': t5_version_counts(t5, load_listed(), _decision_texts({i.decision_no for i in t5})),
            'fixes': fix_counts(items, {r['item_id'] for r in packets}, t4_release_designations()),
            'under_t3l1': underdetermined_split(claude, codex, adjudicated, items),
            'kept': kept_by_task(packets, drop),
            'verdict_rows': verdict_rows(claude, codex, adjudicated, items, drop=drop,
                                         t4_designated=t4_release_designations())}


def _under_t3l1_lines(u) -> list[str]:
    if not u or not u.get('adjudicated', 0) + u.get('agreed', 0):
        return []
    lines = [f'- T3L1의 안 정해짐 {u["rate_only"] + u["scored"]}개(최종 판정 {u["adjudicated"]}개, 두 감사자가 같게 판정한 것 '
             f'{u["agreed"]}개) 가운데 {u["rate_only"]}개는 판정이 부과기준율 칸만 가리키고 문항에 정답 등급의 구간이 있다. '
             '이 문항에서 입력으로 정할 수 없는 것은 구간 안의 정확한 율이며, 채점은 등급과 율이 그 등급 구간 안에 드는지만 보므로 '
             f'정확한 율은 채점하지 않는다. 등급이나 채점에 쓰는 구간·율이 정해지지 않은 것은 {u["scored"]}개다.'
             + (' 그러므로 안 정해짐 판정이 점수에 영향을 주는 T3L1 문항은 없다.' if not u['scored'] else '')]
    if n := u.get('disagreements'):
        ok, rate = u.get('disagreements_ok', 0), u.get('disagreements_rate_only', 0)
        other = f'(그 밖 {n - ok - rate}개)' if n - ok - rate else ''
        lines.append(f'- T3L1에서 두 감사자의 판정이 갈린 {n}개는 최종 판정에서 정상 {ok}개, 정확한 율만 정해지지 않은 '
                     f'안 정해짐 {rate}개가 되었다{other}.')
    return lines


def _details_markdown(summary: dict, d: dict) -> list[str]:
    m = d['method']
    under = {t: s['underdetermined'] for t, s in summary.items() if s['underdetermined']}
    lines = ['## 감사 방법', '',
             f'- 감사자 둘이 서로의 판정을 모른 채, 각자 따로 복사한 묶음 폴더에서 같은 문항 {m["items"]}개를 원문과 대조했다: '
             f'{AUDITORS[0]}, {AUDITORS[1]}. 감사자는 모델 답을 보지 않았다.',
             (f'- 두 감사자의 판정이 갈린 문항 {m["disagreements"]}개를 AI 모델이 원문으로 다시 읽어 최종 판정했다(최종 판정 '
              f'{m["adjudicated"]}개). 한쪽이라도 정답 추출 오류로 본 문항 {m["extract_error_claims"]}개는 모두 이 안에 든다.'
              if m['reread'] == m['disagreements'] else
              f'- 두 감사자의 판정이 갈린 문항 {m["disagreements"]}개와 한쪽이라도 정답 추출 오류로 본 문항 '
              f'{m["extract_error_claims"]}개, 합쳐 {m["reread"]}개를 AI 모델이 원문으로 다시 읽어 최종 판정했다'
              f'(최종 판정 {m["adjudicated"]}개).'),
             '- 최종 판정(세 번째 읽기)은 이 벤치마크를 만든 사람의 AI 작업 세션이 두 감사자의 판정을 본 채로 했다. 눈가림이 '
             '아니고, 만든 쪽과 독립된 판정도 아니다.',
             '- 감사자에게는 정답 칸마다 정답을 뽑을 때 쓴 원문 인용과 그 쪽(`gold_evidence`)을 보여 주었다. 이 인용이 감사자를 '
             '정답에 동의하는 쪽으로 끌었을 수 있다.',
             '- 감사 지시문은 "판단이 반반이면 정답을 의심하는 쪽"을 고르게 했다. 보수적인 기준이라 감사자 판정의 추출 오류와 '
             '안 정해짐 수를 늘리는 쪽으로 작용한다.', '']
    if m['reread_not_adjudicated']:
        lines[-1:-1] = [f'> 주의: 다시 읽어야 할 문항 {m["reread_not_adjudicated"]}개에 최종 판정이 없다.']
    rows = d.get('verdict_rows') or []
    if rows:
        lines += ['## 문항별 최종 판정', '',
                  f'세 번째 읽기로 최종 판정한 문항 가운데 이 공개판에 남은 {len(rows)}개다(처음에 한쪽이라도 추출 오류로 본 '
                  f'{sum("추출 오류" in (r["claude"], r["codex"]) for r in rows)}개 포함). 칸은 판정이 가리킨 정답 칸이고, 이유는 '
                  '최종 판정의 갈래를 한 줄로 적은 것이다.', '', *verdict_table_markdown(rows), '']
    defects = d['defects']
    lines += ['## 입력 결함', '']
    if defects:
        lines.append('- 정답은 맞지만 문항 입력에 원문과 다른 값이 있는 경우: ' +
                     ', '.join(f'`{field}` {n}개' for field, n in defects.items()) + '.')
        if 'rules_version' in defects:
            same, unknown, n = d.get('version_defects_same_steps') or (0, 0, 0)
            effect = ['정답에 주는 영향은 없다' if n and same == n else
                      f'{n - same - unknown}개는 정답이 판에 따라 달라질 수 있다' if n - same - unknown else '']
            if unknown:
                effect.append(f'{unknown}개는 계산기에 없는 판이라 다시 계산하지 못했다')
            lines.append('- `rules_version`: 입력에 적힌 과징금 고시 판은 문항 생성 규칙(의결일과 확정된 위반 종료일로 부칙이 고르는 판, '
                         '종료일이 없으면 후보 판 가운데 하나)이 고른 판이고, 의결서가 "이하 ‘과징금 고시’"로 정의한 판과 다르다. '
                         f'의결서의 판으로 다시 계산해도 단계 금액이 같은 것이 {same}/{n}개다'
                         + ''.join(f'. {x}' for x in effect if x) + '. 이미 돌린 실행의 지시문 해시가 깨지지 않도록 입력은 '
                         '고치지 않았다.')
    else:
        lines.append('- 없음.')
    v = d.get('t5_versions') or {}
    if v:
        tot = {k: sum(c.get(k, 0) for c in v.values())
               for k in ('items', 'known_listed', 'known_text', 'differs', 'differs_same_steps', 'differs_uncomputable')}
        computable = tot['differs'] - tot['differs_uncomputable']
        old = sorted({x for c in v.values() for x in c.get('uncomputable_versions', ())})
        recount = (f'그 {tot["differs"]}개 가운데 의결서의 판으로 다시 계산할 수 있는 것은 {computable}개이고, 그중 단계 '
                   f'금액이 같은 것은 {tot["differs_same_steps"]}개다.')
        if tot['differs_uncomputable']:
            recount += (f' 나머지 {tot["differs_uncomputable"]}개는 계산기에 없는 판(' + '·'.join(old) +
                        ')이라 다시 계산하지 못했다.')
        lines.append(f'- 전체(개발·시험) T5 문항 {tot["items"]}개 가운데 의결서가 적용한 판을 알 수 있는 것은 '
                     f'{tot["known_listed"] + tot["known_text"]}개다(고시 적용 판 지정 목록 {tot["known_listed"]}개, 의결서의 '
                     f'"이하 ‘과징금고시’" 정의에 보관한 판 하나만 나오는 것 {tot["known_text"]}개). 그중 입력의 판이 다른 것은 '
                     f'{tot["differs"]}개다(' + ', '.join(f'{ {"dev": "개발", "test": "시험"}.get(s, s)} {c["differs"]}/'
                                                     f'{c["known_listed"] + c["known_text"]}' for s, c in v.items()) +
                     f'). {recount} 정의 문장은 글자 꼴로만 찾았고 사람이 하나씩 읽지 않았다(판 번호 오기는 '
                     '판으로 치지 않음). T5 정답은 입력에 적힌 판의 규칙으로 계산한 값이고, 실제 숫자 문항(T5orig)은 그 값이 '
                     '의결서 금액과 같을 때만 만든다.')
    lines += ['', '## 안 정해짐', '',
              '- ' + ', '.join(f'{t} {n}개' for t, n in under.items()) + '.' if under else '- 없음.',
              '- T3L1은 사실 부분(기초사실·인정사실)만 입력으로 준다. 의결서가 등급 구간 안에서 기준율을 고른 사실 근거를 자기 '
              '판단 문단에만 적으면 그 근거가 입력에 없을 수 있다(근거가 된 계약금액이 가려진 경우도 있음). 이런 문항은 빼지 않고 '
              '그대로 채점하며, 여기 수를 밝힌다.',
              *_under_t3l1_lines(d.get('under_t3l1')),
              '- 그 밖의 안 정해짐은 판단에 쓴 사실이 입력으로 준 부분 밖에 있거나(사실 인정의 일부, 종기를 정한 현장조사일), '
              '감경 폭을 정한 재무 수치가 입력에 없는 경우다(정답을 드러내지 않게 비율·금액을 가린 자리, 또는 공개본에서 빈 자리). '
              '역시 빼지 않았다.', '']
    fixes = d['fixes']
    lines += ['## 고친 것', '',
              f'AI 감사자들이 찾은 정답 추출 오류는 {sum(t["extract_error"] for t in summary.values())}개였다(최종 판정). '
              '고친 것은 모두 "답 여럿"(다른 답도 맞음)이며, 원인마다 규칙이나 지정 목록 하나로 '
              '개발·시험 전체에 같은 꼴을 찾아 그 답도 정답으로 받게 했다. 정답 자체와 입력은 바꾸지 않았다(고친 뒤에도 모든 문항의 '
              '입력과 평가 지시문 해시가 같음).', '',
              '| 원인 | 표본 안 | 표본 밖 개발 | 시험 | 합계 |', '| --- | ---: | ---: | ---: | ---: |']
    for cause, c in fixes.items():
        lines.append(f"| {cause} | {c['in_sample']} | {c['dev_outside']} | {c['test']} | "
                     f"{c['in_sample'] + c['dev_outside'] + c['test']} |")
    lines += [''] + [f'- {cause}: {text}' for cause, text in FIX_CAUSES.items()]
    lines += ['- 표본 안 수는 감사가 답 여럿으로 본 문항보다 많을 수 있다. 같은 꼴이면 감사자가 정상으로 본 표본 문항에도 규칙이 '
              '똑같이 걸린다.',
              '- 10% 규칙: AI 감사의 최종 판정에서 고치기 전 정답 추출 오류가 10%를 넘은 과제가 없어서(모든 과제 0개) 새 표본으로 '
              '다시 재지 않았다.', '']
    return lines
