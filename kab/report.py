"""Data v0 report: audit error rate, the 의결서 DB (CSV) and `docs/데이터v0_보고.md`.

`wilson` and `audit_error_rate` turn the user's audit results (ReviewResult rows) into error rates;
`build_db_csv` writes one row per (의결번호, 의결일, 피심인) with the confirmed fields and the page each
field's quote is on; `build_report` collects every number from the real files. Sections that need the
user's review say '사용자 검토 대기' until result files exist under data/review/results/.
The report holds aggregate numbers only (no per-item answers); data/db/ is git-ignored.
"""
import csv
import json
import math
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

from . import paths
from .reconcile import DECISION_FIELDS, RESP_FIELDS, STATUSES
from .review import (AUDIT_SAMPLE, ERROR_LABELS, FIELD_LABELS, QUEUE_FROZEN, RESOLVED_SAMPLE, ReviewResult,
                     latest_reviews, representative_key, representatives)
from .sections import page_of

DB_DIR = paths.DATA / 'db'
DB_CSV = DB_DIR / '의결서DB_v0.csv'
REPORT_PATH = paths.REPO / 'docs' / '데이터v0_보고.md'
SPOTCHECK_PATH = paths.REPO / 'docs' / '_독립확인_20행.md'
WAITING = '사용자 검토 대기'
DB_FIELDS = DECISION_FIELDS + RESP_FIELDS


# ---------------------------------------------------------------- error rates

def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for the proportion k / n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def _rate(errors: int, n: int) -> dict:
    if n == 0:
        return {'errors': 0, 'n': 0, 'rate': None, 'wilson95': None}
    return {'errors': errors, 'n': n, 'rate': errors / n, 'wilson95': wilson(errors, n)}


def _is_error(r: ReviewResult) -> bool:
    return r.error_code not in (None, 'ok')


def _field_of(key: str) -> str:
    return key.split('|')[2] if key.count('|') >= 2 else ''


def audit_error_rate(results: list[ReviewResult]) -> dict:
    """Overall, per field kind, per error code and split by `peeked` (the auditor opened the quote
    highlight before choosing). An error is any code other than 'ok'."""
    def group(rows):
        return _rate(sum(_is_error(r) for r in rows), len(rows))

    fields, peeked = {}, {'true': [], 'false': []}
    for r in results:
        fields.setdefault(_field_of(r.key), []).append(r)
        peeked['true' if r.peeked else 'false'].append(r)
    return {
        'overall': group(results),
        'by_field': {f: group(rs) for f, rs in sorted(fields.items())},
        'by_code': dict(Counter(r.error_code for r in results if _is_error(r))),
        'by_peeked': {k: group(v) for k, v in peeked.items()},
    }


# ---------------------------------------------------------------- DB csv

def _squash_map(text: str) -> tuple[str, list[int]]:
    chars, idx = [], []
    for i, ch in enumerate(text):
        if not ch.isspace():
            chars.append(ch)
            idx.append(i)
    return ''.join(chars), idx


def _page(quote: str, smap: tuple[str, list[int]] | None, text: str) -> str:
    q = ''.join((quote or '').split())
    if not q or smap is None:
        return ''
    at = smap[0].find(q)
    return '' if at < 0 else str(page_of(text, smap[1][at]))


def _cell(value) -> str:
    if value is None:
        return ''
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return str(value)


def build_db_csv(final, out: Path, texts: Mapping[str, str] | None = None,
                 dates: Mapping[str, str] | None = None) -> int:
    """One row per (의결번호, 의결일, 피심인). Columns: each gold field, `<field>_page` (page of its quote
    in the decision text) and `<field>_source` (auto/human). Decision-level fields (law_regime,
    rounding_unit_krw) repeat on every respondent row of the decision. Returns the row count."""
    texts, dates = texts or {}, dates or {}
    by_dec: dict[str, dict] = {}
    for f in final:
        d = by_dec.setdefault(f.decision_no, {'': {}})
        d.setdefault(f.respondent, {})[f.field] = f
    maps = {}
    header = ['의결번호', '의결일', '피심인']
    for fld in DB_FIELDS:
        header += [fld, f'{fld}_page', f'{fld}_source']
    rows = []
    for no in sorted(by_dec):
        d = by_dec[no]
        names = [n for n in d if n] or ['']
        smap = None
        if no in texts:
            maps[no] = smap = _squash_map(texts[no])
        for name in names:
            row = {'의결번호': no, '의결일': dates.get(no, ''), '피심인': name}
            for fld in DB_FIELDS:
                f = (d.get(name, {}) if fld in RESP_FIELDS else d.get('', {})).get(fld)
                if f is None:
                    continue
                row[fld] = _cell(f.value)
                row[f'{fld}_page'] = _page(f.quote, smap, texts.get(no, ''))
                row[f'{fld}_source'] = f.source
            rows.append(row)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=header, restval='')
        w.writeheader()
        w.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------- report numbers

def _jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]


def _pct(a: int, b: int, nd: int = 1) -> str:
    return f'{100 * a / b:.{nd}f}%' if b else '-'


def _ci(r: dict) -> str:
    if not r['n']:
        return '-'
    lo, hi = r['wilson95']
    return f"{r['errors']}/{r['n']} = {r['rate']:.1%} (Wilson 95% {lo:.1%}~{hi:.1%})"


def _calc_numbers() -> dict | None:
    from .calculator import compute_penalty, ruleset_for
    from .repro_cases import CASES_PATH, load_disclosed_cases
    if not CASES_PATH.exists():
        return None
    cases = load_disclosed_cases(include_excluded=True)
    ok = {c.key for c in cases if compute_penalty(**c.inputs, rules=ruleset_for(c.date)).final == c.final_amount_krw}
    kept = [c for c in cases if not c.excluded]
    return {'all': len(cases), 'all_ok': len(ok), 'kept': len(kept), 'kept_ok': sum(c.key in ok for c in kept),
            'decisions': len({c.decision_no for c in cases})}


def _limits_sentence() -> str:
    readme = (paths.REPO / 'README.md').read_text(encoding='utf-8')
    m = re.search(r'이 재현율\(180/180\)은.*?구성한 입력의 시험만 확인한다\.', readme, re.S)
    return m.group(0) if m else ''


def _run_facts(run_log: Path | None = None) -> dict:
    """Cost, call and time facts quoted from the local run log (`kab report --run-log`; the log is a working
    file outside the public tree). Without it the sentences that quote it stay empty."""
    log = run_log.read_text(encoding='utf-8') if run_log is not None and run_log.is_file() else ''
    cost = re.search(r'Task 5 전체 실행.*?\$(\d+\.\d+)', log)
    calls = re.search(r'Task 5 전체 실행.*?호출 (\d+)회, 입력 ([\d.]+M)·출력 ([\d.]+M) 토큰', log)
    wall = re.search(r'Task 6 전체 실행.*?약 (\d+시간 \d+분)', log)
    usage = re.search(r'codex 주간 사용량 (\d+%→\d+%)', log)
    metas = sorted((paths.DATA / 'verify').glob('out_*.meta.json'))
    secs = sum(json.loads(m.read_text(encoding='utf-8')).get('codex_wall_s') or 0 for m in metas)
    return {'cost': cost.group(1) if cost else '', 'calls': calls.groups() if calls else None,
            'codex_wall': wall.group(1) if wall else '', 'codex_usage': usage.group(1) if usage else '',
            'codex_batches': len(metas), 'codex_secs': secs}


def _reviews_of(rows: list[dict], kind: str) -> list[ReviewResult]:
    fields = ReviewResult.__dataclass_fields__
    return [ReviewResult(**{k: v for k, v in r.items() if k in fields})
            for r in latest_reviews([r for r in rows if r['kind'] == kind], by_item=False)]


def _audit_section(rows: list[dict], kind: str) -> str:
    audit = _reviews_of(rows, kind)
    if not audit:
        return WAITING
    a = audit_error_rate(audit)
    lines = [f"- 전체: {_ci(a['overall'])}", '', '| 칸 종류 | 오류 / 검사 | 비율 | Wilson 95% |', '|---|---:|---:|---|']
    for fld, r in a['by_field'].items():
        lo, hi = r['wilson95']
        lines.append(f"| {FIELD_LABELS.get(fld, fld)} | {r['errors']}/{r['n']} | {r['rate']:.1%} | {lo:.1%}~{hi:.1%} |")
    lines += ['', '오류 코드별: ' + (', '.join(f'{ERROR_LABELS.get(c, c)} {n}' for c, n in a['by_code'].items()) or '없음'),
              '', '원문 위치 보기(peeked)로 나눈 오류율:']
    for k, lab in (('false', '위치를 열어 보지 않음'), ('true', '위치를 열어 봄')):
        lines.append(f"- {lab}: {_ci(a['by_peeked'][k])}")
    return '\n'.join(lines)


def _human_section(rows: list[dict]) -> tuple[str, str]:
    """Auto audit and adjudication summaries."""
    adj = _reviews_of(rows, 'adjudicate')
    if adj:
        custom = sum(r.custom for r in adj)
        undet = sum(r.error_code == 'underdetermined' for r in adj)
        adj_md = (f'- 판정 {len(adj)}칸: 후보 선택 {len(adj) - custom - undet}, 직접 입력 {custom}, '
                  f'원문으로 정할 수 없음 {undet}')
    else:
        adj_md = WAITING
    return _audit_section(rows, 'audit'), adj_md


def _fix_numbers(gold: Path) -> dict:
    """Counts of the corrections layer (R43) from data/gold/corrections/ (aggregates only)."""
    from .corrections import corrections_dir, load_corrections
    folder = corrections_dir(gold / 'final_auto.jsonl')
    rows = load_corrections(folder)
    later = {r['key']: r for r in rows if r.get('reason') == 'post_audit'}   # its own line below
    effective = {r['key']: r for r in rows if r['key'] not in later}
    versions = {p.stem.removeprefix('articles_mixed_'): Counter(r['action'] for r in _jsonl(p))
                for p in sorted(folder.glob('articles_mixed*.jsonl'))}
    runs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(corrections_dir(gold / 'final_auto.jsonl').glob('*.run.json'))]
    return {'rows': list(effective.values()), 'versions': versions,
            'actions': Counter(r['action'] for r in effective.values()),
            'reasons': Counter(r.get('reason') for r in effective.values()),
            'decisions': len({r['decision_no'] for r in effective.values()}),
            'unknown_keys': {r['key'] for r in effective.values() if r['action'] == 'unknown'},
            'usd': sum(r.get('llm_usd') or 0 for r in runs), 'calls': sum((r.get('llm_usage') or {}).get('calls', 0) for r in runs),
            'post_audit': {'n': len(later), 'decisions': len({r['decision_no'] for r in later.values()}),
                           'fields': Counter(r['field'] for r in later.values())}}


REASON_LABELS = {'disagree': '두 읽기의 조문이 다름', 'both_null': '두 읽기 모두 발췌로 정할 수 없다고 함',
                 'llm_null': 'LLM만 정할 수 없다고 함',
                 'verifier_null': 'codex만 정할 수 없다고 함', 'quote_not_in_source': '인용이 원문에 없거나 너무 짧음'}


def _fix_section(fx: dict) -> list[str]:
    head = ['## 10. 고친 유형: 적용 조문 구법·현행법 섞임', '']
    post = fx.get('post_audit') or {}
    tail = []
    if post.get('n'):
        fields = ' · '.join(f'{k} {v}' for k, v in sorted(post['fields'].items()))
        tail = [f"- 사후 감사로 고친 칸 {post['n']:,}칸(의결 {post['decisions']}건, {fields}): 모델 오답을 원문으로 다시 읽어 "
                '확인한 정답 오류(`data/gold/corrections/post_audit_v1.jsonl`). 위 구법·현행법 섞임 수에는 넣지 않음.']
    if not fx['rows']:
        return head + ['- 고침 층(`data/gold/corrections/`)이 아직 없음(`python3 -m kab fix-articles`로 만듦).'] + tail
    a, n = fx['actions'], len(fx['rows'])
    unknown = {k: v for k, v in fx['reasons'].items() if k != 'agree'}
    versions = [f"- {version}: {sum(counts.values()):,}칸 · 바꿈 {counts['replace']:,} · 유지 {counts['keep']:,} · 모름 {counts['unknown']:,}"
                for version, counts in fx['versions'].items()]
    return head + versions + [
        '- v1의 두 프롬프트는 법 버전 결정 힌트를 공유했다. v2의 검증자는 원문에서 독립적으로 적용 조문을 판단한다.',
        '- 까닭: 결론 절은 "피심인들의 위 행위는 법 제40조 … 또는 구법 제19조 …"처럼 모든 피심인을 한 문장에 함께 적는다. '
        '첫 추출은 이 공통 문장에서 적용 조문을 읽어, 위반행위가 2021. 12. 30. 전부개정 시행 전에 끝나 옛 법(제19조)만 적용된 피심인에게도 '
        '현행 법(제40조) 조문을 함께 적었다(반대도 같음). 규칙 추출·LLM 추출·codex 검증이 모두 같은 문장을 읽어 서로 맞았기 때문에 대조로 걸러지지 않았다. '
        '피심인별 적용 법은 각주·피심인별 기간·적용법령 표·별지에 따로 적혀 있다.',
        f"- 확인한 칸: 혼합 조문 또는 종기·적용법령과 충돌한 {n:,}칸(의결 {fx['decisions']}건). "
        '의결마다 LLM(Claude API)과 새 codex 세션이 서로의 답과 지금 값을 보지 않고 같은 발췌를 읽어 피심인별 조문과 그 피심인의 적용 법을 정해 주는 인용을 냄. '
        '두 조문 목록이 같고 두 쪽 인용이 모두 원문에 있을 때만 그 값으로 확정하고, 나머지는 모름으로 돌림.',
        f"- 바꿈 {a['replace']:,}칸 · 유지 {a['keep']:,}칸 · 모름으로 돌림 {a['unknown']:,}칸"
        + (' (' + ', '.join(f'{REASON_LABELS.get(k, k)} {v}' for k, v in sorted(unknown.items(), key=lambda kv: -kv[1])) + ')'
           if unknown else ''),
        '- 모름으로 돌린 칸은 확정 DB에서 빠지고, 두 읽기의 값을 후보로 `data/review/overflow.jsonl`에 넣음(다음 검토 회차용, 이번 판정 대기열 150칸에는 넣지 않음).',
        '- `final_auto.jsonl`은 고치기 전 기록으로 그대로 두고, 고침은 `data/gold/corrections/`에 따로 두어 DB를 읽을 때마다 적용함(문제·검토 화면·이 보고서·DB CSV가 모두 고친 값을 씀).'
        + (f" LLM 비용 ${fx['usd']:.2f}(호출 {fx['calls']}회)." if fx['usd'] else ''),
    ] + tail


def _t1_score_summary(items_dir: Path) -> list[str]:
    from .grader import load_items, self_check
    t1 = self_check([i for i in load_items(items_dir) if i.task == 'T1'])['plain'].get('T1')
    if not t1:
        return []
    n = t1['items']
    return [f"- T1 자기 점검 · 호 단위 대응 일치(mapped) {t1['mapped']:,}/{n:,} ({_pct(t1['mapped'], n)}) · "
            f"당시 조문 정확 일치(exact) {t1['exact']:,}/{n:,} ({_pct(t1['exact'], n)}).",
            '- 실제 평가도 두 점수를 함께 기록한다. 대응 일치는 신·구법의 호 번호를 맞추며, '
            '구법 제19조 제1항 제9호는 현행 정보교환 규정과 범위가 다르다. 신·구법을 함께 적용한 조문은 정확 일치에서 구분한다.']


def _t3_band_summary(man: dict) -> list[str]:
    """T3 gold grade and band counts from the items manifest."""
    bands = man.get('t3_rate_band') or {}
    if not bands:
        return []
    split_labels = {'dev': '개발', 'test': '시험'}
    lines = ['- T3 정답 등급은 의결서가 적용한 기준율이 속한 등급이다(율이 적힌 등급 구간 밖이고 다른 한 등급 구간 안이면 '
             '그 등급으로 바꿈). 채점은 등급이 맞고 기준율이 정답 등급의 적용 고시 구간 안이면 맞음, 구간이 없으면 정확 일치. '
             '적용 판은 판 지정 목록(의결서 원문)이나 확정 종기로 정하고, 그것으로 하나로 정해지지 않으면 가능한 판 모두에서 '
             '겹치는 구간을 쓴다(겹친 구간에 율이 없으면 구간 없음).']
    reason_labels = (('versions_disagree', '판마다 등급이 갈림'), ('off_table', '어느 등급 구간에도 없음'),
                     ('no_rules', '적용할 판 없음'), ('grade_ambiguous', '등급이 둘 이상'))
    for task, by_split in bands.items():
        for split, c in by_split.items():
            basis = c.get('band_basis', {})
            reasons = c.get('no_band_reason') or {}
            why = ' · '.join(f'{label} {reasons[key]:,}' for key, label in reason_labels if reasons.get(key))
            why = f' ({why})' if why else ''
            excluded = c.get('excluded') or {}
            left_out = ''
            if excluded:
                left_out = (f" · 사업자단체 금지행위 기준율이라 뺀 피심인 {sum(excluded.values()):,} "
                            f"(조문 {excluded.get('association_article', 0):,} · "
                            f"20% 넘는 표 밖 율 {excluded.get('association_rate', 0):,})")
            lines.append(f"- {task} {split_labels.get(split, split)} {c['items']:,}문항: 구간 {c['band']:,} · "
                         f"등급을 율에 맞춰 바꿈 {c['gravity_from_rate']:,} · 판이 여럿이라 겹친 구간 {c['band_ambiguous']:,} · "
                         f"구간 없음(정확 일치) {c['no_band']:,}{why} (구간 근거: 확정 종기 {basis.get('violation_end', 0):,} · "
                         f"의결일에 가능한 판 {basis.get('decision_date', 0):,} · 판 지정 목록 {basis.get('listed', 0):,})"
                         + left_out)
    return lines


def build_report(run_log: Path | None = None) -> str:
    from . import verify_codex
    work, gold, review = paths.DATA / 'work', paths.DATA / 'gold', paths.DATA / 'review'
    targets, skipped = _jsonl(work / 'targets.jsonl'), _jsonl(work / 'skipped.jsonl')
    n_dec = len(_jsonl(work / 'decisions.jsonl'))
    why = Counter(s['reason'] for s in skipped)
    from .corrections import documents_for, load_final, load_human
    db, db_stats = load_final(gold / 'final_auto.jsonl') if (gold / 'final_auto.jsonl').exists() else ([], {})
    final = [asdict(f) for f in db]
    queue, original_over = _jsonl(review / 'queue.jsonl'), _jsonl(review / 'overflow.jsonl')
    reps = representatives(documents_for(gold / 'final_auto.jsonl'))
    known = {representative_key(f.key, reps) for f in db}
    over = [r for r in original_over if representative_key(r['key'], reps) not in known]
    fixes = _fix_numbers(gold)
    correction_unknown = fixes['unknown_keys'] | set(db_stats.get('correction_unknown_keys', []))
    over_cap = [r for r in over if r['key'] not in correction_unknown]
    statuses = Counter(r['status'] for r in _jsonl(paths.DATA / 'verify' / 'statuses.jsonl'))
    n_fields = sum(statuses.values())
    verdicts = Counter()
    for out in sorted((paths.DATA / 'verify').glob('out_*.jsonl')):
        verdicts += Counter(v.verdict for v in verify_codex.parse_verdicts(out))
    man = json.loads((paths.DATA / 'items' / 'v0' / 'manifest.json').read_text(encoding='utf-8'))
    calc, run = _calc_numbers(), _run_facts(run_log)
    human = load_human(gold / 'final_auto.jsonl')
    audit_md, adj_md = _human_section(human)
    audit_sample = _jsonl(review / AUDIT_SAMPLE)
    resolved_sample = _jsonl(review / RESOLVED_SAMPLE)
    audit_n, resolved_audit_n = len(audit_sample), len(resolved_sample)
    reasons = {'no_fine_order': '주문에 과징금 납부 명령이 없음', 'no_text': '원문 텍스트 없음'}

    title = '# 데이터 v0 보고' + ('' if human else ' (사람 검토 전)')
    L = [title, '',
         '공정위 부당한 공동행위 의결서에서 정답을 뽑아 문제를 만든 1차 전체 실행의 결과입니다. 아래 숫자는 모두 실제 파일에서 읽어 `python3 -m kab report`가 다시 씁니다. '
         '사람 검토 결과(`data/review/results/`)가 들어오면 해당 부분이 채워집니다. 이 문서에는 집계 숫자만 있고 문제별 정답은 없습니다.', '',
         '## 1. 대상 의결서', '',
         f'- 선정된 의결서: {len(targets)}건, 뺀 것 {len(skipped)}건 → 작업 사본 {n_dec}건']
    L += [f'  - 뺀 사유: {reasons.get(r, r)} {n}건' for r, n in why.items()]
    over_dec = len({r['decision_no'] for r in over_cap})
    L += [f'- 대기열 상한(150칸)을 넘어 일부 칸이 모름으로 남은 의결서: {over_dec}건(넘친 칸 {len(over_cap)}개)', '',
          '## 2. 칸 상태(규칙 추출 ↔ LLM 추출 대조)', '',
          f'비교한 칸 {n_fields:,}개.', '', '| 상태 | 칸 | 비율 |', '|---|---:|---:|']
    for st in STATUSES:
        L.append(f'| {st} | {statuses[st]:,} | {_pct(statuses[st], n_fields)} |')
    dis = statuses['disagree']
    L += ['', f'- 규칙과 LLM이 갈린 비율(전수): {dis:,}/{n_fields:,} = {_pct(dis, n_fields, 2)} '
              f'(둘 다 값이 있는 칸 {statuses["agree"] + dis:,} 중 {_pct(dis, statuses["agree"] + dis)})',
          f'- codex 독립 검증 판정 {sum(verdicts.values()):,}칸: 맞음(correct) {verdicts["correct"]:,} · '
          f'틀림(wrong) {verdicts["wrong"]:,} · 불분명(unclear) {verdicts["unclear"]:,}', '',
          '## 3. 칸 종류별 확정', '',
          f'확정 {len(final):,}칸(자동 {sum(f["source"] == "auto" for f in final):,} · '
          f'재확인 {db_stats.get("resolved", 0):,} · 사람 {db_stats.get("human_added", 0):,})'
          f' · 원래 대기열 {len(queue)}칸 · 넘침(모름으로 둠) {len(over)}칸'
          + (f"(대기열 상한을 넘은 {len(over_cap)}칸과 10절에서 모름으로 돌린 {len(over) - len(over_cap)}칸)"
             if len(over) != len(over_cap) else '') + '. 확정 칸은 교정, 재확인 및 사람 판정을 반영했습니다.', '',
          '| 칸 종류 | 확정 | 그중 재확인 | 원래 대기열 | 넘침 중 모름 |', '|---|---:|---:|---:|---:|']
    cf, cq, co = (Counter(r['field'] for r in x) for x in (final, queue, over))
    cr = Counter(f['field'] for f in final if f['source'] == 'resolved')
    for fld in sorted(set(cf) | set(cq) | set(co), key=lambda f: -cf[f]):
        L.append(f'| {FIELD_LABELS.get(fld, fld)} | {cf[fld]:,} | {cr[fld]} | {cq[fld]} | {co[fld]} |')
    L += ['', '## 4. 과징금 계산기 재현', '']
    if calc:
        L += [f"- 후보 {calc['all']}명(의결 {calc['decisions']}건) 중 의결서 금액과 같은 것 {calc['all_ok']}명 "
              f"= {_pct(calc['all_ok'], calc['all'])} (빼기 전)",
              f"- 입찰담합 감액·별도 산정 등 계산기가 하지 않는 것을 원문으로 확인해 뺀 {calc['all'] - calc['kept']}명을 제외하면 "
              f"{calc['kept_ok']}/{calc['kept']} = {_pct(calc['kept_ok'], calc['kept'])}", '',
              '한계: ' + _limits_sentence()]
    else:
        L.append('- 재현 사례 파일 없음(`python3 -m kab calc-cases`로 만듦)')
    L += ['', '## 5. 문제', '',
          f"문제 {sum(t['items'] for t in man['tasks'].values()):,}개 (T2 종기 파생 {man.get('t2_end_derived', 0)}개 포함). "
          f"사람 감사에서 제외한 문항 {sum(t.get('excluded_by_review', 0) for t in man['tasks'].values()):,}개. "
          f"분할은 의결서 단위로 고정(개발 {man['split_counts']['dev']}건·시험 {man['split_counts']['test']}건).", '',
          '| 과제 | 문제 | 의결서 | 개발 문제 | 시험 문제 | 누출 표시 | 형제 답 다름 표시 | 못 만든 것(사유별) |',
          '|---|---:|---:|---:|---:|---:|---:|---|']
    for t, v in man['tasks'].items():
        sk = ', '.join(f'{k} {n}' for k, n in man['skipped'].get(t, {}).items()) or '-'
        L.append(f"| {t} | {v['items']:,} | {v['decisions']} | {v['split']['dev']} | {v['split']['test']} | "
                 f"{v['leak_flagged']} | {man['sibling_diff_answer'].get(t, 0)} | {sk} |")
    L += ['', *_t1_score_summary(paths.DATA / 'items' / 'v0'), *_t3_band_summary(man), f"- `t2_end_derived`(종기를 위반 종료 '전날'로 도출한 T2): {man.get('t2_end_derived', 0)}개, "
              f"종기 답이 사실에 없어 못 만든 T2 {man.get('t2_underdetermined', 0)}개", '',
          '## 6. 비용과 실행', '']
    if run['cost']:
        c = run['calls']
        L.append(f"- LLM 추출(Claude API, 의결 {n_dec}건 전체): ${run['cost']}" + (f", 호출 {c[0]}회, 입력 {c[1]}·출력 {c[2]} 토큰" if c else ''))
    L.append(f"- codex 독립 검증: 배치 {run['codex_batches']}개, codex 실행 시간 합 {run['codex_secs'] / 3600:.1f}시간, "
             f"동시 2개로 약 {run['codex_wall']}(실측 벽시계)" + (f", 주간 사용량 {run['codex_usage']}" if run['codex_usage'] else ''))
    L += ['- LLM 추출 벽시계 시간은 기록되지 않음.', '',
          '## 7. 사람 감사 오류율', '',
          '자동 확정층의 같은 문장 검사는 저장된 인용이 사유 문장과 같아서 사실상 자기 확인입니다. '
          '독립 확인은 두 독자가 검토하는 재확인층과 사람 감사로 잽니다.', '',
          f'### 자동 확정 층화 표본 {audit_n:,}칸', '', audit_md, '',
          f'### 넘침 재확인 층화 표본 {resolved_audit_n:,}칸', '', _audit_section(human, 'audit-resolved'), '',
          '## 8. 사람 판정(대기열)', '', adj_md, '',
          '## 9. 의결서 DB', '',
          f'- `data/db/의결서DB_v0.csv`: 한 줄 = (의결번호, 의결일, 피심인), 칸마다 값·원문 쪽 번호·source(auto/resolved/human). `data/db/codebook_v1.json`은 코드북 사본.',
          '- `data/db/`는 정답이 들어 있어 git에 넣지 않음(.gitignore).']
    L += ['', *_fix_section(fixes)]
    if db_stats.get('corrections_stale'):
        L.append(f"- 이전 값 불일치로 모름 처리한 교정 {db_stats['corrections_stale']:,}칸.")
    auto_unknown = db_stats.get('adjustment_unknown_auto', [])
    resolved_unknown = db_stats.get('adjustment_unknown_resolved', [])
    if auto_unknown or resolved_unknown:
        removed = {*auto_unknown, *resolved_unknown}
        known_keys = {f.key for f in db}
        resolved_keys = {f.key for f in db if f.source == 'resolved'}
        fixed_adj = removed & {r['key'] for r in _jsonl(review / QUEUE_FROZEN)} - known_keys
        fixed_audit = removed & {r['key'] for r in audit_sample} - known_keys
        fixed_resolved = removed & {r['key'] for r in resolved_sample} - resolved_keys
        L += ['', '## 조정 사유 인용 점검', '',
              f'- 비율을 담은 문장에서 사유 코드를 뒷받침하지 못해 모름 처리한 칸은 '
              f'자동 확정 {len(auto_unknown):,}개, 넘침 재확인 {len(resolved_unknown):,}개입니다.',
              f'- 고정 검토 키 중 해당 층에서 모름인 칸은 판정 {len(fixed_adj):,}개, '
              f'감사 {len(fixed_audit):,}개, 재확인 감사 {len(fixed_resolved):,}개입니다.']
    if db_stats.get('basis_fallback_auto') or db_stats.get('basis_fallback_resolved'):
        L += ['', '## 기간 대체 기준일', '',
              f"- 원문이 대체 기준일을 채택하여 시작일·종료일 근거를 기타로 분류한 칸은 "
              f"자동 확정 {db_stats['basis_fallback_auto']:,}개, 넘침 재확인 {db_stats['basis_fallback_resolved']:,}개입니다."]
    if SPOTCHECK_PATH.exists():
        L += ['', SPOTCHECK_PATH.read_text(encoding='utf-8').rstrip()]
    return '\n'.join(L) + '\n'


def write_db(db_dir: Path = DB_DIR) -> int:
    """data/db/의결서DB_v0.csv from the auto (+ human) final fields, and the codebook copy."""
    import shutil
    from .corpus import load_working_copy
    from .corrections import load_final
    decs = load_working_copy(paths.DATA / 'work' / 'decisions.jsonl')
    final, _ = load_final(paths.DATA / 'gold' / 'final_auto.jsonl')
    n = build_db_csv(final, db_dir / DB_CSV.name, texts={d.decision_no: d.text for d in decs},
                     dates={d.decision_no: d.date for d in decs})
    shutil.copy(paths.DATA / 'codebook' / 'codebook_v1.json', db_dir / 'codebook_v1.json')
    return n


def write_report(path: Path = REPORT_PATH, run_log: Path | None = None) -> str:
    text = build_report(run_log)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return text
