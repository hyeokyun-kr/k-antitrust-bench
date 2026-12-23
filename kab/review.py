"""Human review: an independent audit sample of the auto-confirmed fields and offline HTML screens.

`sample_audit` draws a reproducible stratified sample (field kind x decision-year period) that never
holds a field of the human adjudication queue. `make_review_html` writes one self-contained HTML file
(inline CSS/JS, opens from file://) in which the user adjudicates queue items ('adjudicate') or
checks auto-confirmed values ('audit'); the browser saves a JSON array of ReviewResult rows.
"""
import hashlib
import html
import json
import random
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .evidence import quote_in_squashed
from .numbers import parse_currency
from .reconcile import FORM_FIELDS, FinalField, QueueItem, parse_value, same_value, shows_value
from .sections import PAGE_RE, squash

ITEM_ERRORS = frozenset({'answer_leak', 'underdetermined', 'multiple_answers'})
ERROR_CODES = ('ok', 'extract_error', 'answer_leak', 'underdetermined', 'multiple_answers')
ERROR_LABELS = {'ok': '맞음', 'extract_error': '정답 추출 오류', 'answer_leak': '입력에 답 누출',
                'underdetermined': '사실만으로 답이 안 정해짐', 'multiple_answers': '정답이 여럿'}
FIELD_LABELS = {
    'articles': '적용 조문', 'start': '위반기간 시작일', 'end': '위반기간 종료일',
    'start_basis': '시작일 근거', 'end_basis': '종료일 근거', 'gravity': '중대성',
    'base_rate_pct': '부과기준율', 'base_fixed_krw': '정액 기준금액',
    'adj1': '1차 조정', 'adj2': '2차 조정', 'final_adj': '부과과징금 결정 단계 조정',
    'final_amount_krw': '최종 과징금', 'related_sales_krw': '관련매출액',
    'law_regime': '적용 법(옛 제19조/새 제40조)', 'rounding_unit_krw': '끝수 처리 단위',
}
REGIME_LABELS = {'old19': '옛 제19조', 'new40': '새 제40조'}
AMOUNT_FIELDS = frozenset({'final_amount_krw', 'base_fixed_krw', 'related_sales_krw', 'rounding_unit_krw'})
ADJ_FIELDS = frozenset({'adj1', 'adj2', 'final_adj'})
PREFIX = {'adjudicate': '판정', 'audit': '감사', 'audit-resolved': '감사R', 'spot': '확인'}
SPOT_CODES = ('ok', 'extract_error', 'not_found')
SPOT_LABELS = {'ok': '같음', 'extract_error': '다름', 'not_found': '원문에서 못 찾음'}
SPOT_FIELDS = ('gravity', 'base_rate_pct', 'adj1', 'adj2', 'final_adj', 'final_amount_krw', 'articles')
ADJ_FIELDS_ORDER = ('adj1', 'adj2', 'final_adj')
SPOT_FIELD_LABELS = {'gravity': '위반 정도(중대성 등급)', 'base_rate_pct': '기준 부과율(%)', 'adj1': '1차 조정',
                     'adj2': '2차 조정', 'final_adj': '최종 조정', 'final_amount_krw': '최종 과징금(원)',
                     'articles': '적용한 법 조항'}
CODE_GLOSS = {
    '보복·방해': '조사 방해·보복 때문에', '현실적부담능력': '현실적으로 낼 능력이 부족해서, 자본잠식·적자 등',
    '자진시정': '위반행위를 스스로 시정·중지해서', '비주도': '위반을 주도하지 않았거나 강요로 참여해서',
    '위반주도': '위반을 주도·교사·강요해서', '고위임원관여': '고위 임원이 관여해서',
    '반복위반': '과거 법 위반 횟수·벌점 때문에', '자진신고감면': '자진신고자 감면 때문에',
    '위반횟수': '이 사건 위반 횟수 때문에', '위반기간': '위반기간이 단기·중기·장기에 해당해서',
    '심의협조': '심리가 끝나기 전에 사실을 인정해서', '조사협력': '조사 단계부터 사실을 인정하고 협력해서',
    '시장경제여건악화': '시장·경제 여건이 나빠져서', '부당이득미미': '얻은 이익·시장 효과에 비해 과중해서',
    '추가감경': '2차 조정 뒤 추가로 감경해서', '사유문구없음': '사유를 나타내는 낱말이 없음',
    '기타': '위 사유에 해당하지 않는 기타 사유'}
SPOT_STAGE_HEAD = {'adj1': r'1차\s*조정', 'adj2': r'2차\s*조정', 'final_adj': r'부과과징금(?:의\s*결정)?'}
SPOT_QUESTION = {'default': '아래 값이 원문에 적힌 값과 같은가요?',
                 'adj': "'{who}'에 대해 원문 문장이 말하는 방향(가중/감경)·%·사유가 위와 같은가?",
                 'none': "이 단계 제목 아래에 '{who}'에 대한 조정(가중·감경) 문장이 없는가? (다른 피심인 이야기는 빼고 봅니다)"}
SPOT_INTRO = ('정답 칸의 값이 원문에 적힌 값과 같은지만 봅니다.', '법률 판단은 하지 않습니다.',
              "원문에서 근거를 못 찾으면 '못 찾음'.",
              "모르겠으면 '원문에서 못 찾음'을 누르고 다음으로 넘어가도 됩니다.")
TEMPLATE = Path(__file__).parent / 'templates' / 'review.html'
PER_BUNDLE = 50
EARLY_YEARS = range(2016, 2021)
QUEUE_FROZEN = 'queue_frozen.jsonl'
AUDIT_SAMPLE = 'audit_sample.jsonl'
RESOLVED_SAMPLE = 'audit_resolved_sample.jsonl'


@dataclass
class ReviewResult:
    key: str
    chosen_value: Any = None
    error_code: str | None = None
    note: str = ''
    reviewed_at: str = ''
    custom: bool = False         # adjudicate: value typed into '직접 입력' (False: a candidate button)
    peeked: bool = False         # audit: highlight toggle opened before the choice
    item_id: str = ''           # audit: concrete item for an item-level error
    quote: str = ''             # optional verbatim evidence supplied with a direct entry
    mode: str = ''              # older exports infer the mode from the result and sample membership


def import_results(path: Path) -> list[ReviewResult]:
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    return [ReviewResult(r['key'], r.get('chosen_value'), r.get('error_code'),
                         r.get('note', ''), r.get('reviewed_at', ''), bool(r.get('custom', False)),
                         bool(r.get('peeked', False)), r.get('item_id') or '', r.get('quote') or '',
                         r.get('mode') or '') for r in rows]


def load_rows(path: Path, cls) -> list:
    """Rows of a jsonl written by reconcile.to_row (FinalField / QueueItem): drop the 'key' column."""
    out = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            out.append(cls(**{k: v for k, v in json.loads(line).items() if k != 'key'}))
    return out


def review_queue(path: Path) -> list[QueueItem]:
    """Frozen membership, with old and current choices available to validate browser exports."""
    frozen = path.with_name(QUEUE_FROZEN)
    current = load_rows(path, QueueItem) if path.is_file() else []
    if not frozen.is_file():
        return current
    fixed = load_rows(frozen, QueueItem)
    keys = {q.key for q in fixed}
    return fixed + [q for q in current if q.key in keys]


def representatives(documents) -> dict[str, str]:
    return {no: min(group) for group in documents for no in group}


def representative_key(key: str, reps: dict[str, str]) -> str:
    no, sep, rest = key.partition('|')
    return reps.get(no, no) + sep + rest


def _review_time(value: str) -> datetime:
    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)    # older exports predate timestamps
    stamp = datetime.fromisoformat(value)
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp


def latest_reviews(rows: list[dict], *, by_item=True) -> list[dict]:
    latest = {}
    for row in rows:
        key = (row['key'], row.get('kind'), (row.get('item_id') or '') if by_item else '')
        prev = latest.get(key)
        if prev is None or _review_time(row.get('reviewed_at', '')) >= _review_time(prev.get('reviewed_at', '')):
            latest[key] = row
    return list(latest.values())


def _human_value(field: str, raw, respondent: str):
    if isinstance(raw, str):
        if field in ADJ_FIELDS or field == 'articles' and raw.lstrip().startswith('['):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                return None
        elif field in AMOUNT_FIELDS:
            return parse_currency(raw)
    if field in AMOUNT_FIELDS and isinstance(raw, float) and not raw.is_integer():
        return None
    return parse_value(field, raw, respondent=respondent)


def resolve_reviews(files, queue: list[QueueItem], audit: list[FinalField], documents=(), texts=None,
                    *, audit_resolved=()):
    """Validate review keys and choices, then compile the latest review for each representative cell."""
    reps = representatives(documents)
    candidates, samples, resolved_samples = {}, {}, {}
    for target, rows in ((candidates, queue), (samples, audit), (resolved_samples, audit_resolved)):
        for cell in sorted(rows, key=lambda c: c.decision_no):
            target.setdefault(representative_key(cell.key, reps), []).append(cell)
    entries, errors, evidence = [], {'unmatched': 0, 'unparsed': 0}, {}
    for path in sorted(set(map(Path, files))):
        for result in import_results(path):
            key = representative_key(result.key, reps)
            try:
                _review_time(result.reviewed_at)
            except (TypeError, ValueError):
                errors['unparsed'] += 1
                continue
            if result.mode == 'adjudicate' or not result.mode and key in candidates and (
                    key not in samples or result.error_code is None
                    or result.error_code == 'underdetermined' and not result.item_id):
                kind = 'adjudicate'
                member = key in candidates
                valid = result.error_code in (None, 'underdetermined') and not result.item_id
            elif result.mode in ('', 'audit', 'audit-resolved'):
                kind = result.mode or 'audit'
                member = key in (resolved_samples if kind == 'audit-resolved' else samples)
                valid = result.error_code in ERROR_CODES and (
                    not result.item_id or isinstance(result.item_id, str) and result.error_code in ITEM_ERRORS | {'ok'})
            else:
                member = False
            if not member:
                errors['unmatched'] += 1
                continue
            if not valid:
                errors['unparsed'] += 1
                continue
            entries.append({**asdict(result), 'key': key, 'kind': kind})
    resolved = []
    for row in latest_reviews(entries):
        key, kind = row['key'], row['kind']
        if kind != 'adjudicate' or row['error_code'] == 'underdetermined':
            resolved.append(row)
            continue
        cells = candidates[key]
        field = cells[0].field
        value = _human_value(field, row['chosen_value'], cells[0].respondent)
        if value is None or (not row['custom'] and not any(
                same_value(field, value, v, respondent=c.respondent) for c in cells for v in c.candidates)):
            errors['unparsed'] += 1
            continue
        quotes = [q for c in cells for q in c.quotes if q]
        if row['quote']:
            quotes = [row['quote']]
        elif field in FORM_FIELDS:
            matching = [q for q in quotes if shows_value(field, value, q)]
            quotes = matching if row['custom'] else matching or quotes
        if texts is not None:
            nos = {c.decision_no for c in cells} | {key.split('|', 1)[0]}
            for no in nos:
                if no not in evidence:
                    evidence[no] = squash(texts.get(no, ''))
            quotes = [q for q in quotes if any(quote_in_squashed(q, evidence[no]) for no in nos)]
            if field in ADJ_FIELDS and value and not all(
                    any(quote_in_squashed(a['reason_text'], evidence[no]) for no in nos) for a in value):
                quotes = []
        if not quotes:
            errors['unparsed'] += 1
            continue
        resolved.append({**row, 'chosen_value': value, 'quote': quotes[0]})
    return resolved, errors


def write_human(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as fh:
        temp = Path(fh.name)
        try:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')
            fh.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


# ---------------------------------------------------------------- audit sample

def _period(decision_no: str) -> str:
    m = re.search(r'(\d{4})-', decision_no)
    return 'early' if m and int(m.group(1)) in EARLY_YEARS else 'late'


def _largest_remainder(sizes: dict, n: int) -> dict:
    total = sum(sizes.values())
    quota = {k: n * v / total for k, v in sizes.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    rest = n - sum(alloc.values())
    for k in sorted(quota, key=lambda k: (-(quota[k] - alloc[k]), k))[:rest]:
        alloc[k] += 1
    return alloc


def _allocate(sizes: dict, n: int) -> dict:
    """Proportional shares summing to n; a stratum smaller than its share gives all its items and the
    rest of n is shared again among the other strata."""
    fixed, active = {}, dict(sizes)
    while active and n - sum(fixed.values()) > 0:
        left = n - sum(fixed.values())
        alloc = _largest_remainder(active, left)
        small = {k: active[k] for k in active if active[k] <= alloc[k]}
        if not small:
            fixed.update(alloc)
            break
        fixed.update(small)
        active = {k: v for k, v in active.items() if k not in small}
    return fixed


def sample_audit(final: list[FinalField], n: int = 300, seed: int = 20261123,
                 exclude: set[str] = frozenset(), documents=(), *, source='auto') -> list[FinalField]:
    reps = representatives(documents)
    exclude = {representative_key(key, reps) for key in exclude}
    cells = {}
    for f in sorted(final, key=lambda f: f.key):
        if f.source == source and (key := representative_key(f.key, reps)) not in exclude:
            cells.setdefault(key, f)
    pool = list(cells.values())
    if len(pool) <= n:
        chosen = pool
    else:
        strata: dict[tuple, list] = {}
        for f in pool:
            strata.setdefault((f.field, _period(f.decision_no)), []).append(f)
        alloc = _allocate({k: len(v) for k, v in strata.items()}, n)
        chosen = []
        for k in sorted(strata):
            if alloc.get(k):
                chosen += random.Random(f'{seed}|{k}').sample(strata[k], alloc[k])
    chosen = sorted(chosen, key=lambda f: f.key)
    random.Random(f'{seed}|order').shuffle(chosen)      # bundles mix kinds and periods
    return chosen


def strata_table(final: list[FinalField], sample: list[FinalField]) -> list[tuple]:
    """(field, period, pool size, sampled) rows, for reports."""
    pool, got = {}, {}
    for f in final:
        pool[(f.field, _period(f.decision_no))] = pool.get((f.field, _period(f.decision_no)), 0) + 1
    for f in sample:
        got[(f.field, _period(f.decision_no))] = got.get((f.field, _period(f.decision_no)), 0) + 1
    return [(k[0], k[1], pool[k], got.get(k, 0)) for k in sorted(pool)]


# ---------------------------------------------------------------- display

def format_value(field: str, value) -> str:
    if value is None:
        return '(없음)'
    if field in AMOUNT_FIELDS and isinstance(value, (int, float)):
        return f'{int(value):,}원'
    if field == 'base_rate_pct' and isinstance(value, (int, float)):
        return f'{value:g}%'
    if field == 'law_regime':
        return REGIME_LABELS.get(value, str(value))
    if field in ADJ_FIELDS and isinstance(value, list):
        if not value:
            return '없음'
        return '\n'.join(f"{a.get('reason_text', '')} · {'가중' if a.get('direction') == '+' else '감경'}"
                         f" · {a.get('pct', 0):g}%" for a in value)
    if field == 'articles' and isinstance(value, list):
        out = []
        for a in value:
            p = str(a).split('-')
            out.append(' '.join(f'제{x}{u}' for x, u in zip(p, ('조', '항', '호', '목'))))
        return ', '.join(out) if out else '(없음)'
    return str(value)


def _squash_map(text: str) -> tuple[str, list[int]]:
    chars, idx = [], []
    for i, c in enumerate(text):
        if not c.isspace():
            chars.append(c)
            idx.append(i)
    return ''.join(chars), idx


def _page_slice(text: str, a: int, b: int) -> tuple[int, int]:
    """Start/end offsets of the page(s) holding text[a:b]."""
    marks = [m.start() for m in PAGE_RE.finditer(text)]
    s = max([m for m in marks if m <= a], default=0)
    e = min([m for m in marks if m >= b], default=len(text))
    return s, e


def _occurrences(sq: str, qs: str) -> list[int]:
    out, p = [], sq.find(qs)
    while p >= 0:
        out.append(p)
        p = sq.find(qs, p + 1)
    return out


def source_blocks(text: str, quotes: list[str], tag: str = 'mark') -> tuple[list[dict], int]:
    """Full text of every page holding a quote, the quoted spans wrapped in <tag> (class q unless mark).
    A quote that occurs several times is shown and marked at every occurrence; the second result is the
    largest number of occurrences of one quote. Quotes on the same page share one block. A quote not
    found (whitespace-squashed match) is listed as a block with found=False."""
    sq, idx = _squash_map(text)
    open_tag = '<mark>' if tag == 'mark' else f'<{tag} class="q">'
    spans: dict[tuple, list] = {}
    missing, most = [], 0
    for q in quotes:
        qs = ''.join(q.split())
        hits = _occurrences(sq, qs) if qs else []
        if not hits:
            missing.append(q)
            continue
        most = max(most, len(hits))
        for p in hits:
            a, b = idx[p], idx[p + len(qs) - 1] + 1
            spans.setdefault(_page_slice(text, a, b), []).append((a, b))
    out = []
    for (s, e), hl in sorted(spans.items()):
        pieces, pos = [], s
        for a, b in sorted(hl):
            a = max(a, pos)
            pieces += [html.escape(text[pos:a]), open_tag, html.escape(text[a:b]), f'</{tag}>']
            pos = max(pos, b)
        pieces.append(html.escape(text[pos:e]))
        out.append({'html': ''.join(pieces).strip('\n'), 'found': True})
    out += [{'html': html.escape(q), 'found': False} for q in missing]
    return out, most


def audit_item_inputs(items, documents=()) -> dict[str, list[dict]]:
    """Actual model inputs and assessed answer keys, indexed by each source DB cell."""
    from .items import item_review_keys
    reps = representatives(documents)
    index = {}
    for item in items:
        display = {'item_id': item.item_id, 'task': item.task, 'input': item.input, 'fields': list(item.answer)}
        for key in item_review_keys(item):
            index.setdefault(representative_key(key, reps), []).append(display)
    return index


def spot_value(field: str, value) -> str:
    """Plain display of a spot cell: adjustments as direction, pct and the scored reason code (not the sentence)."""
    if field in ADJ_FIELDS and isinstance(value, list):
        if not value:
            return '조정 없음'
        lines = []
        for a in value:
            code = a.get('reason_code') or a.get('code') or ''
            gloss = CODE_GLOSS.get(code)
            why = f'{code} ({gloss})' if gloss else code or '(사유 코드 없음)'
            lines.append(f"{'가중' if a.get('direction') == '+' else '감경'} {a.get('pct', 0):g}% · 사유: {why}")
        return '\n'.join(lines)
    return format_value(field, value)


def spot_question(field: str, value, respondent: str = '') -> str:
    if field in ADJ_FIELDS:
        return SPOT_QUESTION['adj' if value else 'none'].format(who=respondent or '(결정 전체)')
    return SPOT_QUESTION['default']


def _item_data(item, text: str, mode: str, examples=()) -> dict:
    if mode == 'adjudicate':
        quotes, tag = list(item.quotes), 'mark'
    else:           # every item of an adjustment list, not only the first quote
        quotes, tag = [item.quote], 'span'
        if item.field in ADJ_FIELDS and isinstance(item.value, list):
            quotes += [a.get('reason_text', '') for a in item.value]
        quotes = list(dict.fromkeys(q for q in quotes if q))
    blocks, most = source_blocks(text, quotes, tag)
    if mode == 'spot' and item.field in ADJ_FIELDS and item.value == [] and _stage_body(item.field, text):
        blocks, most = _stage_blocks(item.field, text), 1
    labels = SPOT_FIELD_LABELS if mode == 'spot' else FIELD_LABELS
    d = {'key': item.key, 'decision_no': item.decision_no, 'respondent': item.respondent or '(결정 전체)',
         'field': labels.get(item.field, item.field), 'blocks': blocks, 'repeats': most}
    if mode == 'adjudicate':
        d['cands'] = [{'value': c, 'text': format_value(item.field, c)} for c in item.candidates]
    else:
        d['value'] = spot_value(item.field, item.value) if mode == 'spot' else format_value(item.field, item.value)
        if mode == 'spot':
            if variant := text_name_variant(item.respondent, text):
                d['respondent'] += f' (본문 표기: {variant})'
            d['question'] = spot_question(item.field, item.value, item.respondent)
        d['examples'] = list(examples)
    return d


def _display_cell(fixed, current, decisions, mode, examples):
    if current is None:
        if mode != 'adjudicate':
            return {'key': fixed.key, 'decision_no': fixed.decision_no, 'respondent': fixed.respondent or '(결정 전체)',
                    'field': FIELD_LABELS.get(fixed.field, fixed.field), 'status': '현재 DB에 없음', 'blocks': []}
        current = fixed
    try:
        text = decisions[current.decision_no].text
    except KeyError:
        text = ''
    settled = mode == 'adjudicate' and isinstance(current, FinalField)
    data = _item_data(current, text, 'audit' if settled else mode, examples)
    data['key'] = fixed.key
    if settled:
        data['status'] = '이미 자동 확정됨' if current.source == 'auto' else '이미 확정됨'
    return data


def _browser_ids(out: Path, keys: list[str], bundle_id: str) -> list[str]:
    """Carry over the old payload-based storage key when the same file held the same ordered keys."""
    if not out.is_file():
        return []
    try:
        previous = json.loads(out.read_text(encoding='utf-8').split('const DATA = ', 1)[1].split(';\n', 1)[0])
        if [it['key'] for it in previous['items']] != keys:
            return []
        ids = [previous['bundle_id'], *previous.get('previous_bundle_ids', [])]
        return list(dict.fromkeys(i for i in ids if i != bundle_id))
    except (IndexError, KeyError, TypeError, ValueError):
        return []


def make_review_html(items, decisions_by_no, out: Path, mode: str, *, item_inputs=None, reps=None,
                     current=None, mask_names=()) -> None:
    """`mask_names`: names the release writes ○ (release.load_mask_names), written the same way on the page."""
    if mode not in PREFIX:
        raise ValueError(f'unknown review mode {mode!r}')
    item_inputs, reps = item_inputs or {}, reps or {}
    active = [it if current is None else current.get(it.key) for it in items]
    keys = [it.key for it in items]
    bundle_id = hashlib.sha1(json.dumps(keys, ensure_ascii=False).encode('utf-8')).hexdigest()[:8]
    title = unicodedata.normalize('NFC', Path(out).stem)
    data = {'mode': mode, 'title': title, 'bundle_id': bundle_id,
            'previous_bundle_ids': _browser_ids(out, keys, bundle_id),
            'errors': ([{'code': c, 'label': SPOT_LABELS[c], 'item_error': False} for c in SPOT_CODES] if mode == 'spot'
                       else [{'code': c, 'label': ERROR_LABELS[c], 'item_error': c in ITEM_ERRORS} for c in ERROR_CODES]),
            'items': [_display_cell(it, now, decisions_by_no, mode,
                                    item_inputs.get(representative_key(it.key, reps), []))
                      for it, now in zip(items, active)]}
    if mode == 'spot':
        data['intro'] = list(SPOT_INTRO)
    if mode != 'adjudicate':    # each decision's full text once per audit bundle
        data['texts'] = {}
        for it in active:
            if it is not None and it.decision_no not in data['texts']:
                try:
                    data['texts'][it.decision_no] = decisions_by_no[it.decision_no].text
                except KeyError:
                    pass
    if mask_names:
        from .release import _mask_names
        data = _mask_names(data, sorted(mask_names, key=lambda name: (-len(name), name)))
    blob = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c').replace('\u2028', '\\u2028')
    page = (TEMPLATE.read_text(encoding='utf-8').replace('__TITLE__', html.escape(title))
            .replace('__DATA__', blob))
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=out.parent, delete=False) as fh:
        temp = Path(fh.name)
        try:
            fh.write(page)
            fh.close()
            temp.replace(out)
        finally:
            temp.unlink(missing_ok=True)


# ---------------------------------------------------------------- user spot check

def _stage_match(field: str):
    return re.compile(rf'^[ \t]*(?:\(?\d{{1,2}}\)|[가-하]\.|[①-⑩])?[ \t]*{SPOT_STAGE_HEAD[field]}[ \t]*$', re.M)


_BODY_LINES = 25
_FOOTER = re.compile(r'^\s*-\s*\d+\s*-\s*$')


def _stage_body(field: str, text: str):
    """(heading start, heading end, body end) of a stage's section, or None when it has no body to show:
    the body runs to the next stage heading or _BODY_LINES lines, and needs that next heading or 3 text lines."""
    m = _stage_match(field).search(text)
    if not m:
        return None
    start, end = m.start() + len(m.group(0)) - len(m.group(0).lstrip()), m.end()
    others = [_stage_match(f) for f in SPOT_STAGE_HEAD if f != field]
    stop = min((x.start() for pat in others if (x := pat.search(text, end))), default=None)
    lines = text[end:].split('\n')[1:_BODY_LINES + 1]
    body_end = end + 1 + sum(len(x) + 1 for x in lines)
    body_end = min(body_end, len(text))
    ended = stop is not None and stop < body_end
    if ended:
        body_end = stop
    body = [x for x in text[end:body_end].split('\n') if x.strip() and not PAGE_RE.search(x) and not _FOOTER.match(x)]
    if not body or not ended and len(body) < 3:
        return None
    return start, end, body_end


def _stage_heading(field: str, text: str) -> str | None:
    """The line that titles a stage's section ('2) 1차 조정', '4) 부과과징금의 결정'), or None when the
    section has no body text after it."""
    pos = _stage_body(field, text)
    return text[pos[0]:pos[1]].strip() if pos else None


def _stage_blocks(field: str, text: str) -> list[dict]:
    """The page(s) from the heading to the end of its body, the heading marked."""
    start, end, body_end = _stage_body(field, text)
    s, _ = _page_slice(text, start, start + 1)
    _, e = _page_slice(text, max(body_end - 1, start), max(body_end, start + 1))
    return [{'html': ''.join([html.escape(text[s:start]), '<span class="q">', html.escape(text[start:end]),
                              '</span>', html.escape(text[end:e])]).strip('\n'), 'found': True}]


def text_name_variant(name: str, text: str) -> str | None:
    """A shorter spelling of a respondent name that occurs in the text when the full name does not."""
    sq = ''.join(text.split())
    if not name or ''.join(name.split()) in sq:
        return None
    bare = re.sub(r'\(주\)|㈜|주식회사|유한회사|유한책임회사|합자회사|\s+', '', name)
    return bare if bare and bare != name and bare in sq else None


def _spot_candidates(sample, final_fields, texts=None):
    """{cell key: representative item_id} and {key: cell}. Empty adjustment cells need a stage heading in
    the decision text (it becomes the quote); without one they are skipped."""
    from .items import item_review_keys
    by_key = {}
    for f in final_fields:
        if f.field not in SPOT_FIELDS or f.value in (None, ''):
            continue
        if f.value == []:
            heading = _stage_heading(f.field, texts.get(f.decision_no, '')) if texts and f.field in ADJ_FIELDS else None
            if not heading:
                continue
            f = FinalField(f.decision_no, f.respondent, f.field, [], f.source, heading)
        by_key[f.key] = f
    rep = {}
    for item in sorted(sample, key=lambda i: (i.task == 'T5syn', i.item_id)):
        for key in sorted(item_review_keys(item)):
            if key in by_key:
                rep.setdefault(key, item.item_id)
    return by_key, rep


def spot_cells(sample, final_fields, n: int = 30, seed: str = '20261221|spot', texts=None) -> list[FinalField]:
    """n checkable cells of the sampled items: kinds evenly (round robin; a short kind gives all it has and
    the rest comes from the others), 2 'no adjustment' cells reserved per adjustment kind when they exist,
    at most 2 cells of one decision."""
    by_key, rep = _spot_candidates(sample, final_fields, texts)
    pools, empties = {}, {}
    for key in sorted(rep):
        cell = by_key[key]
        (empties if cell.value == [] else pools).setdefault(cell.field, []).append(cell)
    for kind, pool in [*pools.items(), *empties.items()]:
        random.Random(f'{seed}|{kind}|{len(pool)}').shuffle(pool)
    used, chosen = Counter(), []

    def take(pool):
        while pool:
            cell = pool.pop()
            if used[cell.decision_no] < 2:
                used[cell.decision_no] += 1
                chosen.append(cell)
                return True
        return False
    for kind in ADJ_FIELDS_ORDER:
        pool = empties.get(kind, [])
        for _ in range(2):
            if len(chosen) < n:
                seen = {c.decision_no for c in chosen if c.field == kind and c.value == []}
                pool.sort(key=lambda c: c.decision_no in seen, reverse=True)   # pop() takes an unseen decision first
                take(pool)
    kinds = [k for k in SPOT_FIELDS if k in pools]
    while len(chosen) < n and any(pools[k] for k in kinds):
        for kind in kinds:
            if len(chosen) < n:
                take(pools[kind])
    random.Random(f'{seed}|order').shuffle(chosen)
    return chosen


def spot_item_ids(sample, final_fields, texts=None) -> dict[str, str]:
    return _spot_candidates(sample, final_fields, texts)[1]


def spot_agreement(spot_rows, final_verdicts) -> dict:
    """Human same/different against the AI audit. final_verdicts: {item_id: {'verdict', 'field'}}. A cell is
    comparable only when the AI said ok, or extract_error on this very field; rows carry key, field,
    error_code and item_id (the cell's representative item)."""
    table, agree, compared = [], 0, 0
    for row in spot_rows:
        ai = final_verdicts.get(row.get('item_id')) or {}
        verdict = ai.get('verdict')
        comparable = verdict == 'ok' or verdict == 'extract_error' and ai.get('field') == row.get('field')
        human = row.get('error_code')
        ok = None
        if comparable and human in ('ok', 'extract_error'):
            ok = human == verdict
            compared += 1
            agree += ok
        else:
            comparable = False
        table.append({'key': row['key'], 'item_id': row.get('item_id'), 'human': human, 'ai': verdict,
                      'comparable': comparable, 'agree': ok})
    return {'cells': len(table), 'compared': compared, 'agree': agree, 'rows': table}


def bundle_files(out_dir: Path, mode: str) -> list[Path]:
    """Existing bundle files of a mode, sorted. Names are compared as NFC: the USB may store them as NFD,
    and a plain glob with a Korean pattern then finds nothing."""
    out_dir = Path(out_dir)
    pat = re.compile(rf'{PREFIX[mode]}_\d{{3}}\.html')
    if not out_dir.is_dir():
        return []
    return sorted(p for p in out_dir.iterdir() if pat.fullmatch(unicodedata.normalize('NFC', p.name)))


def write_bundles(items: list, decisions_by_no, out_dir: Path, mode: str, per: int = PER_BUNDLE,
                  *, item_inputs=None, documents=(), current=None) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    old = {unicodedata.normalize('NFC', p.name): p for p in bundle_files(out_dir, mode)}
    paths, reps = [], representatives(documents)
    for i in range(0, len(items), per):
        name = f'{PREFIX[mode]}_{i // per + 1:03d}.html'
        fp = old.pop(name, out_dir / name)
        make_review_html(items[i:i + per], decisions_by_no, fp, mode,
                         item_inputs=item_inputs, reps=reps, current=current)
        paths.append(fp)
    for fp in old.values():
        fp.unlink()
    return paths
