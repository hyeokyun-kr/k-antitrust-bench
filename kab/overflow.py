"""Independent readings of overflow cells, with the same evidence gate as auto-confirmation."""
import fcntl
import json
import math
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from . import gold_llm, verify_codex
from .corrections import RESOLVED_FILE, apply_corrections, corrections_dir, documents_for, load_corrections
from .corpus import Decision, load_working_copy
from .items import _mentions, _respondent_names
from .reconcile import (AMOUNT_FIELDS, CHOICES, FinalField, QueueItem, _Sources, name_key, normalize_period_basis,
                        parse_value, same_value)
from .review import FIELD_LABELS, load_rows, representative_key, representatives, write_human
from .sections import split_sections, squash

MODEL = 'claude-opus-5-5'
VERSION = 'overflow_v2'
LLM_WORKERS = 4
CODEX_MINUTES_PER_BATCH = 7
PROMPTS = Path(__file__).parent / 'prompts'
PERIOD = frozenset({'start', 'end', 'start_basis', 'end_basis'})
LAW = frozenset({'articles', 'law_regime'})
TABLE = re.compile(r'^[ \t]*(?:[<〈＜\[]\s*(?:표|별\s*지)|별\s*지\s*\d+)', re.M)
TABLE_END = re.compile(r'^[ \t]*(?:[가-하]\s*[.)]|\d{1,3}\s*[.)](?!\s*\d))\s*'
                       r'(?:기초사실|인정사실|위법성|적용법|관련매출액|산정기준|[12]차\s*조정|부과과징금|처분|결론)', re.M)
PERIOD_TABLE = re.compile(r'(?:위반|합의|공동행위|가담|참여|참가|실행)(?:행위)?기간|개시일|종료일|'
                          r'시작일|합의일|시기및종기|가담일|탈퇴일|시기.{0,12}종기')
LAW_TABLE = re.compile(r'조문|적용법|법령|위반조항')
PENALTY_TABLE = re.compile(r'과징금|관련매출액|기준율|중대성|산정기준|[12]차조정|감경|가중')
TABLE_PROSE = re.compile(r'진술조서|신문조서|심사보고서|통화내역|전자우편')
GAP = '\n\n[… 원문 일부 생략 …]\n\n'


@dataclass
class Batch:
    decision_no: str
    cells: list[QueueItem]
    llm_prompt: str
    codex_source: str
    fingerprint: str


@dataclass
class Reading:
    value: object
    quote: str


class _Progress:
    def __init__(self, final_path: Path):
        self.path = corrections_dir(final_path) / RESOLVED_FILE
        self.checkpoint = self.path.with_suffix('.progress.json')
        self.rows = {}
        if self.path.is_file():
            for line in self.path.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[row['key']] = row
        self.completed = json.loads(self.checkpoint.read_text(encoding='utf-8')) if self.checkpoint.is_file() else {}

    def pending(self, batches: list[Batch]) -> list[Batch]:
        todo = []
        for batch in batches:
            entry = self.completed.get(batch.decision_no)
            if not entry or entry['fingerprint'] != batch.fingerprint or not self.rows.keys() >= set(entry['keys']):
                todo.append(batch)
        return todo

    def save(self, batch: Batch, rows: list[dict]) -> None:
        for cell in batch.cells:
            self.rows.pop(cell.key, None)
        self.rows.update((row['key'], row) for row in rows)
        # Publish the results first. If interrupted before the checkpoint, retrying replaces the same keys.
        write_human(self.path, list(self.rows.values()))
        self.completed[batch.decision_no] = {'fingerprint': batch.fingerprint, 'keys': [row['key'] for row in rows]}
        verify_codex._write(self.checkpoint, json.dumps(self.completed, ensure_ascii=False))


def pending_batches(batches: list[Batch], final_path: Path) -> list[Batch]:
    return _Progress(final_path).pending(batches)


def _context(decision: Decision, cells: list[QueueItem]) -> str:
    text = decision.text
    fields = {cell.field for cell in cells}
    sec = split_sections(text)
    parts = []
    if fields & PERIOD:
        parts.extend(gold_llm.period_paragraphs(text, sec).split('\n[…]\n'))
    if fields & LAW:
        parts.extend((sec.illegality, sec.conclusion))
    if fields - LAW - PERIOD:
        parts.append(sec.penalty or sec.disposition)
    if 'final_amount_krw' in fields:
        parts.append(sec.order)
    spans = []
    for part in parts:
        if part.strip() and (start := text.find(part)) >= 0:
            spans.append((start, start + len(part)))
    if not spans and not any((sec.order, sec.basic_facts, sec.found_facts, sec.illegality, sec.disposition, sec.conclusion)):
        return text                         # unsectioned working copy

    names = _respondent_names(list(dict.fromkeys(c.respondent for c in cells if c.respondent)),
                              squash(text), list_aliases=True)
    sections = ((fields & PERIOD, PERIOD_TABLE, gold_llm.PERIOD_WORDS),
                (fields & LAW, LAW_TABLE, re.compile(r'적용|개정되기전|법제\d+조')),
                (fields - LAW - PERIOD, PENALTY_TABLE, PENALTY_TABLE))
    relevant = [(caption, cue, [n for c in cells if c.field in group for n in names.get(c.respondent, [])])
                for group, caption, cue in sections if group]
    # Select whole related tables, including column headings and rows split over page breaks.
    starts = [m.start() for m in TABLE.finditer(text)]
    for a, b in zip(starts, [*starts[1:], len(text)]):
        stop = TABLE_END.search(text, a, b)
        end = stop.start() if stop else b
        first_lines = text[a:min(end, a + 1200)].splitlines()[:10]
        header = squash(''.join(first_lines))
        if not TABLE_PROSE.search(squash(first_lines[0])) and any(caption.search(header) for caption, _, _ in relevant):
            spans.append((a, end))
    # Capture role-relevant passages that name a target respondent, including wrapped lines.
    lines, offsets = text.splitlines(keepends=True), [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    for i in range(len(lines)):
        a, b = max(0, i - 2), min(len(lines), i + 5)
        excerpt = squash(text[offsets[a]:offsets[b]])
        if any(cue.search(excerpt) and _mentions(''.join(lines[i:i + 2]), own) for _, cue, own in relevant):
            spans.append((offsets[a], offsets[b]))

    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return GAP.join(text[a:b].strip('\n') for a, b in merged)


def _field_label(field: str) -> str:
    label = f'{field} ({FIELD_LABELS[field]})'
    if field in CHOICES:
        label += ' / ' + ', '.join(CHOICES[field])
    return label


def _field_list(cells: list[QueueItem], *, include_key: bool = False) -> str:
    lines = []
    for i, cell in enumerate(cells, 1):
        line = f'{i}\t{cell.respondent or "(결정 전체)"}\t{_field_label(cell.field)}'
        lines.append(f'{line}\t{cell.key}' if include_key else line)
    return '\n'.join(lines)


def _codex_excerpt(source: str) -> str:
    limit = verify_codex.MAX_BATCH_CHARS
    if len(source) <= limit:
        return source
    # Keep the beginning and end of an oversized excerpt, with all of the decision's fields together.
    head = (limit - len(GAP)) // 2
    tail = limit - len(GAP) - head
    return source[:head] + GAP + source[-tail:]


def plan(cells: list[QueueItem], decisions: dict[str, Decision]) -> list[Batch]:
    grouped = defaultdict(dict)
    for cell in cells:
        grouped[cell.decision_no][cell.key] = cell
    template = (PROMPTS / 'overflow_llm_v1.md').read_text(encoding='utf-8')
    batches = []
    for no, group in sorted(grouped.items()):
        selected = list(group.values())
        if no not in decisions:
            raise ValueError(f'작업 사본에 {no} 의결이 없습니다.')
        source = _context(decisions[no], selected)
        fill = {'NO': no, 'FIELDS': _field_list(selected), 'SOURCE': source}
        llm_prompt = re.sub(r'\{\{([A-Z]+)\}\}', lambda m: fill[m[1]], template)
        codex_source = _codex_excerpt(source)
        fingerprint = verify_codex._sha(json.dumps(
            [VERSION, decisions[no].text, llm_prompt, codex_source, [(c.key, c.candidates) for c in selected]],
            ensure_ascii=False))
        batches.append(Batch(no, selected, llm_prompt, codex_source, fingerprint))
    return batches


def make_codex_batches(batches: list[Batch]) -> list[list[Batch]]:
    by_no = {b.decision_no: b for b in batches}
    groups = verify_codex.pack_decisions({no: len(b.codex_source) for no, b in by_no.items()},
                                         max_chars=verify_codex.MAX_BATCH_CHARS)
    return [[by_no[no] for no in group] for group in groups]


def _codex_prompt(batches: list[Batch]) -> str:
    template = (PROMPTS / 'overflow_codex_v2.md').read_text(encoding='utf-8')
    blocks = [f'## {b.decision_no}\n\n### 읽을 칸\n\n{_field_list(b.cells, include_key=True)}'
              f'\n\n### 원문 발췌\n\n{b.codex_source}' for b in batches]
    return template.replace('{{DECISIONS}}', '\n\n'.join(blocks))


def estimate(batches: list[Batch]) -> dict:
    cells = sum(len(b.cells) for b in batches)
    llm_chars = sum(len(b.llm_prompt) for b in batches)
    codex_batches = make_codex_batches(batches)
    codex_chars = sum(len(_codex_prompt(group)) for group in codex_batches)
    # Approximation only. Budget output for a quote plus a value per cell and reasoning per request.
    usage = {'input_tokens': math.ceil(llm_chars / 2), 'output_tokens': 160 * cells + 800 * len(batches)}
    return {'cells': cells, 'decisions': len(batches), 'llm_chars': llm_chars, 'codex_chars': codex_chars,
            'codex_calls': len(codex_batches),
            'codex_minutes': math.ceil(len(codex_batches) / verify_codex.MAX_WORKERS) * CODEX_MINUTES_PER_BATCH,
            **usage, 'usd': gold_llm.usd(usage, MODEL)}


def load_targets(overflow_path: Path, working_path: Path, final_path: Path) -> tuple[list[QueueItem], dict[str, Decision]]:
    auto = load_rows(final_path, FinalField)
    corrected, stats = apply_corrections(auto, load_corrections(corrections_dir(final_path)))
    reps = representatives(documents_for(final_path))
    blocked = {representative_key(key, reps) for key in stats['correction_unknown_keys']}
    blocked.update(representative_key(f.key, reps) for f in corrected)
    cells = [c for c in load_rows(overflow_path, QueueItem) if representative_key(c.key, reps) not in blocked]
    nos = {c.decision_no for c in cells}
    return cells, {d.decision_no: d for d in load_working_copy(working_path, nos)} if nos else {}


def _answer_rows(raw: str) -> tuple[list[dict], int]:
    lines = '\n'.join(ln for ln in raw.splitlines() if not ln.strip().startswith('```'))
    return verify_codex.read_jsonl(lines)


def _parse_reading(cell: QueueItem, row: dict) -> Reading:
    if 'value' not in row:
        raise ValueError('응답에 값이 없습니다.')
    field = cell.field
    raw_value, quote = row['value'], row.get('quote')
    if (isinstance(raw_value, float) and (not math.isfinite(raw_value)
                                         or field in AMOUNT_FIELDS and not raw_value.is_integer())):
        raise ValueError('응답 값 형식 불일치')
    try:
        value = parse_value(field, raw_value, respondent=cell.respondent)
    except (ValueError, OverflowError):
        raise ValueError('응답 값 형식 불일치') from None
    if (raw_value is not None and value is None) or (value is not None and not isinstance(quote, str)):
        raise ValueError('응답 값 또는 인용 형식 불일치')
    return Reading(value, quote if isinstance(quote, str) else '')


class Readings(dict):
    """Readings by cell number (1-based); `bad` counts cells nulled for a missing, duplicate or malformed row."""
    bad = 0


def parse_readings(raw: str, cells: list[QueueItem]) -> Readings:
    # Prose, blank lines and code fences are ignored. A problem with one cell nulls only that cell.
    rows, _ = _answer_rows(raw)
    by_id = {}
    for row in rows:
        i = row.get('id')
        if type(i) is int and 1 <= i <= len(cells):
            by_id.setdefault(i, []).append(row)
    readings, good = Readings(), 0
    for i, cell in enumerate(cells, 1):
        reading = Reading(None, '')
        if len(by_id.get(i, [])) == 1:
            try:
                reading = _parse_reading(cell, by_id[i][0])
                good += 1
            except ValueError:
                readings.bad += 1
        else:
            readings.bad += 1
        readings[i] = reading
    if not good:
        raise ValueError('응답에 쓸 수 있는 JSON 행이 없습니다.')
    return readings


def parse_codex_readings(raw: str, batches: list[Batch]) -> dict[tuple[str, str], Reading]:
    expected = {(b.decision_no, cell.key): cell for b in batches for cell in b.cells}
    rows, _ = _answer_rows(raw)
    readings, seen = {}, set()
    for row in rows:
        no, key = row.get('decision_no'), row.get('key')
        if not isinstance(no, str) or not isinstance(key, str) or (no, key) not in expected:
            continue
        target = (no, key)
        if target in seen:
            readings.pop(target, None)
            continue
        seen.add(target)
        try:
            readings[target] = _parse_reading(expected[target], row)
        except ValueError:
            continue
    return readings


def decide(cell: QueueItem, llm: Reading, codex: Reading, sources: _Sources) -> tuple[dict | None, str]:
    field = cell.field
    if llm.value is None or codex.value is None:
        return None, 'null'
    if not same_value(field, llm.value, codex.value, respondent=cell.respondent):
        return None, 'disagree'
    if not any(same_value(field, llm.value, value, respondent=cell.respondent) for value in cell.candidates):
        return None, 'outside_candidates'
    for reader in (llm, codex):
        if not sources.supports(cell.decision_no, cell.respondent, field, reader.value, reader.quote):
            return None, 'unsupported'
    reason = 'both_readers_agree_with_candidate_and_source'
    value = normalize_period_basis(field, codex.value, llm.quote, codex.quote)
    return {'key': cell.key, 'value': value, 'llm_quote': llm.quote, 'codex_quote': codex.quote,
            'reason': reason}, reason


def _read_llm(batch: Batch) -> dict[int, Reading]:
    if len(batch.llm_prompt) > gold_llm.MAX_PROMPT_CHARS:
        raise RuntimeError(f'{batch.decision_no} LLM 발췌가 {gold_llm.MAX_PROMPT_CHARS:,}자를 넘습니다.')
    try:
        llm = gold_llm.run_claude(batch.llm_prompt, MODEL, backend='api', allow_fallback=False)
        try:
            return parse_readings(llm, batch.cells)
        except ValueError:
            gold_llm.discard_cached(batch.llm_prompt, MODEL, backend='api', allow_fallback=False)
            raise
    except (OSError, ValueError, gold_llm.LLMError) as e:
        raise RuntimeError(f'{batch.decision_no} LLM 응답 실패 ({type(e).__name__})') from None


def _read_codex(batches: list[Batch], work: Path) -> dict[tuple[str, str], Reading]:
    prompt = _codex_prompt(batches)
    path = work / f'batch_{verify_codex._sha(prompt)[:16]}.md'
    try:
        verify_codex._write(path, prompt)
        raw, _ = verify_codex.ask_codex(path, path.with_suffix('.log.txt'), version=VERSION)
        readings = parse_codex_readings(raw, batches)
        if not readings:
            for cached in verify_codex.cache_files(prompt):
                cached.unlink(missing_ok=True)
            raise ValueError('대상 칸의 답이 없습니다.')
        return readings
    except (OSError, ValueError, verify_codex.CodexError) as e:
        nos = ', '.join(b.decision_no for b in batches)
        raise RuntimeError(f'{nos} codex 응답 실패 ({type(e).__name__})') from None


def _read_group(batches, llm_futures, work):
    llm, errors = {}, {}
    for batch in batches:
        no = batch.decision_no
        try:
            llm[no] = llm_futures[no].result()
        except RuntimeError as e:
            errors[no] = str(e)
    ready = [b for b in batches if b.decision_no in llm]
    try:
        return llm, _read_codex(ready, work) if ready else {}, errors, None
    except RuntimeError as e:
        return llm, {}, errors, str(e)


def run(batches: list[Batch], decisions: dict[str, Decision], final_path: Path, work: Path, *,
        on_done=None, on_error=None) -> Counter:
    if not batches:
        return Counter()
    folder = corrections_dir(final_path)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.overflow.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('넘침 재확인이 이미 실행 중입니다.') from None
        return _run(batches, decisions, final_path, work, on_done, on_error)


def _run(batches, decisions, final_path, work, on_done, on_error) -> Counter:
    progress = _Progress(final_path)
    todo = progress.pending(batches)
    counts = Counter(skipped_decisions=len(batches) - len(todo))
    if not todo:
        return counts
    if not os.environ.get('KAB_ANTHROPIC_API_KEY'):
        raise RuntimeError('KAB_ANTHROPIC_API_KEY 환경변수가 필요합니다.')
    sources = _Sources({no: d.text for no, d in decisions.items()})
    for cell in load_rows(final_path, FinalField) + [c for b in batches for c in b.cells]:
        if cell.decision_no in decisions and len(name := name_key(cell.respondent)) >= 2:
            sources.names.setdefault(cell.decision_no, set()).add(name)
    work.mkdir(parents=True, exist_ok=True)
    with (ThreadPoolExecutor(max_workers=LLM_WORKERS) as llm_pool,
          ThreadPoolExecutor(max_workers=verify_codex.MAX_WORKERS) as codex_pool):
        llm_futures = {b.decision_no: llm_pool.submit(_read_llm, b) for b in todo}
        futures = {codex_pool.submit(_read_group, group, llm_futures, work): group
                   for group in make_codex_batches(todo)}
        for future in as_completed(futures):
            llm, codex, errors, codex_error = future.result()
            if errors or codex_error:
                counts['failed_batches'] += 1
                if on_error:
                    for error in errors.values():
                        on_error(error)
                    if codex_error:
                        on_error(codex_error)
            for batch in futures[future]:
                no = batch.decision_no
                if no in errors or codex_error:
                    counts.update(failed_decisions=1, failed_cells=len(batch.cells))
                    continue
                rows = []
                for i, cell in enumerate(batch.cells, 1):
                    reading = codex.get((no, cell.key), Reading(None, ''))
                    row, reason = decide(cell, llm[no][i], reading, sources)
                    counts[reason if row is None else 'resolved'] += 1
                    if row is not None:
                        rows.append(row)
                progress.save(batch, rows)
                counts.update(completed_decisions=1, completed_cells=len(batch.cells),
                              llm_bad_cells=getattr(llm[no], 'bad', 0))
                if on_done:
                    on_done(no, len(batch.cells))
    return counts
