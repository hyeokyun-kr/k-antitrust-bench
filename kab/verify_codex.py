"""Blind second reading of the gold fields by a codex session (another vendor's model; see codex_home).

``make_batch`` packs whole decisions into prompts (``data/verify/batch_NNN.md``) holding the same
source parts the LLM extractor saw, plus a manifest (``batch_NNN.json``) that maps each check id to
its field and candidate values. Candidates carry no source label and are shuffled with a fixed seed.
The verifier answers in JSONL with the value it reads in the source and a verbatim quote, or null
when the text does not settle it. Code, not the verifier, turns that into a verdict (``judge``):
'correct' iff its value equals a candidate (``reconcile.same_value``), 'wrong' if it read another
value, 'unclear' if it gave none or an unreadable one.

``run_batch`` calls ``codex exec`` once per prompt, read-only, in a fresh empty folder outside the
repo (R21): the verifier needs only the prompt on stdin, and nothing labelled (``data/gold``,
``data/verify/statuses.jsonl``) is in reach. A run whose log shows a command or tool use is rejected
and nothing of it is kept. The raw answer is cached under ``data/cache/codex/<sha256(prompt)>.txt``,
so a rerun skips every batch already answered; the judged verdicts go to
``data/verify/out_NNN.jsonl`` with counts in ``out_NNN.meta.json``.
"""
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from . import paths
from .codebook import END_BASIS, START_BASIS
from .corpus import Decision
from .gold_llm import period_paragraphs
from .reconcile import ADJ_FIELDS, SEED, FieldStatus, canonical, parse_value, same_value
from .sections import split_sections

PROMPT_FILE = Path(__file__).parent / 'prompts' / 'verify_v1.md'
PROMPT_VERSION = 'verify_v1'
VERIFY_DIR = paths.DATA / 'verify'
CACHE_DIR = paths.DATA / 'cache' / 'codex'
MAX_BATCH_CHARS = 80_000            # section text per batch (R18a)
MAX_WORKERS = 2                     # codex sessions at once
TIMEOUT_S = 4 * 3600
VERDICTS = ('correct', 'wrong', 'unclear')
PART_TITLES = ('주문', '처분 — 과징금', '결론', '인정사실·위법성 판단 중 위반기간 문단')


class CodexError(RuntimeError):
    """A codex run that gave no usable answer."""


@dataclass
class Verdict:
    decision_no: str
    respondent: str
    field: str
    verdict: str                    # 'correct' | 'wrong' | 'unclear' (decided by code)
    value: Any                      # what the verifier read in the source (standard form), None if unclear
    quote: str

    @property
    def key(self) -> str:
        return f'{self.decision_no}|{self.respondent}|{self.field}'


# ---------------------------------------------------------------- prompt

def source_parts(dec: Decision) -> dict[str, str]:
    """The parts of the decision the LLM extractor saw (gold_llm.build_prompt), by title."""
    sec = split_sections(dec.text)
    return dict(zip(PART_TITLES, (
        sec.order.strip() or '(주문 절을 찾지 못함)',
        (sec.penalty or sec.disposition).strip() or '(과징금 부분을 찾지 못함)',
        sec.conclusion.strip() or '(결론 절을 찾지 못함)',
        period_paragraphs(dec.text, sec) or '(해당 문단 없음)')))


def _num(x: float) -> str:
    return f'{x:g}'


def _show(field: str, value) -> str:
    if field in ADJ_FIELDS:
        return '[' + ', '.join(f"{a['direction']}{_num(a['pct'])}% {a['reason_code']}" for a in value) + ']'
    return json.dumps(value, ensure_ascii=False)


def _candidates(s: FieldStatus) -> list:
    out, seen = [], set()
    for c in (s.rule_value, s.llm_value):
        k = canonical(s.field, c)
        if k is not None and k not in seen:
            seen.add(k)
            out.append(c)
    random.Random(f'{SEED}|verify|{s.key}').shuffle(out)
    return out


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _num_of(p: Path) -> str:
    return p.stem.rsplit('_', 1)[-1]


def _answer_files(folder: Path, num: str) -> list[Path]:
    return [folder / f'out_{num}.jsonl', folder / f'out_{num}.meta.json', folder / f'log_{num}.txt']


def pack_decisions(source_chars: dict[str, int], batch_size: int = 20,
                   max_chars: int = MAX_BATCH_CHARS) -> list[list[str]]:
    """Pack decisions in input order, keeping even an oversized decision in one batch."""
    batches, current, chars = [], [], 0
    for no, size in source_chars.items():
        if current and (len(current) >= batch_size or chars + size > max_chars):
            batches.append(current)
            current, chars = [], 0
        current.append(no)
        chars += size
    if current:
        batches.append(current)
    return batches


def make_batch(statuses: list[FieldStatus], sections_by_no: dict[str, dict[str, str]], batch_size: int = 20,
               out_dir: Path | None = None, max_chars: int = MAX_BATCH_CHARS) -> list[Path]:
    """Write the verifier prompts. `sections_by_no` maps decision_no -> {part title: text}
    (``source_parts``). Decisions are never split: whole decisions are packed, in the order they
    first appear in `statuses`, until `max_chars` of section text or `batch_size` decisions.
    'both_missing' fields are not checked. An answer left from a different prompt with the same
    number, and batches beyond the new count, are removed (the raw answers stay in the cache)."""
    out_dir = Path(out_dir) if out_dir else VERIFY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[FieldStatus]] = {}
    for s in statuses:
        if s.status != 'both_missing' and s.decision_no in sections_by_no:
            groups.setdefault(s.decision_no, []).append(s)
    source_chars = {no: sum(len(t) for t in sections_by_no[no].values()) for no in groups}
    batches = pack_decisions(source_chars, batch_size, max_chars)
    template = PROMPT_FILE.read_text(encoding='utf-8')
    written = []
    for k, nos in enumerate(batches, 1):
        items, blocks = [], []
        for no in nos:
            lines, who_now = [], None
            for s in groups[no]:
                if s.respondent != who_now:
                    who_now = s.respondent
                    lines.append(f"\n[{'의결 전체' if not who_now else '피심인: ' + who_now}]")
                cands = _candidates(s)
                cid = f'c{len(items) + 1}'
                items.append({'id': cid, 'decision_no': no, 'respondent': s.respondent, 'field': s.field,
                              'candidates': cands})
                lines.append(f"- {cid} {s.field} — 후보: {' / '.join(_show(s.field, c) for c in cands)}")
            body = '\n\n'.join(f'#### {t}\n\n{x}' for t, x in sections_by_no[no].items())
            blocks.append(f'## {no}\n\n### 발췌\n\n{body}\n\n### 확인할 칸\n' + '\n'.join(lines))
        fill = {'START_BASIS': ', '.join(START_BASIS), 'END_BASIS': ', '.join(END_BASIS),
                'N_CHECKS': str(len(items)), 'DECISIONS': '\n\n'.join(blocks)}
        prompt = re.sub(r'\{\{([A-Z_]+)\}\}', lambda m: fill[m.group(1)], template)
        md, man = out_dir / f'batch_{k:03d}.md', out_dir / f'batch_{k:03d}.json'
        sha = _sha(prompt)
        if man.exists() and json.loads(man.read_text(encoding='utf-8')).get('prompt_sha256') != sha:
            for p in _answer_files(out_dir, f'{k:03d}'):
                p.unlink(missing_ok=True)
        md.write_text(prompt, encoding='utf-8')
        man.write_text(json.dumps({'batch': k, 'prompt_version': PROMPT_VERSION, 'prompt_sha256': sha,
                                   'decisions': nos, 'section_chars': sum(source_chars[no] for no in nos),
                                   'items': items}, ensure_ascii=False, indent=1), encoding='utf-8')
        written.append(md)
    for p in out_dir.glob('batch_*.md'):
        if int(_num_of(p)) > len(batches):
            for q in [p, p.with_suffix('.json'), *_answer_files(out_dir, _num_of(p))]:
                q.unlink(missing_ok=True)
    return written


# ---------------------------------------------------------------- the verifier's answer

def read_jsonl(text: str) -> tuple[list[dict], int]:
    """JSON objects, one per line; returns them with the count of other non-blank lines."""
    rows, bad = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
        else:
            bad += 1
    return rows, bad


def judge(manifest: dict, raw: str) -> tuple[list[Verdict], dict]:
    """Verdicts for the checks of one batch, decided by code from the verifier's values. The first
    answer to an id counts; a label the verifier adds itself is ignored."""
    items = {i['id']: i for i in manifest['items']}
    rows, bad = read_jsonl(raw)
    got: dict[str, Verdict] = {}
    unknown = dup = unreadable = 0
    for row in rows:
        ids = row.get('ids', row.get('id'))
        ids = [ids] if isinstance(ids, str) else ids if isinstance(ids, list) else []
        for cid in ids:
            it = items.get(cid) if isinstance(cid, str) else None
            if it is None:
                unknown += 1
                continue
            if cid in got:
                dup += 1
                continue
            field = it['field']
            value = parse_value(field, row.get('value'), respondent=it['respondent'])
            if value is None and row.get('value') is not None:
                unreadable += 1
            quote = row.get('quote') if isinstance(row.get('quote'), str) else ''
            if not quote.strip() and value and field in ADJ_FIELDS:
                quote = value[0]['reason_text']           # a stated adjustment quotes itself
            if value is None:
                verdict = 'unclear'
            elif any(same_value(field, value, c, respondent=it['respondent']) for c in it['candidates']):
                verdict = 'correct'
            else:
                verdict = 'wrong'
            got[cid] = Verdict(it['decision_no'], it['respondent'], field, verdict, value, quote)
    verdicts = [got[i] for i in items if i in got]
    stats = {'json_rows': len(rows), 'bad_lines': bad, 'checks': len(items), 'answered': len(got),
             'missing_ids': [i for i in items if i not in got], 'unknown_ids': unknown, 'duplicate_ids': dup,
             'unreadable': unreadable, 'verdicts': dict(Counter(v.verdict for v in verdicts))}
    return verdicts, stats


def parse_verdicts(path: Path) -> list[Verdict]:
    """Verdict rows of an out_NNN.jsonl (lines that are not a verdict are skipped)."""
    rows, _ = read_jsonl(Path(path).read_text(encoding='utf-8'))
    out = []
    for r in rows:
        try:
            v = Verdict(r['decision_no'], r['respondent'], r['field'], r['verdict'], r.get('value'), r.get('quote') or '')
        except KeyError:
            continue
        if v.verdict in VERDICTS:
            out.append(v)
    return out


def checked_verdicts(manifest_path: Path, output_path: Path) -> tuple[set[str], list[Verdict]]:
    """Load a completed batch only if its prompt, metadata, and output keys agree."""
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    meta_path = output_path.with_suffix('.meta.json')
    prompt_path = manifest_path.with_suffix('.md')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    expected_hash = manifest['prompt_sha256']
    if expected_hash != meta['prompt_sha256'] or expected_hash != _sha(prompt_path.read_text(encoding='utf-8')):
        raise ValueError(f'{manifest_path.name}: verification prompt hash mismatch')
    decisions = set(manifest['decisions'])
    keys = {(r['decision_no'], r['respondent'], r['field']) for r in manifest['items']}
    verdicts = parse_verdicts(output_path)
    actual = [(v.decision_no, v.respondent, v.field) for v in verdicts]
    if (len(keys) != len(manifest['items']) or set(actual) - keys or len(set(actual)) != len(actual)
            or {k[0] for k in keys} - decisions):
        raise ValueError(f'{manifest_path.name}: unexpected or duplicate verification keys')
    return decisions, verdicts



# ---------------------------------------------------------------- running codex

def _write(fp: Path, text: str):
    tmp = fp.with_name(f'{fp.name}.tmp{os.getpid()}-{threading.get_ident()}')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, fp)


# a line of the codex log that starts a command, patch or tool block, or reports a command's end
COMMAND_LINE = re.compile(r'^(?:exec|apply_patch|file update:?|mcp(?: tool)?(?: .*)?|tool .*|web_search(?: .*)?)$'
                          r'|^ ?(?:succeeded|failed|exited -?\d+|declined)(?: in [\d.]+m?s)?:?$')


def commands_in_log(log: str, prompt: str) -> list[str]:
    """Lines of a codex log that show a command or tool use, looked for after the echoed prompt (the
    prompt itself may contain any text)."""
    p = prompt.strip()
    i = log.find(p) if p else -1
    tail = log[i + len(p):] if i >= 0 else log.split('\nuser\n', 1)[-1]
    return [line for line in tail.splitlines() if COMMAND_LINE.match(line)]


def codex_home() -> Path:
    """The codex configuration folder (the login of a codex subscription, never an API key): KAB_CODEX_HOME if set,
    else CODEX_HOME, else codex's standard ~/.codex."""
    return Path(os.environ.get('KAB_CODEX_HOME') or os.environ.get('CODEX_HOME') or Path.home() / '.codex')


def _call_codex(prompt: Path, log: Path, timeout: int) -> tuple[int, str]:
    """One codex run in a fresh empty folder outside the repo, read-only; (exit code, answer text)."""
    env = {k: v for k, v in os.environ.items()
           if k not in ('OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'KAB_ANTHROPIC_API_KEY')}
    env['CODEX_HOME'] = str(codex_home())          # a codex subscription's login, never an API key
    workdir = Path(tempfile.mkdtemp(prefix='kab-verify-'))
    try:
        if workdir.resolve().is_relative_to(paths.REPO.resolve()):
            raise CodexError(f'temporary folder {workdir} is inside the repo')
        answer = workdir / 'answer.txt'
        args = ['codex', 'exec', '--skip-git-repo-check', '-C', str(workdir), '-s', 'read-only',
                '-o', str(answer), '-']
        with open(prompt, encoding='utf-8') as fin, open(log, 'w', encoding='utf-8') as flog:
            proc = subprocess.run(args, stdin=fin, stdout=flog, stderr=subprocess.STDOUT, env=env, timeout=timeout)
        return proc.returncode, answer.read_text(encoding='utf-8') if answer.exists() else ''
    except (OSError, subprocess.TimeoutExpired) as e:
        raise CodexError(f'codex did not finish: {type(e).__name__}: {e}') from None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def cache_files(text: str) -> tuple[Path, Path]:
    """(raw answer, run meta) cache paths of a prompt, by its sha256."""
    sha = _sha(text)
    return CACHE_DIR / f'{sha}.txt', CACHE_DIR / f'{sha}.meta.json'


def ask_codex(prompt: Path, log: Path, timeout: int = TIMEOUT_S, version: str = PROMPT_VERSION) -> tuple[str, bool]:
    """Codex's answer to the prompt file `prompt` and whether it came from the cache. One isolated run
    (``_call_codex``: fresh empty folder outside the repo, read-only, prompt on stdin, R21); a run whose
    log shows a command or tool use, that fails, or whose answer has no JSON line is rejected and
    nothing of it is kept. Answers are cached by prompt hash, so the same prompt is never sent twice."""
    text = Path(prompt).read_text(encoding='utf-8')
    cached, cached_meta = cache_files(text)
    if cached.exists() and read_jsonl(cached.read_text(encoding='utf-8'))[0]:
        return cached.read_text(encoding='utf-8'), True
    t0 = time.time()
    code, answer = _call_codex(Path(prompt), Path(log), timeout)
    cmds = commands_in_log(Path(log).read_text(encoding='utf-8', errors='replace'), text)
    if cmds:
        raise CodexError(f'codex used a command or tool ({len(cmds)} log lines, first {cmds[0]!r}); '
                         f'the run is not kept (log {log})')
    n_rows = len(read_jsonl(answer)[0])
    if code != 0 or not n_rows:
        raise CodexError(f'codex exit {code}, JSON lines {n_rows} (log {log})')
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _write(cached, answer)
    _write(cached_meta, json.dumps({'prompt_version': version, 'wall_s': round(time.time() - t0, 1),
                                    'finished': datetime.now().isoformat(timespec='seconds'),
                                    'prompt_chars': len(text), 'sandbox': 'read-only, empty folder'},
                                   ensure_ascii=False))
    return answer, False


def run_batch(prompt: Path, timeout: int = TIMEOUT_S) -> Path:
    """Verify one batch; returns its out_NNN.jsonl. A prompt answered before is not sent again."""
    prompt = Path(prompt)
    text = prompt.read_text(encoding='utf-8')
    manifest = json.loads(prompt.with_suffix('.json').read_text(encoding='utf-8'))
    num, sha = _num_of(prompt), _sha(text)
    out, meta_fp, log = _answer_files(prompt.parent, num)
    cached, cached_meta = cache_files(text)
    answer, from_cache = ask_codex(prompt, log, timeout)
    verdicts, stats = judge(manifest, answer)
    _write(out, ''.join(json.dumps(asdict(v), ensure_ascii=False) + '\n' for v in verdicts))
    first = json.loads(cached_meta.read_text(encoding='utf-8')) if cached_meta.exists() else {}
    _write(meta_fp, json.dumps({'batch': manifest.get('batch'), 'prompt_sha256': sha, 'from_cache': from_cache,
                                'decisions': len(manifest['decisions']), 'section_chars': manifest.get('section_chars'),
                                'prompt_chars': len(text), 'codex_wall_s': first.get('wall_s'), **stats,
                                'raw': str(cached)}, ensure_ascii=False, indent=1))
    return out


def run_batches(prompts: list[Path], workers: int = MAX_WORKERS,
                on_done: Callable[[Path, Path | None, str | None], None] | None = None
                ) -> list[tuple[Path, Path | None, str | None]]:
    """Run batches, at most MAX_WORKERS at once; (prompt, out or None, error or None) per batch."""
    def one(p: Path):
        try:
            r = (p, run_batch(p), None)
        except CodexError as e:
            r = (p, None, str(e))
        if on_done:
            on_done(*r)
        return r
    with ThreadPoolExecutor(max_workers=max(1, min(workers, MAX_WORKERS))) as ex:
        return list(ex.map(one, prompts))
