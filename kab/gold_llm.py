"""LLM pass over the gold fields: prompt, model call (cached), answer parsing, quote check.

The model reads the 주문, the 과징금 part of 처분, the 결론 and the violation-period paragraphs of the
facts/legal-analysis part, and answers in the GoldRecord shape with a source quote for every field
(prompts/extract_v1.md). Quotes are verified against the full decision text; a field whose quote is
not in the source is turned into None (unknown beats guessed). The records keep the evidence
keys (``law_regime``, ``rounding_unit_krw``, ``respondents[i].<field>``) so rule and LLM records
compare key by key.

Backends (``KAB_LLM_BACKEND``): ``cli`` (default) runs ``claude -p``; ``api`` posts to the Messages
API with urllib and reads its key only from ``KAB_ANTHROPIC_API_KEY``. Every answer is cached under
``data/cache/claude/<sha256(model id + "\\n" + prompt)>.json`` with its token usage.
"""
import copy
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable

from . import paths
from .codebook import END_BASIS, START_BASIS, classify_reason
from .corpus import Decision
from .evidence import quote_in_squashed
from .gold_rules import ART, RESP_FIELDS, footnote_spans, parse_date, parse_krw
from .schema import Adj, GoldRecord, RespondentGold
from .sections import Sections, split_sections, squash

PROMPT_FILE = Path(__file__).parent / 'prompts' / 'extract_v1.md'
PROMPT_VERSION = 'extract_v1'
CACHE_DIR = paths.DATA / 'cache' / 'claude'
MAX_PROMPT_CHARS = 600_000          # longer prompts are reported, never truncated
WORKERS = 3
RETRIES = 3                         # retries after the first attempt
RETRY_WAIT_S = 20                   # x attempt number

MODEL_IDS = {'sonnet': 'claude-sonnet-5-5', 'opus': 'claude-opus-5-5', 'haiku': 'claude-haiku-5-5'}
PRICE_PER_MTOK = {'claude-sonnet-5-5': (2.0, 10.0), 'claude-opus-5-5': (4.0, 20.0),
                  'claude-haiku-5-5': (0.10, 0.50)}        # (input, output) USD per million tokens
API_URL = 'https://api.anthropic.com/v1/messages'
API_VERSION = '2026-10-21'
API_BETA = 'server-side-fallback-2026-07-01'
MAX_TOKENS = 32000
TIMEOUT_S = 900

LLM_FIELDS = ('name', 'final_amount_krw', 'articles', 'start', 'start_basis', 'end', 'end_basis', 'gravity',
              'base_rate_pct', 'base_fixed_krw', 'adj1', 'adj2', 'final_adj', 'related_sales_krw')
assert set(LLM_FIELDS) == set(RESP_FIELDS) | {'start_basis', 'end_basis'}
ADJ_FIELDS = ('adj1', 'adj2', 'final_adj')
GRAVITIES = ('매우중대', '중대', '중대성약함')
REGIMES = ('old19', 'new40')


class LLMError(RuntimeError):
    """A model call that gave no usable answer (also refusals and answers cut at max_tokens)."""

    def __init__(self, msg: str, usage: dict | None = None):
        super().__init__(msg)
        self.usage = usage or {}


# ---------------------------------------------------------------- prompt

# words that decide a period (on whitespace-free text); '위반기간 동안' only narrates
PERIOD_WORDS = re.compile(r'위반기간(?!동안|중|도중)|위반행위의?기간|공동행위의?기간|개시일|종료일|종기'
                          r'|시기(?:로|는|및|와)|가담기간|참여기간|참가기간')
LETTER = '[가나다라마바사아자차카타파하]'          # heading letters (not every syllable: '답)' is no heading)
PAGE_LINE = re.compile(r'^[ \t]*(?:=== p\.\d+ ===|-[ \t]*\d+[ \t]*-)[ \t]*$')
HEADING = re.compile(rf'^[ \t]*(?:\d{{1,2}}\.|{LETTER}\.|\d{{1,2}}\)|{LETTER}\)|\(\d{{1,2}}\)|\({LETTER}\))[ \t]*(?=\S)(?!\d{{1,2}}\.)')   # '5. 22.' is a date
BLOCK_START = re.compile(r'^[ \t]*(?:\d{1,3}[ \t]+(?=[^\d\s])|<\s*표)')   # numbered paragraph, table caption
SENTENCE = re.compile(r'다\.|다$')
DATE_SQ = re.compile(r'(?:\d{4}|\d{2})\.\d{1,2}\.\d{1,2}\.')
RUN_CHARS = 60_000                   # one run stops here (a missed stop must not eat the text)


def _facts_range(text: str, sec: Sections) -> tuple[int, int]:
    """Offsets of the facts + legal-analysis part (Sections.found_facts and .illegality together)."""
    if sec.basic_facts:
        lo = text.find(sec.basic_facts) + len(sec.basic_facts)
    elif sec.order:
        lo = text.find(sec.order) + len(sec.order)
    else:
        lo = 0
    end_part = sec.disposition or sec.conclusion
    hi = text.find(end_part, lo) if end_part else len(text)
    return lo, (len(text) if hi < 0 else hi)


def _blocks(text: str, lo: int, hi: int) -> list[tuple[int, int]]:
    """(start, end) of each paragraph, heading, table caption or row, and page line."""
    starts, off = [], lo
    for line in text[lo:hi].splitlines(keepends=True):
        body = line.rstrip('\n')
        if not starts or HEADING.match(body) or BLOCK_START.match(body) or PAGE_LINE.match(body):
            starts.append(off)
        off += len(line)
    return [(a, starts[k + 1] if k + 1 < len(starts) else hi) for k, a in enumerate(starts)]


def period_paragraphs(text: str, sec: Sections) -> str:
    """Paragraphs of the facts / legal analysis about the violation period (시기·종기·위반기간).
    A paragraph or heading with a period word starts a run; the run goes on over table rows, notes
    and up to two dated sentences, and stops at another heading or an undated sentence."""
    lo, hi = _facts_range(text, sec)
    if hi <= lo:
        return ''
    notes = [s for s in footnote_spans(text) if s[1] > lo and s[0] < hi]
    blocks = _blocks(text, lo, hi)
    kinds = []
    for a, b in blocks:
        t = text[a:b]
        s, first = squash(t), t.split('\n', 1)[0]
        head = bool(HEADING.match(first)) and len(squash(first)) <= 40 and not SENTENCE.search(first)
        if any(x <= a < y for x, y in notes) or PAGE_LINE.match(t.strip()):
            kinds.append('skip')
        elif PERIOD_WORDS.search(s) or head and '시기' in first:
            kinds.append('seed')
        elif head:
            kinds.append('head')
        elif SENTENCE.search(t):
            kinds.append('dated' if DATE_SQ.search(s) else 'prose')
        else:
            kinds.append('row')
    runs, i = [], 0
    while i < len(blocks):
        if kinds[i] != 'seed':
            i += 1
            continue
        a, j, dated = blocks[i][0], i + 1, 0
        while j < len(blocks) and blocks[j][1] - a <= RUN_CHARS:
            if kinds[j] == 'seed':
                dated = 0
            elif kinds[j] in ('head', 'prose') or kinds[j] == 'dated' and dated == 2:
                break
            elif kinds[j] == 'dated':
                dated += 1
            j += 1
        while j - 1 > i and kinds[j - 1] == 'skip':
            j -= 1
        if runs and runs[-1][1] == a:                        # touching runs: no gap to mark
            runs[-1] = (runs[-1][0], blocks[j - 1][1])
        else:
            runs.append((a, blocks[j - 1][1]))
        i = j
    return '\n[…]\n'.join(text[a:b].strip('\n') for a, b in runs)


# '1) 주식회사 가나 : 8,000,000원' in the 주문: counts respondents to check an answer is complete
FINE_LINE = re.compile(r'^[ \t]*\d{1,2}\)[ \t]*(\S[^\n]*?)[ \t]*[:：]?[ \t]*(?:총[ \t]*|금[ \t]*)?\d[\d,]*[ \t]*원[ \t]*$',
                       re.M)


def order_fine_count(order: str) -> int:
    """Distinct names on one-line amount items of the 주문 (a lower bound: wrapped or grouped items
    are not counted)."""
    return len({squash(m.group(1)) for m in FINE_LINE.finditer(order)})


def build_prompt(dec: Decision, sec: Sections) -> str:
    n = order_fine_count(sec.order)
    fill = {
        'DECISION_NO': dec.decision_no, 'DATE': dec.date,
        'N_RESP': (f' 이 의결의 주문 과징금액 목록에는 피심인 {n}명의 이름과 금액이 적혀 있으므로, '
                   f'`respondents`에는 적어도 {n}명이 들어가야 한다.') if n else '',
        'START_BASIS': ', '.join(START_BASIS), 'END_BASIS': ', '.join(END_BASIS),
        'ORDER': sec.order.strip() or '(주문 절을 찾지 못함)',
        'PENALTY': (sec.penalty or sec.disposition).strip() or '(과징금 부분을 찾지 못함)',
        'CONCLUSION': sec.conclusion.strip() or '(결론 절을 찾지 못함)',
        'PERIODS': period_paragraphs(dec.text, sec) or '(해당 문단 없음)',
    }
    return re.sub(r'\{\{([A-Z_]+)\}\}', lambda m: fill[m.group(1)], PROMPT_FILE.read_text(encoding='utf-8'))


# ---------------------------------------------------------------- model call (cached)

def model_id(model: str) -> str:
    return MODEL_IDS.get(model, model)


def _cache_file(prompt: str, mid: str) -> Path:
    return CACHE_DIR / f"{hashlib.sha256((mid + chr(10) + prompt).encode('utf-8')).hexdigest()}.json"


def _write_json(fp: Path, obj: dict):
    fp.parent.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_name(f'{fp.name}.tmp{os.getpid()}')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(tmp, fp)


def _aside(fp: Path, tag: str) -> Path:
    """Next free '<sha>.<tag>-N.json' next to a cache entry (kept so the cost sum sees every call)."""
    n = 1
    while (p := fp.with_name(f'{fp.stem}.{tag}-{n}.json')).exists():
        n += 1
    return p


def _call_cli(prompt: str, mid: str) -> tuple[str, dict, str]:
    try:
        proc = subprocess.run(['claude', '-p', '--output-format', 'json', '--model', mid], input=prompt,
                              capture_output=True, text=True, timeout=TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise LLMError(f'claude CLI failed: {type(e).__name__}') from None
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise LLMError(f'claude CLI exit {proc.returncode}, no JSON: {proc.stderr[-300:]}') from None
    if proc.returncode != 0 or out.get('is_error'):
        raise LLMError(f"claude CLI error: {str(out.get('result'))[:300]}", out.get('usage'))
    return out.get('result') or '', out.get('usage') or {}, mid


def _call_api(prompt: str, mid: str, *, allow_fallback: bool = True) -> tuple[str, dict, str]:
    key = os.environ.get('KAB_ANTHROPIC_API_KEY')
    if not key:
        raise LLMError('KAB_ANTHROPIC_API_KEY is not set (the api backend reads only this variable)')
    body = {'model': mid, 'max_tokens': MAX_TOKENS, 'output_config': {'effort': 'medium'},
            'messages': [{'role': 'user', 'content': prompt}]}
    headers = {'x-api-key': key, 'anthropic-version': API_VERSION, 'content-type': 'application/json'}
    if allow_fallback:
        body['fallbacks'] = 'default'
        headers['anthropic-beta'] = API_BETA
    req = urllib.request.Request(API_URL, data=json.dumps(body, ensure_ascii=False).encode('utf-8'), method='POST',
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            out = json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        raise LLMError(f'API HTTP {e.code}') from None
    except (OSError, ValueError) as e:
        raise LLMError(f'API call failed: {type(e).__name__}') from None
    if not isinstance(out, dict):
        raise LLMError('API response must be a JSON object')
    usage = out.get('usage')
    usage = {k: v for k, v in usage.items() if type(v) is int and key not in k} if isinstance(usage, dict) else {}
    stop = out.get('stop_reason')
    if stop in ('refusal', 'max_tokens'):
        raise LLMError(f'API stop_reason={stop}', usage)
    content = out.get('content') or []
    if not isinstance(content, list) or not all(isinstance(b, dict) for b in content):
        raise LLMError('API response content is unreadable', usage)
    text = ''.join(str(b.get('text') or '') for b in content if b.get('type') == 'text')
    served = out.get('model') or mid
    if not allow_fallback and served != mid:
        raise LLMError('API returned a different model', usage)
    return text.replace(key, '[redacted]'), usage, str(served).replace(key, '[redacted]')


def _call_cache_file(prompt: str, mid: str, backend: str | None, allow_fallback: bool) -> Path:
    if backend or not allow_fallback:
        prompt = f'{backend}|fallback={allow_fallback}\n{prompt}'
    return _cache_file(prompt, mid)


def run_claude(prompt: str, model: str = 'sonnet', *, backend: str | None = None,
               allow_fallback: bool = True) -> str:
    """The model's answer text; a cached answer for the same model and prompt makes no call."""
    mid = model_id(model)
    fp = _call_cache_file(prompt, mid, backend, allow_fallback)
    if fp.exists():
        return json.loads(fp.read_text(encoding='utf-8'))['text']
    backend = backend or os.environ.get('KAB_LLM_BACKEND', 'cli')
    call = {'cli': _call_cli, 'api': _call_api}.get(backend)
    if call is None:
        raise LLMError(f'unknown KAB_LLM_BACKEND {backend!r} (cli | api)')
    if not allow_fallback and backend != 'api':
        raise LLMError('disabling model fallback requires the API backend')
    meta = {'model': mid, 'backend': backend, 'prompt_chars': len(prompt),
            'created': datetime.now().isoformat(timespec='seconds')}
    try:
        text, usage, served = call(prompt, mid) if allow_fallback else _call_api(prompt, mid, allow_fallback=False)
    except LLMError as e:
        if e.usage:
            _write_json(_aside(fp, 'failed'), {**meta, 'error': str(e), 'usage': e.usage})
        raise
    _write_json(fp, {**meta, 'served_model': served, 'text': text, 'usage': usage})
    return text


def discard_cached(prompt: str, model: str = 'sonnet', *, backend: str | None = None,
                   allow_fallback: bool = True):
    """Move a cached answer aside (a bad answer must not come back on the retry)."""
    fp = _call_cache_file(prompt, model_id(model), backend, allow_fallback)
    if fp.exists():
        os.replace(fp, _aside(fp, 'rejected'))


def call_usage(prompt: str, model: str = 'sonnet') -> dict:
    """Tokens of every call made for this prompt (the answer kept plus rejected and failed ones)."""
    fp = _cache_file(prompt, model_id(model))
    tot = {'input_tokens': 0, 'output_tokens': 0, 'calls': 0}
    for p in fp.parent.glob(f'{fp.stem}*.json') if fp.parent.is_dir() else []:
        u = json.loads(p.read_text(encoding='utf-8')).get('usage') or {}
        tot['input_tokens'] += (u.get('input_tokens') or 0) + (u.get('cache_creation_input_tokens') or 0) \
            + (u.get('cache_read_input_tokens') or 0)
        tot['output_tokens'] += u.get('output_tokens') or 0
        tot['calls'] += 1
    return tot


def usd(usage: dict, model: str = 'sonnet') -> float:
    pin, pout = PRICE_PER_MTOK.get(model_id(model), (0.0, 0.0))
    return (usage.get('input_tokens', 0) * pin + usage.get('output_tokens', 0) * pout) / 1e6


# ---------------------------------------------------------------- answer -> GoldRecord

def _load_json(raw: str) -> dict:
    s = raw.strip()
    m = re.search(r'```(?:json)?\s*(.*?)```', s, re.S)
    if m:
        s = m.group(1)
    a, b = s.find('{'), s.rfind('}')
    if a < 0 or b < a:
        raise ValueError('no JSON object in the LLM answer')
    try:
        d = json.loads(s[a:b + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f'bad JSON in the LLM answer: {e}') from None
    if not isinstance(d, dict):
        raise ValueError('the LLM answer is not a JSON object')
    return d


def _int(v) -> int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    if isinstance(v, str):
        t = v.strip().replace(',', '')
        if re.fullmatch(r'\d+(?:\.0+)?', t):
            return int(float(t))
        return parse_krw(v) if v.strip().endswith('원') else None
    return None


def _float(v) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        t = squash(v).rstrip('%')
        m = re.fullmatch(r'(?:100분의)?(\d+(?:\.\d+)?)', t)
        return float(m.group(1)) if m else None
    return None


def _date(v) -> str | None:
    if not isinstance(v, str):
        return None
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', v.strip()):
        try:
            return date.fromisoformat(v.strip()).isoformat()
        except ValueError:
            return None
    return parse_date(v)


def _articles(v) -> list[str] | None:
    if not isinstance(v, list):
        return None
    out = []
    for a in v:
        if not isinstance(a, str):
            return None
        if re.fullmatch(r'\d+-\d+(?:-\d+)?', a.strip()):
            out.append(a.strip())
            continue
        m = ART.search(squash(a))
        if not m:
            return None
        hos = re.findall(r'제(\d+)호', m.group(3))
        out += [f'{m.group(1)}-{m.group(2)}-{h}' for h in hos] or [f'{m.group(1)}-{m.group(2)}']
    return list(dict.fromkeys(out)) or None


def _adjs(v, quote, respondent: str) -> list[Adj] | None:
    """A whole stage is unknown (None) when any of its items is unreadable."""
    if not isinstance(v, list):
        return None
    out = []
    for a in v:
        if not isinstance(a, dict):
            return None
        text, pct = quote(a.get('reason_text')), _float(a.get('pct'))
        if not text or pct is None or a.get('direction') not in ('+', '-'):
            return None
        out.append(Adj(text, classify_reason(text, pct=pct, respondent=respondent), a['direction'], pct))
    return out


def parse_llm_json(raw: str, decision_no: str) -> GoldRecord:
    """The model's answer as a GoldRecord (extractor 'llm'). Quote ids are replaced by their text;
    values in the wrong form become None, and a None field gets no evidence key."""
    d = _load_json(raw)
    quotes = {k: v for k, v in (d.get('quotes') or {}).items() if isinstance(v, str)} \
        if isinstance(d.get('quotes'), dict) else {}

    def quote(v) -> str | None:
        if not isinstance(v, str) or not v.strip():
            return None
        return quotes.get(v.strip(), v)

    top_ev = d.get('evidence') if isinstance(d.get('evidence'), dict) else {}
    rows = d.get('respondents')
    if not isinstance(rows, list) or not rows:
        raise ValueError('the LLM answer has no respondents')
    evidence: dict[str, str] = {}
    resps = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or not isinstance(r.get('name'), str) or not r['name'].strip():
            raise ValueError(f'respondent {i} has no name')
        rg = RespondentGold(
            name=r['name'].strip(), articles=_articles(r.get('articles')),
            start=_date(r.get('start')), start_basis=r.get('start_basis') if r.get('start_basis') in START_BASIS else None,
            end=_date(r.get('end')), end_basis=r.get('end_basis') if r.get('end_basis') in END_BASIS else None,
            gravity=r.get('gravity') if r.get('gravity') in GRAVITIES else None,
            base_rate_pct=_float(r.get('base_rate_pct')), base_fixed_krw=_int(r.get('base_fixed_krw')),
            adj1=_adjs(r.get('adj1'), quote, r['name']), adj2=_adjs(r.get('adj2'), quote, r['name']),
            final_adj=_adjs(r.get('final_adj'), quote, r['name']),
            final_amount_krw=_int(r.get('final_amount_krw')), related_sales_krw=_int(r.get('related_sales_krw')))
        ev = r.get('evidence') if isinstance(r.get('evidence'), dict) else {}
        for f in LLM_FIELDS:
            val = getattr(rg, f)
            if val is None:
                continue
            key = f'respondents[{i}].{f}'
            q = quote(ev.get(f)) or quote(top_ev.get(key))
            if q is None and f in ADJ_FIELDS and val:
                q = val[0].reason_text                    # a stated adjustment quotes itself
            if q is None and f == 'name':
                q = val                                   # so does a name copied from the 주문
            if q:
                evidence[key] = q
        resps.append(rg)
    law_regime = d.get('law_regime') if d.get('law_regime') in REGIMES else None
    rounding = _int(d.get('rounding_unit_krw'))
    for key, val in (('law_regime', law_regime), ('rounding_unit_krw', rounding)):
        q = quote(top_ev.get(key))
        if val is not None and q:
            evidence[key] = q
    return GoldRecord(decision_no, law_regime, rounding, resps, evidence, 'llm')


def asserted_fields(rec: GoldRecord) -> list[str]:
    """Evidence keys of the fields that hold a value (an empty adjustment list counts)."""
    keys = [k for k in ('law_regime', 'rounding_unit_krw') if getattr(rec, k) is not None]
    return keys + [f'respondents[{i}].{f}' for i, r in enumerate(rec.respondents)
                   for f in LLM_FIELDS if getattr(r, f) is not None]


def drop_unquoted(rec: GoldRecord, text: str) -> tuple[GoldRecord, list[str]]:
    """Copy of `rec` where every field whose quote is missing or not in `text` is None (lists too:
    an unquoted [] is "unknown", not "none"); returns it with the dropped evidence keys."""
    rec = copy.deepcopy(rec)
    sq = squash(text)
    dropped = []

    def ok(q) -> bool:
        return quote_in_squashed(q, sq)

    for key in ('law_regime', 'rounding_unit_krw'):
        if getattr(rec, key) is not None and not ok(rec.evidence.get(key)):
            setattr(rec, key, None)
            rec.evidence.pop(key, None)
            dropped.append(key)
    for i, r in enumerate(rec.respondents):
        for f in LLM_FIELDS:
            key, val = f'respondents[{i}].{f}', getattr(r, f)
            if val is None:
                rec.evidence.pop(key, None)
                continue
            if not ok(rec.evidence.get(key)) or f in ADJ_FIELDS and not all(ok(a.reason_text) for a in val):
                setattr(r, f, None)
                rec.evidence.pop(key, None)
                dropped.append(key)
    return rec, dropped


# where a reason clause starts, searching back from a quote: after '…다.', after '…하고,' / '…하며,',
# or at a numbered paragraph / heading line
REASON_START = re.compile(rf'(?<=[가-힣]다\.)|(?<=[가-힣][고며나],)|\n(?=[ \t]*\d{{1,3}}[ \t]+\S)'
                          rf'|\n(?=[ \t]*(?:\d{{1,2}}\)|{LETTER}\)|\(\d{{1,2}}\)|\({LETTER}\)))')
REASON_LOOKBACK = 800


def widen_reasons(rec: GoldRecord, text: str) -> GoldRecord:
    """Copy of `rec` where each adjustment quote is widened, in the source, back to the start of its
    clause, sentence or paragraph and coded again: the model often quotes only the percentage part
    ("…100분의 20을 감경한다") and drops the reason. A quote found more than once in the text is
    ambiguous and left as it is."""
    rec = copy.deepcopy(rec)
    pos = [i for i, ch in enumerate(text) if not ch.isspace()]
    sq = ''.join(text[i] for i in pos)
    for i, r in enumerate(rec.respondents):
        for f in ADJ_FIELDS:
            for a in getattr(r, f) or []:
                q = squash(a.reason_text)
                if not q or sq.count(q) != 1:
                    continue
                k = sq.index(q)
                start, end = pos[k], pos[k + len(q) - 1] + 1
                lo = max(0, start - REASON_LOOKBACK)
                cut = [m.end() for m in REASON_START.finditer(text, lo, start)]
                wide = text[cut[-1] if cut else lo:end].strip()
                key = f'respondents[{i}].{f}'
                if rec.evidence.get(key) == a.reason_text:
                    rec.evidence[key] = wide
                a.reason_text, a.reason_code = wide, classify_reason(wide, pct=a.pct, respondent=r.name)
    return rec


# ---------------------------------------------------------------- many decisions

@dataclass
class RunResult:
    decision_no: str
    status: str = 'failed'                  # 'ok' | 'failed' | 'too_long'
    record: GoldRecord | None = None
    dropped: list[str] = field(default_factory=list)
    asserted: list[str] = field(default_factory=list)
    attempts: int = 0
    prompt_chars: int = 0
    error: str = ''
    warning: str = ''                       # kept answer that lists fewer respondents than the 주문
    usage: dict = field(default_factory=dict)


def extract_one(dec: Decision, model: str = 'sonnet', retries: int = RETRIES) -> RunResult:
    """One decision: call, parse, check quotes, widen reason fragments. A failed call is retried
    after a wait; an unreadable answer, or one listing fewer respondents than the 주문, is asked
    again (not taken from the cache). A short answer on the last attempt is kept with a warning."""
    sec = split_sections(dec.text)
    prompt = build_prompt(dec, sec)
    res = RunResult(dec.decision_no, prompt_chars=len(prompt))
    if len(prompt) > MAX_PROMPT_CHARS:
        res.status = 'too_long'
        return res
    expected = order_fine_count(sec.order)
    for attempt in range(1, retries + 2):
        res.attempts = attempt
        last = attempt > retries
        try:
            rec = parse_llm_json(run_claude(prompt, model), dec.decision_no)
        except ValueError as e:
            res.error = f'bad answer: {e}'
            discard_cached(prompt, model)
            continue
        except Exception as e:                   # call failed (network, refusal, cut-off, CLI error)
            res.error = f'{type(e).__name__}: {e}'
            if not last:
                time.sleep(RETRY_WAIT_S * attempt)
            continue
        short = f'answer lists {len(rec.respondents)} of {expected} respondents in the 주문'
        if len(rec.respondents) < expected and not last:
            res.error = short
            discard_cached(prompt, model)
            continue
        kept, res.dropped = drop_unquoted(rec, dec.text)
        res.record = widen_reasons(kept, dec.text)
        res.status, res.asserted, res.error = 'ok', asserted_fields(rec), ''
        res.warning = short if len(rec.respondents) < expected else ''
        break
    res.usage = call_usage(prompt, model)
    return res


def extract_many(decs: list[Decision], model: str = 'sonnet', workers: int = WORKERS, retries: int = RETRIES,
                 on_done: Callable[[RunResult], None] | None = None) -> list[RunResult]:
    def one(d: Decision) -> RunResult:
        r = extract_one(d, model, retries)
        if on_done:
            on_done(r)
        return r
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, decs))
