"""Grader: scores a model's raw text answer to one benchmark item.

``parse_answer`` takes the first JSON object of the response (fenced or not, trailing text allowed) and
turns amount/rate strings ('3억 1,200만 원', '2%', '100분의 2') into numbers with the reconcile/gold_llm
value parsers. ``score`` compares it with ``Item.answer``:
- T1 correct = exact article set; parts exact / mapped (map_article on both sides, old 제19조 = new 제40조) /
  lossy (a 19-1-9 on either side: 정보교환 was added only to 40-1-9). Remedy and fine articles in the answer
  (SANCTION_ARTICLES: the articles a decision's 법령의 적용 sentence applies beside the violated one, by the gold's
  law) are left out of both comparisons unless the gold has them; an answer of only such articles is wrong, not a
  format error. score(..., ignore_sanctions=False) keeps them (the first, strict rule).
- T2 correct = start, end (YYYY-MM-DD) and both bases (exact codebook strings; a start basis listed in
  answer.start_basis_alt is correct too, and an end basis listed in answer.end_basis_alt, release
  label audit).
- T3 correct = gravity (exact codebook string) and base rate inside the gold grade's band of the applied
  고시 (item.meta.rate_band: low inclusive, high inclusive only when high_inclusive; a design
  choice). parts: gravity, base_rate_in_band, base_rate_exact (within 0.001, the reference score 'rate
  exactly right'). An item without rate_band (rate outside every grade, or no 고시 version) scores
  base_rate_in_band as base_rate_exact.
- T4 correct = all three adjustment lists equal as multisets of (code, direction, pct) (R19, R41); a list in
  answer['<step>_alt'] is correct too (one sentence giving two codebook reasons, data/rules/T4_복수정답.json
  and, for test decisions, the local T4_복수정답_시험.json).
- T5 correct = exact final; base / after_adj1 / after_adj2 accept +-1 원 (R41); log_dist = |log10 pred - log10 gold|.
A missing required key is not a parse failure: its parts are False and ``parts['missing:<key>']`` is True.
"""
import json
import math
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from .codebook import is_lossy_mapping, map_article
from .gold_llm import _date, _float
from .numbers import parse_currency
from .items import ITEMS_DIR, TASKS, Item
from .sections import squash

RATE_TOL = 0.001
STEP_TOL_KRW = 1
T5_STEPS = ('base', 'after_adj1', 'after_adj2')
T4_STEPS = ('adj1', 'adj2', 'final_adj')
REQUIRED = {
    'T1': ('articles',),
    'T2': ('start', 'start_basis', 'end', 'end_basis'),
    'T3L1': ('gravity', 'base_rate_pct'), 'T3L2': ('gravity', 'base_rate_pct'),
    'T4': T4_STEPS,
    'T5syn': T5_STEPS + ('final',), 'T5orig': T5_STEPS + ('final',),
}


@dataclass
class Score:
    item_id: str
    task: str
    correct: bool
    parts: dict[str, bool] = field(default_factory=dict)
    parse_fail: bool = False
    log_dist: float | None = None
    format_error: bool = False


# ---------------------------------------------------------------- parsing

def _first_object(raw: str) -> dict | None:
    dec = json.JSONDecoder()
    i = raw.find('{')
    while i != -1:
        try:
            obj, _ = dec.raw_decode(raw, i)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            return obj
        i = raw.find('{', i + 1)
    return None


def _krw(v) -> int | None:
    """Whole-won amount: ints, whole floats (80.0) and amount strings; a fractional number is None
    (gold_llm._int would truncate 80.9 to 80)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, float):
        return int(v) if math.isfinite(v) and v == round(v) else None
    return parse_currency(v) if isinstance(v, str) else v if isinstance(v, int) else None


def _num(conv, v):
    out = conv(v)
    return v if out is None else out


def parse_answer(raw: str, task: str) -> dict | None:
    """First JSON object in `raw` with numeric strings turned into numbers; None when there is none."""
    obj = _first_object(raw) if isinstance(raw, str) else None
    if obj is None:
        return None
    if task in ('T5syn', 'T5orig'):
        for k in T5_STEPS + ('final',):
            if k in obj:
                obj[k] = _num(_krw, obj[k])
    elif task in ('T3L1', 'T3L2'):
        if 'base_rate_pct' in obj:
            obj['base_rate_pct'] = _num(_float, obj['base_rate_pct'])
    elif task == 'T4':
        for k in T4_STEPS:
            if isinstance(obj.get(k), list):
                obj[k] = [dict(e, pct=_num(_float, e['pct'])) if isinstance(e, dict) and 'pct' in e else e
                          for e in obj[k]]
    return obj


# ---------------------------------------------------------------- scoring

_ACT = r'(?:(?:구|현행)?(?:공정거래)?법|(?:구|현행)?[「『]?독점규제및공정거래에관한법률[」』]?)'
_ARTICLE_FULL = re.compile(rf'(?:{_ACT})?제?(\d{{1,4}})조-?제?(\d{{1,4}})항(?:-?제?(\d{{1,4}})호)?')
_ARTICLE_LABELLED_CODE = re.compile(rf'(?:{_ACT})?제?(\d{{1,4}})조-(\d{{1,4}})(?:-(\d{{1,4}}))?')
_ARTICLE_CODE = re.compile(r'(\d{1,4})-(\d{1,4})(?:-(\d{1,4}))?')
_ARTICLE_HO = re.compile(r'(?:같은항)?제?(\d{1,4})호')
_ARTICLE_SEP = re.compile(r'(?:및|또는|와|과|,|ㆍ|·|;|내지|[~∼])')
# Remedy (시정조치) and fine (과징금) articles of each violated article (조), by the gold's law. The decisions'
# 법령의 적용 sentence applies them with it ("…에 위반되므로 시정조치에 대하여는 법 제21조, 과징금 부과에 대하여는
# 법 제22조의 규정을 각각 적용하여", in the closing sentence of every development T1 decision), and the T1 prompt
# asks for every article applied, so an answer listing them is not wrong. Old-law (제19조) cases decided after the
# revised law took effect (2021-12-30) apply 제42조·제43조 too ("법 제42조 또는 구법 제21조"), so an old-law gold
# ignores both numberings. A new-law (제40조) gold ignores only 제42조·제43조: in the revised law 제21조·제22조
# are violation articles (상호출자·순환출자). 사업자단체 (old 제26조): 제27조·제28조; no gold has the new 제51조.
# The leniency articles (old 제22조의2, new 제44조) are not in those sentences and are not ignored.
SANCTION_ARTICLES = {'19': ('21', '22', '42', '43'), '40': ('42', '43'), '26': ('27', '28')}
_ARTICLE_BARE = re.compile(rf'(?:{_ACT})?제?(\d{{1,4}})(?:조(?:-?제?\d{{1,4}}항(?:-?제?\d{{1,4}}호)?)?|(?:-\d{{1,4}}){{0,2}})'
                           rf'(?=$|{_ARTICLE_SEP.pattern})')


def sanction_articles(gold_articles) -> frozenset[str]:
    """Article numbers (조) an answer may list beside `gold_articles` without being wrong: the remedy and fine
    articles of the gold's violated articles (SANCTION_ARTICLES), minus any article the gold itself holds."""
    if not gold_articles:
        return frozenset()
    held = {article.split('-')[0] for article in gold_articles}
    return frozenset(sanction for base in held for sanction in SANCTION_ARTICLES.get(base, ())) - held


def _articles_of(value, ignore: frozenset[str] = frozenset()) -> set[str] | None:
    """Article codes ('19-1-8') of a list or string answer, None when a token cannot be read. A token naming an
    article (조) in `ignore`, with or without 항·호, is read and left out (the set may then be empty)."""
    rows = [value] if isinstance(value, str) else value
    if not isinstance(rows, list) or not rows:
        return None
    collected = set()
    for row in rows:
        if not isinstance(row, str) or not (text := squash(row)):
            return None
        pos, previous, through = 0, None, False
        while pos < len(text):
            if ignore and (bare := _ARTICLE_BARE.match(text, pos)) and bare[1] in ignore:
                if through:
                    return None
                previous, pos = None, bare.end()
                if sep := _ARTICLE_SEP.match(text, pos):
                    if sep[0] in ('내지', '~', '∼') or sep.end() == len(text):
                        return None
                    pos = sep.end()
                continue
            match = (_ARTICLE_FULL.match(text, pos) or _ARTICLE_LABELLED_CODE.match(text, pos)
                     or _ARTICLE_CODE.match(text, pos))
            if match:
                article = tuple(int(x) for x in match.groups() if x is not None)
            elif previous and (match := _ARTICLE_HO.match(text, pos)):
                article = (*previous[:2], int(match[1]))
            else:
                return None
            if through:
                if (len(previous) != 3 or len(article) != 3 or previous[:2] != article[:2]
                        or not 0 <= article[2] - previous[2] <= 99):
                    return None
                collected.update((*article[:2], n) for n in range(previous[2] + 1, article[2]))
            collected.add(article)
            previous, pos, through = article, match.end(), False
            if sep := _ARTICLE_SEP.match(text, pos):
                pos = sep.end()
                through = sep[0] in ('내지', '~', '∼')
                if pos == len(text):
                    return None
    return {'-'.join(map(str, article)) for article in collected}


def _t1_ignored(gold: dict, ignore_sanctions: bool) -> frozenset[str]:
    return sanction_articles(_articles_of(gold['articles'])) if ignore_sanctions else frozenset()


def _score_t1(gold: dict, pred: dict, ignore_sanctions: bool = True) -> dict:
    g = _articles_of(gold['articles'])
    p = _articles_of(pred.get('articles'), _t1_ignored(gold, ignore_sanctions))
    ok = g is not None and p is not None
    return {'exact': ok and g == p,
            'mapped': ok and {map_article(a) for a in g} == {map_article(a) for a in p},
            'lossy': any(is_lossy_mapping(a) for a in (g or set()) | (p or set()))}


_KO_DATE = re.compile(r'(\d{4})\s*[년/.-]\s*(\d{1,2})\s*[월/.-]\s*(\d{1,2})\s*일?\.?')


def _norm_date(v) -> str | None:
    """YYYY-MM-DD from '2021-05-17', '2021. 5. 17.' (gold_llm._date) or '2021년 5월 17일' / '2021/5/17'."""
    got = _date(v)
    if got is None and isinstance(v, str) and (m := _KO_DATE.fullmatch(v.strip())):
        got = _date(f'{m.group(1)}. {m.group(2)}. {m.group(3)}.')
    return got


def _score_t2(gold: dict, pred: dict) -> dict:
    parts = {}
    for k in ('start', 'end'):
        gd, pd = _norm_date(gold[k]), _norm_date(pred.get(k))
        parts[k] = gd is not None and gd == pd
    for k in ('start_basis', 'end_basis'):
        pv = pred.get(k)
        accepted = {gold[k], *(gold.get(f'{k}_alt') or ())}
        parts[k] = isinstance(pv, str) and pv.strip() in accepted
    return parts


def _in_band(rate: float, band: dict) -> bool:
    r = Decimal(str(rate))
    low, high = Decimal(str(band['low'])), Decimal(str(band['high']))
    return low <= r and (r < high or (bool(band['high_inclusive']) and r == high))


def _score_t3(gold: dict, pred: dict, band: dict | None = None) -> dict:
    pg, pr = pred.get('gravity'), _float(pred.get('base_rate_pct'))
    exact = pr is not None and abs(pr - float(gold['base_rate_pct'])) <= RATE_TOL + 1e-9
    in_band = exact if band is None else pr is not None and math.isfinite(pr) and _in_band(pr, band)
    return {'gravity': isinstance(pg, str) and squash(pg) == squash(gold['gravity']),
            'base_rate_in_band': in_band, 'base_rate_exact': exact}


def _adj_multiset(rows) -> Counter | None:
    if not isinstance(rows, list):
        return None
    out = Counter()
    for r in rows:
        if not isinstance(r, dict):
            return None
        pct = _float(r.get('pct'))
        code, d = r.get('code'), r.get('direction')
        if not isinstance(code, str) or d not in ('+', '-') or pct is None:
            return None
        out[(code.strip(), d, round(pct, 6))] += 1
    return out


def _score_t4(gold: dict, pred: dict) -> dict:
    parts = {}
    for k in T4_STEPS:
        p = _adj_multiset(pred.get(k))
        accepted = [_adj_multiset(rows) for rows in (gold[k], *(gold.get(f'{k}_alt') or ()))]
        parts[k] = p is not None and any(g is not None and g == p for g in accepted)
    return parts


def _score_t5(gold: dict, pred: dict) -> dict:
    parts = {}
    for k in T5_STEPS:
        p = _krw(pred.get(k))
        parts[k] = p is not None and abs(p - int(gold[k])) <= STEP_TOL_KRW
    p = _krw(pred.get('final'))
    parts['final'] = p is not None and p == int(gold['final'])
    return parts


def _log_dist(gold: dict, pred: dict) -> float | None:
    g, p = _krw(gold.get('final')), _krw(pred.get('final'))
    if g is None or p is None or g <= 0 or p <= 0:
        return None
    return abs(math.log10(p) - math.log10(g))


def score(item: Item, raw: str, *, ignore_sanctions: bool = True) -> Score:
    """Grade one raw response. ignore_sanctions=False is the strict T1 rule (remedy and fine articles count)."""
    pred = parse_answer(raw, item.task)
    if pred is None:
        return Score(item.item_id, item.task, False, {}, parse_fail=True)
    t = item.task
    if t in ('T3L1', 'T3L2'):
        parts = _score_t3(item.answer, pred, item.meta.get('rate_band'))
    elif t == 'T1':
        parts = _score_t1(item.answer, pred, ignore_sanctions)
    else:
        fn = {'T1': _score_t1, 'T2': _score_t2, 'T4': _score_t4, 'T5syn': _score_t5, 'T5orig': _score_t5}[t]
        parts = fn(item.answer, pred)
    for k in REQUIRED[t]:
        if k not in pred:
            parts[f'missing:{k}'] = True
    invalid = (t == 'T1' and 'articles' in pred
               and _articles_of(pred['articles'], _t1_ignored(item.answer, ignore_sanctions)) is None)
    if t == 'T1':
        correct = parts['exact']
    elif t in ('T3L1', 'T3L2'):
        correct = parts['gravity'] and parts['base_rate_in_band']
    elif t in ('T5syn', 'T5orig'):
        correct = parts['final']
    else:
        correct = all(parts[k] for k in REQUIRED[t])
    return Score(item.item_id, t, correct, parts, format_error=invalid,
                 log_dist=_log_dist(item.answer, pred) if t in ('T5syn', 'T5orig') else None)


# ---------------------------------------------------------------- self-check

def iter_items(items_dir: Path = ITEMS_DIR, *, tasks=TASKS, include_excluded: bool = False) -> Iterator[Item]:
    for t in tasks:
        p = Path(items_dir) / f'{t}.jsonl'
        if p.exists():
            with open(p, encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        item = Item(**json.loads(line))
                        if include_excluded or not item.meta.get('excluded_by_review'):
                            yield item


def load_items(items_dir: Path = ITEMS_DIR, *, include_excluded: bool = False) -> list[Item]:
    """Items of every <task>.jsonl in `items_dir`, in TASKS order (missing files are skipped)."""
    return list(iter_items(items_dir, include_excluded=include_excluded))


def _wrap(raw: str) -> str:
    return f'분석 결과는 다음과 같습니다.\n\n```json\n{raw}\n```\n\n이상입니다. {{참고}}'


def _off_by_one(item: Item) -> str:
    a = dict(item.answer)
    a['final'] = a['final'] + 1
    return json.dumps(a, ensure_ascii=False)


def self_check(items: list[Item]) -> dict:
    """Each item's own answer fed back as the response. Variants: plain, wrapped (prose + ```json fence),
    t5_off_by_one (T5 final +1 won; must score 0% correct). {variant: {task: {items, correct, parse_fail}}}"""
    variants = {'plain': lambda it: json.dumps(it.answer, ensure_ascii=False),
                'wrapped': lambda it: _wrap(json.dumps(it.answer, ensure_ascii=False)),
                't5_off_by_one': _off_by_one}
    res: dict = {v: {} for v in variants}
    for it in items:
        for v, make in variants.items():
            if v == 't5_off_by_one' and it.task not in ('T5syn', 'T5orig'):
                continue
            s = score(it, make(it))
            r = res[v].setdefault(it.task, {'items': 0, 'correct': 0, 'parse_fail': 0})
            r['items'] += 1
            r['correct'] += s.correct
            r['parse_fail'] += s.parse_fail
            if it.task == 'T1':
                for metric in ('mapped', 'exact'):
                    r[metric] = r.get(metric, 0) + bool(s.parts.get(metric))
    return res
