"""Adjustment-reason codes, period-basis values and the old-to-new article map.

The codes and selection rules are documented in docs/코드북.md.
"""
import csv
import json
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from . import paths
from .numbers import PERCENTAGE, percentage_value
from .sections import PAGE_RE, quote_sentences, squash

CODEBOOK_VERSION = 'v4'
START_BASIS = ('합의일', '실행개시일', '효과발생일', '기타')
END_BASIS = ('합의파기일', '실행종료일', '현장조사일', '심의종결일', '기타')

CODEBOOK_DIR = paths.DATA / 'codebook'
FREQ_CSV = CODEBOOK_DIR / 'reason_freq.csv'
ARTICLE_MAP_JSON = CODEBOOK_DIR / 'article_map.json'

_COOP_CLAUSE = re.compile(r'3\.?다\.?\(?3\)?\.?(?:(?P<investigation>\(?가\)?)|(?P<hearing>\(?나\)?))')
_DENIAL = r'부인|인정하지(?:않|아니)'
_BEFORE_DENIAL = r'(?:(?!협[력조]|인정되)[^.!?。,，]){0,35}?'
_COOP_TIMING = re.compile(
    r'(?P<investigation>조사단계(?:부터|및심의)[^.!?。]{0,65}?일관되게)'
    r'|(?P<hearing>(?:심리|심의)종결전(?:에)?(?:[^.!?。]{0,45}?인정(?!하지)|(?:행위)?사실을?$)'
    r'|심의단계에이르러|심사보고서송부이후'
    r'|심의(?:단계|과정)에서[^.!?。]{0,45}?인정(?!하지)'
    rf'|조사단계에서는{_BEFORE_DENIAL}(?:{_DENIAL})'
    rf'|조사단계에서{_BEFORE_DENIAL}(?:{_DENIAL})[^.!?。]{{0,45}}?(?:이후|심의)[^.!?。]{{0,35}}?인정)'
)

# In fallback order. Short word cues are kept separately so the original boundaries survive.
_RULES: list[tuple[str, str]] = [
    ('보복·방해', r'조사방해|증거인멸|자료.{0,4}(?:미제출|은폐|폐기)|허위.{0,4}(?:자료|진술)'),
    ('현실적부담능력', r'부담능력|자본잠식|당기순이익|부채비율|재무구조|지급능력'),
    ('자진시정', r'자진\s*시정|스스로시정|시정.{0,6}(?:노력|조치).{0,10}(?:감경|감액)|위반행위.{0,6}(?:중지|종료).{0,12}(?:감경|감액)'),
    ('비주도', r'강요(?:에|를)\s*(?:의해|받|따라)|교사(?:를|에)\s*(?:받|따라)|관행적으로.{0,20}참여'),
    ('위반주도', ''),
    ('고위임원관여', r'고위\s*임원|대표이사.{0,20}(?:관여|서명|참석|직접)|임원.{0,10}(?:관여|직접)'),
    ('반복위반', r'과거\s*\d*\s*년?간?.{0,40}(?:조치|법위반)|위반횟수\s*가중치|누산점수|위반\s*전력'
                r'|(?:Ⅳ|IV)\.?2\.?나\.?\(1\)\.?\([가-라]\)'),
    ('자진신고감면', r'자진신고|감면신청|리니언시|(?:조사|감면)\s*협력.{0,10}감면'),
    ('위반횟수', r'위반\s*행위?\s*횟수|합의\s*횟수|위반\s*횟수|\d+\s*회\s*(?:이상|에\s*걸)'),
    ('위반기간', r'위반\s*기간|\d+\s*(?:년|개월)\s*(?:초과|이내|이하|미만|이상)'),
    ('심의협조', ''),
    ('조사협력', r'(?:행위\s*)?사실을?\s*인정.{0,40}(?:감경|감액)|(?:감경|감액).{0,40}사실을?\s*인정'),
    ('시장경제여건악화', r'Ⅳ\.?4\.?가\.?\(?1\)?\(?가\)?'),
    ('부당이득미미', ''),
    ('추가감경', r'추가(?:로)?(?:(?:100분의)?\d+(?:\.\d+)?[%％]?(?:을|를)?)?(?:감경|감액)'),
]
_COMPILED = [(c, re.compile(p)) for c, p in _RULES if p]
CODES = tuple(c for c, _ in _RULES) + ('사유문구없음', '기타')

_WORD_START = r'(?<![가-힣A-Za-z0-9])'
_WORD_END = (r'(?:[이가은는을를도의와과에]|(?:으?로|에서|에|와|과)(?:만|도|는)?|만|부터|까지|보다|처럼|라고|'
             r'으?로서|이(?:다|고|며|면서|므로|어서|었\w*|나|라(?:는|고)?|거나)|인|이었\w*|였\w*)?(?![가-힣A-Za-z])')
_VERB_END = r'(?:하[가-힣]*|한|할|함|해[가-힣]*|했[가-힣]*|되[가-힣]*|된|될)?'
_WORD_RULES = {
    '보복·방해': rf'보\s*복{_VERB_END}',
    '현실적부담능력': (r'(?:영업\s*|당기\s*순\s*|순\s*|누적\s*|재정\s*|무역\s*|경상\s*)?적\s*자'
                       rf'|당기\s*순\s*손\s*실|부\s*채[가는]?\s*과\s*다{_VERB_END}'),
    '비주도': r'주\s*도\s*하\s*지|주\s*도[^.!?。]{0,6}(?:않|아니)[가-힣]*',
    '위반주도': rf'(?:주\s*도|교\s*사|강\s*요|주\s*동(?:자)?){_VERB_END}',
    '반복위반': rf'벌\s*점|반\s*복(?:적(?:인|으로)?|(?:된|되는|되어)|{_VERB_END})|법\s*위반으로',
    '시장경제여건악화': (r'불\s*황|(?:시\s*장(?:의?\s*경\s*제|\s*[·ㆍ]\s*경\s*제)?|경\s*제)\s*여\s*건'
                       rf'|(?:건\s*설\s*)?경\s*기(?:\s*의)?\s*(?:악화|침체|위축){_VERB_END}'
                       r'|경\s*영상\s*어려움'),
    '부당이득미미': (rf'부당\s*이득|(?:과\s*중|과\s*다|과\s*도|영\s*세(?:성|기업|사업자)?){_VERB_END}'
                    r'|들러\s*리(?:\s*(?:사업자|매출액))?'
                    r'|취\s*득(?:한|할\s*수\s*있는|하는)\s*이\s*익'
                    rf'|이\s*익{_WORD_END}\s+(?:거의\s*)?(?:제한|미미|없(?!애)|크\s*지)[가-힣]*'
                    r'|낙\s*찰\s*(?:받은\s*(?:경우가|사실이)\s*없|되지|못)[가-힣]*'
                    r'|적\s*격\s*심\s*사(?:\s*제(?:도)?)?|컨\s*소\s*시\s*엄'
                    r'|중\s*소\s*기\s*업(?:\s*(?:자\s*간|자|간|들))?|열악한\s*지위'),
}
_WORD_RULES = {code: re.compile(rf'{_WORD_START}(?:{pattern}){_WORD_END}')
               for code, pattern in _WORD_RULES.items()}
_NON_LEAD = re.compile(rf'{_WORD_START}주\s*도\s*하\s*지\s*[는도]?\s*(?:않|아니)')
_INCREASE = re.compile(r'가중|가산|할증|증액')
_DECREASE = re.compile(r'감경|감액')
_COOP_CODES = {'investigation': '조사협력', 'hearing': '심의협조'}
_COOP_VERB = rf'협\s*[력조](?={_VERB_END}{_WORD_END})'
_COOP_LINK = (r'\s*(?:(?:단\s*계|과\s*정)\s*)?(?:(?:에\s*서|에)\s*)?'
              rf'(?:(?:적\s*극(?:\s*적(?:\s*으\s*로)?)?|성\s*실(?:\s*히|\s*하\s*게))\s*)?{_COOP_VERB}')
_EXPLICIT_COOP = re.compile(
    rf'{_WORD_START}(?:(?P<investigation>(?:현\s*장\s*)?조\s*사(?:\s*(?:및|[·ㆍ])\s*심\s*의)?{_COOP_LINK}'
    rf'|조\s*사\s*단\s*계\s*에\s*서(?:(?!심\s*의|[.!?。])[\s\S]){{0,75}}?등\s*적\s*극\s*{_COOP_VERB})'
    rf'|(?P<hearing>심\s*의{_COOP_LINK}|심\s*의\s*의\s*신\s*속하고\s*효\s*율적인\s*운\s*영에'
    rf'\s*적\s*극(?:\s*적\s*으로)?\s*{_COOP_VERB}))'
)
_GENERIC_COOP = re.compile(
    rf'{_WORD_START}(?:조\s*사{_WORD_END}[^.!?。]{{0,8}}?{_WORD_START}{_COOP_VERB}'
    rf'|(?:조\s*사{_WORD_END}[^.!?。]{{0,18}}?)?적\s*극[^.!?。]{{0,10}}?{_WORD_START}{_COOP_VERB}'
    rf'|조\s*사\s*단\s*계[^.!?。]{{0,55}}?(?:{_WORD_START}{_COOP_VERB}|(?:인\s*정|진\s*술)(?={_VERB_END}{_WORD_END})))'
)
_COOP_DENIED = re.compile(
    r'하지[는도]?(?:않|아니|못)|(?:감경|감액)(?:은|는|을)?(?:없|제외)|(?:이|가)?없'
    r'|(?:하였|했|한)다고(?:는)?(?:보기어[렵려]|볼수(?:는)?없)'
)

# A reason that has an adjustment percentage but fits no pattern above is still an adjustment of
# some kind: it is coded '기타' (not UNCLASSIFIED). UNCLASSIFIED means "no adjustment wording".
_ADJ_WORDING = re.compile(r'감경|감액|감면|가중|가산|추가|조정|\d+\s*%|100분의|백분의|할증|증액')

_REASON_WORDS = re.compile(r'점|고려|감안|인정|해당|때문|바|므로|하여|경우|않|없')

_PAGE_NO = r'-[ \t]*\d+[ \t]*-'
_PAGE_BOUNDARY = rf'(?:{_PAGE_NO}\s*)?{PAGE_RE.pattern}|(?m:^[ \t]*{_PAGE_NO}[ \t]*$)'
_FOOTNOTE_AT_PAGE = re.compile(
    rf'\s+\d{{1,3}}\)[ \t]+(?=\S)(?P<body>(?:(?!{_PAGE_BOUNDARY}).){{1,300}}?)(?={_PAGE_BOUNDARY})',
    re.S,
)
_KEEP_AT_PAGE = re.compile(r'감경|감액|가중|협력|산정기준|^[12]차조정')
_REASON_PAGE = re.compile(
    rf'\s*(?:{_PAGE_BOUNDARY})\s*(?:\d{{1,3}}\s+(?:\d{{1,3}}\s+(?![%％]|퍼센트|분\s*의))+)?'
)
_INLINE_NOTE = re.compile(r'(?<=[가-힣)）])\d{1,3}\)')


def _clean_reason(text: str) -> str:
    # PDF footers sit between the last body line on one page and its continuation.
    def strip_note(match):
        return match[0] if _KEEP_AT_PAGE.search(squash(match['body'])) else ''

    text = _FOOTNOTE_AT_PAGE.sub(strip_note, text)
    text = _REASON_PAGE.sub(' ', text)
    return _INLINE_NOTE.sub('', text)


def reason_sentences(text: str):
    """Read sentences for adjustment coding and evidence from the same cleaned quote."""
    return quote_sentences(_clean_reason(text))


def _reason_spans(text: str):
    """Use compact offsets for proximity while finding short cues in the original text."""
    positions = [i for i, ch in enumerate(text) if not ch.isspace()]
    t = ''.join(text[i] for i in positions)
    def compact_span(m):
        return tuple(bisect_left(positions, p) for p in m.span())

    explicit = [(*compact_span(m), _COOP_CODES[m.lastgroup]) for m in _EXPLICIT_COOP.finditer(text)]
    clauses, stages = ([(m.start(), m.end(), _COOP_CODES[m.lastgroup]) for m in rx.finditer(t)]
                       for rx in (_COOP_CLAUSE, _COOP_TIMING))
    wording = [(a, b, code) for a, b, code in explicit if not _COOP_DENIED.match(t, b)]
    generic = [(*compact_span(m), '조사협력') for m in _GENERIC_COOP.finditer(text)]
    hits = defaultdict(list)
    for code, rx in _COMPILED:
        for m in rx.finditer(t):
            if code == '조사협력':
                generic.append((m.start(), m.end(), code))
            else:
                hits[code].append(m.span())
    for code, rx in _WORD_RULES.items():
        if code == '위반주도' and not _INCREASE.search(t):
            continue
        for m in rx.finditer(text):
            if code == '위반주도' and _NON_LEAD.match(text, m.start()):
                continue
            hits[code].append(compact_span(m))
    generic = [(a, b, code) for a, b, code in generic
               if not any(a < end and start < b for start, end, _ in explicit)]
    return t, positions, hits, (clauses, stages, wording, generic)


_ADJUSTMENT_TAIL = re.compile(
    r'\s*(?:에\s*(?:해당|상당)하는(?:\s*금\s*액)?)?\s*[을를]?\s*'
    r'(?:(?:각(?:각)?|추\s*가(?:\s*적)?(?:\s*으?\s*로)?|더|모두)\s*)*'
    r'(?:(?P<minus>감\s*경|감\s*액|감\s*면)|(?P<plus>가\s*중|가\s*산|할\s*증|증\s*액)|조\s*정)'
)
_ADJUSTMENT_PREFIX = re.compile(
    r'(?:(?P<minus>감\s*경|감\s*액|감\s*면)|(?P<plus>가\s*중|가\s*산|할\s*증|증\s*액))'
    r'(?:\s*(?:률|율|비\s*율|폭))?\s*(?:[은는이가:]\s*)?$'
)
_RATE_SIGN = re.compile(r'(?<!\d)([+−-])\s*$')
_REASON_AFTER_RATE = re.compile(r'(?:한|하는|의)?(?:사유|이유)|[:：\(（]')
_RATE_JOIN = re.compile(r'\s*[을를]?\s*(?:[,，]|및|또는|이고|이며|[와과])')
_JOINT_REASON = re.compile(r'(?:인|한)?(?:(?:점|사실)?(?:및|와|과|또는|아울러)|(?:점|사실)[,，])'
                           r'|하였을뿐만아니라(?:공정거래)?위원회의?')
_OTHER_RATE = re.compile(r'(?:부과)?기준율|부채비율|매출액|지분율')
_RATE_LABEL = re.compile(r'(?<!\w)([\w·ㆍ]+)\s*(?:에\s*(?:대하여|대해서)는?|에게는)\s*')
_CORP_NAME = re.compile(r'주식회사|\(주\)|（주）|㈜|\s+#\d+$')
_NAME_END = r'(?:(?:에게|에서|에[게서]?|으로|로|[은는이가의와과을를도만])?(?!\w)|(?:주식회사|유한회사))'


def _distance(start: int, end: int, a: int, b: int) -> int:
    return max(start - b, a - end, 0)


def _nearest_reason(text: str, start: int, end: int) -> str:
    t, positions, hits, cooperation = _reason_spans(text)
    start, end = bisect_left(positions, start), bisect_left(positions, end)
    if _DECREASE.search(t):
        hits.pop('위반주도', None)
    clauses, stages, wording, generic = cooperation
    strongest = clauses or stages or wording or generic
    if strongest:
        ordered = sorted(strongest)
        for (_, b, code), (c, d, other) in zip(ordered, ordered[1:]):
            if code != other and d <= start and _JOINT_REASON.fullmatch(t[b:c]):
                return '사유문구없음'
        distance = min(_distance(start, end, a, b) for a, b, _ in strongest)
        codes = {code for a, b, code in strongest if _distance(start, end, a, b) == distance}
        if len(codes) > 1 and not clauses:
            # Clear cooperation wording can still be coded when the stage cues tie.
            codes = {code for _, _, code in wording}
        if len(codes) != 1:
            return '사유문구없음'
        # Once the stage is known, the other cooperation wording describes the same reason.
        hits[codes.pop()] = [(a, b) for level in cooperation for a, b, _ in level]
    if len(hits) > 1:
        hits.pop('추가감경', None)   # "추가 감경" states the action when a reason is also given.
    spans = sorted((a, b, code) for code, matches in hits.items() for a, b in matches)
    for (a, b, code), (c, d, other) in zip(spans, spans[1:]):
        if code != other and d <= start and _JOINT_REASON.fullmatch(t[b:c]):
            return '사유문구없음'
    distances = [(_distance(start, end, a, b), code) for a, b, code in spans]
    if not distances:
        return '사유문구없음'
    nearest = min(distance for distance, _ in distances)
    codes = {code for distance, code in distances if distance == nearest}
    return codes.pop() if len(codes) == 1 else '사유문구없음'


def _name_pattern(name: str | None) -> re.Pattern | None:
    name = squash(_CORP_NAME.sub('', name or ''))
    if not name:
        return None
    letters = r'\s*'.join(map(re.escape, name))
    return re.compile(rf'(?<!\w){letters}(?={_NAME_END})', re.I)


def reason_name_pattern(names) -> re.Pattern | None:
    patterns = [pattern.pattern for name in names if (pattern := _name_pattern(name)) is not None]
    return re.compile('|'.join(patterns), re.I) if patterns else None


def _labeled_reasons(sentence: str, first_rate: int, last_rate: int) -> dict[str, str]:
    labels = list(_RATE_LABEL.finditer(sentence, 0, last_rate))
    if not labels or labels[0].start() >= first_rate:
        return {}
    preamble = sentence[:labels[0].start()]
    names = '|'.join(dict.fromkeys(re.escape(m[1]) for m in labels))
    subjects = list(re.finditer(rf'(?<!\w)({names})[은는이가](?=\s)', preamble, re.I))
    # The stated reason for one subject can precede the whole list of awards.
    ends = [m.start() for m in subjects[1:]] + [len(preamble)]
    return {m[1].casefold(): preamble[m.start():end] for m, end in zip(subjects, ends)}


def _sentence_rates(sentence: str, name: re.Pattern | None):
    rates = []
    for m in PERCENTAGE.finditer(sentence):
        tail = _ADJUSTMENT_TAIL.match(sentence, m.end())
        after = squash(sentence[(tail.end() if tail else m.end()):])
        before = squash(sentence[:m.start()])
        if not tail and (_OTHER_RATE.search(before[-14:]) or after.startswith(('이상', '이하', '초과', '미만', '이내'))):
            continue
        rates.append((m, tail, bool(_REASON_AFTER_RATE.match(after))))
    by_label = _labeled_reasons(sentence, rates[0][0].start(), rates[-1][0].start()) if len(rates) > 1 else {}
    directions = [None] * len(rates)
    for i in reversed(range(len(rates))):
        m, tail, _ = rates[i]
        lead = _ADJUSTMENT_PREFIX.search(sentence, 0, m.start()) if not tail else None
        action = tail or lead
        if tail and squash(sentence[tail.end():]).startswith('대상'):
            continue  # Eligibility describes a possible rate, not an adjustment applied here.
        if action and action.lastgroup:
            directions[i] = '-' if action.lastgroup == 'minus' else '+'
        elif not tail and (sign := _RATE_SIGN.search(sentence, 0, m.start())):
            directions[i] = '+' if sign[1] == '+' else '-'
        elif not tail and i + 1 < len(rates) and _RATE_JOIN.match(sentence, m.end()):
            # "A 20%를, B 10%를 각각 감경" shares the last rate's action.
            directions[i] = directions[i + 1]
    for i, (m, tail, reason_follows) in enumerate(rates):
        left = (rates[i - 1][1] or rates[i - 1][0]).end() if i else 0
        right = rates[i + 1][0].start() if i + 1 < len(rates) else len(sentence)
        prefix = sentence[left:m.start()]
        matches = list(name.finditer(prefix)) if name else []
        proximity = len(squash(prefix[matches[-1].end():])) if matches else None
        preamble = ''
        labels = list(_RATE_LABEL.finditer(prefix)) if by_label else []
        if labels:
            label = labels[-1]
            left += label.start()
            if reason := by_label.get(label[1].casefold()):
                preamble = reason + ' '
        if reason_follows and len(rates) > 1:
            left = m.start()
        elif tail and not reason_follows and (i + 1 < len(rates) or
                                              not _COOP_CLAUSE.search(squash(sentence[tail.end():right]))):
            # The adjustment action ends the wording associated with the preceding rate.
            right = tail.end()
        elif i + 1 < len(rates) and _RATE_JOIN.match(sentence, m.end()):
            right = m.end()
        offset = len(preamble) - left
        yield percentage_value(m), directions[i], proximity, preamble + sentence[left:right], (
            m.start() + offset, m.end() + offset)


def reason_rate_codes(sentence: str, name: re.Pattern | None):
    """Yield signed rates and the codes their wording supports in one sentence."""
    rates = list(_sentence_rates(sentence, name))
    occurrences = Counter(pct for pct, direction, *_ in rates if direction is not None)
    by_rate = defaultdict(list)
    for pct, direction, proximity, fragment, span in rates:
        if direction is not None:
            code = (_classify_reason(sentence, pct, name) if occurrences[pct] == 1
                    else _nearest_reason(fragment, *span))
            if code == '사유문구없음' and occurrences[pct] > 1 and classify_reason(fragment) == '기타':
                code = '기타'
            by_rate[pct, direction].append((proximity, code))
    for key, matches in by_rate.items():
        nearest = min((d for d, _ in matches if d is not None), default=None)
        yield key, {code for d, code in matches if nearest is None or d == nearest}


def _rate_reasons(text: str, pct: Decimal | None, name: re.Pattern | None) -> str:
    rates = [rate for sentence in quote_sentences(text) for rate in _sentence_rates(sentence, name)]
    if not rates:
        return _nearest_reason(text, len(text), len(text))
    found = [(proximity, _nearest_reason(fragment, *span))
             for rate, _, proximity, fragment, span in rates if pct is None or rate == pct]
    nearest = min((distance for distance, _ in found if distance is not None), default=None)
    codes = {code for distance, code in found if nearest is None or distance == nearest}
    return codes.pop() if len(codes) == 1 else '사유문구없음'


def classify_reason(text: str, *, pct: float | Decimal | None = None, respondent: str | None = None) -> str:
    """Classify a quoted reason using the adjustment's rate and respondent when supplied."""
    return _classify_reason(_clean_reason(text or ''), None if pct is None else Decimal(str(pct)),
                            _name_pattern(respondent))


def _classify_reason(text: str, pct: Decimal | None, name: re.Pattern | None) -> str:
    t, _, hits, cooperation = _reason_spans(text)
    coop_codes = {code for level in cooperation for _, _, code in level}
    if coop_codes and (hits or len(coop_codes) > 1):
        return _rate_reasons(text, pct, name)
    if coop_codes:
        return coop_codes.pop()
    if _DECREASE.search(t):
        hits.pop('위반주도', None)
    for code, _ in _RULES:
        if code in hits:
            return code
    if not _ADJ_WORDING.search(t):
        return 'UNCLASSIFIED'
    # Fragment that lost its reason sentence: unknown beats guessed (do not infer a code from the %).
    return '기타' if _REASON_WORDS.search(t) else '사유문구없음'


@dataclass
class FreqRow:
    count: int
    text: str


def load_reason_freq(path: Path = FREQ_CSV) -> list[FreqRow]:
    with open(path, encoding='utf-8', newline='') as f:
        return [FreqRow(int(r['count']), r['text']) for r in csv.DictReader(f)]


_ARTICLE_MAP: dict | None = None


def _article_map() -> dict:
    global _ARTICLE_MAP
    if _ARTICLE_MAP is None:
        _ARTICLE_MAP = json.loads(ARTICLE_MAP_JSON.read_text(encoding='utf-8'))
    return _ARTICLE_MAP


def map_article(a: str) -> str:
    """Old Act (19-1-N) -> current Act (40-1-M); current-Act articles pass through."""
    return _article_map()['old_to_new'].get(a, a)


# Old '19-1-9' lacked the 정보교환 wording that current '40-1-9' has, so the number maps but the
# content differs; a decision under the old Act cannot be an information-exchange case.
_LOSSY = {'19-1-9'}


def is_lossy_mapping(a: str) -> bool:
    return a in _LOSSY
