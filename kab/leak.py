"""Answer leaks in benchmark inputs: masking (mask_*) and checks (leak_findings, answer_findings).

- ``mask_facts`` hides applied-law version sentences ('[적용법 가림]'), article citations
  ('법 제40조 제1항 제1호 및 제3호' -> '법 [조문]'), 고시 clause
  numbers ('과징금고시 Ⅳ. 3. 다. 2) 가)' -> '과징금고시 [조문]') and the given unmasked natural-person
  names (-> '○○'). Evidence numbers ('소갑 제1호증') and dates are kept.
- ``mask_rate_passage`` (T3L2) also hides grade words (every word holding 중대 or 경미, R40), every
  percentage and amounts; ``mask_adjustments``
  (T4) hides percentages, direction words (감경·가중·감액·가산 ...) and amounts, so a rate cannot be
  recomputed from amounts either.
- ``leak_findings(text, task)`` lists what still looks like an answer for that task in general
  (T1 article numbers, T3 grade words and rates in rate context, T4 direction words and 100분의 N);
  ``answer_findings(text, task, answer)`` looks for the item's own answer values in any notation.
  Both return 'label: snippet' strings; an item with findings is marked, not dropped (design choice).
- ``answerable_t2`` says whether the answer dates appear in the input in some date notation (the end
  may also show as the day after it, R30; ``t2_end_derived`` tells that case apart).

Patterns allow whitespace inside words, since the texts break words across lines ("광현레미\\n콘") and
some write '중 대한 위반행위'. Two-syllable words (감경, 가중, 중대성 ...) allow only a line break, so that
they do not match across words ('7건 중 대성이 간사로': 중 + the company 대성).
"""
import re
from datetime import date, timedelta
from typing import Iterable

from .reconcile import _DATE_TEXT, shows_value
from .sections import squash

ARTICLE_MASK = '[조문]'
LAW_VERSION_MASK = '[적용법 가림]'
HIDE = '[가림]'
AMOUNT_MASK = '[금액]'
PERSON_MASK = '○○'

_KL = '가나다라마바사아자차카타파하'           # Korean list letters of clause numbering (가. 나. 다. ...)

# ---------------------------------------------------------------- articles and 고시 clauses

_ART_FIRST = (r'(?:제\s*\d+\s*조(?:\s*의\s*\d+)?(?:\s*제?\s*\d+\s*항)?(?:\s*제?\s*\d+\s*호(?!\s*증))?'
              rf'(?:\s*[{_KL}]\s*목)?|제\s*\d+\s*항|제\s*\d+\s*호(?!\s*증))')
_ART_NEXT = rf'(?:제\s*\d+\s*조(?:\s*의\s*\d+)?|제\s*\d+\s*항|제\s*\d+\s*호(?!\s*증)|[{_KL}]\s*목)'
_ART_JOIN = r'\s*(?:및|또는|내지|와|과|,|ㆍ|·|∼|~)?\s*'
ARTICLE_RE = re.compile(rf'{_ART_FIRST}(?:{_ART_JOIN}{_ART_NEXT})*')

_ROMAN = r'(?:[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]|(?<![A-Za-z])(?:IV|VI{0,3}|I{1,3})(?![A-Za-z]))'
_TOK = rf'(?:(?:\d{{1,2}}|[{_KL}])\s*\.|\(\s*(?:\d{{1,2}}|[{_KL}])\s*\)|(?:\d{{1,2}}|[{_KL}])\s*\))'
CLAUSE_RE = re.compile(rf'{_ROMAN}\s*\.(?:\s*{_TOK})+')      # needs at least one token after the numeral


_AMEND = r'(?:(?:일|전)\s*부\s*)?개\s*정'
_OLD_LAW = (r'구\s*[「『“‘]?\s*(?:공\s*정\s*거\s*래\s*법|'
            r'독\s*점\s*규\s*제\s*및\s*공\s*정\s*거\s*래\s*에\s*관\s*한\s*법\s*률)')
_LAW_AMENDMENT = (r'(?:법\s*률\s*(?:제?\s*\d+\s*호|\[조문\])\s*(?:(?:로|에\s*의해)\s*)?'
                  r'|제?\s*\d+\s*호\s*(?:로|에\s*의해)\s*)')
_LAW_VERSION = re.compile(
    rf'(?:{_AMEND}|시\s*행)\s*되\s*기\s*(?:이\s*)?전\s*의\s*것'
    rf'|{_LAW_AMENDMENT}{_AMEND}\s*'
    rf'(?:되\s*기\s*(?:이\s*)?전|된\s*(?:것|법을\s*적용)|되\s*어(?:{_DATE_TEXT.pattern}|[^.!?]){{0,45}}시\s*행)'
    r'|전부\s*개정(?:되기)?\s*전|개정(?:되기)?\s*전(?:의\s*것|의?\s*(?:법|공정거래법|독점규제))'
    rf'|{_OLD_LAW}'
    r'|(?<![가-힣])구\s*법(?!령)|현행\s*(?:공정거래\s*)?법(?=[^.!?]{0,80}적용)'
    r'|적용[^.!?]{0,80}현행\s*(?:공정거래\s*)?법'
)
_SENTENCE_BREAK = re.compile(r'(?<=[가-힣)”」])\.(?=\s|$)|[!?](?=\s|$)|\n(?=[ \t]*(?:\n|\d+\)|\d+\s+[가-힣]))')
_LAW_BLOCK = re.compile(r'\n(?=[ \t]*(?:\n|\d+[ \t]*\)|\d+[ \t]+[가-힣]'
                        r'|\d+[ \t]*번[ \t]*입찰은|연[ \t]*번[ \t]+사[ \t]*건[ \t]*명|===|-\s*\d+\s*-))')
_FOOTNOTE_START = re.compile(r'\s*\d+\s*\)')
_LAW_TOKEN = re.compile(rf'(?P<date>{_DATE_TEXT.pattern})|(?P<open>[(（])|(?P<close>[)）])'
                        r'|(?P<stop>[.!?。](?=\s|$|[(（]))')
_OLD_LAW_PREFIX = re.compile(rf'{_OLD_LAW}\s*[」』”’]?\s*$')
_OLD_LAW_CITATION = re.compile(rf'{_OLD_LAW}\s*[」』”’](?=\s*(?:\d+\)|제\s*\d+\s*조|\[조문\]))')
_LAW_TABLE_CELL = re.compile(
    rf'{_DATE_TEXT.pattern}[ \t]*{_LAW_AMENDMENT}{_AMEND}[ \t]*'
    rf'(?:되[ \t]*어(?:{_DATE_TEXT.pattern}|[^.!?]){{0,45}}시[ \t]*행[ \t]*)?'
    r'되[ \t]*기[ \t]*(?:이[ \t]*)?전[ \t]*의[ \t]*것[ \t]*$'
)


def _law_sentences(text: str):
    """Yield sentence offsets and balanced parentheses, skipping the dots in dates."""
    start, stack, parens = 0, [], []
    for token in _LAW_TOKEN.finditer(text):
        if token.lastgroup == 'open':
            stack.append(token.start())
        elif token.lastgroup == 'close' and stack:
            parens.append((stack.pop(), token.end()))
        elif token.lastgroup == 'stop' and not stack:
            yield start, token.end(), parens
            start, parens = token.end(), []
    yield start, len(text), parens


def _law_version_spans(text: str):
    start = 0
    for end in [m.start() for m in _LAW_BLOCK.finditer(text)] + [len(text)]:
        block = text[start:end]
        if _LAW_VERSION.search(block):
            for a, b, parens in _law_sentences(block):
                first = a + len(block[a:b]) - len(block[a:b].lstrip())
                last = a + len(block[a:b].rstrip())
                if not _LAW_VERSION.search(block, first, last):
                    continue
                spans = []
                for left, right in sorted(parens):
                    if spans and left < spans[-1][1]:
                        continue
                    if _LAW_VERSION.search(block, left, right):
                        prefix = _OLD_LAW_PREFIX.search(block, first, left)
                        spans.append((prefix.start() if prefix else left, right))
                footnote = a == 0 and _FOOTNOTE_START.match(block)
                if not footnote:
                    lines = block[first:last].splitlines(keepends=True)
                    entries, offset = [], first
                    for line in lines:
                        if entry := _LAW_TABLE_CELL.search(line):
                            entries.append((offset + entry.start(), offset + entry.end()))
                        offset += len(line)
                    entries += [m.span() for m in _OLD_LAW_CITATION.finditer(block, first, last)]
                    for left, right in entries:
                        if not any(left < end and right > begin for begin, end in spans):
                            spans.append((left, right))
                    spans.sort()
                if spans and (not footnote or len(spans) > 1):
                    outside = []
                    pos = first
                    for left, right in spans:
                        outside.append(block[pos:left])
                        pos = right
                    outside.append(block[pos:last])
                    if not any(_LAW_VERSION.search(part) for part in outside):
                        yield from ((start + left, start + right) for left, right in spans)
                        continue
                yield start + first, start + last
        start = end


def _name_re(name: str) -> re.Pattern:
    return re.compile(r'\s*'.join(re.escape(c) for c in squash(name)))


def count_names(text: str, names: Iterable[str]) -> int:
    return sum(len(_name_re(n).findall(text)) for n in names if squash(n))


def mask_facts(text: str, names: Iterable[str] = ()) -> str:
    """Hide applied-law version sentences, citations, 고시 clause numbers and the given names."""
    out = text or ''
    for a, b in reversed(list(_law_version_spans(out))):
        out = out[:a] + LAW_VERSION_MASK + out[b:]
    out = CLAUSE_RE.sub(ARTICLE_MASK, ARTICLE_RE.sub(ARTICLE_MASK, out))
    return mask_names(out, names)


def mask_names(text: str, names: Iterable[str]) -> str:
    """`text` with each of `names` (spacing ignored) replaced by PERSON_MASK, longest first."""
    out = text or ''
    for n in sorted({squash(n) for n in names if squash(n)}, key=len, reverse=True):
        out = _name_re(n).sub(PERSON_MASK, out)
    return out


# ---------------------------------------------------------------- natural persons

_CORP = r'(?:주식회사|유한회사|유한책임회사|합자회사|합명회사|\(주\)|㈜|（주）|\(유\)|\(사\)|사단법인|재단법인|법인|조합|협회)'
_PERSON = re.compile(r'[가-힣]{2,4}')
_PERSON_WITH_ROLE = re.compile(r'([가-힣]{2,4})[(（][^()（）]{1,48}?(?:공동)?대표(?:자|이사)?[)）]')
_HEADER_PERSON = re.compile(r'^[ \t]*\d+[ \t]*\.[ \t]*([가-힣]{2,4})[ \t]*(?:\(|$)', re.M)
_ORDER_HEAD = re.compile(r'^\s*주\s*문\s*$', re.M)
_RESP_HEAD = re.compile(r'피\s*심\s*인')


def natural_person_names(respondents: Iterable[str], text: str) -> list[str]:
    """Unmasked natural-person respondents of a decision: a 2-4 syllable Hangul name (no ○, no corporate
    marker) that the text never writes next to a corporate marker ('주식회사 가온' is a company).
    Candidates are the given respondent names (' #k' suffixes dropped) and the entries of the header's
    피심인 list (before the 주문) written as '2. <이름>(다라약품 대표)'. Sorted, without repeats."""
    cands, explicit = set(), set()
    for n in respondents:
        k = squash(re.sub(r'\s*#\d+$', '', n or ''))
        if _PERSON.fullmatch(k):
            cands.add(k)
        elif person := _PERSON_WITH_ROLE.fullmatch(k):
            explicit.add(person[1])
    m, h = _ORDER_HEAD.search(text or ''), _RESP_HEAD.search(text or '')
    if m and h and h.start() < m.start():           # the 피심인 list of the header, before the 주문
        cands |= set(_HEADER_PERSON.findall(text[h.start():m.start()]))
    sq = squash(text or '')
    return sorted(explicit | {k for k in cands
                              if not re.search(rf'{_CORP}{re.escape(k)}|{re.escape(k)}{_CORP}', sq)})


# ---------------------------------------------------------------- task masks

_PCT_RE = re.compile(r'(?:[+\-−△▲▽]\s*)?\d+(?:\.\d+)?\s*(?:[∼~〜～\-–]\s*\d+(?:\.\d+)?\s*)?(?:%|％|퍼센트)'
                     r'|\d+\s*분\s*의\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*/\s*100(?!\d)')
_AMOUNT_RE = re.compile(r'\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:\s*원)?|\d{5,}(?:\s*원)?'
                        r'|\d+(?:\.\d+)?\s*(?:조|억|천만|백만|십만|만|천)\s*(?:\d[\d,]*\s*(?:억|천만|백만|만|천)\s*)*원')
_GRADE_RE = re.compile(r'매\s*우\s*중\s*대\s*한|중\s*대\s*성\s*이\s*약\s*[한함하]|중\s*대\s*한')
_BR = r'(?:[ \t]*\n[ \t]*)?'                    # a line break may split a two-syllable word
# R40: every word holding 중대 or 경미 (with '매우' before it) is a grade word: '매우 중대하다고 보기는
# 어려운', '경미한 피해', '중대성의'. '중대형' (size) is not.
_GRADE_TOKEN = re.compile(rf'(?:매\s*우\s*)?[^\s\[\]]*(?:중{_BR}대(?!{_BR}형)|경{_BR}미)[^\s\[\]]*')
_DIRECTION_RE = re.compile(rf'감{_BR}경|가{_BR}중(?!{_BR}(?:치|평균))|감{_BR}액|가{_BR}산|할{_BR}증|증{_BR}액|경{_BR}감')


def mask_amounts(text: str) -> str:
    return _AMOUNT_RE.sub(AMOUNT_MASK, text or '')


def mask_rate_passage(text: str) -> str:
    """T3L2: grade words and every percentage -> [가림], amounts -> [금액] (sales x rate = base)."""
    return _GRADE_TOKEN.sub(HIDE, _GRADE_RE.sub(HIDE, _PCT_RE.sub(HIDE, mask_amounts(text))))


def mask_adjustments(text: str) -> str:
    """T4: percentages and direction words -> [가림], amounts -> [금액]. '가중치'·'가중평균' stay."""
    return _DIRECTION_RE.sub(HIDE, _PCT_RE.sub(HIDE, mask_amounts(text)))


# ---------------------------------------------------------------- generic findings

_RATE_CTX = (r'기\s*준\s*율[^\n%％]{0,15}?\d+(?:\.\d+)?\s*(?:%|％|퍼센트)'
             r'|\d+(?:\.\d+)?\s*(?:%|％)\s*(?:의|를|을|가|이)?\s*(?:부\s*과\s*)?기\s*준\s*율'
             r'|기\s*준\s*율[^\n]{0,15}?100\s*분\s*의\s*\d+')
_T1 = [('조문 번호', r'제\s*\d+\s*조|제\s*\d+\s*항|제\s*\d+\s*호(?!\s*증)'),
       ('조문 번호', r'(?<![\d.,])\d+\s*조\s*(?:제\s*)?\d+\s*항'),
       ('조문 번호', r'(?<![\d\-.])(?:19|40)\s*-\s*1\s*-\s*\d{1,2}(?![\d\-])')]
_T3_GRADE = [('등급어', r'매\s*우\s*중\s*대\s*한|중\s*대\s*한\s*위\s*반|중\s*대\s*성\s*이\s*약\s*[한함하]'),
             ('등급어', _GRADE_TOKEN.pattern), ('부과기준율 비율', _RATE_CTX)]
_LEAK = {
    'T1': _T1,
    'T3': _T3_GRADE,
    'T3L1': _T3_GRADE + [('부과기준율', r'부\s*과\s*기\s*준\s*율')],
    'T3L2': _T3_GRADE,                  # the reasoning talks about 중대성 and 부과기준율 by design
    'T4': [('조정 방향', _DIRECTION_RE.pattern), ('조정 비율', r'100\s*분\s*의\s*\d+')],
}
_LEAK_RE = {t: [(label, re.compile(p)) for label, p in pats] for t, pats in _LEAK.items()}


def _snippet(text: str, a: int, b: int) -> str:
    return ' '.join(text[max(0, a - 12):b + 12].split())


def leak_findings(text: str, task: str) -> list[str]:
    """'label: snippet' for each general answer cue of `task` left in `text` (none for T2 and T5)."""
    out = []
    for label, rx in _LEAK_RE.get(task, []):
        for m in rx.finditer(text or ''):
            out.append(f'{label}: {_snippet(text, m.start(), m.end())}')
    if task == 'T1':
        out.extend(f'적용 법 버전: {_snippet(text, a, b)}' for a, b in _law_version_spans(text or ''))
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- the item's own answer

_GRADE_OF = {'매우중대': r'매\s*우\s*중\s*대\s*한', '중대': r'(?<!우)(?<!우\s)중\s*대\s*한\s*위\s*반',
             '중대성약함': r'중\s*대\s*성\s*이\s*약\s*[한함하]'}
_RATE_WORD = re.compile(r'기\s*준\s*율')
_NEAR = 25


def _windows(text: str, rx: re.Pattern) -> list[str]:
    return [text[max(0, m.start() - _NEAR):m.end() + _NEAR] for m in rx.finditer(text)]


_DASH = r'\s*-\s*'


def _article_res(a: str) -> list[re.Pattern]:
    parts = a.split('-')
    out = [re.compile(rf'(?<![\d\-.]){_DASH.join(parts)}(?![\d\-])')]
    # '40조' / '40조에' / '40조 1항', but not '19 조달청' (paragraph 19) or an amount ('40조 원')
    out.append(re.compile(rf'(?<![\d.,]){parts[0]}조(?:(?=[에를은는의와과로및])|(?![가-힣]))'
                          r'(?!\s*(?:원|억|천|\d[\d,.]*\s*(?:억|천|만|원)))'))
    return out


def answer_findings(text: str, task: str, answer: dict) -> list[str]:
    """'label: snippet' for each place where the item's own answer shows in `text`: T1 the article
    numbers (any notation, also mapped old/new), T3 the grade word and the rate next to '기준율', T4 an
    adjustment percentage next to a direction word or a [가림], T5 an answer amount."""
    text, out = text or '', []

    def hit(label, m):
        out.append(f'{label}: {_snippet(text, m.start(), m.end())}')

    if task == 'T1':
        from .codebook import map_article
        arts = set(answer.get('articles') or [])
        arts |= {map_article(a) for a in arts}
        for a in sorted(arts):
            for rx in _article_res(a):
                for m in rx.finditer(text):
                    hit(f'정답 조문 {a}', m)
    elif task in ('T3L1', 'T3L2'):
        g = _GRADE_OF.get(answer.get('gravity'))
        for m in re.finditer(g, text) if g else []:
            hit('정답 등급어', m)
        rate = answer.get('base_rate_pct')
        if rate is not None and any(shows_value('base_rate_pct', rate, w) for w in _windows(text, _RATE_WORD)):
            out.append(f'정답 부과기준율: {rate:g}%')
    elif task == 'T4':
        pcts = {a['pct'] for k in ('adj1', 'adj2', 'final_adj') for a in answer.get(k) or []}
        near = re.compile(rf'{_DIRECTION_RE.pattern}|{re.escape(HIDE)}')
        wins = _windows(text, near)
        for p in sorted(pcts):
            if any(shows_value('pct', p, w) for w in wins):
                out.append(f'정답 조정 비율: {p:g}%')
    elif task in ('T5syn', 'T5orig'):
        for k in ('base', 'after_adj1', 'after_adj2', 'final'):
            v = answer.get(k)
            if v and shows_value('final_amount_krw', v, text):
                out.append(f'정답 금액 {k}: {v:,}')
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- T2

def _date_forms(iso: str) -> list[str]:
    y, m, d = (int(x) for x in iso.split('-'))
    yy = y % 100
    return [f'{y}.{m}.{d}', f'{y}.{m:02d}.{d:02d}', f'{yy:02d}.{m}.{d}', f'{yy:02d}.{m:02d}.{d:02d}',
            f'{y}년{m}월{d}일', f'{y}년{m:02d}월{d:02d}일', f'{y:04d}-{m:02d}-{d:02d}']


def _date_in(sq: str, iso: str) -> bool:
    if not isinstance(iso, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', iso):
        return False
    return any(re.search(rf'(?<!\d){re.escape(f)}(?!\d)', sq) for f in _date_forms(iso))


def _next_day(iso: str) -> str | None:
    try:
        return (date.fromisoformat(iso) + timedelta(days=1)).isoformat()
    except (TypeError, ValueError):
        return None


_END_EVENT = {
    '합의파기일': re.compile(r'(?:합의|결의(?:문)?|협정|약정|공동행위)[^.!?]{0,28}?(?:파기|탈퇴|철수|취소)'
                         r'|파기(?:하|했|되|일)|(?:시장|합의에서)(?:철수|탈퇴)'),
    '실행종료일': re.compile(r'(?:실행|이행|공동행위|위반행위|절차)[^.!?]{0,32}?(?:종료|중단|취소|제외)'
                         r'|(?:실행|이행)종료'),
    '기타': re.compile(r'(?:영업|사업|업등록|지정서)[^.!?]{0,24}?(?:철수|취소|반납|중단)'),
}


def _event_at(text: str, iso: str, end_basis: str, names=(), other_names=()) -> bool:
    cue = _END_EVENT.get(end_basis)
    if not cue or iso is None:
        return False
    dates = list(_DATE_TEXT.finditer(text))
    dates_of_interest = set(_date_forms(iso))
    own, others = [set(map(squash, n)) - {''} for n in (names, other_names)]
    for i, m in enumerate(dates):
        if squash(m[0]).strip("’'.") not in dates_of_interest:
            continue
        a = max(0, m.start() - 75, dates[i - 1].end() if i else 0)
        b = min(len(text), m.end() + 75, dates[i + 1].start() if i + 1 < len(dates) else len(text))
        left = _SENTENCE_BREAK.split(text[a:m.start()])[-1]
        right = _SENTENCE_BREAK.split(text[m.end():b])[0]
        context = squash(left + right)
        if any(n in context for n in others - own) and not any(n in context for n in own):
            continue
        if cue.search(context):
            return True
    return False


def answerable_t2(input_text: str, start: str, end: str, end_basis: str | None = None,
                  *, names=(), other_names=()) -> bool:
    """Require the written start and either the written end or a supported end event the next day."""
    text = input_text or ''
    sq = squash(text)
    return _date_in(sq, start) and (_date_in(sq, end) or
                                    _event_at(text, _next_day(end), end_basis, names, other_names))


def t2_end_derived(input_text: str, end: str, end_basis: str | None = None, *, names=(), other_names=()) -> bool:
    """The written end is absent and the next day's event agrees with the confirmed end basis."""
    text = input_text or ''
    return not _date_in(squash(text), end) and _event_at(text, _next_day(end), end_basis, names, other_names)
