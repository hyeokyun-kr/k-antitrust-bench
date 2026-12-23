"""Split a KFTC decision text into its fixed sections."""
import re
from dataclasses import dataclass

from .numbers import NUMBER

NUM = r'(?:\d|[ⅠⅡⅢⅣⅤ])'
ORDER_HEAD = re.compile(r'^\s*주\s*문\s*$', re.M)
REASON_HEAD = re.compile(r'^\s*이\s*유\s*$', re.M)


def _head(name: str, extra: str = '') -> re.Pattern:
    return re.compile(rf'^[ \t]*{NUM}\s*\.\s*{name}{extra}', re.M)


BASIC_HEAD = _head(r'기\s*초\s*사\s*실')
ILLEG_HEAD = _head(r'(?:사실의\s*인정|위법성\s*판단|사실\s*인정|위법성|인정\s*사실)')
LAW_HEAD = _head(r'위법성\s*판단')  # separate top-level section after a top-level '인정사실'
DISP_HEAD = _head(r'처\s*분')
DISP_ALT = _head(r'(?:시정\s*조치|과\s*징\s*금)')  # fallback when no '처분' heading
CONC_HEAD = _head(r'결\s*론')
FOUND_HEAD = re.compile(r'^[ \t]*가\s*\.\s*(?:인정\s*사실|사실의?\s*인정)', re.M)
NEXT_SUB = re.compile(r'^[ \t]*나\s*\.\s', re.M)
PENALTY_HEAD = re.compile(r'^[ \t]*[가-하]\s*\.\s*과\s*징\s*금', re.M)
PENALTY_SUB = re.compile(r'^[ \t]*(?:\d\)|[가-하]\))\s*과\s*징\s*금', re.M)
PENALTY_ANY = re.compile(r'^[ \t]*[가-하]\s*\.\s*[^\n]*과\s*징\s*금', re.M)
SIGN_HEAD = re.compile(r'공\s*정\s*거\s*래\s*위\s*원\s*회\s*는\s*위\s*와\s*같\s*이\s*의\s*결')
ATTACH_HEAD = re.compile(r'^[ \t]*<?\s*별\s*지', re.M)
PAGE_RE = re.compile(r'=== p\.(\d+) ===')

DATE_TEXT = re.compile(r"(?<!\d)(?:[’']?(?:\d{4}|\d{2})\s*\.\s*\d{1,2}\s*\.\s*\d{1,2}\.?"
                       r'|\d{4}\s*년\s*\d{1,2}\s*월\s*\d{1,2}\s*일'
                       r'|\d{4}-\d{1,2}-\d{1,2})(?!\d)')
_QUOTE_PAGE = re.compile(rf'(?:-[ \t]*\d+[ \t]*-[ \t]*\n?[ \t]*)?{PAGE_RE.pattern}(?:[ \t]*\n)?')
_PAREN_CLAUSE = r'\s*\((?:\d+|[가-하])\)\.?'
_QUOTE_CLAUSE = (rf'(?:[Ⅰ-Ⅹⅰ-ⅹ]|IV|III|II|I|V)\s*\.(?:\s*(?:\d+|[가-하])\s*\.|{_PAREN_CLAUSE})+'
                 rf'|(?<![\w.])\d+\s*\.\s*[가-하]\s*\.(?:{_PAREN_CLAUSE}|\s*\d+\))+')
_TABLE_CELL = rf'(?:[△▲+−-]?[ \t]*{NUMBER}(?:[%％]|원)?|[-–—−])'
_QUOTE_BREAK = re.compile(
    rf'{DATE_TEXT.pattern}|(?i:\bXXXX\s*\.\s*XX\s*\.\s*XX\.?)|{_QUOTE_CLAUSE}|(?<![\w.])\d{{1,3}}\.(?=[ \t])'
    rf'|(?P<stop>^[ \t]*[^.!?\n。]*?[ \t|│]+(?:{_TABLE_CELL}(?:[ \t|│]+{_TABLE_CELL})+|'
    rf'[△▲][ \t]*{NUMBER}[%％])[ \t|│]*$|[.!?。](?!\d)|\n[ \t]*\n)', re.M
)


def quote_sentences(quote: str):
    """Separate prose sentences, skipping numeric table rows, and preserving dates and citations."""
    quote = _QUOTE_PAGE.sub(' ', quote)
    start = 0
    for m in _QUOTE_BREAK.finditer(quote):
        if m.lastgroup == 'stop':
            yield quote[start:m.start()]
            start = m.end()
    yield quote[start:]


@dataclass
class Sections:
    order: str = ''
    basic_facts: str = ''
    found_facts: str = ''
    illegality: str = ''
    disposition: str = ''
    penalty: str = ''
    conclusion: str = ''


def squash(s: str) -> str:
    return ''.join(s.split())


_FORMS = re.compile(r'주식회사|\(주\)|㈜|（주）|유한책임회사|유한회사|합자회사|합명회사|농업회사법인|영농조합법인'
                    r'|사단법인|재단법인')
_QO, _QC = '‘\'"“「『', '’\'"”」』'
_DEF_DIRECT = re.compile(rf'(?:{_FORMS.pattern})?(?:\d{{1,3}}\))?\(이하[{_QO}{_QC}]([^{_QO}{_QC})]{{1,20}})[{_QO}{_QC}][^)]{{0,15}}\)')
_MARKER = re.compile(rf'(?:{_FORMS.pattern})?(\d{{1,3}})\)')


def plain_respondent(text: str) -> str:
    """Whitespace and legal-form words (주식회사, 유한회사, 합자회사, 농업회사법인 ...) removed."""
    return _FORMS.sub('', squash(text or ''))


def defined_short_names(base: str, text_sq: str, *, list_aliases=False) -> set[str]:
    """Short names the decision defines for this respondent next to its full name (R37c'): '세진씨엔씨
    (이하 ‘세진’이라 한다)', '(이하 "세진")', in any quote style, or in the footnote whose marker follows
    the full name ('경기남부레미콘사업협동조합1)' ... '1) 이하 ‘남부조합’이라 한다'). Whitespace-free text."""
    out = set()
    for full in {squash(base), plain_respondent(base)}:
        if len(full) < 2:
            continue
        for m in re.finditer(re.escape(full), text_sq):
            rest = text_sq[m.end():m.end() + 80]
            d = _DEF_DIRECT.match(rest)
            if d:
                out.add(d.group(1))
                continue
            # A footnote may define a list: "가나산업은 ‘가나’, 다라산업은 ‘다라’라 한다".
            named = re.match(rf'(?:은|는)[{_QO}]([^{_QO}{_QC}]{{1,20}})[{_QC}]'
                             r'(?=,|및|(?:이)?라(?:고)?한다)', rest)
            if list_aliases and named:
                out.add(named.group(1))
                continue
            fn = _MARKER.match(rest)
            if fn:
                note = re.search(rf'(?<!\d){fn.group(1)}\)이하[{_QO}{_QC}]([^{_QO}{_QC})]{{1,20}})[{_QO}{_QC}]',
                                 text_sq[m.end():])
                if note:
                    out.add(note.group(1))
    return out


def page_of(text: str, offset: int) -> int:
    pages = PAGE_RE.findall(text[:offset])
    return int(pages[-1]) if pages else 1


def _first(pat: re.Pattern, text: str, start: int, end: int | None = None):
    m = pat.search(text, start, len(text) if end is None else end)
    return m.start() if m else -1


def split_sections(text: str) -> Sections:
    s = Sections()
    n = len(text)
    o = _first(ORDER_HEAD, text, 0)
    r = _first(REASON_HEAD, text, max(o, 0))
    if o >= 0:
        s.order = text[o:r if r >= 0 else n]
    base = r if r >= 0 else 0
    b = _first(BASIC_HEAD, text, base)
    i = _first(ILLEG_HEAD, text, b if b >= 0 else base)
    d = _first(DISP_HEAD, text, i if i >= 0 else (b if b >= 0 else base))
    if d < 0:
        d = _first(DISP_ALT, text, i if i >= 0 else (b if b >= 0 else base))
    c = _first(CONC_HEAD, text, d if d >= 0 else (i if i >= 0 else base))
    marks = [x for x in (b, i, d, c) if x >= 0]

    def nxt(pos: int) -> int:
        later = [x for x in marks if x > pos]
        return min(later) if later else n

    if b >= 0:
        s.basic_facts = text[b:nxt(b)]
    if i >= 0:
        ill = text[i:nxt(i)]
        f = _first(FOUND_HEAD, ill, 0)
        if _head(r'인정\s*사실').match(ill):  # top-level '2. 인정사실 및 근거' then '3. 위법성 판단'
            e = _first(LAW_HEAD, ill, 1)
            e = len(ill) if e < 0 else e
            s.found_facts, s.illegality = ill[:e], ill[e:]
        elif f >= 0:
            e = _first(NEXT_SUB, ill, f + 1)
            e = len(ill) if e < 0 else e
            s.found_facts = ill[f:e]
            s.illegality = ill[:f] + ill[e:]
        else:
            s.illegality = ill
    if d >= 0:
        s.disposition = text[d:nxt(d)]
        p = _first(PENALTY_HEAD, s.disposition, 0)
        if p < 0:
            p = _first(PENALTY_SUB, s.disposition, 0)
        if p < 0:
            p = _first(PENALTY_ANY, s.disposition, 0)
            if p >= 0:  # heading like '가. 시정조치 및 과징금 부과': penalty starts after it
                nl = s.disposition.find('\n', p)
                p = nl + 1 if nl >= 0 else len(s.disposition)
        if p >= 0:
            s.penalty = s.disposition[p:]
    if c >= 0:
        ends = [x for x in (_first(SIGN_HEAD, text, c), _first(ATTACH_HEAD, text, c)) if x >= 0]
        s.conclusion = text[c:min(ends) if ends else n]
    return s
