"""Rule-based extraction of gold answer fields from a KFTC cartel decision.

Conservative by design: a field is filled only when the text states it in a recognised wording AND
the statement can be tied to the respondent. Anything else stays None / [] with no evidence key
(an LLM pass and an independent verifier fill the gaps later). Every filled field carries a quote
copied from the source text (`schema` explains how evidence keys mark a field as decided).

Text handling: page lines (`=== p.N ===`, `- N -`) and footnote blocks are dropped before reading,
words broken across lines are rejoined by matching on whitespace-free text, and every match is
mapped back to source offsets so quotes stay verbatim.
"""
import re
from dataclasses import dataclass, field

from .corpus import Decision
from .schema import Adj, GoldRecord, RespondentGold
from .sections import Sections, squash

NEW_LAW_DATE = '2021-12-30'   # 전부개정 시행일: 옛 제19조 제1항 -> 제40조 제1항

# ---------------------------------------------------------------- small parsers

_SMALL = {'천': 1000, '백': 100, '십': 10, '': 1}
_BIG = (('조', 10 ** 12), ('억', 10 ** 8), ('만', 10 ** 4))
MONEY = r'\d[\d,]*(?:(?:천|백|십)?(?:조|억|만)(?:\d[\d,]*)?(?:천|백|십)?(?:억|만)?(?:\d[\d,]*)?)?원'   # whitespace-free


def parse_krw(s: str) -> int | None:
    """'1,320,000,000원' / '13억 2천만 원' / '31,864백만 원' / '12억원' -> int (None if not money)."""
    t = squash(s).rstrip('원').replace(',', '')
    if not t:
        return None
    if t.isdigit():
        return int(t)
    total, rest = 0, t
    for unit, mul in _BIG:
        m = re.match(rf'(\d*)(천|백|십)?{unit}', rest)
        if m:
            total += (int(m.group(1)) if m.group(1) else 1) * _SMALL[m.group(2) or ''] * mul
            rest = rest[m.end():]
    if rest:
        m = re.fullmatch(r'(\d+)(천|백|십)?', rest)
        if not m:
            return None
        total += int(m.group(1)) * _SMALL[m.group(2) or '']
    return total or None


DATE = r"(?:’|')?(\d{4}|\d{2})\.(\d{1,2})\.(\d{1,2})\.?"   # whitespace-free


def parse_date(s: str) -> str | None:
    """'2021. 5. 17.' / '21. 5. 17.' -> '2021-05-17'."""
    m = re.fullmatch(DATE, squash(s))
    return _iso(*m.groups()) if m else None


def _iso(y: str, mo: str, d: str) -> str | None:
    year = int(y) if len(y) == 4 else 2000 + int(y)
    if not (1990 <= year <= 2100 and 1 <= int(mo) <= 12 and 1 <= int(d) <= 31):
        return None
    return f'{year:04d}-{int(mo):02d}-{int(d):02d}'


HO_LIST = r'((?:제?\d+호|및|또는|,|ㆍ|·|내지|와|과)*)'
ART = re.compile(r'제(\d+)조(?:의\d+)?제(\d+)항' + HO_LIST)


def normalize_article(s: str) -> str:
    """'법 제40조 제1항 제1호' -> '40-1-1' (first article in `s`; '40-1' when no 호)."""
    m = ART.search(squash(s))
    if not m:
        raise ValueError(f'no article in {s!r}')
    ho = re.findall(r'제(\d+)호', m.group(3))
    return f'{m.group(1)}-{m.group(2)}' + (f'-{ho[0]}' if ho else '')


# ---------------------------------------------------------------- text views

PAGE_LINE = re.compile(r'^[ \t]*(?:=== p\.\d+ ===|-[ \t]*\d+[ \t]*-)[ \t]*$')


class View:
    """Characters kept from `src` (page lines / dropped spans removed); text[i] came from src[pos[i]]."""

    def __init__(self, src: str, text: str, pos: list[int]):
        self.src, self.text, self.pos = src, text, pos

    @classmethod
    def of(cls, src: str, start: int, end: int, drop=()):
        chars, pos = [], []
        spans = [s for s in drop if s[1] > start and s[0] < end]
        k, off = 0, start
        for line in src[start:end].splitlines(keepends=True):
            a, off = off, off + len(line)
            if PAGE_LINE.match(line.rstrip('\n')):
                continue
            for j, ch in enumerate(line):
                i = a + j
                while k < len(spans) and spans[k][1] <= i:
                    k += 1
                if k < len(spans) and spans[k][0] <= i:
                    continue
                chars.append(ch)
                pos.append(i)
        return cls(src, ''.join(chars), pos)

    def sub(self, a: int, b: int) -> 'View':
        return View(self.src, self.text[a:b], self.pos[a:b])

    def squashed(self) -> 'View':
        keep = [i for i, ch in enumerate(self.text) if not ch.isspace()]
        return View(self.src, ''.join(self.text[i] for i in keep), [self.pos[i] for i in keep])

    def quote(self, a: int = 0, b: int | None = None) -> str:
        b = len(self.text) if b is None else b
        while a < b and self.text[a].isspace():
            a += 1
        while b > a and self.text[b - 1].isspace():
            b -= 1
        return self.src[self.pos[a]:self.pos[b - 1] + 1] if a < b else ''


def _section_view(src: str, part: str, drop) -> View | None:
    if not part.strip():
        return None
    a = src.find(part)
    return View.of(src, a, a + len(part), drop) if a >= 0 else None


FN_START = re.compile(r'[ \t]*(\d{1,3})\)')
FN_MARK = re.compile(r'(?<=[가-힣A-Za-z)\]』」’”>%○●◇◆□■△▲☆★ㅇ*])(\d{1,3})\)')
FN_MARK_LINE = re.compile(r'[ \t]*(?:\d{1,3}\))+[ \t]*$')


def footnote_spans(text: str) -> list[tuple[int, int]]:
    """Footnote blocks at page bottoms: a line 'N) …' whose marker N appeared earlier on that page
    (or was left over from the previous page) starts a block that runs to the page end."""
    spans, consumed, carry = [], 0, {}
    pages, cur, off = [], [], 0
    for line in text.splitlines(keepends=True):
        if PAGE_LINE.match(line.rstrip('\n')):
            if cur:
                pages.append(cur)
            cur = []
        else:
            cur.append((off, line))
        off += len(line)
    if cur:
        pages.append(cur)
    for page in pages:
        marks = {n: -1 for n in carry}
        carry = {}
        for i, (o, line) in enumerate(page):
            body = line.rstrip('\n')
            m = FN_START.match(body)
            if m and not FN_MARK_LINE.match(body):
                n = int(m.group(1))
                rest = body[m.end():]
                looks_body = re.search(r'[:：]?\s*\d[\d,]*\s*원\s*$', rest) or len(squash(rest)) < 12 and '.' not in rest
                if n in marks and n > consumed and marks[n] < i and not looks_body:
                    spans.append((o, page[-1][0] + len(page[-1][1])))
                    consumed = max(k for k, v in marks.items() if v < i)
                    break
            nums = re.findall(r'(\d{1,3})\)', body) if FN_MARK_LINE.match(body) else FN_MARK.findall(body)
            for k in nums:
                marks.setdefault(int(k), i)
        else:
            carry = {k: v for k, v in marks.items() if k > consumed}
    return spans


# ---------------------------------------------------------------- respondent names

LEGAL_FORM = re.compile(r'주식회사|유한책임회사|유한회사|합자회사|합명회사|\(주\)|㈜|\(유\)|사단법인|재단법인')
MASKED = re.compile(r'[○ㅇ◯●*◇◆□■△▲☆★]')
NAME_END = (r'(?=$|[^가-힣]|은|는|이|가|의|과|와|및|에|을|를|도|등|만|모두|로|으로|께|측|주식회사|'
            r'유한회사|사가|사는|사의|사와|사에)')


def _core(name: str) -> str:
    return LEGAL_FORM.sub('', squash(name)) or squash(name)


def _aliases(names: list[str], text: str) -> list[list[str]]:
    """Strings that name each respondent in running text: the name without its legal form plus short
    names that belong to exactly one respondent -- a table row's first word, or a quoted word that
    is defined as a name ('(이하 ‘X’라 한다)') or follows '피심인'. (A quoted ‘가구’란 … is a product.)"""
    cores = [_core(n) for n in names]
    dup = {c for c in cores if cores.count(c) > 1}
    out = [set() if c in dup else {c} for c in cores]
    flat = squash(text)
    cands = {m.group(1) for m in re.finditer(
        r'^[ \t]*(?:\d{1,3}[ \t]+)?([가-힣A-Za-z][^\s\d]{1,20})[ \t]+[-△▽\d]', text, re.M)}
    for m in re.finditer(r'[‘\'"“]([^’\'"”\n]{2,20})[’\'"”]', text):
        c = squash(m.group(1))
        if re.search(r'이하[‘\'"“]' + re.escape(c) + r'[’\'"”]|피심인[‘\'"“]?' + re.escape(c), flat):
            cands.add(c)
    for c in cands:
        if len(c) < 2:
            continue
        owners = [i for i, k in enumerate(cores) if k == c] or [i for i, k in enumerate(cores) if c in k]
        if len(owners) == 1 and cores[owners[0]] not in dup:
            out[owners[0]].add(c)
    return [sorted(a, key=len, reverse=True) for a in out]


def _find_names(s: str, aliases: list[list[str]]) -> list[tuple[int, int, int]]:
    """Non-overlapping (start, end, respondent index) hits of respondent names in whitespace-free text."""
    pairs = sorted(((a, i) for i, al in enumerate(aliases) for a in al), key=lambda p: -len(p[0]))
    taken = bytearray(len(s))
    hits = []
    for a, i in pairs:
        for m in re.finditer(re.escape(a) + NAME_END, s):
            if any(taken[m.start():m.end()]):
                continue
            taken[m.start():m.end()] = b'\x01' * (m.end() - m.start())
            hits.append((m.start(), m.end(), i))
    return sorted(hits)


# ---------------------------------------------------------------- who a statement is about

GROUP_SEP = re.compile(r'(?:[,，、·ㆍ‘’\'"“”]|및|과|와|그리고|피심인|\([^()]{0,20}\))*')
STRONG = r'을제외한|를제외한|을제외하고|를제외하고|에대해서는|에대하여는|에대하여서는|에대하여|에대해|에대한|에관하여는|에관해서는|의경우|에게는|에게'
GROUP_TAIL = re.compile(
    r'(?:\d{1,3}\))*[’\'"”)]?(?:(등)?(?:상위|하위)?(\d+)?(?:개)?(?:사|사업자|업체)?)?(?:피심인)?(?:들)?'
    r'(' + STRONG + r'|모두|은|는|이|가|의|도|만)')
UNKNOWN_RESP = re.compile(r'피심인(?!들|모두|전원|별|측|이|의|은|는|과|와|에|으로|로|중|간|을|를|도|만|및|,)'
                          r'(?=[가-힣A-Za-z㈜(])')
COUNTED = re.compile(r'(?<![\d가-힣])(\d+)개(?:피심인|사업자|업체|사)(?:들)?(?:' + '|'.join(['은', '는', '의', '과', '와', '에', '이', '가', '모두']) + ')')
ALL_TOKEN = re.compile(r'(나머지|그외의?|그밖의|이외의|외의|제외한(?:\d+개)?)?'
                       r'(?:피심인들(?!중|가운데)|피심인모두|모든피심인|피심인전원)')


@dataclass
class Target:
    pos: int          # where the subject phrase ends
    mode: str         # 'S' named, 'X' all except named, 'O' the others, 'A' all, 'U' unresolvable
    who: frozenset = frozenset()
    strong: bool = False   # scope phrase ('A에 대하여는', 'A의 경우', 'A를 제외한') rather than a plain subject


def _targets(s: str, aliases) -> list[Target]:
    """Subject phrases of a whitespace-free sentence, in order: "피심인 A, B는", "피심인들은",
    "A를 제외한 피심인들은", "나머지 피심인들은", "A 등 3개 피심인들은" (complete only if 3 named) …"""
    hits = _find_names(s, aliases)
    out, used = [], []
    i = 0
    while i < len(hits):
        j = i
        while j + 1 < len(hits) and GROUP_SEP.fullmatch(s, hits[j][1], hits[j + 1][0]):
            j += 1
        who = frozenset(h[2] for h in hits[i:j + 1])
        m = GROUP_TAIL.match(s, hits[j][1])
        if m:
            used.append((hits[i][0], m.end()))
            strong = bool(re.fullmatch(STRONG, m.group(3)))
            if '제외' in m.group(3):
                out.append(Target(m.end(), 'X', who, True))
            elif m.group(1) and not m.group(2) or m.group(2) and int(m.group(2)) != len(who):
                out.append(Target(m.end(), 'U'))          # "A 등 23개 피심인": the list is incomplete
            else:
                out.append(Target(m.end(), 'S', who, strong))
        i = j + 1
    for m in UNKNOWN_RESP.finditer(s):           # '피심인 X는' naming someone this reading does not know
        a = m.end()
        if any(a <= h[0] <= a + 6 for h in hits):
            continue
        t = re.match(r'[^,.]{1,20}?(?:' + STRONG + r'|은|는|이|가|의)', s[a:])
        if t:
            out.append(Target(a + t.end(), 'U'))
    for m in COUNTED.finditer(s):                # '피심인 19개사는', '7개 피심인과 관련하여'
        if not any(a <= m.start() <= b + 8 for a, b in used):
            out.append(Target(m.end(), 'A' if int(m.group(1)) == len(aliases) else 'U'))
    for m in ALL_TOKEN.finditer(s):
        if any(a <= m.start() <= b + 8 for a, b in used):
            continue          # part of "A를 제외한 5개 피심인들은" / "A 등 11개 피심인들은"
        pre = m.group(1) or ''
        strong = bool(re.match(STRONG, s[m.end():]))
        mode = 'U' if pre.startswith('제외') or _qualified(s, m.start()) else 'O' if pre else 'A'
        out.append(Target(m.end(), mode, strong=strong))
    return sorted(out, key=lambda t: t.pos)


MODIFIER_END = set('한된인는던할될른린은진운난')


def _qualified(s: str, p: int) -> bool:
    """'피심인들' at p is narrowed by a relative clause ('입찰에 참여한 피심인들', '2021년 고시 적용대상인
    피심인들'): the word before ends like a verb modifier ('-한', '-인', '-된' …), not '이 사건'."""
    if re.search(r'(?:권|지역|그룹|계열|소속|組)$', s[:p]):      # '영남권 피심인들', '경인권 피심인들'
        return True
    return p > 0 and s[p - 1] in MODIFIER_END and not re.search(r'(?:사건|본건|관련|당해)$', s[:p])


def _pick(targets: list[Target], lo: int, hi: int) -> Target | None:
    """The subject governing a value at `hi`, from the phrases between `lo` (the previous value in
    the sentence) and `hi`: the last scope phrase if later names are only part of it ("A, B, C에
    대하여는 … C는 5차례 …"), or the one subject named; competing subjects give 'U'."""
    win = [t for t in targets if lo <= t.pos <= hi]
    if not win:
        return None
    if len({(t.mode, t.who) for t in win}) == 1:
        return win[-1]
    strong = [j for j, t in enumerate(win) if t.strong]
    if strong:
        t = win[strong[-1]]
        later = win[strong[-1] + 1:]
        if all(t.mode == 'S' and u.mode == 'S' and u.who <= t.who for u in later):
            return t
    return Target(hi, 'U')


def _last_before(targets: list[Target], p: int) -> Target | None:
    best = None
    for t in targets:
        if t.pos <= p:
            best = t
    return best


# ---------------------------------------------------------------- paragraphs, sentences, stages

WRAPPED = re.compile(r'(?:[가-힣]|[\dⅠⅡⅢⅣⅤ]\.)[ \t]*\n[ \t]*$')   # '…도달하였\n다.' / '고시 Ⅳ. 3.\n다. 2)'
SUB_HEAD = re.compile(r'(?:\(\d{1,2}\)|[가-하]\)|\(?[가-하]\))(.{1,24})')
PARA_START = re.compile(r'^[ \t]*(?:\d{1,3}[ \t]+(?=\S)|\(?\d{1,2}\)|\(?[가-하]\)|(?P<letter>[가-하]\.)|\d\.|<\s*표)', re.M)
SENT_END = re.compile(r'(?<=[가-힣]다)\.')
CLAUSE_END = re.compile(r'(?<=[가-힣](?:고|며|나)),')
CLAIM = re.compile(r'주장')
EXCEPTION = re.compile(r'(?:\d{1,3})*(?:다만|단,)')


@dataclass
class Sentence:
    v: View                     # whitespace-free
    para: int
    targets: list[Target]
    scope: Target | None = None     # subject named by the sub-heading above ('(2) 천안아산협의회')
    names: bool = False             # mentions a respondent (as subject or not)


def _sentences(view: View | None, aliases) -> list[Sentence]:
    if view is None:
        return []
    out = []
    starts = [m.start() for m in PARA_START.finditer(view.text)
              if not (m.group('letter') and WRAPPED.search(view.text[max(0, m.start() - 6):m.start()]))]
    bounds = sorted({0, len(view.text), *starts})      # '다.' continuing a wrapped line is no heading
    scope = None
    for pi, (a, b) in enumerate(zip(bounds, bounds[1:])):
        sq = view.sub(a, b).squashed()
        head = SUB_HEAD.fullmatch(sq.text)
        if head:                         # a short sub-heading: it scopes what follows, up to the next one
            hits = _find_names(head.group(1), aliases)
            counted = re.match(r'(\d+)개(?:피심인|사업자|업체|사)', head.group(1))
            scope = (Target(0, 'S', frozenset(h[2] for h in hits)) if hits else
                     Target(0, 'A' if int(counted.group(1)) == len(aliases) else 'U') if counted else None)
        cuts = [0] + [m.end() for m in SENT_END.finditer(sq.text)] + [len(sq.text)]
        for x, y in zip(cuts, cuts[1:]):
            if y > x:
                part = sq.sub(x, y)
                out.append(Sentence(part, pi, _targets(part.text, aliases), scope,
                                    bool(_find_names(part.text, aliases))))
    return out


def _who(sents: list[Sentence], k: int, p: int, lo: int = 0, inherit: bool = True) -> Target | None:
    """Subject of a value at position p of sentence k (lo = end of the previous value there): a
    subject between lo and p, else the last one earlier in the sentence, else (when `inherit`) the
    subject of an earlier sentence of the same paragraph, else None (the sentence names nobody)."""
    t = _pick(sents[k].targets, lo, p) or _last_before(sents[k].targets, lo)
    if t:
        return t
    if inherit:
        for j in range(k - 1, -1, -1):
            if sents[j].para != sents[k].para:
                break
            if CLAIM.search(sents[j].v.text):
                continue
            if sents[j].targets:
                return _pick(sents[j].targets, 0, len(sents[j].v.text))
    if sents[k].scope:
        return sents[k].scope
    if sents[k].names:
        return Target(p, 'U')            # respondents are named, but none as the subject of this value
    return None


def _has_names(sents: list[Sentence]) -> bool:
    return any(t.mode in 'SXOU' for s in sents for t in s.targets)


HEAD = r'^[ \t]*(?:\d{1,3}[ \t]+)*(?:\(?\d{1,2}\)|\(?[가-하]\)|[가-하]\.|\d\.)[ \t]*'   # '47 (3) 2차 조정' too
STAGE_HEADS = {
    'rate': re.compile(HEAD + r'[^\n]{0,25}부\s*과\s*기\s*준\s*율[^\n]{0,12}$', re.M),
    'adj12': re.compile(HEAD + r'1\s*[․·ㆍ‧∙・.,]?\s*(?:및\s*)?2\s*차\s*조\s*정', re.M),
    'adj1': re.compile(HEAD + r'(?:행위\s*요소에\s*의한\s*)?1\s*차\s*조\s*정', re.M),
    'adj2': re.compile(HEAD + r'(?:행위자\s*요소\s*등?에\s*의한\s*)?2\s*차\s*조\s*정', re.M),
    'final': re.compile(HEAD + r'(?:최종\s*)?부\s*과\s*과\s*징\s*금', re.M),
}


def _stages(view: View) -> dict[str, View]:
    """'pre' (산정기준·부과기준율·기간·관련매출액), 'rate', 'adj1', 'adj2', 'adj12', 'final'."""
    marks = []
    for k, pat in STAGE_HEADS.items():
        m = pat.search(view.text)
        if m:
            marks.append((m.start(), k))
    marks = sorted(x for x in marks if not (x[1] == 'adj1' and any(q == x[0] and j == 'adj12' for q, j in marks)))
    adj_pos = [p for p, k in marks if k != 'rate']
    out = {'pre': view.sub(0, min(adj_pos) if adj_pos else len(view.text))}
    for i, (p, k) in enumerate(marks):
        out[k] = view.sub(p, marks[i + 1][0] if i + 1 < len(marks) else len(view.text))
    return out


# ---------------------------------------------------------------- statements -> respondents

@dataclass
class Stmt:
    target: Target | None       # None = the sentence names nobody (generic)
    kind: str                   # 'val' | 'none' (no adjustment) | 'bad' (unreadable: blocks the field)
    value: object
    sent: Sentence
    at: int = 0                 # match position inside the sentence

    @property
    def quote(self) -> str:
        return self.sent.v.quote()


def _resolve(stmts: list[Stmt], n: int, has_names: bool, generic_all: bool,
             combine: bool = False) -> list[list[Stmt] | None]:
    """Per respondent: the statements that apply to it, or None. Statements naming the respondent
    win over statements about 'all'; when `combine` (adjustment lists) a value stated for 'all' next
    to one naming the respondent is ambiguous (added on top, or replaced?) and gives None.
    A generic statement counts as 'all' only if `generic_all` or nobody is named nearby."""
    named = set()
    for s in stmts:
        if s.target and s.target.mode == 'S':
            named |= s.target.who
    spec = [[] for _ in range(n)]
    gen = [[] for _ in range(n)]
    for s in stmts:
        t = s.target
        mode = t.mode if t else ('A' if generic_all or not has_names else 'U')
        if mode == 'U' and n == 1:
            mode = 'A'                       # a lone respondent: whoever is meant, it is this one
        if mode == 'U':
            return [None] * n
        for r in range(n):
            if mode == 'S' and r in t.who or mode == 'X' and r not in t.who or mode == 'O' and r not in named:
                spec[r].append(s)
            elif mode == 'A':
                gen[r].append(s)
    out = []
    for r in range(n):
        if any(s.kind == 'bad' for s in spec[r] + gen[r]):
            out.append(None)
        elif spec[r]:
            out.append(None if combine and any(s.kind == 'val' for s in gen[r]) else spec[r])
        else:
            out.append(gen[r] or None)
    return out


def _one_value(stmts: list[Stmt] | None) -> Stmt | None:
    """The statement of the single distinct value given; None when absent or contradictory."""
    if not stmts or any(s.kind != 'val' for s in stmts):
        return None
    return stmts[0] if len({s.value for s in stmts}) == 1 else None


def _pct(x: str, top: float) -> float | None:
    v = float(x)
    return v if 0 < v <= top else None


def _tight(v: View, m: re.Match) -> bool:
    """Every number in match `m` of whitespace-free view `v` was one token in the source (removing
    whitespace can glue paragraph numbers onto a value: '155 156 3.0%' -> '1551563.0%')."""
    for g in range(1, (m.re.groups or 0) + 1):
        if m.start(g) < 0:
            continue
        for d in re.finditer(r'\d[\d,.]*\d|\d', m.group(g)):
            a, b = m.start(g) + d.start(), m.start(g) + d.end()
            if v.pos[b - 1] - v.pos[a] != b - 1 - a:
                return False
    return True


def _statements(sents: list[Sentence], pattern, value_of, inherit=True) -> list[Stmt]:
    out = []
    for k, s in enumerate(sents):
        if CLAIM.search(s.v.text):
            continue
        lo = 0
        for m in pattern.finditer(s.v.text):
            val = value_of(m) if _tight(s.v, m) else None
            if val is not None:
                out.append(Stmt(_who(sents, k, m.end(), lo, inherit), 'val', val, s, m.start()))
                lo = m.end()
    return out


# ---------------------------------------------------------------- the 주문: names and amounts

FINE_BLOCK = re.compile(r'과\s*징\s*금\s*액(.*?)(?=^[ \t]*[나-하]\s*\.|\Z)', re.S | re.M)
MONEY_SP = r'\d[\d,]*(?:\s*(?:천|백|십)?\s*(?:조|억|만)(?:\s*\d[\d,]*\s*(?:천|백|십)?\s*(?:억|만)?)*)?\s*원'
ITEM_LINE = re.compile(r'[ \t]*(?:(\d{1,2})\)|\(([가-하])\))[ \t]*(.*)')
ITEM_MID = re.compile(r'(?<=[ \t])\d{1,2}\)[ \t]*(?=[^\s\d∼~항])')
ORPHAN = re.compile(r'[ \t]*[:：][ \t]*(?:총\s*)?(' + MONEY_SP + r')[ \t]*')
NAME_AMT = re.compile(r'(?P<name>(?:[^\n:：()]|\([^()\n]*\))+?)[ \t]*(?:[:：][ \t]*)?(?:총\s*)?(?:금\s*)?(?P<amt>'
                      + MONEY_SP + r')[ \t]*')
FINE_ITEM_TAIL = re.compile(r'[:：]?[ \t]*' + MONEY_SP + r'[ \t]*$')
PROSE_ITEM = re.compile(r'경우|소멸|^단\s*,|하여야|한다|이다')
NOT_IN_ITEM = r'(?!다\s*시\s*하\s*여|하\s*여\s*서\s*는|과\s*징\s*금|\n[ \t]*\d+\s*\.)'
PAY_PARA = re.compile(r'피\s*심\s*인\s*((?:' + NOT_IN_ITEM + r'.){0,400}?)\s*(?:은|는)\s*(?:다음\s*)?각\s*호에\s*따라\s*'
                      r'과\s*징\s*금을', re.S)


def _header_names(head: str) -> list[str]:
    """Respondents listed in the decision header ('피 심 인 1. … 2. …'), which precedes the 주문."""
    m = re.search(r'피\s*심\s*인[ \t]*(.*?)(?=^[ \t]*(?:심\s*의\s*종\s*결|주\s*문|원\s*심\s*결)|\Z)', head, re.S | re.M)
    if not m:
        return []
    nums = re.findall(r'^[ \t]*\d{1,2}\.[ \t]*(\S[^\n]*?)[ \t]*$', m.group(1), re.M)
    names = nums or [m.group(1).strip().split('\n')[0].strip()]
    return [re.sub(r'\([^)]*$', '', x).strip() for x in names if x.strip()]   # cut a wrapped '(English'


def _is_masked(name: str) -> bool:
    return bool(MASKED.search(name) or re.search(r'O{2,}|Ｏ{2,}', name))


def _clean_name(s: str) -> str:
    s = re.sub(r'^\s*피\s*심\s*인\s*', '', ' '.join(s.split()))
    return s.strip(' ,.:：')


@dataclass
class OrderFine:
    names: list[str] = field(default_factory=list)
    name_quotes: list[str] = field(default_factory=list)
    amounts: list[int | None] = field(default_factory=list)
    amount_quotes: list[str] = field(default_factory=list)


def _fine_items(ov: View, start: int, a: int, b: int):
    """Items of the 과징금액 block as (name, amount|None, quote) -- no amount when names and amounts
    sit in separate columns --, the total stated on the block's first line (or None) with its
    quote, and whether the block lists several cases (numbering restarts or sub-case headings)."""
    lines, off = [], a
    for ln in ov.text[a:b].split('\n'):
        lines.append((off, ln))
        off += len(ln) + 1
    toks = []   # ('item', text, start, end, two-column?, number|None) | ('orphan', amount, start, end) | ('text', ln, start, end)
    for o, ln in lines:
        m = ITEM_LINE.fullmatch(ln)
        if m and not m.group(3).startswith('항'):
            parts = [p.start() for p in ITEM_MID.finditer(ln, m.start(3))]
            if parts and not PROSE_ITEM.search(ln):     # '1) A 2) B : X원' -- names and amounts in columns
                cuts = [m.start(3)] + parts + [len(ln)]
                for x, y in zip(cuts, cuts[1:]):
                    seg = re.sub(r'^\d{1,2}\)\s*', '', ln[x:y])
                    toks.append(('item', FINE_ITEM_TAIL.sub('', seg), o + x, o + y, True, None))
            else:
                toks.append(('item', m.group(3), o + m.start(3), o + len(ln), False,
                             int(m.group(1)) if m.group(1) else None))
            continue
        m = ORPHAN.fullmatch(ln)
        toks.append(('orphan', parse_krw(m.group(1)), o, o + len(ln)) if m else ('text', ln, o, o + len(ln)))
    out, multi_case, last_no = [], False, 0
    i = 0
    while i < len(toks):
        t = toks[i]
        i += 1
        if t[0] != 'item':
            continue
        _, text, s, e, two_col, no = t
        if no is not None:
            multi_case |= no <= last_no
            last_no = no
        if two_col:
            out.append((text, None, ov.quote(s, e)))
            continue
        text = FN_MARK.sub('', text)
        na = NAME_AMT.fullmatch(text)
        while not na and i < len(toks) and toks[i][0] == 'text' and toks[i][1].strip():
            text, e = text + ' ' + FN_MARK.sub('', toks[i][1]), toks[i][3]     # an item wrapped onto the next line
            na = NAME_AMT.fullmatch(text)
            i += 1
        if na and not PROSE_ITEM.search(na.group('name')):
            out.append((na.group('name'), parse_krw(na.group('amt')), ov.quote(s, e)))
        elif not na and i < len(toks) and toks[i][0] == 'orphan' and (i + 1 >= len(toks) or toks[i + 1][0] != 'orphan'):
            out.append((text, toks[i][1], ov.quote(s, toks[i][3])))     # name, then ': N원' below
            i += 1
        elif PROSE_ITEM.search(text) or len(squash(text)) > 45:
            continue                                      # '단, … 납부의무는 소멸한다' / joint payment
        elif no is not None and next((u for u in toks[i:] if u[0] != 'text'), ('end',))[0:1] == ('item',) \
                and next(u for u in toks[i:] if u[0] != 'text')[5] is None:
            multi_case = True                             # heading of a sub-case listing (가), (나) …
        else:
            out.append((text, None, ov.quote(s, e)))
    head = toks[0] if toks else ('text', '', 0, 0)
    total = head[1] if head[0] == 'orphan' else None
    return out, total, (ov.quote(start, head[3]) if head[0] == 'orphan' else ''), multi_case


def _order_fines(dec: Decision, sec: Sections, drop) -> OrderFine:
    ov = _section_view(dec.text, sec.order, drop)
    if ov is None:
        return OrderFine()
    f = OrderFine()
    blk = FINE_BLOCK.search(ov.text)
    items, total, total_quote, multi_case = (_fine_items(ov, blk.start(), blk.start(1), blk.end(1)) if blk
                                              else ([], None, '', False))
    if items:
        for name, amt, q in items:
            f.names.append(_clean_name(name))
            f.name_quotes.append(q)
            f.amounts.append(amt)
            f.amount_quotes.append(q if amt is not None else '')
        if total is not None and len(items) > 1 and None not in f.amounts and sum(f.amounts) != total:
            f.amounts = [None] * len(items)          # the lines do not add up to the stated total
    else:
        para = PAY_PARA.search(ov.text[:blk.start()] if blk else ov.text)
        if not para:
            return OrderFine()
        header = _header_names(dec.text[:max(dec.text.find(sec.order), 0)])
        raw = re.sub(r'\d{1,3}\)', '', ' '.join(para.group(1).split())).strip()
        if raw in ('', '들'):
            listed = header
        else:
            listed = [_clean_name(x) for x in re.split(r',|및|、', raw) if x.strip()]
            listed = [x if LEGAL_FORM.search(x) else
                      next((h for h in header if squash(x) in squash(h)
                            and sum(squash(x) in squash(g) for g in header) == 1), x) for x in listed]
        f.names = listed
        f.name_quotes = [ov.quote(para.start(), para.end())] * len(listed)
        one = total is not None and len(listed) == 1
        f.amounts = [total] if one else [None] * len(listed)
        f.amount_quotes = [total_quote] if one else [''] * len(listed)
    plain = [squash(x) for x in f.names if not _is_masked(x)]
    dups = {x for x in plain if plain.count(x) > 1}
    if dups and multi_case:                    # the same company in several cases decided together
        keep, seen = [], set()
        for i, nm in enumerate(f.names):
            if _is_masked(nm) or squash(nm) not in seen:
                seen.add(squash(nm))
                keep.append(i)
        for k in ('names', 'name_quotes', 'amounts', 'amount_quotes'):
            setattr(f, k, [getattr(f, k)[i] for i in keep])
        for i, nm in enumerate(f.names):
            if squash(nm) in dups:
                f.amounts[i], f.amount_quotes[i] = None, ''
    return f


# ---------------------------------------------------------------- tables

CAPTION = re.compile(r'^[ \t]*<\s*표[^\n]*$', re.M)
UNIT = re.compile(r'단위\s*[:：]?\s*(천\s*원|백만\s*원|억\s*원|원)')
UNIT_MUL = {'천원': 1000, '백만원': 10 ** 6, '억원': 10 ** 8, '원': 1}
NUM = re.compile(r'(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+)(?![\d,.%])(?!\s*%)')
CONT_LINE = re.compile(r'^[\s\d,.%△▽()\-~∼]+$')


def _table_bodies(view: View):
    """(offset, caption text, lines) of each captioned table; a table runs to the next caption or
    the first line of running prose."""
    caps = list(CAPTION.finditer(view.text))
    for ci, c in enumerate(caps):
        end = caps[ci + 1].start() if ci + 1 < len(caps) else len(view.text)
        lines = view.text[c.start():end].split('\n')
        keep = []
        for ln in lines:
            if keep and len(re.findall(r'[가-힣]', ln)) >= 25 and not re.search(r'\d,\d{3}', ln):
                break
            keep.append(ln)
        yield c.start(), squash(' '.join(lines[:2])), keep


def _tables(view: View, words: tuple[str, ...], not_words: tuple[str, ...] = ()):
    """(unit multiplier, offset, body) for tables whose caption mentions one of `words` and states a unit."""
    for off, cap, lines in _table_bodies(view):
        if not any(w in cap for w in words) or any(w in cap for w in not_words):
            continue
        u = UNIT.search('\n'.join(lines[:4]))
        if u:
            yield UNIT_MUL[squash(u.group(1))], off, '\n'.join(lines)


def _rows(body: str, aliases) -> list[tuple[int, int, int, str]]:
    """(respondent, start, end, row text): lines that start by naming exactly one respondent,
    plus the number-only lines that follow them."""
    lines, off = [], 0
    for ln in body.split('\n'):
        lines.append((off, ln))
        off += len(ln) + 1
    out, i = [], 0
    while i < len(lines):
        o, ln = lines[i]
        sq = squash(ln)
        hits = _find_names(sq, aliases)
        lead = len(re.match(r'\d{0,3}', sq).group(0))
        if len({h[2] for h in hits}) == 1 and hits[0][0] <= lead + 3:
            j = i
            while j + 1 < len(lines) and lines[j + 1][1].strip() and CONT_LINE.match(lines[j + 1][1]):
                j += 1
            end = lines[j][0] + len(lines[j][1])
            out.append((hits[0][2], o, end, body[o:end]))
            i = j + 1
        else:
            i += 1
    return out


def _numbers(row: str) -> list[int]:
    row = re.sub(r'^\s*\d{1,3}\s+(?=\D)', '', row)                         # 연번
    row = FN_MARK.sub(' ', row)                                               # footnote marks 'A사34)'
    row = re.sub(DATE.replace(r'\.', r'\.\s*'), ' ', row)
    row = re.sub(r'[△▽-]?\s*\d+(?:\.\d+)?\s*%', ' ', row)
    return [int(x.replace(',', '')) for x in NUM.findall(row)]


def _row_pcts(views, aliases, n: int) -> list[set[float]]:
    """Percentages shown on table rows of each respondent in the given views."""
    out = [set() for _ in range(n)]
    for v in views:
        if v is not None:
            for _, _, lines in _table_bodies(v):
                for r, _, _, row in _rows('\n'.join(lines), aliases):
                    out[r] |= {float(x) for x in re.findall(r'(\d+(?:\.\d+)?)\s*%', row)}
    return out


# ---------------------------------------------------------------- patterns of the fields

ADJ = re.compile(r'(?:(\d+)분의(\d+(?:\.\d+)?)|(?<![\d.])(\d+(?:\.\d+)?)%)(?:에해당하는금액|에해당하는|에상당하는금액)?'
                 r'(?:을|를)?(?:각각|추가로|추가|더|모두)?(가중|가산|감경|감액|감면)'
                 r'(?=한다|하고|하여|하기로|함|하며|해|하는것|하였|된다|되어|하되)')
ADJ_LIKE = re.compile(r'(?:가중|가산|감경|감액|감면)(?:한다|하기로한다|함)')
NONE = re.compile(r'해당(?:하는|되는)?사항(?:이|은|도)?(?:없|부존재)|(?:조정|가중|감경|감면)?사유(?:가|는|도|에해당하는사항이)?없'
                  r'|사유에해당하지(?:아니|않)|(?:가중|감경|조정|가산|감액)하지(?:아니|않)|적용하지(?:아니|않)'
                  r'|산정기준(?:과|와)동일|그대로[^.]{0,20}산정기준으로')
# words showing that an adjustment sentence belongs to another stage (a missed heading)
OTHER_STAGE = {
    'adj1': re.compile(r'1차조정산정기준|1차조정된|2차조정|조사단계|협력|자진시정|행위자요소|부과과징금'),
    'adj2': re.compile(r'2차조정산정기준의|2차조정된|위반기간|위반행위의?기간|위반횟수|위반행위의?횟수|현실적부담능력|부과과징금'),
    'final_adj': re.compile(r'1차조정(?!산정기준)|위반기간|위반행위의?기간|위반횟수|위반행위의?횟수|조사단계|협력|자진시정'),
}
NONE_OTHER = {
    'adj1': re.compile(r'2차조정|행위자요소|부과과징금'),
    'adj2': re.compile(r'1차조정(?!산정기준)|행위요소에|부과과징금'),
    'final_adj': re.compile(r'1차조정사유|2차조정사유|행위자?요소'),
}
ADJ1_CUE = re.compile(r'위반기간|위반행위의?기간|기간및횟수|위반횟수|위반행위의?횟수|벌점|과거\d+년|위반전력|1차조정(?!산정기준|된)')
ADJ2_CUE = re.compile(r'2차조정|1차조정산정기준|1차조정된|조사|협력|자진시정|시정하|주도|권유|방해|보복|소극|가담|심리|심의|진술|인정하')
GRAVITY = re.compile(r'(매우중대한위반행위|중대성이약한위반행위|중대한위반행위)'
                     r'(?![’\'"”]?(?:로|에|라고)?(?:보기|볼수|해당한다고보기|해당하지))')
GRAVITY_MAP = {'매우중대한위반행위': '매우중대', '중대한위반행위': '중대', '중대성이약한위반행위': '중대성약함'}
RATE = re.compile(r'(?<![\d.～~∼〜\-])(\d+(?:\.\d+)?)%(?:의|인)?부과기준율(?:을|로|이)?(?:각각)?(?:적용|정하|결정)(?!하기로하되)'
                  r'|부과기준율(?:은|을|로)?(?:각각)?(\d+(?:\.\d+)?)%(?:를|을|로)?(?:각각)?(?:적용|정하|결정|곱|로한다|이다)')
FIXED = re.compile(r'(' + MONEY + r')(?:을|를)(?:기본)?산정기준(?:으로|금액으로)(?:정한다|한다|정하|하기로|결정|정함)'
                   r'|산정기준(?:은|을)(' + MONEY + r')(?:으로|로)(?:정한다|한다|결정)')
START = re.compile(DATE + r'(?:\([^()]{0,20}\))?(?:을|를|로|으로)[가-힣]{0,14}?(?:개시일|시기)(?:로|으로)'
                   r'(?:본다|보는것이타당|한다|정한다|판단|봄|보아)'
                   r'|(?:개시일|시기)(?:은|는)(?:[가-힣]{0,12}인)?' + DATE + r'(?:로본다|으로본다|이다|로한다)')
END = re.compile(DATE + r'(?:\([^()]{0,20}\))?(?:을|를|로|으로)[가-힣]{0,14}?(?:종료일|종기)(?:로|으로)'
                 r'(?:본다|보는것이타당|한다|정한다|판단|봄|보아)'
                 r'|(?:종료일|종기)(?:은|는)(?:[가-힣]{0,12}인)?' + DATE + r'(?:로본다|으로본다|이다|로한다|까지로)')
ROUND = re.compile(r'((?:\d[\d,]*)?(?:천|백|십)?(?:만|억)?)원(?:단위)?(?:미만|이하)(?:의금액|금액)?(?:을|은|는|를|의)?'
                   r'(?:버|절사|절삭)')
SALES = re.compile(r'(' + MONEY + r')(?:을|를|이)[가-힣]{0,15}?관련매출액으로(?:본다|한다|산정한다|하여|산정하여)')
ART_ANY = re.compile(ART.pattern + r'|(?:같은|동)항' + HO_LIST.replace('*)', '+)'))
ART_NEGATED = re.compile(r'[^.]{0,6}(?:위반되는지|위반된다고보기|해당한다고보기|위반되지|해당하지|여부)')


FOOTNOTE_LED = re.compile(r'\d{1,3}\)\s*위\s*<표')      # '34) 위 <표 6> …': a note on one table line


def _adjustments(view: View | None, aliases, n: int, stage: str) -> list[list[Stmt] | None]:
    """Per respondent, the statements of one adjustment stage ('adj1' | 'adj2' | 'final_adj');
    `view` may be a combined '1·2차 조정' part, whose clauses are sorted by cue words."""
    if view is None:
        return [None] * n
    combined = stage != 'final_adj' and STAGE_HEADS['adj12'].match(view.text) is not None
    sents = _sentences(view, aliases)
    stmts = []

    def add(k, s, at, end, kind, value):
        nonlocal lo
        who = _who(sents, k, at, lo)
        if who is None and EXCEPTION.match(s.v.text):
            who = Target(at, 'U')        # '다만 …': an exception for someone this reading cannot tell
        stmts.append(Stmt(who, kind, value, s, at))
        lo = end

    for k, s in enumerate(sents):
        txt = s.v.text
        if CLAIM.search(txt) or FOOTNOTE_LED.match(txt):
            continue
        lo = 0
        cuts = [0] + [m.end() for m in CLAUSE_END.finditer(txt)] + [len(txt)]
        for ca, cb in zip(cuts, cuts[1:]):
            clause = txt[ca:cb]
            if combined:
                both = re.search(r'1[․·ㆍ‧∙・.,]?2차|1차및2차', clause)
                c1, c2 = bool(ADJ1_CUE.search(clause)), bool(ADJ2_CUE.search(clause))
            hits = [m for m in ADJ.finditer(clause) if _tight(s.v.sub(ca, cb), m)]
            for m in hits:
                kind = 'val'
                if combined:
                    if c1 == c2:
                        kind = 'bad'
                    elif c1 != (stage == 'adj1'):
                        lo = ca + m.end()
                        continue
                elif OTHER_STAGE[stage].search(clause):
                    kind = 'bad'
                if m.group(1) and m.group(1) != '100':      # '10분의 1' etc. is not a stage form
                    continue
                pct = float(m.group(3)) if m.group(3) else float(m.group(2))
                if not 0 < pct <= 100:
                    continue
                d = '+' if m.group(4) in ('가중', '가산') else '-'
                add(k, s, ca + m.start(), ca + m.end(), kind, Adj(s.v.quote(), '', d, pct))
            if hits:
                continue
            m = NONE.search(clause) or ADJ_LIKE.search(clause)
            if not m:
                continue
            kind = 'none' if m.re is NONE else 'bad'
            if kind == 'none' and not combined and NONE_OTHER[stage].search(clause):
                lo = ca + m.end()
                continue
            if kind == 'none' and combined and not both:
                one = '1차' in clause and '2차' not in clause
                two = '2차' in clause and not re.search(r'1차(?!조정산정기준|조정된)', clause)
                if not (one or two):
                    kind = 'bad'
                elif (stage == 'adj1') != one:
                    lo = ca + m.end()
                    continue
            add(k, s, ca + m.start(), ca + m.end(), kind, None)
    out = []
    for got in _resolve(stmts, n, _has_names(sents), generic_all=False, combine=True):
        adjs = [s.value for s in got or [] if s.kind == 'val']
        # the same step twice: a repeated mention or two reasons? leave it to the LLM pass
        out.append(None if got is None or len({(a.direction, a.pct) for a in adjs}) < len(adjs) else got)
    return out


# ---------------------------------------------------------------- field readers

@dataclass
class _Ctx:
    """What the field readers share for one decision."""
    dec: Decision
    sec: Sections
    drop: list[tuple[int, int]]
    resp: list[RespondentGold]
    ev: dict[str, str]
    aliases: list[list[str]]
    pen: View | None            # the penalty part, cut into stages in `st`
    st: dict[str, View]
    pre_s: list[Sentence]
    rate_s: list[Sentence]

    @property
    def n(self) -> int:
        return len(self.resp)

    def put(self, i: int, key: str, value, quote: str):
        setattr(self.resp[i], key, value)
        self.ev[f'respondents[{i}].{key}'] = quote


def _read_rounding(c: _Ctx) -> int | None:
    units = {}
    for s in _sentences(c.st.get('final') or c.pen, c.aliases):
        for m in ROUND.finditer(s.v.text):
            g = m.group(1) or ''
            u = parse_krw((g if g[:1].isdigit() else '1' + g) + '원')
            if u and u >= 10:
                units.setdefault(u, s.v.quote())
    if len(units) != 1:
        return None
    unit, c.ev['rounding_unit_krw'] = next(iter(units.items()))
    return unit


def _read_amounts(c: _Ctx, fines: OrderFine, rounding: int | None):
    """The 주문 amount is binding. A 부과과징금 table row reading differently (per-case tables,
    a wrong unit label) is kept as a flag under '…final_amount_krw@table', never used instead."""
    table_amt = [{} for _ in range(c.n)]
    if 'final' in c.st:
        for mul, off, body in _tables(c.st['final'], ('부과과징금', '최종과징금')):
            for r, a, b, row in _rows(body, c.aliases):
                nums = _numbers(row)
                if nums and (rounding is None or nums[-1] * mul % rounding == 0):
                    table_amt[r].setdefault(nums[-1] * mul, c.st['final'].quote(off + a, off + b))
    for i in range(c.n):
        o, tv = fines.amounts[i], table_amt[i]
        if o is None:
            continue
        c.put(i, 'final_amount_krw', o, fines.amount_quotes[i])
        t = next(iter(tv)) if len(tv) == 1 else None
        if t is not None and t != o:
            c.ev[f'respondents[{i}].final_amount_krw@table'] = tv[t]


def _read_base(c: _Ctx):
    """Fixed base amount, or base rate; and gravity (the one tied to the applied rate)."""
    fixed = _resolve(_statements(c.pre_s, FIXED, lambda m: parse_krw(m.group(1) or m.group(2))),
                     c.n, _has_names(c.pre_s), False)
    rates = _resolve(_statements(c.rate_s, RATE, lambda m: _pct(m.group(1) or m.group(2), 20), inherit=False),
                     c.n, False, True)
    shown = _row_pcts([c.st.get('pre')], c.aliases, c.n)
    grav_all = {}
    for s in c.rate_s:
        if not CLAIM.search(s.v.text):
            for m in GRAVITY.finditer(s.v.text):
                grav_all.setdefault(GRAVITY_MAP[m.group(1)], s.v.quote())
    for i in range(c.n):
        fx = _one_value(fixed[i])
        rt = _one_value(rates[i])
        if fx and (re.search(r'각입찰|입찰별|건별', fx.sent.v.text) or rt and (fx.target is None or fx.target.mode == 'A')):
            fx = rt = None           # a fixed amount per bid next to a rate: the base is mixed, leave it
        if fx:
            c.put(i, 'base_fixed_krw', fx.value, fx.quote)
            rt = None
        if rt and not shown[i] - {rt.value}:          # a table row showing another rate blocks it
            c.put(i, 'base_rate_pct', rt.value, rt.quote)
        else:
            rt = None
        g = None
        if rt:
            near = [m for m in GRAVITY.finditer(rt.sent.v.text) if m.start() < rt.at]
            if near:
                g = (GRAVITY_MAP[near[-1].group(1)], rt.quote)
        if g is None and len(grav_all) == 1:
            g = next(iter(grav_all.items()))
        if g:
            c.put(i, 'gravity', *g)


def _read_adjustments(c: _Ctx):
    """adj1 / adj2 / final_adj; a table row showing a percentage the text reading did not give
    blocks all three for that respondent."""
    shown = _row_pcts([c.st.get(k) for k in ('adj1', 'adj2', 'adj12', 'final')], c.aliases, c.n)
    stages = {
        'adj1': _adjustments(c.st.get('adj1') or c.st.get('adj12'), c.aliases, c.n, 'adj1'),
        'adj2': _adjustments(c.st.get('adj2') or c.st.get('adj12'), c.aliases, c.n, 'adj2'),
        'final_adj': _adjustments(c.st.get('final'), c.aliases, c.n, 'final_adj'),
    }
    for i in range(c.n):
        got = {k: v[i] for k, v in stages.items()}
        said = {s.value.pct for v in got.values() if v for s in v if s.kind == 'val'}
        if shown[i] - said - {c.resp[i].base_rate_pct}:
            continue
        for k, stm in got.items():
            if stm is not None:
                c.put(i, k, [s.value for s in stm if s.kind == 'val'], stm[0].quote)


# a table or sentence that gives the period per respondent, or a 'earlier/later day' exception:
# a general "…을 종료일로 본다" then holds only for some respondents, so start/end stay None
PERIOD_PER_RESP = re.compile(r'[<〈]\s*표\s*\d+\s*[>〉]\s*(?:\S+\s){0,3}?피심인별[^\n<]{0,25}?(?:종료일|종기|시기|개시일|기간)')
PERIOD_EXCEPTION = re.compile(r'이보다\s*(?:빠른|늦은)\s*날')


def _period_is_per_respondent(c: _Ctx) -> bool:
    return bool(PERIOD_PER_RESP.search(c.dec.text) or PERIOD_EXCEPTION.search(c.dec.text))


def _read_period(c: _Ctx):
    if _period_is_per_respondent(c):
        return
    for key, pat in (('start', START), ('end', END)):
        stm = _statements(c.pre_s, pat, lambda m: _iso(*[g for g in m.groups() if g is not None][:3]))
        word = r'(?:개시일|시기)' if key == 'start' else r'(?:종기|종료일)'
        named = re.compile(word + r'(?:은|는)(?:[가-힣]{0,12}인)?' + DATE)
        for x in stm:                    # 'A 및 B를 각 종기로', '…개시일은 X로, …개시일은 Y로': several at once
            t = x.sent.v.text
            dates = {m.groups()[:3] for m in named.finditer(t)} | {m.groups()[:3] for m in pat.finditer(t)
                                                                     if m.group(1)}
            if (re.search(DATE + r'(?:및|,|과|와)$', t[:x.at]) or re.match(DATE + r'\S{0,6}각', t[x.at:])
                    or len(dates) > 1):
                x.target = Target(x.at, 'U')
        for i, got in enumerate(_resolve(stm, c.n, _has_names(c.pre_s), generic_all=True)):
            one = _one_value(got)
            if one:
                c.put(i, key, one.value, one.quote)


def _read_sales(c: _Ctx):
    """A table captioned 관련매출액 (unit 원), or "N원을 … 관련매출액으로 본다". Kept only when the
    final fine is a plausible share of it (0.05~2 x sales x rate): per-bid or per-case tables
    otherwise slip in values that are not the respondent's related sales."""
    if 'pre' not in c.st:
        return
    vals = [{} for _ in range(c.n)]
    for mul, off, body in _tables(c.st['pre'], ('관련매출액',), ('산정기준', '부과기준율')):
        for r, a, b, row in _rows(body, c.aliases):
            nums = _numbers(row)
            if mul == 1 and len(nums) == 1 and nums[0] >= 1000 and re.search(r'\d,\d{3}', row):
                vals[r].setdefault(nums[0], c.st['pre'].quote(off + a, off + b))
            elif nums:
                vals[r].setdefault(None, '')            # a row this reading cannot use
    stated = _resolve(_statements(c.pre_s, SALES, lambda m: parse_krw(m.group(1))), c.n, _has_names(c.pre_s), False)
    for i in range(c.n):
        one = _one_value(stated[i])
        if one:
            vals[i].setdefault(one.value, one.quote)
        x = c.resp[i]
        if len(vals[i]) == 1 and None not in vals[i] and x.final_amount_krw and x.base_rate_pct:
            sales, q = next(iter(vals[i].items()))
            if 0.05 <= x.final_amount_krw / (sales * x.base_rate_pct / 100) <= 2:
                c.put(i, 'related_sales_krw', sales, q)


def _read_articles(c: _Ctx) -> str:
    """Violated articles from the 결론 only; returns the law regime ('old19' | 'new40')."""
    regimes, stmts = set(), []
    for s in _sentences(_section_view(c.dec.text, c.sec.conclusion, c.drop), c.aliases):
        prev, lo = None, 0
        for m in ART_ANY.finditer(s.v.text):
            if m.group(1):
                jo, hang, hos = m.group(1), m.group(2), m.group(3)
                prev = (jo, hang)
            elif prev:
                (jo, hang), hos = prev, m.group(4)
            else:
                continue
            if jo not in ('19', '40', '26', '51') or ART_NEGATED.match(s.v.text, m.end()):
                continue
            arts = tuple(f'{jo}-{hang}-{h}' for h in re.findall(r'제(\d+)호', hos)) or (f'{jo}-{hang}',)
            regimes.add('old19' if jo in ('19', '26') else 'new40')
            who = _pick(s.targets, lo, m.start())
            if who is None and re.search(r'[가-힣A-Za-z0-9]의(?:위|행위|이사건)', s.v.text[lo:m.start()]):
                who = Target(m.start(), 'U')              # a subject this reading does not know
            stmts.append(Stmt(who or _last_before(s.targets, lo), 'val', arts, s, m.start()))
            lo = m.end()
    # one set of articles stated: every fined respondent violated exactly that, whoever the subject is
    per = [stmts] * c.n if len({s.value for s in stmts}) == 1 else _resolve(stmts, c.n, True, generic_all=True)
    for i, got in enumerate(per):
        if got:
            c.put(i, 'articles', list(dict.fromkeys(a for s in got for a in s.value)), got[0].quote)
    if len(regimes) == 1:
        c.ev['law_regime'] = stmts[0].quote
        return regimes.pop()
    return 'new40' if c.dec.date >= NEW_LAW_DATE else 'old19'   # none, or old and new law together


# ---------------------------------------------------------------- main entry

def extract_rules(dec: Decision, sec: Sections) -> GoldRecord:
    drop = footnote_spans(dec.text)
    fines = _order_fines(dec, sec, drop)
    ev = {f'respondents[{i}].name': q for i, q in enumerate(fines.name_quotes) if q}
    aliases = _aliases(fines.names, dec.text)
    pen = _section_view(dec.text, sec.penalty, drop) or _section_view(dec.text, sec.disposition, drop)
    st = _stages(pen) if pen else {}
    pre_s = _sentences(st.get('pre'), aliases)
    rate_s = _sentences(st['rate'], aliases) if 'rate' in st else pre_s
    c = _Ctx(dec, sec, drop, [RespondentGold(name=nm) for nm in fines.names], ev, aliases, pen, st, pre_s, rate_s)
    rounding = _read_rounding(c)
    _read_amounts(c, fines, rounding)
    _read_base(c)
    _read_adjustments(c)
    _read_period(c)
    _read_sales(c)
    law_regime = _read_articles(c)
    return GoldRecord(dec.decision_no, law_regime, rounding, c.resp, ev, 'rules')


RESP_FIELDS = ('name', 'final_amount_krw', 'articles', 'start', 'end', 'gravity', 'base_rate_pct',
               'base_fixed_krw', 'adj1', 'adj2', 'final_adj', 'related_sales_krw')


def fill_rates(recs: list[GoldRecord]) -> list[tuple[str, int, int]]:
    """(field, filled, total) -- a field is filled when its evidence key exists (so an empty
    adjustment list counts only if the text said 'no adjustment')."""
    resps = [(r, i) for r in recs for i in range(len(r.respondents))]
    rows = [(f, sum(f'respondents[{i}].{f}' in r.evidence for r, i in resps), len(resps)) for f in RESP_FIELDS]
    rows.append(('base_rate_pct|base_fixed_krw', sum(f'respondents[{i}].base_rate_pct' in r.evidence or
                                                     f'respondents[{i}].base_fixed_krw' in r.evidence
                                                     for r, i in resps), len(resps)))
    rows.append(('rounding_unit_krw', sum('rounding_unit_krw' in r.evidence for r in recs), len(recs)))
    rows.append(('law_regime (본문)', sum('law_regime' in r.evidence for r in recs), len(recs)))
    return rows
