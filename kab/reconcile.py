"""Compare the rule and LLM gold records field by field, then settle every field: auto-confirmed or
sent to the human review queue.

Value equality lives here, in one place (``parse_value`` / ``canonical`` / ``same_value``), and is
used by ``compare``, by the verifier's judge (verify_codex) and by ``settle``:
amounts and rates compare as numbers, dates as 'YYYY-MM-DD' strings, articles as sets, adjustment
lists as multisets of (code, direction, pct) -- order does not count, a repeated item does (R19) --
where the code is ``classify_reason(reason_text)`` on both sides (R3: rule records keep reason_code ''
on disk).

A field is known only when its value is not None and its evidence key exists (R13: an empty list
without its evidence key is unknown, never an agreeing "no adjustment").

Respondents are paired by name with spaces removed and 주식회사 / (주) / ㈜ treated as equal; a name
left over is paired once more ignoring bracket notes such as "(신설법인)" and dots or commas, but only
when that loose name occurs once on each side (R20). An LLM respondent without a name is paired by
position only when both sides list the same number of respondents.

Auto-confirming needs evidence the verifier found itself (R22, ``written_forms`` / ``shows_value``):
a quote of at least MIN_QUOTE_CHARS characters that is in the source and, for amounts, rates, dates
and the rounding unit, shows the value as decisions write it. For adjustment lists the reader's
quote must show each item's reason code in a sentence containing its percentage.
"""
import random
import re
import unicodedata
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Mapping

from .codebook import (END_BASIS, START_BASIS, classify_reason, reason_name_pattern, reason_rate_codes,
                       reason_sentences)
from .evidence import quote_in_squashed
from .gold_llm import GRAVITIES, REGIMES, _articles, _date, _float, _int
from .numbers import PERCENTAGE, currency_tokens, percentage_value
from .schema import Adj, GoldRecord
from .sections import DATE_TEXT as _DATE_TEXT
from .sections import defined_short_names, quote_sentences, squash

DECISION_FIELDS = ('law_regime', 'rounding_unit_krw')
RESP_FIELDS = ('final_amount_krw', 'articles', 'start', 'start_basis', 'end', 'end_basis', 'gravity',
               'base_rate_pct', 'base_fixed_krw', 'adj1', 'adj2', 'final_adj', 'related_sales_krw')
AMOUNT_FIELDS = frozenset({'final_amount_krw', 'base_fixed_krw', 'related_sales_krw', 'rounding_unit_krw'})
DATE_FIELDS = frozenset({'start', 'end'})
ADJ_FIELDS = frozenset({'adj1', 'adj2', 'final_adj'})
CHOICES = {'gravity': GRAVITIES, 'start_basis': START_BASIS, 'end_basis': END_BASIS, 'law_regime': REGIMES}
STATUSES = ('agree', 'disagree', 'rule_missing', 'llm_missing', 'both_missing')
SEED = 20261123                 # candidate order in the review queue


# ---------------------------------------------------------------- value equality

def _article_order(a: str) -> tuple:
    return tuple(int(x) for x in a.split('-'))


def _adj_list(raw, respondent: str | None) -> list[dict] | None:
    if not isinstance(raw, list):
        return None
    out = []
    for a in raw:
        if isinstance(a, Adj):
            text, d, pct = a.reason_text, a.direction, _float(a.pct)
        elif isinstance(a, dict):
            text, d, pct = a.get('reason_text'), a.get('direction'), _float(a.get('pct'))
        else:
            return None
        if not isinstance(text, str) or not text.strip() or d not in ('+', '-') or pct is None:
            return None
        out.append({'reason_text': text, 'reason_code': classify_reason(text, pct=pct, respondent=respondent),
                    'direction': d, 'pct': pct})
    return out


_CALENDAR = re.compile(r'(\d{4})(?:년|[/.-])(\d{1,2})(?:월|[/.-])(\d{1,2})일?\.?')


def _calendar_date(raw) -> str | None:
    if not isinstance(raw, str):
        return None
    try:
        if m := _CALENDAR.fullmatch(squash(raw)):
            return date(*map(int, m.groups())).isoformat()
        value = _date(raw)
        return date.fromisoformat(value).isoformat() if value else None
    except ValueError:
        return None


def parse_value(field: str, raw, *, respondent: str | None = None) -> Any:
    """`raw` (a record value, or a looser form such as '312,000,000원', '2.0%', '2021. 5. 17.') in the
    standard JSON-ready form of `field`; None when unknown or unreadable. Adjustment lists become
    dicts whose reason_code is classify_reason(reason_text), whatever code they carried."""
    if raw is None:
        return None
    if field in AMOUNT_FIELDS:
        return _int(raw)
    if field == 'base_rate_pct':
        return _float(raw)
    if field in DATE_FIELDS:
        return _calendar_date(raw)
    if field == 'articles':
        arts = _articles([raw] if isinstance(raw, str) else raw)
        return sorted(arts, key=_article_order) if arts else None
    if field in CHOICES:
        v = squash(raw) if isinstance(raw, str) else None
        return v if v in CHOICES[field] else None
    if field in ADJ_FIELDS:
        return _adj_list(raw, respondent)
    raise ValueError(f'unknown field {field!r}')


def canonical(field: str, value, *, respondent: str | None = None) -> Any:
    """Hashable comparison key of a value (None when unknown)."""
    v = parse_value(field, value, respondent=respondent)
    if v is None:
        return None
    if field == 'base_rate_pct':
        return round(v, 6)
    if field == 'articles':
        return frozenset(v)
    if field in ADJ_FIELDS:
        return tuple(sorted((a['reason_code'], a['direction'], round(a['pct'], 6)) for a in v))
    return v


def same_value(field: str, a, b, *, respondent: str | None = None) -> bool:
    """True when both are known and equal for this field type (unknown never equals unknown)."""
    ca = canonical(field, a, respondent=respondent)
    return ca is not None and ca == canonical(field, b, respondent=respondent)


# ---------------------------------------------------------------- written forms (R22)

MIN_QUOTE_CHARS = 6             # after removing whitespace; shorter quotes prove nothing ('시장에서')
FORM_FIELDS = frozenset({'final_amount_krw', 'base_fixed_krw', 'related_sales_krw', 'rounding_unit_krw',
                         'base_rate_pct', 'start', 'end'})
_UNIT_NAMES = {1000: '천', 10 ** 4: '만', 10 ** 5: '십만', 10 ** 6: '백만', 10 ** 7: '천만', 10 ** 8: '억'}


def _krw_forms(v: int) -> list[str]:
    out = [f'{v:,}', str(v)]
    if v % 10 ** 4 == 0:
        eok, man = divmod(v // 10 ** 4, 10 ** 4)
        if eok and man:
            out += [f'{eok:,}억{man:,}만', f'{eok}억{man}만']
            if man % 1000 == 0:
                out.append(f'{eok}억{man // 1000}천만')
        elif eok:
            out += [f'{eok:,}억', f'{eok}억']
        else:
            out += [f'{man:,}만', f'{man}만']
            if man % 1000 == 0 and man < 10 ** 4:
                out.append(f'{man // 1000}천만')
    if v % 10 ** 6 == 0:
        out += [f'{v // 10 ** 6:,}백만', f'{v // 10 ** 6}백만']
    if v % 1000 == 0:
        out.append(f'{v // 1000:,}천')
    return out


def _rounding_forms(v: int) -> list[str]:
    out = [f'{v:,}원', f'{v}원']
    if v in _UNIT_NAMES:
        out += [f'{_UNIT_NAMES[v]}원', f'1{_UNIT_NAMES[v]}원']
    if v % 10 ** 4 == 0 and v > 10 ** 4:
        out.append(f'{v // 10 ** 4:,}만원')
    return out


def _pct_forms(p: float) -> list[str]:
    g = f'{p:g}'
    return [f'{g}%', f'{p:.1f}%', f'{g}％', f'100분의{g}', f'{g}퍼센트']


def _date_forms(iso: str) -> list[str]:
    y, m, d = (int(x) for x in iso.split('-'))
    return [f'{y}.{m}.{d}', f'{y}.{m:02d}.{d:02d}', f'{y % 100:02d}.{m}.{d}', f'{y}년{m}월{d}일',
            f'{y:04d}-{m:02d}-{d:02d}']


def written_forms(field: str, value) -> list[str]:
    """Ways a decision writes `value` (whitespace removed), e.g. 312,000,000 / 3억1,200만 / 312백만;
    2% / 2.0% / 100분의2; 2021.5.17 / 2021년5월17일. `field` 'pct' is an adjustment percentage."""
    v = parse_value('base_rate_pct' if field == 'pct' else field, value)
    if v is None:
        return []
    if field == 'rounding_unit_krw':
        forms = _rounding_forms(v)
    elif field in AMOUNT_FIELDS:
        forms = _krw_forms(v)
    elif field in ('base_rate_pct', 'pct'):
        forms = _pct_forms(v)
    elif field in DATE_FIELDS:
        forms = _date_forms(v)
    else:
        raise ValueError(f'no written forms for {field!r}')
    return list(dict.fromkeys(forms))


_DATE_CUE = re.compile(r'(?P<start>부터|개\s*시|시\s*작|합의(?:한\s*날|일)|실행한\s*날|시\s*기)'
                       r'|(?P<end>까지|종\s*료|종\s*기|파기|중단|탈퇴|현장\s*조사일)')
_START_COLUMN = r'시\s*기|(?:개\s*시|시\s*작|합의)\s*일'
_END_COLUMN = r'종\s*기|(?:종\s*료|파기|중단|탈퇴)\s*일'
_DATE_SUBJECT = re.compile(rf'(?:(?P<start>{_START_COLUMN})|(?P<end>{_END_COLUMN}))\s*[은는]')
_DATE_SENTENCE_BREAK = re.compile(r'[.!?。](?=\s|$)|\n[ \t]*\n')
_DATE_COLUMN = re.compile(rf'(?<![가-힣])(?:(?P<start>{_START_COLUMN})|(?P<end>{_END_COLUMN}))(?![가-힣])')
_TABLE_HEADER_REST = re.compile(r'(?:[\s|│·ㆍ/]|연번|순번|번호|구\s*분|피심인(?:명)?|사업자(?:명)?|'
                                r'(?:업체|회사|사건)(?:명)?|이름|대상|위반행위|공동행위|비고|관련매출액|기간)*')
_TABLE_NOTE = re.compile(r'\([^()\n]*\)|（[^（）\n]*）')
_TABLE_DIVIDER = re.compile(r'\s*(?:[|│][|│ :\-]+[|│]|[-─━]+)\s*')
_TABLE_BOUNDARY = re.compile(r'^\s*(?:[<〈＜]\s*(?:각주\s*)?표|(?:각주\s*)?표\s*\d|===|-\s*\d+\s*-)')
_DATE_PROSE_TAIL = re.compile(r'\s*(?:[을를]|으?로)\s*(?:시기|종기|개시일|종료일|시작일|본다|한다|정한다)')
_NO_ADJUSTMENT = re.compile(
    r'(?:가중|감경|감액|조정)(?:관련|할)?(?:사유|요인)?'
    r'(?:에?해당(?:하는)?(?:사항|사유|사정)?|사유에해당(?:하는)?(?:사항|사정)?)?'
    r'(?:은|는|이|가)?없(?:다|음|어|으므로|는|고|$)'
    r'|(?:가중|감경|감액|조정)(?:을|를)?하지(?:않|아니)'
)
_NUMERIC_ROLE = re.compile(
    r'(?P<final_amount_krw>최종(?:부과)?과징금|부과과징금[은는]|과징금을부과|국고에납부)'
    r'|(?P<related_sales_krw>관련매출액)|(?P<base_fixed_krw>정액(?:과징금|산정기준)?)'
    r'|(?P<base_rate_pct>부과기준율|기준율)|(?P<pct>감경률|감액률|가중률|조정률)'
)
_STAGE = re.compile(r'(?P<adj1>1차조정(?:단계|사유|비율|관련|[:：]))|(?P<adj2>2차조정(?:단계|사유|비율|관련|[:：]))'
                    r'|(?P<final_adj>부과과징금(?:단계|조정))')
_STAGE_NO_ADJUSTMENT = re.compile(r'(?:^|[:：])해당(?:하는)?(?:사항|사유|사정)?(?:은|는|이|가)?없')
_GROUP_EXCLUSION = re.compile(r'(?:을|를)?제외한(?:나머지)?피심인')


def _date_spans(field: str, value: str, quote: str, columns: Mapping[tuple[int, int], str | None]):
    dates = list(_DATE_TEXT.finditer(quote))
    breaks = [m.end() for m in _DATE_SENTENCE_BREAK.finditer(quote)
              if not any(d.start() <= m.start() < d.end() for d in dates)]
    bounds = [0, *breaks, len(quote)]
    for i, m in enumerate(dates):
        if _calendar_date(m[0]) != value:
            continue
        if m.span() in columns:
            if columns[m.span()] == field:
                yield m.span()
            continue
        sentence = bisect_right(breaks, m.start())
        start, end = bounds[sentence:sentence + 2]
        # A topical date label controls the clause even when a modifier names another date role.
        clause_start = max(start, dates[i - 1].end()) if i else start
        subjects = list(_DATE_SUBJECT.finditer(quote, clause_start, m.start()))
        if subjects:
            if subjects[-1].lastgroup == field:
                yield m.span()
            continue
        cues = list(_DATE_CUE.finditer(quote, start, end))
        roles = {c.lastgroup for c in cues}
        if len(roles) > 1:
            # When the sentence describes both endpoints, match a cue to the nearer date.
            def distance(cue, d):
                return max(cue.start() - d.end(), d.start() - cue.end(), 0)

            local = [c for c in cues if all(distance(c, m) < distance(c, d) for d in dates
                                            if d != m and start <= d.start() < end)]
            if local:
                nearest = min(distance(c, m) for c in local)
                roles = {c.lastgroup for c in local if distance(c, m) == nearest}
            else:
                roles = set()
        if roles == {field}:
            yield m.span()


def _date_cells(line: str, *, continuation: bool = False) -> list[re.Match]:
    """Find the date cells on a line of a flattened table."""
    dates = list(_DATE_TEXT.finditer(line))
    if not dates:
        return []
    parts = _TABLE_NOTE.sub('', _DATE_TEXT.sub('\0', line)).split('\0')
    if len(parts) != len(dates) + 1:
        return []
    label, *gaps, tail = parts
    if continuation:
        if label.strip(' \t|│~∼～–—-'):
            return []
    elif not label.strip(' \t|│~∼～–—-') or not re.fullmatch(r'[^.!?。]+[ \t|│]', label) or _DATE_CUE.search(label):
        return []
    if not all(re.fullmatch(r'[ \t|│~∼～–—-]+', gap) for gap in gaps):
        return []
    if tail and not re.fullmatch(r'(?:[ \t|│]+[\d,]+)*[ \t|│]*', tail):
        return []
    return dates


def _date_row(lines: list[str], line_no: int) -> tuple[int, list[tuple[int, re.Match]]]:
    """A labeled row can continue on lines containing only date cells or their notes."""
    start = line_no
    while start and (_date_cells(lines[start], continuation=True) or _TABLE_NOTE.fullmatch(lines[start].strip())):
        start -= 1
    cells = [(start, cell) for cell in _date_cells(lines[start])]
    if cells:
        for i in range(start + 1, len(lines)):
            if _TABLE_NOTE.fullmatch(lines[i].strip()):
                continue
            following = _date_cells(lines[i], continuation=True)
            if not following:
                break
            cells.extend((i, cell) for cell in following)
    return start, cells


def _date_header_roles(lines: list[str], row: int, count: int) -> list[str]:
    roles = []
    for line in reversed(lines[max(0, row - 20):row]):
        if _TABLE_BOUNDARY.match(line):
            break
        if _date_cells(line) or _date_cells(line, continuation=True):
            if roles:
                break
        elif _TABLE_DIVIDER.fullmatch(line) or line.strip().startswith(('(', '（')) or line.strip().endswith((')', '）')):
            continue                      # an annotation or divider beneath the column headings
        elif line.strip() and _TABLE_HEADER_REST.fullmatch(_DATE_COLUMN.sub('', line)):
            roles[:0] = [m.lastgroup for m in _DATE_COLUMN.finditer(line)]
        else:
            break                         # prose, a new table caption, or a page/paragraph break
    return roles if len(roles) == count else []


def _value_spans(field: str, value, quote: str, *,
                 date_columns: Mapping[tuple[int, int], str | None] | None = None):
    if field in AMOUNT_FIELDS:
        # A bare amount in a table is in won by default. An explicit table unit takes precedence.
        heading = re.search(r'단위\s*[:：]\s*([^\n)）]+)', quote)
        scale = next((v for _, v, unit in currency_tokens(heading[1]) if unit), 1) if heading else 1
        dates = [m.span() for m in _DATE_TEXT.finditer(quote)]
        for span, amount, stated_unit in currency_tokens(quote):
            before, after = quote[:span[0]], quote[span[1]:]
            if not stated_unit and (field == 'rounding_unit_krw' or re.match(r'\s*[%％호항조년월일차건명]', after)
                                    or re.search(r'100\s*분의\s*$', before)
                                    or any(a <= span[0] < b for a, b in dates)):
                continue
            if (amount if stated_unit else amount * scale) == value:
                yield span
    elif field in ('base_rate_pct', 'pct'):
        expected = Decimal(str(value))
        for m in PERCENTAGE.finditer(quote):
            if percentage_value(m) == expected:
                yield m.span()
    else:
        yield from _date_spans(field, value, quote, date_columns or {})


def shows_value(field: str, value, quote: str | None) -> bool:
    """Find the complete value in the quote, with its currency unit, percentage or date role."""
    parsed = parse_value('base_rate_pct' if field == 'pct' else field, value)
    return parsed is not None and next(_value_spans(field, parsed, quote or ''), None) is not None


def _shows_no_adjustment(field: str, respondent: str, quote: str) -> bool:
    text = squash(quote)
    stage = {m.lastgroup for m in _STAGE.finditer(text)}
    if stage and field not in stage:
        return False
    if _NO_ADJUSTMENT.search(text) or field in stage and _STAGE_NO_ADJUSTMENT.search(text):
        return True
    name = name_key(respondent)
    if not name:
        return False
    for row in quote.splitlines():
        if name in name_key(row):
            row = re.sub(r'^\s*\d{1,3}[.)]?\s+(?=[가-힣])', '', row)
            columns = re.findall(r'(?<!\S)(?:[-–—−]|\d+(?:[.,]\d+)*[%％]?)(?!\S)',
                                 re.sub(r'[|│]', ' ', row))
            if columns and all(c in ('-', '–', '—', '−', '0', '0%', '0％') for c in columns):
                return True
    return False


_REMAINING_RESPONDENTS = re.compile(r'나\s*머\s*지\s*피\s*심\s*인\s*들')


def adjustment_quote_status(value, *quotes: str | None, respondent: str | None = None, aliases=(),
                            decision_names=()) -> str:
    """Require one reason code for each signed rate in each reader's applicable sentences.
    `decision_names` (name_key form) are all respondents of the decision: a quote that names some of
    them but neither this respondent nor the remaining group says nothing about this one."""
    if not quotes or not isinstance(value, list):
        return 'undetermined'
    if not value:
        return 'match'  # No reason codes in a known empty list.
    result = 'match'
    name = reason_name_pattern((respondent, *aliases))
    for quote in quotes:
        sentences = list(reason_sentences(quote or ''))
        named = [s for s in sentences if name and name.search(s)]
        remainder = [s for s in sentences if _REMAINING_RESPONDENTS.search(s)]
        if not (named or remainder) and any(n in name_key(x) for x in sentences for n in decision_names):
            result = 'undetermined'
            continue
        by_rate = {}
        for sentence in named or remainder or sentences:
            for key, codes in reason_rate_codes(sentence, name if named else _REMAINING_RESPONDENTS if remainder else None):
                by_rate.setdefault(key, set()).update(codes - {'UNCLASSIFIED', '사유문구없음'})
        for item in value:
            pct = Decimal(str(item['pct']))
            expected = item.get('reason_code') or classify_reason(item['reason_text'], pct=pct, respondent=respondent)
            codes = by_rate.get((pct, item['direction']), set())
            if len(codes) != 1:
                result = 'undetermined'
            elif expected not in codes:
                return 'mismatch'
    return result


_BASIS_ROLES = {'start_basis': re.compile(r'개시일|시작일|시기'),
                'end_basis': re.compile(r'종료일|종기')}
_START_ROLE = rf'(?:{_BASIS_ROLES["start_basis"].pattern})'
_END_ROLE = rf'(?:{_BASIS_ROLES["end_basis"].pattern})'
_BASIS_ROLES_TEXT = rf'{_START_ROLE}(?:(?:및|와|과){_END_ROLE})?|{_END_ROLE}'
_BASIS_BEFORE_DATE = re.compile(rf'(?P<role>{_BASIS_ROLES_TEXT})[은는][^,]{{0,45}}$')
_BASIS_AFTER_DATE = re.compile(rf'^[을를].{{0,40}}?(?P<role>{_BASIS_ROLES_TEXT})(?:으?로|[,，])')
_BASIS_RULING = re.compile(r'보기로한다|본다|정한다|삼는다')
_SUBSTITUTE_BASIS = re.compile(r'특정되지(?:아니하|않으)므로|특정할수없으므로|(?<!이하)편의상|대신|갈음')
_PROXY_DAY = re.compile(r'(?:공고(?:일|한|된)|입찰(?:실시일|이실시된)|계약체결일|직전일|전날|다음날|익일|말일|초일)(?:인)?$')
_ACTUAL_DAY = re.compile(r'(?:합의|파기|탈퇴|실행|이행|투찰|개시|시작|종료|중단|참여)(?:한|된).{0,20}$')


def normalize_period_basis(field: str, value, *quotes: str | None):
    """Code an explicitly substituted start or end date as 기타."""
    if field not in _BASIS_ROLES or value is None or value == '기타':
        return value
    for quote in quotes:
        for sentence in quote_sentences(quote or ''):
            sentence = squash(sentence)
            if not _BASIS_RULING.search(sentence):
                continue
            dates = list(_DATE_TEXT.finditer(sentence))
            for i, day in enumerate(dates):
                before = sentence[dates[i - 1].end() if i else 0:day.start()]
                after = sentence[day.end():dates[i + 1].start() if i + 1 < len(dates) else len(sentence)]
                role = _BASIS_AFTER_DATE.match(after) or _BASIS_BEFORE_DATE.search(before)
                if role is None or not _BASIS_ROLES[field].search(role['role']):
                    continue
                explicit = _SUBSTITUTE_BASIS.search(before) or _SUBSTITUTE_BASIS.search(after)
                proxy = '보기로한다' in after and _PROXY_DAY.search(before) and not _ACTUAL_DAY.search(before)
                if explicit or proxy:
                    return '기타'
    return value


# ---------------------------------------------------------------- respondent pairing

_CORP = re.compile(r'주식회사|\(주\)|㈜|（주）')
_NOTE = re.compile(r'\([^()]*\)|（[^（）]*）|[.,·ㆍ]')


def name_key(name: str | None) -> str:
    return _CORP.sub('', squash(unicodedata.normalize('NFC', name or '')))


def _loose_key(name: str | None) -> str:
    return _NOTE.sub('', name_key(name))


@dataclass
class Pairing:
    pairs: list[tuple[int | None, int | None, str]]     # (rule index, llm index, respondent label)
    unpaired_rule: list[str]
    unpaired_llm: list[str]


def pair_respondents(rule: GoldRecord, llm: GoldRecord) -> Pairing:
    """Pairs in rule order, then LLM-only respondents. The label is the rule name (the LLM name for
    an LLM-only respondent); a name that occurs more than once gets ' #k' in order of appearance.
    The loose pass (bracket notes and dots ignored) pairs only a loose name that occurs once among
    all rule names and once among all LLM names, so '윤○○(A)', '윤○○(B)' vs two '윤○○' stay unpaired.
    A nameless LLM respondent left unpaired is reported but not compared (nobody can tell who it is)."""
    R, L = rule.respondents, llm.respondents
    match: dict[int, int] = {}
    used: set[int] = set()
    for i, r in enumerate(R):                      # exact (normalized) names; repeats in order
        k = name_key(r.name)
        j = next((j for j, x in enumerate(L) if j not in used and x.name and name_key(x.name) == k), None)
        if j is not None:
            match[i] = j
            used.add(j)
    r_loose = Counter(_loose_key(r.name) for r in R)
    l_loose = Counter(_loose_key(x.name) for x in L if x.name)
    for i, r in enumerate(R):                      # loose names, one-to-one only
        k = _loose_key(r.name)
        if i in match or r_loose[k] != 1 or l_loose[k] != 1:
            continue
        j = next(j for j, x in enumerate(L) if x.name and _loose_key(x.name) == k)
        if j not in used:
            match[i] = j
            used.add(j)
    if len(R) == len(L):
        for j, x in enumerate(L):
            if not x.name and j not in used and j not in match:
                match[j] = j
                used.add(j)
    raw = [(i, match.get(i), r.name) for i, r in enumerate(R)]
    raw += [(None, j, x.name) for j, x in enumerate(L) if j not in used and x.name]
    seen, total = Counter(), Counter(name_key(n) for *_, n in raw)
    pairs = []
    for i, j, n in raw:
        seen[name_key(n)] += 1
        pairs.append((i, j, f'{n} #{seen[name_key(n)]}' if total[name_key(n)] > 1 else n))
    return Pairing(pairs,
                   [r.name for i, r in enumerate(R) if i not in match],
                   [x.name or f'(이름 없음, LLM {j + 1}번째)' for j, x in enumerate(L) if j not in used])


# ---------------------------------------------------------------- compare

@dataclass
class FieldStatus:
    decision_no: str
    respondent: str                 # '' for a decision-level field (law_regime, rounding_unit_krw)
    field: str
    rule_value: Any                 # standard form (parse_value); None = unknown
    llm_value: Any
    status: str                     # one of STATUSES
    rule_quote: str = ''
    llm_quote: str = ''

    @property
    def key(self) -> str:
        return f'{self.decision_no}|{self.respondent}|{self.field}'


def _known(rec: GoldRecord, idx: int | None, field: str) -> tuple[Any, str]:
    """(value, quote) of a field that counts as known, else (None, ''). idx None = decision level."""
    key, obj = (field, rec) if idx is None else (f'respondents[{idx}].{field}', rec.respondents[idx])
    value = parse_value(field, getattr(obj, field), respondent=None if idx is None else obj.name)
    if value is None or key not in rec.evidence:
        return None, ''
    return value, rec.evidence[key]


def _status(no, who, field, rule: tuple, llm: tuple) -> FieldStatus:
    (rv, rq), (lv, lq) = rule, llm
    if rv is None and lv is None:
        status = 'both_missing'
    elif rv is None:
        status = 'rule_missing'
    elif lv is None:
        status = 'llm_missing'
    else:
        status = 'agree' if same_value(field, rv, lv, respondent=who) else 'disagree'
    return FieldStatus(no, who, field, rv, lv, status, rq, lq)


def compare(rule: GoldRecord, llm: GoldRecord) -> list[FieldStatus]:
    no, none = rule.decision_no, (None, '')
    out = [_status(no, '', f, _known(rule, None, f), _known(llm, None, f)) for f in DECISION_FIELDS]
    for ri, li, label in pair_respondents(rule, llm).pairs:
        for f in RESP_FIELDS:
            out.append(_status(no, label, f, none if ri is None else _known(rule, ri, f),
                               none if li is None else _known(llm, li, f)))
    return out


# ---------------------------------------------------------------- settle

@dataclass
class FinalField:
    decision_no: str
    respondent: str
    field: str
    value: Any
    source: str                     # 'auto' | 'resolved' | 'human'
    quote: str

    @property
    def key(self) -> str:
        return f'{self.decision_no}|{self.respondent}|{self.field}'


@dataclass
class QueueItem:
    decision_no: str
    respondent: str
    field: str
    candidates: list                # rule, LLM and verifier values, deduplicated, shuffled, no source names
    quotes: list[str]

    @property
    def key(self) -> str:
        return f'{self.decision_no}|{self.respondent}|{self.field}'


def to_row(obj) -> dict:
    """JSON row of a FieldStatus / FinalField / QueueItem / Verdict, with its key."""
    return {'key': obj.key, **asdict(obj)}


def _verdict_key(v) -> str:
    return f'{v.decision_no}|{v.respondent}|{v.field}'


class _Sources:
    """Quote check against the full decision text (squashed once per decision)."""

    def __init__(self, texts: Mapping[str, str] | None):
        self.texts, self.sq = texts, {}
        self.names: dict[str, set[str]] = {}
        self.aliases: dict[tuple[str, str], set[str]] = {}
        self.date_lines: dict[str, tuple[list[str], list[int]]] = {}

    def add_names(self, no: str, respondent: str | None) -> None:
        if len(name := name_key(re.sub(r'\s+#\d+$', '', respondent or ''))) >= 2:
            self.names.setdefault(no, set()).add(name)

    def can_check(self, no: str) -> bool:
        return self.texts is not None and no in self.texts

    def has(self, no: str, quote: str | None) -> bool:
        if not self.can_check(no):
            return False
        if no not in self.sq:
            self.sq[no] = squash(self.texts[no])
        return quote_in_squashed(quote, self.sq[no])

    def adjustment_aliases(self, no: str, respondent: str) -> set[str]:
        key = no, respondent
        if key not in self.aliases and self.can_check(no):
            if no not in self.sq:
                self.sq[no] = squash(self.texts[no])
            base = re.sub(r'\s+#\d+$', '', respondent)
            self.aliases[key] = defined_short_names(base, self.sq[no], list_aliases=True)
        return self.aliases.get(key, set())

    def date_columns(self, no: str, respondent: str, quote: str) -> dict[tuple[int, int], str | None]:
        """Locate the quoted dates in the original rows, using the same whitespace folding as has."""
        if no not in self.date_lines:
            lines = self.texts[no].split('\n')
            offsets = [0]
            for line in lines:
                offsets.append(offsets[-1] + len(squash(line)))
            self.date_lines[no] = lines, offsets
        lines, offsets = self.date_lines[no]
        dates = [(m.span(), len(squash(quote[:m.start()]))) for m in _DATE_TEXT.finditer(quote)]
        compact = squash(quote)
        source = self.sq[no]
        columns: dict[tuple[int, int], set[str | None]] = {}
        start = source.find(compact)
        while start != -1:
            for span, date_offset in dates:
                pos = start + date_offset
                line_no = bisect_right(offsets, pos) - 1
                row, cells = _date_row(lines, line_no)
                for i, (cell_line, cell) in enumerate(cells):
                    if cell_line != line_no or offsets[line_no] + len(squash(lines[line_no][:cell.start()])) != pos:
                        continue
                    roles = _date_header_roles(lines, row, len(cells))
                    if not roles and len(cells) == 1 and _DATE_PROSE_TAIL.match(quote, span[1]):
                        continue          # the date is followed by a predicate split over a source line break
                    right_name = self.for_respondent(no, respondent, lines[row], cells[0][1].span())
                    role = roles[i] if roles and right_name else None
                    columns.setdefault(span, set()).add(role)
            start = source.find(compact, start + 1)
        return {span: next(iter(roles)) if len(roles) == 1 else None for span, roles in columns.items()}

    def for_respondent(self, no: str, respondent: str, quote: str, span=None) -> bool:
        if not respondent or not self.names.get(no):
            return True
        prefix = None
        if span is not None:
            a, b = span
            start = quote.rfind('\n', 0, a) + 1
            end = quote.find('\n', b)
            prefix = name_key(quote[start:a])
            quote = quote[start:end if end >= 0 else len(quote)]
        normalized = name_key(quote)
        mentioned = {name for name in self.names[no] if name in normalized}
        who = name_key(respondent)
        if not mentioned:
            return True
        if excluded := _GROUP_EXCLUSION.search(normalized):
            return who not in normalized[:excluded.start()]
        if who not in mentioned:
            return False
        if prefix is not None and len(mentioned) > 1:
            positions = sorted((pos, n) for n in mentioned if (pos := prefix.rfind(n)) >= 0)
            if positions:
                # Consecutive names joined by a conjunction share the reading.
                right, last = positions[-1]
                group = {last}
                for left, name in reversed(positions[:-1]):
                    if not re.fullmatch(r'및|와|과|,|·|ㆍ|및피심인', prefix[left + len(name):right]):
                        break
                    group.add(name)
                    right = left
                return who in group
        return True

    @staticmethod
    def for_numeric_role(field: str, quote: str, span: tuple[int, int]) -> bool:
        if field not in ('final_amount_krw', 'related_sales_krw', 'base_fixed_krw', 'base_rate_pct'):
            return True
        kinds = {'base_rate_pct', 'pct'} if field == 'base_rate_pct' else {
            'final_amount_krw', 'related_sales_krw', 'base_fixed_krw'}
        a, b = span
        line_start = quote.rfind('\n', 0, a) + 1
        line_end = quote.find('\n', b)
        prefix = squash(quote[line_start:a])
        nearby = squash(quote[line_start:line_end if line_end >= 0 else len(quote)])
        preceding = [m.lastgroup for m in _NUMERIC_ROLE.finditer(prefix) if m.lastgroup in kinds and
                     len(prefix) - m.end() < 35]
        if preceding:
            return preceding[-1] == field
        roles = {m.lastgroup for m in _NUMERIC_ROLE.finditer(nearby) if m.lastgroup in kinds}
        return not roles or field in roles

    def supports(self, no: str, respondent: str, field: str, value, quote: str) -> bool:
        """R22: the verifier's quote is long enough, is in the source and shows the value; for a list,
        every reason quote is in the source and the reader's quote supports every reason code."""
        if len(squash(quote or '')) < MIN_QUOTE_CHARS or not self.has(no, quote):
            return False
        if field in ADJ_FIELDS and value:
            aliases = self.adjustment_aliases(no, respondent)
            alias = reason_name_pattern(aliases)

            def in_scope(evidence):
                return (self.for_respondent(no, respondent, evidence)
                        or (alias and alias.search(evidence))
                        or _REMAINING_RESPONDENTS.search(evidence))

            if not in_scope(quote) or adjustment_quote_status(
                    value, quote, respondent=respondent, aliases=aliases,
                    decision_names=self.names.get(no, ())) != 'match':
                return False
            return all(self.has(no, a['reason_text']) and in_scope(a['reason_text'])
                       and shows_value('pct', a['pct'], a['reason_text']) for a in value)
        if not self.for_respondent(no, respondent, quote):
            return False
        if field in FORM_FIELDS:
            columns = self.date_columns(no, respondent, quote) if field in DATE_FIELDS else None
            return any(self.for_respondent(no, respondent, quote, span)
                       and self.for_numeric_role(field, quote, span)
                       for span in _value_spans(field, value, quote, date_columns=columns))
        if field in ADJ_FIELDS:
            return _shows_no_adjustment(field, respondent, quote)
        return True


def _confirmed(s: FieldStatus, v, src: _Sources):
    """The verifier's value to auto-confirm, or None. It must equal a candidate (a 'correct' label
    alone is not enough) and its own quote must support it (``_Sources.supports``). The verifier's
    value is what is kept, so an adjustment list keeps the reason quotes that passed the check."""
    if v is None or v.verdict == 'unclear':
        return None
    # For adjustments the saved label used the codebook at verification time.
    # The reader's own value and quote can be compared to today's candidates locally.
    if s.field not in ADJ_FIELDS and v.verdict != 'correct':
        return None
    value = parse_value(s.field, v.value, respondent=s.respondent)
    if value is None:
        return None
    if not any(c is not None and same_value(s.field, c, value, respondent=s.respondent)
               for c in (s.rule_value, s.llm_value)):
        return None
    if not src.supports(s.decision_no, s.respondent, s.field, value, v.quote):
        return None
    return normalize_period_basis(s.field, value, v.quote)


def _queue_item(s: FieldStatus, v, src: _Sources) -> QueueItem:
    cands, seen = [], set()
    vv = None if v is None else parse_value(s.field, v.value, respondent=s.respondent)
    for c in (s.rule_value, s.llm_value, vv):
        k = canonical(s.field, c, respondent=s.respondent)
        if k is not None and k not in seen:
            seen.add(k)
            cands.append(c)
    vq = '' if v is None else v.quote or ''
    if len(squash(vq)) < MIN_QUOTE_CHARS or src.texts is not None and not src.has(s.decision_no, vq):
        vq = ''                                     # a short quote or one not in the text would mislead
    quotes = list(dict.fromkeys(q for q in (s.rule_quote, s.llm_quote, vq) if q))
    rng = random.Random(f'{SEED}|{s.key}')
    rng.shuffle(cands)
    rng.shuffle(quotes)
    return QueueItem(s.decision_no, s.respondent, s.field, cands, quotes)


def settle(statuses: list[FieldStatus], verdicts: list,
           sources: Mapping[str, str] | None = None) -> tuple[list[FinalField], list[QueueItem]]:
    """Auto-confirm a field when the verifier's own value equals the agreed value ('agree') or one
    side's value (any other status) and its own quote supports it against `sources` (decision_no ->
    full text; R22 checks; without a decision's text nothing in it is auto-confirmed). Every
    other field goes to the queue, except 'both_missing', which stays unknown."""
    by_key = {_verdict_key(v): v for v in verdicts}
    src = _Sources(sources)
    for s in statuses:
        if len(name := name_key(s.respondent)) >= 2:
            src.names.setdefault(s.decision_no, set()).add(name)
    final, queue = [], []
    for s in statuses:
        if s.status == 'both_missing':
            continue
        v = by_key.get(s.key)
        value = _confirmed(s, v, src)
        if value is not None:
            final.append(FinalField(s.decision_no, s.respondent, s.field, value, 'auto', v.quote))
        else:
            queue.append(_queue_item(s, v, src))
    return final, queue


def drop_over_cap(final: list[FinalField], queue: list[QueueItem],
                  cap: int) -> tuple[list[FinalField], list[QueueItem], list[dict]]:
    """Drop whole decisions, most queue items first, until the queue fits `cap`. A dropped decision
    leaves v0 entirely (its auto-confirmed fields too); returns the dropped list with counts."""
    per = Counter(q.decision_no for q in queue)
    auto = Counter(f.decision_no for f in final)
    left, dropped = len(queue), []
    for no, n in sorted(per.items(), key=lambda kv: (-kv[1], kv[0])):
        if left <= cap:
            break
        dropped.append({'decision_no': no, 'queue_items': n, 'auto_fields': auto[no]})
        left -= n
    out = {d['decision_no'] for d in dropped}
    return ([f for f in final if f.decision_no not in out], [q for q in queue if q.decision_no not in out],
            dropped)


def overflow_over_cap(final: list[FinalField], queue: list[QueueItem],
                      cap: int) -> tuple[list[FinalField], list[QueueItem], list[QueueItem]]:
    """R33: the same queue selection as drop_over_cap (largest decisions go first), but every
    auto-confirmed field stays and the queue items that do not fit become `overflow` (unknown for
    now, same row format as the queue, for a later review round)."""
    _, kept, dropped = drop_over_cap(final, queue, cap)
    out = {d['decision_no'] for d in dropped}
    return final, kept, [q for q in queue if q.decision_no in out]


def finalize(statuses: list[FieldStatus], verdicts: list, cap: int = 150,
             sources: Mapping[str, str] | None = None,
             overflow: str = 'fields') -> tuple[list[FinalField], list[QueueItem]]:
    """settle + the cap (the CLI calls the steps itself to also write the overflow/dropped files).
    overflow='fields' keeps every auto field (R33); 'decisions' drops whole decisions."""
    final, queue = settle(statuses, verdicts, sources)
    if overflow == 'decisions':
        final, queue, _ = drop_over_cap(final, queue, cap)
    else:
        final, queue, _ = overflow_over_cap(final, queue, cap)
    return final, queue
