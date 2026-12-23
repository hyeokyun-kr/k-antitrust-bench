"""Find natural-person names in item inputs so their decisions can be dropped, in two forms: a name then a title
('<이름> 부장', '<이름>대표') and a title then a name ('대표이사 <이름>', '영업부장 <이름>', '부장<이름>'). A pattern
search: a name with no title next to it, or with another word between, is not found."""
import re
from collections.abc import Iterable

SURNAMES = ('김이박최정강조윤장임한오서신권황안송류유홍전고문양손배백허남심노하곽성차주우구민나진지엄채원천방공'
            '현함변염여추도소석선설마길연위표명기반왕금옥육맹제모탁국어은편용예경봉복피두목태팽승가')
TITLES = ('대표이사|대표자|공동대표|대표|사장|부사장|부장|차장|과장|대리|상무|전무|팀장|본부장|부회장|회장|실장|소장|주임'
          '|이사장|이사|위원장|조합장|지점장|센터장|사무국장|국장|공장장')
NAME_RE = re.compile(rf'(?<![가-힣])[{SURNAMES}][가-힣]{{2}}\s?(?:{TITLES})(?!점|회|건|인|단|권|성|적)')
NOT_NAMES = {'주차장', '지사장', '조합의', '소재한', '방식과', '위하여', '설립한', '제품을', '제품의', '금원을',
             '지역의', '오피스', '기술부', '은광사', '하메스', '양진의', '신한은',
             '사업부', '부사업', '부분을', '사실상', '공약한', '변화가', '부터는',
             '권유나',   # 고시: '다른 사업자의 권유나 대리로 참여한 경우'
             '방배로', '제안서'}   # 도로명 주소, '제안서 대리 작성'
NOT_NAME_ENDS = ('기업',)   # a company ('○기업 대표이사') when it ends the three-syllable name part

# A title then a name ('소장' 訴狀 and '감사' 監査 are left out as common words). Spaced (any whitespace, a line break
# too) or joined to the title, the name has two to four letters and ends the word or takes a particle. The title may
# close a longer word ('영업부장 <이름>').
TITLES_BEFORE = ('대표이사|대표자|공동대표|대표|부사장|사장|부회장|회장|이사장|이사|전무|상무|부장|차장|과장|팀장|본부장'
                 '|실장|지점장|위원장|조합장|센터장|공장장|사무국장|국장|담당자|직원|사원|주임|대리')
_PARTICLE = '은|는|이|가|의|을|를|과|와|에게|에|도|로|으로|씨|님|등|이다|이고|이며'
BEFORE_RE = re.compile(rf'(?:{TITLES_BEFORE})(?:\s+(?P<spaced>[{SURNAMES}][가-힣]{{1,3}}?)|(?P<joined>[{SURNAMES}][가-힣]{{1,3}}?))'
                       rf'(?=(?:{_PARTICLE})?(?![가-힣]))')
# A shortest reading that is one of these words followed by one of _NAME_FINAL, then the end of the word, is read once
# more with it, so the invented name 이하은 after 대표이사 is found ('이하은' is not '이하' + a particle the way '이하의'
# is). Other words keep their particle ('현황은' is '현황' + '은').
_WORDS_THAT_START_NAMES = ('이하', '이상')
_NAME_FINAL = ('은', '이', '도')
# A two-letter name joined to the title does not end in a particle ('대표성을').
_PARTICLE_LETTERS = frozenset('을를의은는이가에도로와과만')
# Words, not names, next to a title (the decisions mask the people: '대표이사 김○○', '임직원 명단', '대표자 소재지').
NOT_NAMES_AFTER_TITLE = {'명단', '성명', '이상', '이하', '공동', '주소', '소재지', '문구', '전자우편', '명칭', '모두', '공석',
                         '위반행위', '기간', '조사', '하여', '현황', '권한',
                         '위반유형', '조치유형',   # columns of the case list: 대표위반유형, 대표조치유형
                         '고발',                   # '임직원 고발 통지서'
                         '한테',                   # a particle after a line break: '상무⏎한테'
                         '도쿄', '오사카', '홍콩'}   # foreign branch cities: '지점장⏎도쿄'
NOT_NAMES_BEFORE_DAEPYO = {'제강사', '제조사', '설립일', '기업간', '피심인'}   # '제조사 대표', '피심인 대표자'
_NOT_NAME_STARTS = ('진술', '확인', '모임', '주요')   # '부장 진술조서', '대표 확인서', '팀장 모임', '담당자 주요기간'
_TITLE_START = re.compile(rf'(?:{TITLES}|직)')            # '대표' + '이사로서', '대표이사' + '직을'
# A particle or ending joined to the title ('부장이었던', '차장하고', '부장한테서', '이사이기도'): '이' is a surname too.
_JOINED_ENDING = re.compile(r'이[었던며고자라나거면지므니어셨신시다든야랑기]|여서|였|한테|하고|하며|하여|은|도|가|나|조차|마저')
_TITLE_WORDS = TITLES.split('|')
# A particle that ends the word before '대표' ('경농을 대표로', '구간의 대표값'), or a store ('구미점 대표').
_DAEPYO_WORD_ENDS = ('을', '를', '의', '에', '와', '과', '로', '점')
# A title inside another word: 주차장 (parking lot).
_NOT_TITLE_BEFORE = ('주',)
# Letters before a title that make it another word: 감사원 (the Board of Audit) is not 사원.
_NOT_TITLE_AFTER = {'사원': ('감',)}
# A district, not a title, before a neighbourhood: '광주 상무⏎마륵동'.
_PLACE_TITLES = {'상무': ('광주',)}


def _not_a_name(match: str) -> bool:
    name = match[:3]
    if any(n in match for n in NOT_NAMES) or name.endswith(NOT_NAME_ENDS) or name.startswith(_NOT_NAME_STARTS):
        return True
    title = match[3:].strip()
    return title.startswith('대표') and (name in NOT_NAMES_BEFORE_DAEPYO or name.endswith(_DAEPYO_WORD_ENDS))


def _not_a_name_after_title(text: str, m: re.Match, name: str | None = None) -> bool:
    group = 'spaced' if m['spaced'] else 'joined'
    name, title = name or m[group], text[m.start():m.start(group)].rstrip()
    if (name in NOT_NAMES_AFTER_TITLE or name in NOT_NAMES or _TITLE_START.match(name)
            or name.startswith(_NOT_NAME_STARTS)):
        return True
    if m['joined'] and (_JOINED_ENDING.match(name) or any(t.startswith(title + name[0]) for t in _TITLE_WORDS)
                        or (len(name) == 2 and name[1] in _PARTICLE_LETTERS)):
        return True   # '이사' + '장으로' is '이사장으로'
    for word, letters in _NOT_TITLE_AFTER.items():
        start = m.start() + len(title) - len(word)          # where the title word begins
        if title.endswith(word) and start > 0 and text[start - 1] in letters:
            return True
    for word, places in _PLACE_TITLES.items():
        if title == word and name.endswith('동') and text[:m.start()].rstrip().endswith(places):
            return True
    return title.endswith('차장') and text[max(0, m.start() - 1):m.start()] in _NOT_TITLE_BEFORE


def _longer_name(text: str, m: re.Match) -> str | None:
    """The name when the shortest reading after the title is a word and the next letter ends a name (_NAME_FINAL)."""
    group = 'spaced' if m['spaced'] else 'joined'
    name, end = m[group], m.end(group)
    if name not in _WORDS_THAT_START_NAMES:
        return None
    letter, after = text[end:end + 1], text[end + 1:end + 2]
    if letter in _NAME_FINAL and not ('가' <= after <= '힣') and not _not_a_name_after_title(text, m, name + letter):
        return name + letter
    return None


def name_spans(text: str) -> list[tuple[int, str, str]]:
    """(offset, name, match) of every name-like match, in text order: a name then a title (the name is the
    three-letter part) and a title then a name."""
    found = [(m.start(), m.group(0)[:3], m.group(0)) for m in NAME_RE.finditer(text) if not _not_a_name(m.group(0))]
    for m in BEFORE_RE.finditer(text):
        group = 'spaced' if m['spaced'] else 'joined'
        if not _not_a_name_after_title(text, m):
            found.append((m.start(group), m[group], text[m.start():m.end(group)]))
        elif longer := _longer_name(text, m):
            found.append((m.start(group), longer, text[m.start():m.end(group) + 1]))
    return sorted(found)


def person_name_spans(text: str) -> list[tuple[int, str]]:
    """(offset, match) of every name-like match outside the not-a-name filters (both forms; see name_spans)."""
    return [(offset, match) for offset, _, match in name_spans(text)]


def person_names(text: str) -> list[str]:
    """The name parts of name_spans, in text order."""
    return [name for _, name, _ in name_spans(text)]


# A respondent label of a natural person: '<이름>(가나상사 대표)', '<이름> (공동대표자)'.
LABEL_RE = re.compile(rf'(?<![가-힣])([{SURNAMES}][가-힣]{{1,3}})\s*[(（][^()（）]{{1,48}}?(?:공동)?대표(?:자|이사)?\s*[)）]')
_CORP_BEFORE = re.compile(r'(?:주식회사|유한회사|\(주\)|㈜|（주）|\(유\)|법인|조합|협회)\s*$')


def person_label_spans(text: str) -> list[tuple[int, str]]:
    """(offset, name part) of every person-label match ('<이름>(가나상사 대표)') whose name has no corporate marker before it."""
    return [(m.start(), m[1]) for m in LABEL_RE.finditer(text)
            if not _CORP_BEFORE.search(text[max(0, m.start() - 8):m.start()])]


def find_person_names(text: str) -> list[str]:
    return [match for _, match in person_name_spans(text)]


def _strings(value) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def scan_items(items) -> dict[str, list[dict]]:
    """decision_no -> [{item_id, match, context}] for every name-like hit (name_spans) in the item input strings."""
    hits: dict[str, list[dict]] = {}
    for it in items:
        for s in _strings(it.input):
            for offset, _, match in name_spans(s):
                ctx = s[max(0, offset - 20):offset + len(match) + 20]
                hits.setdefault(it.decision_no, []).append({'item_id': it.item_id, 'match': match, 'context': ctx})
    return hits
