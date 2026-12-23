"""Derive paired development items with a common perturbation per decision."""

import random
import re
from calendar import monthrange
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP, localcontext
from functools import lru_cache

from .calculator import VERSIONS
from .gold_rules import NEW_LAW_DATE
from .item_sets import derived_item
from .items import SEED, Item, _base, _leaks, _respondent_names, _texts, _unions
from .leak import CLAUSE_RE, answerable_t2, t2_end_derived
from .sections import plain_respondent, squash

_FACT_TASKS = ('T1', 'T2', 'T3L1', 'T3L2', 'T4')
KINDS = {
    'names': _FACT_TASKS,
    'dates': _FACT_TASKS,
    'numbers': ('T1', 'T2', 'T4'),
    'all': _FACT_TASKS,  # Names and dates.
    'rerun': _FACT_TASKS,
}

FICTIONAL_FIRMS = (
    '가온해운', '누리산업', '다온물류', '마루기공', '바림화학', '새론기술', '아람상사', '자람전기',
    '차오름건설', '하늬기계', '여울철강', '솔마루소재', '너울운송', '모람유통', '도담정밀', '보늬금속',
    '한별전선', '이든식품', '라온포장', '윤슬섬유', '나봄산업', '가람교역', '온새미유리', '참솔상운',
    '물비늘화학', '나래해운', '해찬기계', '새벽전력', '보름엔지니어링', '오롯종합건설', '이음콘크리트',
    '여민제지', '열매산업', '서리전자', '푸른결레미콘', '구름재건설', '수풀산전', '마중건재', '다솜기공',
    '온길토목', '해밝음소재', '라움제철', '늘품운수', '가새제약', '한결기술', '그루철강', '가온빛물류',
    '새롬해양', '산들제분', '소담건설', '온누비섬유', '고운빛화학', '꽃담도료', '해랑전기', '하람산업',
    '샘온기계', '단비식품', '별하포장', '라미정공', '노을전선', '늘솔주강', '햇비운송', '다울레미콘',
    '산울림소재', '푸름유통', '가슬상사', '두빛정밀', '아라토건', '모아름금속', '참울제지', '도리전력',
    '비단기공', '온봄건재', '한울림산전', '물결건설', '큰솔상운', '나루교역', '여명전기', '해든제철',
    '맑은샘콘크리트', '솔빛자원', '범울상사', '아우름소재', '미리내화학', '들샘유리', '소온유통',
    '다솜정밀', '자온기계', '온벗섬유', '가람합금', '여울공업', '한별토건', '참솔건재', '바림운송',
)

# Keep the administrative and facility suffixes, including when the source uses a short form.
_REGION_STEMS = (
    ('서울', '한울', ('특별시', '시', '')),
    ('부산', '해솔', ('광역시', '시', '신항', '항', '')),
    ('대구', '다울', ('광역시', '시', '')),
    ('인천', '마온', ('광역시', '시', '신항', '항', '')),
    ('광주', '노담', ('광역시', '시', '')),
    ('대전', '여람', ('광역시', '시', '')),
    ('울산', '서람', ('광역시', '시', '신항', '항', '국가산업단지', '석유화학단지', '')),
    ('세종', '우솔', ('특별자치시', '시', '')),
    ('경기', '산마루', ('도', '')),
    ('강원', '마루온', ('특별자치도', '도', '')),
    ('충청북', '온북', ('도',)), ('충북', '온북', ('',)),
    ('충청남', '온남', ('도',)), ('충남', '온남', ('',)),
    ('전라북', '산북', ('도',)), ('전북', '산북', ('특별자치도', '')),
    ('전라남', '산남', ('도',)), ('전남', '산남', ('',)),
    ('경상북', '해북', ('도',)), ('경북', '해북', ('',)),
    ('경상남', '해남부', ('도',)), ('경남', '해남부', ('',)),
    ('제주', '바라', ('특별자치도', '도', '시', '항', '')),
    ('광양', '여온포', ('항', '제철산업단지', '제철산단')),
    ('포항', '가온포', ('항', '철강산업단지', '철강산단')),
    ('평택', '마루포', ('당진항', '항')),
    ('여수', '새롬포', ('항', '국가산업단지', '국가산단', '산단')),
    ('군산', '나루포', ('항', '국가산업단지', '산단')),
    ('목포', '해울', ('신항', '항')),
    ('마산', '도담포', ('항', '자유무역지역')),
    ('대산', '나봄포', ('항', '석유화학단지')),
    ('당진', '솔바다', ('항', '산업단지', '산단')),
    ('반월', '해람', ('국가산업단지', '공단', '산단')),
    ('시화', '누리온', ('국가산업단지', '공단', '산단')),
    ('구미', '마루담', ('국가산업단지', '공단', '산단')),
    ('창원', '솔누리', ('국가산업단지', '공단', '산단')),
    ('온산', '산누리', ('국가산업단지', '공단', '산단')),
    ('남동', '새누리', ('국가산업단지', '공단', '산단')),
)
# 행정안전부 행정구역 기준(2026). 자치구와 일반구를 함께 싣는다.
_ADMIN_REGIONS = (
    '종로구', '중구', '용산구', '성동구', '광진구', '동대문구', '중랑구', '성북구', '강북구',
    '도봉구', '노원구', '은평구', '서대문구', '마포구', '양천구', '강서구', '구로구', '금천구',
    '영등포구', '동작구', '관악구', '서초구', '강남구', '송파구', '강동구',
    '서구', '동구', '영도구', '부산진구', '동래구', '남구', '북구', '해운대구', '사하구', '금정구',
    '연제구', '수영구', '사상구', '기장군',
    '수성구', '달서구', '달성군', '군위군',
    '미추홀구', '연수구', '남동구', '부평구', '계양구', '강화군', '옹진군', '제물포구', '영종구', '검단구',
    '광산구', '유성구', '대덕구', '울주군',
    '수원시', '성남시', '의정부시', '안양시', '부천시', '광명시', '평택시', '동두천시', '안산시',
    '고양시', '과천시', '구리시', '남양주시', '오산시', '시흥시', '군포시', '의왕시', '하남시',
    '용인시', '파주시', '이천시', '안성시', '김포시', '화성시', '광주시', '양주시', '포천시',
    '여주시', '연천군', '가평군', '양평군',
    '장안구', '권선구', '팔달구', '영통구', '수정구', '중원구', '분당구', '만안구', '동안구',
    '원미구', '소사구', '오정구', '상록구', '단원구', '덕양구', '일산동구', '일산서구',
    '처인구', '기흥구', '수지구', '만세구', '효행구', '병점구', '동탄구',
    '춘천시', '원주시', '강릉시', '동해시', '태백시', '속초시', '삼척시', '홍천군', '횡성군',
    '영월군', '평창군', '정선군', '철원군', '화천군', '양구군', '인제군', '고성군', '양양군',
    '청주시', '충주시', '제천시', '보은군', '옥천군', '영동군', '증평군', '진천군', '괴산군',
    '음성군', '단양군', '상당구', '서원구', '흥덕구', '청원구',
    '천안시', '공주시', '보령시', '아산시', '서산시', '논산시', '계룡시', '당진시', '금산군',
    '부여군', '서천군', '청양군', '홍성군', '예산군', '태안군', '동남구', '서북구',
    '전주시', '군산시', '익산시', '정읍시', '남원시', '김제시', '완주군', '진안군', '무주군',
    '장수군', '임실군', '순창군', '고창군', '부안군', '완산구', '덕진구',
    '목포시', '여수시', '순천시', '나주시', '광양시', '담양군', '곡성군', '구례군', '고흥군',
    '보성군', '화순군', '장흥군', '강진군', '해남군', '영암군', '무안군', '함평군', '영광군',
    '장성군', '완도군', '진도군', '신안군',
    '포항시', '경주시', '김천시', '안동시', '구미시', '영주시', '영천시', '상주시', '문경시',
    '경산시', '의성군', '청송군', '영양군', '영덕군', '청도군', '고령군', '성주군', '칠곡군',
    '예천군', '봉화군', '울진군', '울릉군',
    '창원시', '진주시', '통영시', '사천시', '김해시', '밀양시', '거제시', '양산시', '의령군',
    '함안군', '창녕군', '남해군', '하동군', '산청군', '함양군', '거창군', '합천군',
    '의창구', '성산구', '마산합포구', '마산회원구', '진해구',
    '제주시', '서귀포시',
)
_LOCAL_REGIONS = (
    '분당', '일산', '평촌', '동탄', '판교', '산본', '중동', '위례', '광교', '김포한강', '운정',
    '양주옥정', '옥정', '별내', '다산', '송도', '청라', '영종', '검단', '마곡', '고덕',
    '광명시흥', '왕숙', '교산', '대장', '계양', '마산', '진해', '대포', '보라매',
)
_REGION_AREAS = (
    '수도권', '비수도권', '충청권', '영남권', '호남권', '강원권', '대전권', '대구권', '부산권',
    '서울권', '인천권', '경기권', '광주권', '울산권', '세종권', '제주권', '전라권', '경상권',
    '중부권', '남부권', '동부권', '서부권', '동남권', '서남권', '동북권', '서북권', '부울경',
)
_STATION_REGIONS = (
    '회현역', '서울역', '용산역', '영등포역', '시청역', '종각역', '을지로입구역', '명동역', '충무로역',
    '광화문역', '여의도역', '여의나루역', '강남역', '역삼역', '선릉역', '삼성역', '잠실역',
    '사당역', '신도림역', '신촌역', '홍대입구역', '합정역', '공덕역', '왕십리역', '청량리역',
    '광명역', '신경주역', '오송역', '천안아산역', '수서역', '부전역', '동대구역',
)
# Keep the same fictional stem across short names and administrative/facility forms.
_REGION_PREFIXES = (
    '가온', '다솜', '나래', '누리', '도담', '마루', '물빛', '바림', '보람', '새롬',
    '소담', '솔빛', '아람', '여울', '온새미', '이든', '자람', '참솔', '푸른결', '하늬',
)
_REGION_ENDINGS = (
    '골', '나루', '내', '담', '들', '뜰', '마루', '메', '못', '벌', '봉', '샘', '숲', '재', '터', '평',
)


def _region_changes():
    keys = [(stem, suffix) for stem, _, suffixes in _REGION_STEMS for suffix in suffixes]
    keys.extend((name[:-1], name[-1]) for name in _ADMIN_REGIONS + _STATION_REGIONS)
    keys.extend((name, '') for name in _LOCAL_REGIONS)
    keys.extend((name[:-1], '권') if name.endswith('권') else (name, '') for name in _REGION_AREAS)
    keys.extend((name[:-1], '') for name in _ADMIN_REGIONS if name.endswith(('시', '군')) and len(name) >= 3)
    fakes = {stem: fake for stem, fake, _ in _REGION_STEMS}
    pool = iter(prefix + end for prefix in _REGION_PREFIXES for end in _REGION_ENDINGS)
    for stem in sorted({stem for stem, _ in keys} - fakes.keys()):
        fakes[stem] = next(pool)
    return {stem + suffix: fakes[stem] + suffix for stem, suffix in keys}


_REGION_CHANGES = _region_changes()
REGIONS = tuple(_REGION_CHANGES)
_REGION_TAIL = (r'(?=(?:에서부터|에서만|에서도|에서는|에만|에는|에도|'
                r'까지는|까지|부터|에서|한테|에게|처럼|보다|이고|이나마|하고|[의에도만]|'
                r'(?:으로|이라|이나|이며|[이가은는을를와과로나라며])(?:부터|까지|서|도|만|는|라도)?|)(?![가-힣]))')
_REGION_GAP = r'(?:[ \t]*\r?\n\s*)?'
_REGION_CONTEXT = (
    '지방조달청', '지방조달청장', '지방국세청', '지방경찰청', '지방해양수산청', '지방해양수산청장',
    '지방해양항만청', '지방해양항만청장', '지방고용노동청', '지방환경청', '지방중소벤처기업청',
    '지방검찰청', '지방법원', '지방항공청', '지방청', '교육지원청', '교육청', '교육청장', '경찰청',
    '시청', '군청', '구청', '도청', '청', '청장', '의회', '지원청', '본부', '지사', '지점', '공장',
    '사업소', '사업장', '출장소', '팀', '역', '신항', '항', 'IC', 'JCT', '산업단지', '산단', '공단',
    '신도시', '생활권', '권', '내', '대로', '로', '길',
)
_REGION_ORG = r'(?=\s*레미콘\s*제조사\s*협의회)'
_GYEONGGI_CONTEXT = (r'(?=\s*(?:(?:지역|남부|북부)' + _REGION_TAIL
                     + r'|[·ㆍ]\s*(?:서울|인천|강원|충북|충남)' + _REGION_TAIL + '))')


def _region_pattern(names, *, gap=_REGION_GAP):
    return '|'.join(gap.join(map(re.escape, name))
                    for name in sorted(set(names), key=lambda name: (-len(name), name)))


_REGION_STEM_END = (rf'(?=\s*(?:(?:{_region_pattern(_REGION_CONTEXT)}){_REGION_TAIL}'
                    rf'|{_region_pattern(("지역",))}))')
_REGION_FORMS = _region_pattern(name for name in REGIONS if name != '경기')
_REGION_PATTERN = (r'(?<![가-힣])(?:경기(?:' + _GYEONGGI_CONTEXT + '|' + _REGION_STEM_END
                   + r')|(?:' + _REGION_FORMS + r')(?:'
                   + _REGION_TAIL + '|' + _REGION_STEM_END + '|' + _REGION_ORG + '))')
# A spaced port suffix may follow a compound like 여수·광양 항.
_SPACED_PORTS = {name: fake for name, fake in _REGION_CHANGES.items() if name.endswith(('항', '역'))}
_PORT_PATTERN = '|'.join(_region_pattern((name[:-1],)) + r'\s+' + name[-1]
                         for name in sorted(_SPACED_PORTS, key=lambda name: (-len(name), name)))
_REGION_PATTERN = rf'(?<![가-힣])(?:{_PORT_PATTERN}){_REGION_TAIL}|{_REGION_PATTERN}'
_REGION_CHECK = re.compile(_REGION_PATTERN)
_REGION_IN_ORG = r'(?<![가-힣])(?:' + _REGION_FORMS + ')' + _REGION_ORG


_MONTH = r'(?:1[0-2]|0?[1-9])'
_DAY = r'(?:3[01]|[12][0-9]|0?[1-9])'
_DATE_QUOTES = "'‘’\x60´ʼ′"
_DATE_START = r'(?<![0-9.])'
_MONTH_END = r'(?![0-9]|,[0-9]{3}(?![0-9.]))'
_DATE_END = rf'{_MONTH_END}(?!\.[0-9])'
_DATE_OR_NOTE_END = rf'(?:{_DATE_END}|(?<=[월일])(?=[0-9]{{1,3}}\)))'
_DOT_DAY = rf'\s*{_DAY}\.?{_DATE_END}'
_DOT_MONTH_DAY = rf'\s*\.\s*{_MONTH}(?![0-9])'
_MONTH_SUFFIX = rf'\s*월(?:\s*{_DAY}\s*일)?'
_DOT_SUFFIX = rf'(?:{_MONTH_SUFFIX}|\s*\.(?:{_DOT_DAY})?)'
_KOREAN_MONTH = rf'\s*년\s*{_MONTH}(?:{_MONTH_SUFFIX}|(?=\s*[,，~～∼–-]\s*{_MONTH}\s*월))'
_EXPLICIT_DATE = (
    rf"(?:[0-9]{{4}}(?:{_DOT_MONTH_DAY}{_DOT_SUFFIX}?|{_KOREAN_MONTH}"
    rf"|-[0-9]{{2}}-[0-9]{{2}})"
    rf"|(?P<short>[{_DATE_QUOTES}]\s*[0-9]{{2}}(?:{_DOT_MONTH_DAY}{_DOT_SUFFIX}?|{_KOREAN_MONTH}"
    rf"|\s+{_MONTH}{_DOT_SUFFIX})"
    rf"|[0-289][0-9](?:{_DOT_MONTH_DAY}(?:\s*\.\s*{_DAY}\.?|{_MONTH_SUFFIX})|{_KOREAN_MONTH})))"
)
_MARKED_MD = rf'{_MONTH}(?:\s*\.\s*{_DAY}\.|\s*월\s*{_DAY}\s*일)'
_BARE_MD = rf'{_MONTH}\s*\.\s*{_DAY}'
_DATE = re.compile(
    rf'{_DATE_START}(?:{_EXPLICIT_DATE}|(?<![{_DATE_QUOTES}])(?P<yearless>{_MARKED_MD}|{_BARE_MD})){_DATE_OR_NOTE_END}'
)
_DATE_TAIL = re.compile(
    rf'\s*(?:초순|중순|하순|말|초|경)?\s*(?P<link>[~～∼–·,，-]|부터|까지|에서|내지|및|과|와)\s*'
    rf'(?P<tail>{_MARKED_MD}|{_MONTH}{_MONTH_SUFFIX}|{_BARE_MD}|{_MONTH}){_DATE_OR_NOTE_END}'
)
_DATE_DIGITS = re.compile(r'([0-9]+)')
_DATE_UNIT = re.compile(
    r'\s*(?:[%％]|(?:배|원|달러|유로|개사?(?!\s*찰)|명|척|건|톤|대|세대|곳|회|번|조|항|호|㎜|㎡|㎥|㎏|kg|mm|cm|m²)'
    r'(?=$|[^가-힣A-Za-z]|[은는이가을를에도과와]|당|씩|의|으로))', re.IGNORECASE
)
_ARTICLE_PREFIX = re.compile(r'(?:(?<![가-힣])제|[0-9]\s*조의)\s*$')
_YEAR_PREFIX = re.compile(rf'(?<![0-9])(?:[0-9]{{4}}|[{_DATE_QUOTES}]\s*[0-9]{{2}})\s*[.년]\s*$')
_DECIMAL_PREFIX = re.compile(r'(?<![0-9])[0-9]{1,3}[.,]\s*$')
_FOLLOWING_NUMBER = re.compile(r'[ \t]+[0-9]+(?![0-9.,)월일년])')
_LIST_JOIN = re.compile(r'\s*[,，]\s*')
_RANGE_LINKS = frozenset('~～∼–-')
_LOCAL_DATES = re.compile(r'\n\s*\n|(?<=[가-힣)”])\.(?=\s)|[!?|]')
_EARLIER_DATE = re.compile(r'앞서|이전|그 전|(?:하루|이틀|사흘|며칠|\d+\s*일)\s*전')
_NEXT_LIST_DATE = re.compile(rf'\s*[,，]\s*{_BARE_MD}\.?{_DATE_END}')
_LIST_START = re.compile(r'\s*[,，]?\s*[(（]?\s*')
_DATE_WORD = re.compile(r'\s*(?:투찰|마감|공고|입찰|개찰|계약|회의|합의)')
_SECTION_WORD = re.compile(r'\s*(?:[0-9]+\.\s*)*(?:항목|목차|소절|절|항|호|조)(?![가-힣A-Za-z])')
_DOTTED_MD = re.compile(rf'(?<![0-9.．]){_MONTH}\s*[.．]\s*{_DAY}[.．]{_MONTH_END}')
_DATE_TABLE = re.compile(r'(?m)^[ \t]*<[ \t]*표[ \t]*[0-9]+[ \t]*>')
_DATE_TABLE_YEAR = re.compile(
    r'(?m)^[ \t]*[*※][ \t]*(?:연도|년도)\s*표시가\s*없는\s*것은\s*([0-9]{4})년(?:의)?\s*월\s*[,，·]\s*일'
)
_BLANK_LINE = re.compile(r'\n[ \t]*\n')
_WIDE_YEAR_MONTH = re.compile(
    rf"{_DATE_START}(?P<year>[0-9]{{4}}|[{_DATE_QUOTES}]\s*[0-9]{{2}})"
    rf"(?P<gap>[\s.년·．/\-–]{{1,6}})(?P<month>{_MONTH}){_MONTH_END}"
)
_WIDE_KOREAN_MONTH_END = re.compile(r'\s*(?:[월년경.．~～∼–/-]|[0-9]{1,3}\)|[0-9]{1,2}\s*일|[,，]\s*[0-9]{1,2}\s*월|$)')
_MONTH_PERIOD = r'[ \t]*분(?=$|[^가-힣]|[은는을를이의에과와도만]|부터|까지)'
_MONTH_TOKEN = re.compile(
    rf'(?<![0-9])[0-9]+(?:\s*월(?!{_MONTH_PERIOD})'
    rf'|(?=\s*[~～∼–-]\s*[0-9]+\s*월(?!{_MONTH_PERIOD})))'
)
_AFTER_MONTH = re.compile(_MONTH_PERIOD)
_AFTER_MONTH_NUMBER = re.compile(rf'\s*월{_MONTH_PERIOD}')
_AFTER_DOTTED_YEAR = re.compile(rf'\s*{_MONTH}\s*월{_MONTH_PERIOD}')
_DOTTED_YEAR_TOKEN = re.compile(
    rf"(?<![0-9.,])(?:[{_DATE_QUOTES}]\s*[0-9]\s*[0-9]|(?:1\s*9|2\s*0)\s*[0-9]\s*[0-9])\s*[.．]"
)
_YEAR_SEPARATED_DATE = re.compile(
    r'(?<![0-9])(?:1\s*9|2\s*0)\s*[0-9]\s*[0-9]\s*[-/]\s*[0-9]{1,2}\s*[-/]\s*[0-9]{1,2}(?![0-9])'
)
_WIDE_MD_LIST = re.compile(rf'{_DATE_START}{_MONTH}\s*[.．]\s*{_DAY}\.?'
                           rf'(?:\s*[,，]\s*{_MONTH}\s*[.．]\s*{_DAY}\.?)+{_DATE_END}')
_WIDE_MD = re.compile(rf'{_MONTH}\s*[.．]\s*{_DAY}\.?')
_SHIFTS = (-2, -1, 1, 2)
_BOUNDARIES = tuple(date.fromisoformat(day) for day in {NEW_LAW_DATE, *(v.effective_from for v in VERSIONS)})

_NUMBER = r'(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?'
_KRW_MAGNITUDES = {'조': 12, '천억': 11, '백억': 10, '십억': 9, '억': 8,
                   '천만': 7, '백만': 6, '십만': 5, '만': 4, '천': 3, '백': 2, '십': 1}
_KRW_UNIT = r'(?:[천백십][ \t]*[억만]|[조억만천백십])'
_AFTER_UNIT = (r'(?:(?![가-힣A-Za-z])|(?=은|는|이|가|을|를|에|으?로|와|과|의|도|만|당|씩'
               r'|까지|부터|보다|마다|미만|이상|이하|정도|가량|규모|단위|기준))')
_NUMBER_START = r'(?<![0-9A-Za-z])(?<![0-9][.,])'
_MONEY = re.compile(
    rf'{_NUMBER_START}(?:(?P<lower>{_NUMBER})(?P<join>[ \t]*[~∼～–-][ \t]*))?'
    rf'(?P<amount>(?:{_NUMBER}[ \t]*{_KRW_UNIT}[ \t]*)*{_NUMBER})'
    rf'(?P<suffix>[ \t]*(?:{_KRW_UNIT}[ \t]*)?원){_AFTER_UNIT}'
)
_MONEY_PART = re.compile(rf'({_NUMBER})(?:[ \t]*({_KRW_UNIT}))?')
_TABLE_UNIT = re.compile(r'[(（][ \t]*단위[ \t]*[:：][ \t]*([^()（）\n]*원[^()（）\n]*)[)）]')
_TABLE_END = re.compile(r'\r?\n[ \t]*\r?\n|<[ \t]*표')
_TABLE_PROSE = re.compile(r'(?m)^[ \t]*(?:[*※]|[0-9]+\)?\.?[ \t]+(?:이와|위와|이러한|피심인들?은|이에|한편))')
_TABLE_OTHER_MEASURE = r'비율|(?:투찰|낙찰|인하|증감|점유)률|점수|평점|수량|물량|인원|종업원|건수|면적|중량|규격'
_TABLE_NON_MONEY = re.compile(rf'순번|번호|연도|연차|일시|일자|순위|{_TABLE_OTHER_MEASURE}|^\(?[%％]\)?$')
_TABLE_OTHER_HEADER = re.compile(rf'{_TABLE_OTHER_MEASURE}|\([ \t]*[%％][ \t]*\)')
_TABLE_MONEY = re.compile(r'금액|천원|백만원|억원|매출액?|원가|단가|투찰가|예정가|계약가|가격|이익|자산|자본|합계|총액')
_OTHER_TABLE_UNIT = re.compile(r'(?:^|[,，])[ \t]*(?:[%％]|점|개(?:사)?|세대|명|척|건|톤|캔|㎜|㎡|㎏|kg|mm|USD|달러|엔)(?=[ \t]*(?:[,，/]|$))',
                               re.IGNORECASE)
_BARE_TABLE_NUMBER = re.compile(
    rf'{_NUMBER_START}(?<![가-힣])(?P<value>{_NUMBER})(?=$|[\s|~∼～–\-),])'
    r'(?![.,][0-9]|[ \t]*(?:[%％]|년|월|일|순위|번|차|개|사|명|척|건|톤|㎜|㎡|㎏|kg\b|mm\b))'
)
_TABLE_NUMBERS = re.compile(
    rf"{_MONEY.pattern}|{_DATE_START}(?:{_EXPLICIT_DATE}|{_MARKED_MD}){_DATE_END}|{_BARE_TABLE_NUMBER.pattern}",
    re.VERBOSE,
)


class _Skip(Exception):
    """A perturbation would invalidate this item."""


def _map_text(value, change):
    if isinstance(value, str):
        return change(value)
    if isinstance(value, dict):
        return {key: _map_text(member, change) for key, member in value.items()}
    if isinstance(value, list):
        return [_map_text(member, change) for member in value]
    return value


def _model_text(items: list[Item]) -> str:
    # Shared evidence can be large and appears in several tasks and for several respondents.
    return '\0'.join(squash(text) for text in sorted({text for item in items for text in _texts(item.input)}))


def _name_pattern(names, *, gap='') -> re.Pattern:
    return re.compile('|'.join(gap.join(map(re.escape, name))
                               for name in sorted(names, key=lambda name: (-len(name), name))) or r'(?!)')


_PARTICLE_PAIRS = (('은', '는'), ('이', '가'), ('을', '를'), ('과', '와'),
                   ('으로', '로'), ('이나', '나'), ('이라', '라'), ('이며', '며'))
_PARTICLE_FORMS = {particle: pair for pair in _PARTICLE_PAIRS for particle in pair}
_PARTICLE = re.compile(
    rf"(?P<quote>[’'”\"]?)(?P<particle>{_name_pattern(_PARTICLE_FORMS).pattern})"
    r'(?=(?:부터|까지|서|도|만|는|라도)?(?![가-힣A-Za-z]))'
)


def _adjust_particle(match, name: str) -> str:
    last = name[-1]
    final = (ord(last) - ord('가')) % 28 if '가' <= last <= '힣' else 0
    closed, open_ = _PARTICLE_FORMS[match['particle']]
    return match['quote'] + (closed if final and (closed != '으로' or final != 8) else open_)


_REPRESENTATIVE = re.compile(r'(?P<person>.+?)\s*[(（]\s*(?P<business>.+?)\s*대표(?:자)?\s*[)）]')
_FORMER_LABEL = r'(?:구\s*상호(?:명)?|상호(?:명)?\s*변경\s*전|변경\s*전\s*상호(?:명)?|舊(?:\s*상호(?:명)?)?)'
_FORMER_NOTE = re.compile(
    rf'[(（]\s*(?:{_FORMER_LABEL}|상호(?:명)?\s*변경)\s*[:：]?\s*(?P<name>[^()（）,，]{{2,60}})[)）]'
)
_FORMER_INLINE = re.compile(
    rf'{_FORMER_LABEL}(?:\s*[:：]\s*(?P<bare>[^()（）,，.\n]{{2,40}})|'
    r'[^.!?()（）‘’“”\'"]{0,65}?[‘“\'"](?P<quoted>[^‘’“”\'"]{2,60})[’”\'"]|'
    r'(?:은|는)?\s+(?P<simple>[가-힣A-Za-z0-9&·-]{2,40}?)(?:이었다|였다|이다)?(?=\s*(?:[,，.;!?)]|$)))'
)
_FORMER_FROM = re.compile(
    r'(?<![가-힣A-Za-z0-9])(?:[‘“\'"](?P<quoted>[^‘’“”\'"]{2,60})[’”\'"]|'
    r'(?:[(（]주[)）]|㈜|주식회사\s+)?(?P<bare>[가-힣A-Za-z0-9&·-]{2,40}(?:\s*주식회사)?))'
    r'에서\s+[^.!?()（）]{0,40}?상호(?:명)?(?:로|를)?\s*변경'
)
_NAME_END = re.compile(r'(?:[\s‘’“”\'":：]+|(?:으로|로)\s*변경)$')


def _former_names(text):
    for pattern in (_FORMER_NOTE, _FORMER_INLINE, _FORMER_FROM):
        for match in pattern.finditer(text):
            old = next(name for name in match.groups() if name is not None)
            old = _NAME_END.sub('', old.strip(' \t\r\n‘’“”\'":：')).strip()
            if 2 <= len(squash(old)) <= 40:
                yield match.start(), plain_respondent(old)


def _firm_table(items: list[Item], text_sq: str, rng: random.Random) -> dict[str, str]:
    labels = sorted({label for item in items for label in (item.respondent, item.input.get('respondent')) if label})
    firms = defaultdict(set)
    for label, aliases in _respondent_names(labels, text_sq, list_aliases=True).items():
        base = _base(label)
        core = plain_respondent(base)
        if not core or not core.strip('○'):
            continue
        if representative := _REPRESENTATIVE.fullmatch(base):
            core = plain_respondent(representative['business'])
            person = plain_respondent(representative['person'])
            firms[core].update(alias for alias in (person, plain_respondent(base)) if alias.strip('○'))
        # The helper's first entry is the full label or its short-name qualifier '피심인'.
        firms[core].update([core, *aliases[1:]])

    alias_to_core = {alias: core for core, aliases in sorted(firms.items()) for alias in sorted(aliases)}
    mentions = _name_pattern(alias_to_core, gap=r'\s*')
    for text in sorted({text for item in items for text in _texts(item.input)}):
        for start, old in _former_names(text):
            if not old or old in alias_to_core:
                continue
            before = text[max(0, start - 160):start]
            sentence = re.split(r'(?<=[다음함])\.\s|[!?]', before)[-1]
            nearest = list(mentions.finditer(sentence))
            core = alias_to_core[squash(nearest[-1][0])] if nearest else old
            firms[core].add(old)

    aliases = {alias for names in firms.values() for alias in names}
    originals = _name_pattern(aliases)
    available = [name for name in FICTIONAL_FIRMS
                 if name not in text_sq and not originals.search(name) and not _REGION_CHECK.search(name)]
    table = {}
    for core in sorted(firms):
        if not available:
            raise _Skip('name_pool')
        fake = rng.choice(available)
        available.remove(fake)
        table.update(dict.fromkeys(firms[core], fake))
    return table


class _NameChange:
    def __init__(self, items: list[Item], text_sq: str, rng: random.Random):
        self.firms = _firm_table(items, text_sq, rng)
        firms = _name_pattern(self.firms, gap=r'\s*')
        names = rf'(?P<org_region>{_REGION_IN_ORG})|(?P<firm>{firms.pattern})|(?P<region>{_REGION_PATTERN})'
        self.pattern = re.compile(rf'(?:{names})(?:{_PARTICLE.pattern})?')
        self.original = _name_pattern(self.firms)
        self.change = lru_cache(maxsize=32)(self._change)

    def _change(self, text: str) -> tuple[str, int]:
        count = 0

        def substitute(match):
            nonlocal count
            firm = match['firm']
            if firm is not None:
                name = squash(firm)
                if len(name) > 1 and '\n' not in firm and len(firm.split()) == len(name):
                    # Leave letter-spaced spellings for the survivor check.
                    return match[0]
                fake = self.firms[name]
            else:
                fake = _REGION_CHANGES[squash(match['region'] or match['org_region'])]
            if match['particle'] is not None:
                fake += _adjust_particle(match, fake)
            count += 1
            return fake

        result = self.pattern.sub(substitute, text)
        if self.original.search(squash(result)):
            raise _Skip('name_survived')
        if _REGION_CHECK.search(result):
            raise _Skip('region_survived')
        return result, count

    def apply(self, inp: dict) -> tuple[dict, int]:
        count = 0

        def change(text):
            nonlocal count
            result, replaced = self.change(text)
            count += replaced
            return result

        return _map_text(inp, change), count


def _date_year(text: str) -> int:
    digits = text.lstrip(_DATE_QUOTES).strip()
    year = int(digits)
    if len(digits) == 2:
        return year + (1900 if year >= 70 else 2000)
    return year


def _wide_year_months(text: str):
    for match in _WIDE_YEAR_MONTH.finditer(text):
        if match['gap'].isspace() and not re.match(r'\s*[월.．]', text[match.end():match.end() + 8]):
            continue
        if '년' in match['gap'] and not _WIDE_KOREAN_MONTH_END.match(text, match.end()):
            continue
        if (_date_period(text, match) or _DATE_UNIT.match(text, match.end())
                or _ARTICLE_PREFIX.search(text, max(0, match.start() - 30), match.start())):
            continue
        yield match, (_date_year(match['year']), int(match['month']))


def _date_period(text, match):
    if match[0].endswith('월'):
        return _AFTER_MONTH.match(text, match.end())
    return _AFTER_MONTH_NUMBER.match(text, match.end())


def _dotted_date_candidates(text: str):
    # A bare dotted token needs a date label, a list or a table note naming its year.
    tables = []
    for note in _DATE_TABLE_YEAR.finditer(text):
        table = next(reversed(list(_DATE_TABLE.finditer(text, 0, note.start()))), None)
        if table and not _BLANK_LINE.search(text, table.end(), note.start()):
            tables.append((table.end(), note.start(), int(note[1])))
    candidates = []
    clauses = iter(CLAUSE_RE.finditer(text))
    clause = next(clauses, None)
    for match in _DOTTED_MD.finditer(text):
        start, end = match.span()
        while clause and clause.end() <= start:
            clause = next(clauses, None)
        if (clause and clause.start() <= start
                or _YEAR_PREFIX.search(text, max(0, start - 40), start)
                or _ARTICLE_PREFIX.search(text, max(0, start - 30), start)
                or _SECTION_WORD.match(text, end)):
            continue
        label = bool(_DATE_WORD.match(text, end))
        if label or not _DATE_UNIT.match(text, end):
            candidates.append((match, label))
    for index, (match, label) in enumerate(candidates):
        joins_previous = index > 0 and text[candidates[index - 1][0].end():match.start()].isspace()
        joins_next = index + 1 < len(candidates) and text[match.end():candidates[index + 1][0].start()].isspace()
        year = next((year for start, end, year in tables if start <= match.start() < end), None)
        if label or joins_previous or joins_next or year is not None:
            yield match, year


def _date_tail(text: str, end: int, month_only: bool):
    match = _DATE_TAIL.match(text, end)
    if match is None or _date_period(text, match) or _SECTION_WORD.match(text, match.end()):
        return None
    tail = match['tail']
    if tail.isdigit() and not (month_only and match['link'] in _RANGE_LINKS):
        return None
    if _DATE_UNIT.match(text, match.end()) and not (tail.endswith('.') and _DATE_WORD.match(text, match.end())):
        return None
    return match


@lru_cache(maxsize=512)
def _scan_dates(text: str):
    mentions = []
    problem = None
    last_written = None
    end = 0
    list_started = False
    dotted = {match.span(): year for match, year in _dotted_date_candidates(text)}
    clauses = iter(CLAUSE_RE.finditer(text))
    clause = next(clauses, None)
    for match in _DATE.finditer(text):
        start = match.start()
        if start < end:
            continue
        while clause and clause.end() <= start:
            clause = next(clauses, None)
        confirmed_dot = match.span() in dotted
        table_year = dotted.get(match.span())
        if (clause and clause.start() <= start or _date_period(text, match) or
                _ARTICLE_PREFIX.search(text, max(0, start - 30), start) or
                not confirmed_dot and _DATE_UNIT.match(text, match.end()) or
                match['yearless'] and _SECTION_WORD.match(text, match.end())):
            continue
        parts = tuple(_DATE_DIGITS.split(match[0]))
        values = list(map(int, parts[1::2]))
        anchor = None
        if match['yearless']:
            if _YEAR_PREFIX.search(text, max(0, start - 40), start):
                continue
            gap = text[max(end, start - 200):start]
            marked = match[0].endswith(('일', '.'))
            local = last_written is not None and start - end <= 200 and not _LOCAL_DATES.search(gap)
            starts_list = _LIST_START.fullmatch(gap) and _NEXT_LIST_DATE.match(text, match.end())
            continues_list = list_started and _LIST_JOIN.fullmatch(gap)
            if not marked and not (local and (starts_list or continues_list)):
                continue
            if not confirmed_dot and (_DECIMAL_PREFIX.search(gap) or _FOLLOWING_NUMBER.match(text, match.end())):
                continue
            if not local and table_year is None:
                # Without a written year, a Korean month/day is still a date.
                # Bare dotted tokens outside a date group can be section numbers.
                if match[0].endswith('일'):
                    problem = problem or 'year_unsure'
                continue
            anchor = table_year if table_year is not None else last_written
            values.insert(0, table_year if table_year is not None else last_written.year)
        elif match['short']:
            values[0] = _date_year(parts[0] + parts[1])

        month_only = len(values) == 2
        if month_only:
            values.append(1)
        try:
            before = date(*values)
        except ValueError:
            continue
        if anchor is None:
            last_written = before
            list_started = False
        elif isinstance(anchor, date):
            previous = mentions[-1][1]
            if ((starts_list or continues_list or confirmed_dot) and before.month < previous.month or
                    before.month < anchor.month and not _EARLIER_DATE.search(gap)):
                problem = problem or 'year_unsure'
            list_started = bool(starts_list or continues_list)
        else:
            list_started = False
        mentions.append((match, before, parts, month_only, anchor))
        end = match.end()
        tail_anchor = anchor if anchor is not None else before
        while extent := _date_tail(text, end, month_only):
            if dotted.get(extent.span('tail')) is not None:
                break  # A date in a table row takes its year from the table note.
            parts = tuple(_DATE_DIGITS.split(extent['tail']))
            values = list(map(int, parts[1::2]))
            month_only = len(values) == 1
            try:
                following = date(before.year, values[0], 1 if month_only else values[1])
            except ValueError:
                problem = problem or 'stale_date'
                break
            is_range = extent['link'] in _RANGE_LINKS or extent['link'] in ('부터', '까지', '에서', '내지')
            if following.month < before.month or is_range and not month_only and following < before:
                problem = problem or 'year_unsure'
            mentions.append((extent, following, parts, month_only, tail_anchor))
            before, end = following, extent.end()
    return tuple(mentions), problem


def _date_mentions(text: str):
    return iter(_scan_dates(text)[0])


def _date_span(match: re.Match) -> tuple[int, int]:
    return match.span('tail') if match.re is _DATE_TAIL else match.span()


def _check_date_shapes(text: str, spans: list[tuple[int, int]]) -> None:
    def check(shapes):
        covers = iter(spans)
        covered = next(covers, None)
        for match in shapes:
            start, end = match.span()
            while covered and covered[1] <= start:
                covered = next(covers, None)
            if not covered or start < covered[0] or end > covered[1]:
                raise _Skip('stale_date')

    wide_months = list(_wide_year_months(text))
    check(match for match, _ in wide_months)
    check(match for match, _ in _dotted_date_candidates(text))
    check(_MONTH_TOKEN.finditer(text))
    check(match for match in _DOTTED_YEAR_TOKEN.finditer(text) if not _AFTER_DOTTED_YEAR.match(text, match.end()))
    check(_YEAR_SEPARATED_DATE.finditer(text))
    anchors = iter(sorted({end for _, end in spans} | {match.end() for match, _ in wide_months}))
    anchor, following = None, next(anchors, None)
    for group in _WIDE_MD_LIST.finditer(text):
        while following is not None and following <= group.start():
            anchor, following = following, next(anchors, None)
        if (anchor is not None and _LIST_START.fullmatch(text, anchor, group.start())
                and not _DATE_UNIT.match(text, group.end())):
            check(_WIDE_MD.finditer(text, group.start(), group.end()))


class _DateShift:
    def __init__(self, months: int, today: date):
        self.months = months
        self.today = today
        self.fallback = False

    def target_month(self, before: date) -> tuple[int, int]:
        year, month = divmod(before.year * 12 + before.month - 1 + self.months, 12)
        return year, month + 1

    def day(self, before: date, anchor: date | int | None = None) -> tuple[date | None, list[str]]:
        year, month = self.target_month(before)
        problems = []
        if anchor is not None and (year != before.year
                                   or isinstance(anchor, date) and year != self.target_month(anchor)[0]):
            problems.append('year_rollover')
        if year < date.min.year:
            return None, [*problems, 'invalid_day']
        if year > date.max.year:
            return None, [*problems, 'future']
        after = date(year, month, min(before.day, monthrange(year, month)[1]))
        if after.day != before.day:
            problems.append('invalid_day')
        first, last = sorted((before, after))
        if any(first < day <= last for day in _BOUNDARIES):
            problems.append('boundary')
        if after > self.today:
            problems.append('future')
        return after, problems

    def checked_day(self, before: date, anchor: date | int | None = None, *, critical: bool) -> date:
        after, problems = self.day(before, anchor)
        if after is None:
            raise _Skip(problems[0])
        for reason in problems:
            if critical or not self.fallback or reason == 'future':
                raise _Skip(reason)
        return after

    def iso(self, text: str) -> str:
        return self.checked_day(date.fromisoformat(text), critical=True).isoformat()

    def text(self, text: str, evidence: Collection[date] = (), *, critical: bool = False) -> tuple[str, int]:
        chunks, cursor, clamped = [], 0, 0
        mentions, problem = _scan_dates(text)
        if problem:
            raise _Skip(problem)
        _check_date_shapes(text, [_date_span(match) for match, *_ in mentions])
        if not mentions:
            return text, 0
        replaced, expected = [], []
        offset = 0
        written_year = None
        explicit_short, explicit_quote = False, ''
        for match, before, original, month_only, anchor in mentions:
            after = self.checked_day(before, anchor, critical=critical or (not month_only and before in evidence))
            if (before.year, before.month) == (after.year, after.month):
                raise _Skip('stale_date')
            expected.append((after, month_only))
            clamped += after.day != before.day
            parts = list(original)
            prefix = ''
            if anchor is not None:
                field = 1
                # A written year here can become the anchor for the following dates.
                if after.year != before.year or isinstance(anchor, date) and after.year != written_year:
                    if isinstance(anchor, date) and explicit_short:
                        prefix = f'{explicit_quote}{after.year % 100:02d}.'
                        if len(parts) > 3:
                            prefix += parts[2].partition('.')[2]
                    elif '월' in match[0]:
                        prefix = f'{after.year:04d}년 '
                    else:
                        prefix = f'{after.year:04d}. '
                    written_year = after.year
            else:
                field = 3
                written_year = after.year
                explicit_short, explicit_quote = match['short'] is not None, parts[0]
                parts[1] = f'{after.year % 100:02d}' if explicit_short else f'{after.year:04d}'
            fields = (after.month,) if month_only else (after.month, after.day)
            iso = anchor is None and parts[2] == '-'
            for index, value in zip(range(field, len(parts), 2), fields):
                parts[index] = f'{value:02d}' if iso or parts[index].startswith('0') else str(value)
            start, _ = _date_span(match)
            replacement = prefix + ''.join(parts)
            replaced.append((start + offset, start + offset + len(replacement)))
            offset += len(replacement) - (match.end() - start)
            chunks.extend((text[cursor:start], replacement))
            cursor = match.end()

        chunks.append(text[cursor:])
        result = ''.join(chunks)
        shifted, problem = _scan_dates(result)
        _check_date_shapes(result, replaced)
        if problem or expected != [(day, month_only) for _, day, _, month_only, _ in shifted]:
            raise _Skip('date_count')
        return result, clamped


def _violation_dates(item: Item):
    for key in ('violation_start', 'violation_end', 'violation_date'):
        if item.meta.get(key):
            yield item.meta[key]


def _year_months(days):
    return {(day.year, day.month) for day in days}


def _choose_date_shift(items: list[Item], rng: random.Random) -> _DateShift:
    shifts = list(_SHIFTS)
    rng.shuffle(shifts)
    today = datetime.now(timezone.utc).date()
    occurrences = Counter()
    texts = Counter()
    answer_months = []
    for item in items:
        days = [item.decision_date, *_violation_dates(item)]
        if item.task == 'T2':
            answers = item.answer['start'], item.answer['end']
            days.extend(answers)
            facts = (day for _, day, *_ in _date_mentions(item.input.get('facts') or ''))
            answer_months.append((_year_months(map(date.fromisoformat, answers)), set(facts)))
        occurrences.update((date.fromisoformat(day), None) for day in days)
        for key, value in item.input.items():
            if key != 'decision_date' or value != item.decision_date:
                texts.update(_texts(value))
    for text, count in texts.items():
        for _, before, _, _, anchor in _date_mentions(text):
            occurrences[before, anchor] += count

    best, best_score = None, None
    for months in shifts:
        shift = _DateShift(months, today)
        problems = sum(count * len(shift.day(*dates)[1]) for dates, count in occurrences.items())
        # A moved date can land in an old T2 answer month and block that pair.
        collisions = sum(any(shift.target_month(day) in old for day in facts) for old, facts in answer_months)
        if (collisions, problems) == (0, 0):
            return shift
        if best_score is None or (collisions, problems) < best_score:
            best, best_score = shift, (collisions, problems)
    best.fallback = True
    return best


def _shift_item_dates(item: Item, inp: dict, dates: _DateShift) -> tuple[dict, dict, str, int]:
    decision_date = dates.iso(item.decision_date)
    for day in _violation_dates(item):
        dates.iso(day)

    answer = item.answer
    evidence = set()
    if item.task == 'T2':
        start, end, basis = answer['start'], answer['end'], answer.get('end_basis')
        answer = dict(answer, start=dates.iso(start), end=dates.iso(end))
        end_day = date.fromisoformat(end)
        evidence.update((date.fromisoformat(start), end_day))
        if t2_end_derived(inp.get('facts'), end, basis):
            evidence.add(end_day + timedelta(days=1))

    shifted, clamped = {}, 0

    def shift_text(text: str, field: str) -> str:
        nonlocal clamped
        result, count = dates.text(text, evidence if field == 'facts' else (), critical=field == 'decision_date')
        clamped += count
        return result

    for key, value in inp.items():
        if key == 'decision_date' and value == item.decision_date:
            shifted[key] = decision_date
        else:
            shifted[key] = _map_text(value, lambda text: shift_text(text, key))
    if item.task == 'T2':
        facts = shifted.get('facts') or ''
        old_months = _year_months(map(date.fromisoformat, (start, end)))
        new_months = _year_months(day for _, day, *_ in _date_mentions(facts))
        new_months.update(pair for _, pair in _wide_year_months(facts))
        if old_months & new_months:
            raise _Skip('stale_date')
        if (answerable_t2(inp.get('facts'), start, end, basis)
                and not answerable_t2(facts, answer['start'], answer['end'], basis)):
            # A next-day event can stop supporting the answer when month lengths differ.
            raise _Skip('date_count')
    return shifted, answer, decision_date, clamped


def _check_other_edits(before: dict, after: dict) -> None:
    # A name can overlap a date token or change how the date is read.
    for source, result in zip(_texts(before), _texts(after), strict=True):
        if source == result:
            continue
        old, old_problem = _scan_dates(source)
        new, new_problem = _scan_dates(result)
        if (old_problem != new_problem or
                [(match[0], day) for match, day, *_ in old] != [(match[0], day) for match, day, *_ in new] or
                [pair for _, pair in _wide_year_months(source)] != [pair for _, pair in _wide_year_months(result)]):
            raise _Skip('stale_date')
        _check_date_shapes(result, [_date_span(match) for match, *_ in new])


def _scaled_number(text: str, scale: Decimal, *, integer: bool = False) -> str:
    value = Decimal(text.replace(',', ''))
    if not value:
        return text
    figures = len(value.as_tuple().digits)
    with localcontext() as ctx:
        ctx.prec = figures + len(scale.as_tuple().digits) + 1
        scaled = value * scale
        if integer and '.' not in text:
            rounded = scaled.to_integral_value(rounding=ROUND_HALF_UP)
        else:
            rounded = scaled.quantize(Decimal(1).scaleb(scaled.adjusted() - figures + 1))
            rounded = rounded.quantize(Decimal(1).scaleb(rounded.adjusted() - figures + 1))
    return format(rounded, ',f' if ',' in text else 'f')


def _scale_money(match, scale: Decimal) -> str:
    amount, suffix = match['amount'], match['suffix']
    parts = _MONEY_PART.findall(amount + suffix)
    if len(parts) == 1:
        value = _scaled_number(amount, scale, integer=True)
        if match['lower'] is not None:
            value = _scaled_number(match['lower'], scale, integer=True) + match['join'] + value
        return value + suffix

    magnitudes = [_KRW_MAGNITUDES.get(squash(unit), 0) for _, unit in parts]
    with localcontext() as ctx:
        ctx.prec = sum(len(number) for number, _ in parts) + max(magnitudes) + len(scale.as_tuple().digits) + 1
        amounts = [Decimal(number.replace(',', '')).scaleb(power) for (number, _), power in zip(parts, magnitudes)]
        won = sum(amounts[1:], amounts[0])
        grouping = ',f' if ',' in parts[0][0] else 'f'
        if won == won.to_integral_value():
            result = (won * scale).to_integral_value(rounding=ROUND_HALF_UP).scaleb(-magnitudes[0])
            value = format(result.normalize(), grouping)
        else:
            value = _scaled_number(format(won.scaleb(-magnitudes[0]), grouping), scale)
    return value + parts[0][1] + (' 원' if suffix.endswith((' 원', '\t원')) else '원')


def _table_money_mentions(text: str, unit: str, *, strict: bool = True):
    """Yield offsets and tokens for the money cells whose units can be identified."""
    # A paragraph or a source note can follow the rows before the next table marker.
    note = _TABLE_PROSE.search(text)
    body, rest = (text[:note.start()], text[note.start():]) if note else (text, '')
    lines = body.splitlines(keepends=True)
    index = next((i for i, line in enumerate(lines) if line.strip()), len(lines))
    header = lines[index] if index < len(lines) else ''
    if '|' in header:
        cells = re.compile(r'([ \t]*\|[ \t]*)')
    elif '\t' in header.strip():
        cells = re.compile(r'(\t+)')
    else:
        cells = re.compile(r'( +)')
    labels = cells.split(header.strip())[::2]
    money = {column for column, label in enumerate(labels)
             if _TABLE_MONEY.search(label) and not _TABLE_NON_MONEY.search(label)}
    non_money = any(_TABLE_NON_MONEY.search(label) for label in labels)
    has_header = bool(money or non_money or not _BARE_TABLE_NUMBER.search(header) and not _MONEY.search(header))
    mixed_units = bool(_OTHER_TABLE_UNIT.search(unit))
    if has_header:
        # Extracted PDF tables can distribute column headings across several lines.
        for line in lines[index:]:
            if _BARE_TABLE_NUMBER.search(line) or _MONEY.search(line):
                break
            mixed_units |= bool(_TABLE_OTHER_HEADER.search(line))
    numbered = re.compile(r'[ \t]*([0-9]{1,3})[ \t]+(?=\S)')
    leading = [int(match[1]) for match in map(numbered.match, lines) if match]
    sequential = len(leading) > 1 and leading == list(range(leading[0], leading[0] + len(leading)))

    offset = 0
    for i, line in enumerate(lines):
        start_of_line = offset
        offset += len(line)
        if (i == index and has_header) or not line.strip():
            continue
        if money and (non_money or mixed_units):
            start = len(line) - len(line.lstrip())
            end = len(line.rstrip())
            fields = cells.split(line[start:end])
            if len(fields[::2]) == len(labels):
                start_of_field = start_of_line + start
                for position, field in enumerate(fields):
                    if position % 2 == 0 and position // 2 in money:
                        for match in _TABLE_NUMBERS.finditer(field):
                            if match['amount'] is not None or match['value']:
                                yield start_of_field, match
                    start_of_field += len(field)
                continue
        if mixed_units and _BARE_TABLE_NUMBER.search(line):
            if strict:
                raise _Skip('money_table')
            continue
        # Preserve list/row markers, page markers and paragraph labels.
        ordinal = re.match(r'[ \t]*(?:\d+[.)](?![0-9])|-\s+\d+\s+-|===.*===)', line)
        if ordinal is None and sequential:
            ordinal = numbered.match(line)
        first = ordinal.end() if ordinal else 0
        for match in _TABLE_NUMBERS.finditer(line[first:]):
            value = match['value']
            if match['amount'] is not None or value and not re.fullmatch(r'(?:19|20)[0-9]{2}', value):
                yield start_of_line + first, match
    for match in _MONEY.finditer(rest):
        yield len(body), match


def _scale_table(text: str, unit: str, scale: Decimal) -> str:
    chunks, cursor = [], 0
    for offset, match in _table_money_mentions(text, unit):
        start, end = match.span()
        replacement = (_scale_money(match, scale) if match['amount'] is not None
                       else _scaled_number(match['value'], scale, integer=True))
        chunks.extend((text[cursor:offset + start], replacement))
        cursor = offset + end
    return ''.join((*chunks, text[cursor:]))


def _scale_text(text: str, scale: Decimal) -> str:
    def prose(match):
        return _scale_money(match, scale)

    chunks, cursor = [], 0
    for match in _TABLE_UNIT.finditer(text):
        if match.start() < cursor:
            raise _Skip('money_table')
        end = _TABLE_END.search(text, match.end())
        if end is None:
            raise _Skip('money_table')
        chunks.extend((_MONEY.sub(prose, text[cursor:match.start()]), match[0],
                       _scale_table(text[match.end():end.start()], match[1], scale)))
        cursor = end.start()
    chunks.append(_MONEY.sub(prose, text[cursor:]))
    return ''.join(chunks)


def _require_dev(item: Item):
    if item.meta.get('split') != 'dev':
        raise ValueError('개발 세트 문항만 바꿀 수 있습니다.')


def _perturb(item: Item, kind: str, rng: random.Random, names=None, dates=None) -> Item | str:
    inp, answer, decision_date = item.input, item.answer, item.decision_date
    scale = None
    names_replaced = clamped = 0
    if item.meta.get('leak'):
        return 'leak'
    try:
        if names is not None:
            inp, names_replaced = names.apply(inp)
            if dates is not None:
                _check_other_edits(item.input, inp)
        if dates is not None:
            before = inp
            inp, answer, decision_date, clamped = _shift_item_dates(item, inp, dates)
            if (kind == 'dates' and answer == item.answer
                    and all(inp[key] == value for key, value in before.items() if key != 'decision_date')):
                return 'no_change'
        if kind == 'numbers':
            scale = rng.uniform(*rng.choice(((0.6, 0.9), (1.1, 1.6))))
            factor = Decimal(str(scale))
            inp = _map_text(inp, lambda text: _scale_text(text, factor))
    except _Skip as error:
        return str(error)
    if kind != 'rerun' and (inp, answer, decision_date) == (item.input, item.answer, item.decision_date):
        return 'no_change'
    if _leaks(item.task, inp, answer):
        return 'leak'
    record = dict(kind=kind, shift_months=None, scale=scale, names_replaced=names_replaced)
    if dates is not None:
        record.update(shift_months=dates.months, clamped=clamped)
    changed = derived_item(item, kind, input=inp, answer=answer, record=record)
    return replace(changed, decision_date=decision_date)


def perturb_item(item: Item, kind: str, rng: random.Random, *, avoid: str = '') -> Item | str:
    _require_dev(item)
    if item.task not in KINDS[kind]:
        return 'task'
    if item.meta.get('long'):
        return 'long'
    names = None
    if kind in ('names', 'all'):
        try:
            names = _NameChange([item], _model_text([item]) + '\0' + squash(avoid), rng)
        except _Skip as error:
            return str(error)
    dates = _choose_date_shift([item], rng) if kind in ('dates', 'all') else None
    return _perturb(item, kind, rng, names, dates)


def build_set(kind: str, items: list[Item], seed: int = SEED) -> tuple[list[Item], dict]:
    tasks = KINDS[kind]
    decisions = defaultdict(list)
    original, made, skipped = dict.fromkeys(tasks, 0), dict.fromkeys(tasks, 0), Counter()
    change_names = kind in ('names', 'all')
    for item in items:
        _require_dev(item)
    document = _unions(
        list({item.decision_no for item in items}),
        ((item.decision_no, no) for item in items for no in item.meta.get('group') or ()),
    ) if change_names else {}
    for index, item in enumerate(items):
        no = document.get(item.decision_no, item.decision_no)
        decisions[no].append((index, item))

    built = {}
    for decision_no, indexed in decisions.items():
        candidates = [(index, item) for index, item in indexed if item.task in tasks and not item.meta.get('long')]
        for _, item in candidates:
            original[item.task] += 1
        if not candidates:
            continue
        rng = random.Random(f'{seed}|{kind}|{decision_no}')
        names = None
        if change_names:
            members = [item for _, item in indexed]
            try:
                names = _NameChange(members, _model_text(members), rng)
            except _Skip as error:
                skipped[str(error)] += len(candidates)
                continue
        dates = _choose_date_shift([item for _, item in candidates], rng) if kind in ('dates', 'all') else None
        state = rng.getstate()
        for index, item in candidates:
            rng.setstate(state)
            result = _perturb(item, kind, rng, names, dates)
            if isinstance(result, str):
                skipped[result] += 1
            else:
                built[index] = result
                made[item.task] += 1
    return [built[index] for index in sorted(built)], dict(original=original, made=made, skipped=dict(skipped))
