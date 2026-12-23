from pathlib import Path

FIXTURES = Path(__file__).parent / 'fixtures'


def fixture_path(name: str) -> Path:
    return FIXTURES / name


def read_fixture(name: str) -> str:
    return fixture_path(name).read_text(encoding='utf-8')


_META = {
    'D2026-002.txt': ('의결2026-002', '2026-01-08'),
    'D2017-317.txt': ('의결2017-317', '2017-10-13'),
}


def load(name: str):
    from kab.corpus import Decision
    from kab.sections import split_sections
    no, date = _META[name]
    d = Decision(no, date, '', [], read_fixture(name))
    return d, split_sections(d.text)


D26_AMOUNTS = {"동양레미콘 주식회사": 312_000_000, "주식회사 케이더블유": 432_000_000,
               "주식회사 고려레미콘": 326_000_000, "광현레미콘 주식회사": 323_000_000,
               "중원산업 주식회사": 268_000_000, "주식회사 서흥산업": 288_000_000,
               "전국산업 주식회사": 290_000_000}


def find_resp(rec, short: str):
    """The one respondent whose formal name contains `short` (spaces ignored)."""
    key = ''.join(short.split())
    hits = [r for r in rec.respondents if key in ''.join(r.name.split())]
    assert len(hits) == 1, f'{short!r}: {len(hits)} respondents match in {[r.name for r in rec.respondents]}'
    return hits[0]
