from conftest import read_fixture
from kab.evidence import quote_in_source


def test_quote_with_linebreak():
    assert quote_in_source("광현레미콘 주식회사", "피심인 …, 광현레미\n콘 주식회사, 중원산업")


def test_quote_missing():
    assert not quote_in_source("부과기준율 3%", read_fixture("D2026-002.txt"))


# --- added beyond the brief -------------------------------------------------

def test_empty_or_blank_quote_is_not_evidence():
    text = read_fixture("D2026-002.txt")
    assert not quote_in_source("", text) and not quote_in_source(" \n ", text)
    assert not quote_in_source(None, text)


def test_quote_across_spaces_in_source():
    assert quote_in_source("부과기준율2%를적용한다", "해당하는 부과기준율 2%를\n적용한다.")
