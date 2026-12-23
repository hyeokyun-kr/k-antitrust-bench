from kab.select import is_target, load_listing, select_targets
from conftest import fixture_path


def test_is_target_keeps_primary_cartel_decision():
    row = {"대표위반유형": "부당한 공동행위", "의결일": "2026-01-08", "의결번호": "의결2026-002",
           "대표조치유형": "과징금", "사건명": "광양지역 7개 레미콘 제조·판매사업자의 부당한 공동행위에 대한 건"}
    assert is_target(row)


def test_is_target_drops_side_decisions():
    base = {"대표위반유형": "부당한 공동행위", "의결일": "2026-03-01", "의결번호": "의결2026-050", "대표조치유형": "과징금"}
    assert not is_target({**base, "사건명": "○○의 부당한 공동행위에 대한 건 관련 과징금 납부기한 연장 신청에 대한 건"})
    assert not is_target({**base, "의결번호": "약식2026-002", "사건명": "x"})
    assert not is_target({**base, "의결일": "2015-12-31", "사건명": "x"})
    assert not is_target({**base, "대표조치유형": "재결기각", "사건명": "x"})


def test_listing_sample_has_five_targets():
    rows = load_listing(fixture_path("listing_sample.jsonl"))
    assert len(rows) == 20
    assert sum(is_target(r) for r in rows) == 5


def test_select_targets_merges_case_numbers():
    base = {"대표위반유형": "부당한 공동행위", "의결일": "2026-03-01", "의결번호": "의결2026-050",
            "대표조치유형": "과징금", "사건명": "x"}
    out = select_targets([{**base, "사건번호": "A"}, {**base, "사건번호": "B"}])
    assert len(out) == 1 and out[0]["사건번호들"] == ["A", "B"]
