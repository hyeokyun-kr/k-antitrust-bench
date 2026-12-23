import unicodedata
from kab.corpus import find_text_path, build_working_copy, load_working_copy
from conftest import read_fixture


def test_find_text_path_nfd(tmp_path):
    (tmp_path / "2026").mkdir()
    name = unicodedata.normalize("NFD", "2026-01-08_의결2026-002_광양지역.txt")
    (tmp_path / "2026" / name).write_text("x", encoding="utf-8")
    assert find_text_path("의결2026-002", "2026", tmp_path) is not None
    assert find_text_path("의결2026-003", "2026", tmp_path) is None


def test_build_working_copy_skips_and_roundtrips(tmp_path):
    (tmp_path / "2026").mkdir()
    (tmp_path / "2026" / "2026-01-08_의결2026-002_a.txt").write_text(read_fixture("D2026-002.txt"), encoding="utf-8")
    (tmp_path / "2026" / "2026-01-09_의결2026-004_b.txt").write_text("주문 없음", encoding="utf-8")
    rows = [{"의결번호": n, "의결일": d, "사건명": "t", "사건번호들": ["c1"]}
            for n, d in [("의결2026-002", "2026-01-08"), ("의결2026-004", "2026-01-09"), ("의결2026-005", "2026-01-10")]]
    out = tmp_path / "work" / "decisions.jsonl"
    assert build_working_copy(rows, out, root=tmp_path) == 1
    ds = load_working_copy(out)
    assert ds[0].decision_no == "의결2026-002" and ds[0].case_nos == ["c1"]
    reasons = (tmp_path / "work" / "skipped.jsonl").read_text(encoding="utf-8")
    assert "no_fine_order" in reasons and "no_text" in reasons


def test_build_working_copy_order_mark_across_linebreak(tmp_path):
    (tmp_path / "2026").mkdir()
    (tmp_path / "2026" / "2026-01-08_의결2026-002_a.txt").write_text("과징금을 국고에\n납부하여야 한다", encoding="utf-8")
    rows = [{"의결번호": "의결2026-002", "의결일": "2026-01-08", "사건명": "t", "사건번호들": ["c1"]}]
    assert build_working_copy(rows, tmp_path / "w" / "d.jsonl", root=tmp_path) == 1


def test_has_fine_order_variants():
    from kab.corpus import has_fine_order
    assert has_fine_order("2. 피심인들은 다음 각 호에 따라 과징금을 납부하여야 한다.")
    assert has_fine_order("과징금을 국고에\n납부하여야 한다")
    assert not has_fine_order("1. 시정명령을 한다.\n2. 피심인에게 경고한다.")
