import json
import re
from pathlib import Path

import pytest

from kab import refs
from kab.calculator import VERSIONS
from kab.items import Item
from kab.refs import law_version_for, refs_for


def item_on(date, task):
    company = "가상별빛철도주식회사"
    return Item("sample", task, "의결 2099-999", date, company,
                {"decision_date": date, "respondent": company,
                 "facts": "해오라기 터널에서 열차 배차를 논의하였다."}, {}, {})


def test_refs_switch_at_2021_12_30():
    old = refs_for(item_on("2021-12-29", "T1"))
    new = refs_for(item_on("2021-12-30", "T1"))
    assert "제19조" in old and "제40조" in new
    assert "제40조" not in old
    assert "제19조" not in new


@pytest.mark.parametrize("day", [v.effective_from for v in VERSIONS] + ["2026-01-08"])
def test_refs_length_cap(day):
    assert len(refs_for(item_on(day, "T3L1"))) <= 40_000


def test_refs_reject_oversize_instead_of_truncating(monkeypatch):
    monkeypatch.setattr(refs, "_notice", lambda day: "가" * 40_001)
    with pytest.raises(ValueError, match="열린책 참고 자료.*40,000자"):
        refs_for(item_on("2026-01-08", "T3L1"))


def test_refs_have_no_case_text():
    item = item_on("2026-01-08", "T4")
    r = refs_for(item)
    assert re.search(r"의결\s*\d{4}", r) is None
    assert "피심인" not in r
    assert "해오라기 터널" not in r
    assert item.input["respondent"] not in r
    assert "의결서에 명시하여야 한다." in r


def test_refs_are_built_only_from_rule_files(monkeypatch):
    day = "2021-12-30"
    files = {
        "법조문_판목록.json": json.dumps({
            "covered_from": day,
            "covered_through": day,
            "law": [{"version": "가상법률", "effective_from": day,
                     "articles": [{"file": "법조문/법률.txt"}]}],
            "decree": [{"version": "가상시행령", "effective_from": day,
                        "articles": [{"file": "법조문/시행령.txt"}]}],
            "notice_tables": {day: {"file": "법조문/표.txt"}},
        }),
        "법조문/법률.txt": "법률 조문",
        "법조문/시행령.txt": "시행령 조문",
        f"{day}_과징금고시.txt": (
            "고시 제목\n고시 번호\nⅡ. 앞부분\nⅢ. 기준\nⅣ. 의결일·의결서\nⅤ. 뒷부분"
        ),
        "법조문/표.txt": "부과기준율 표",
    }

    def read_rule(path, *, encoding):
        assert encoding == "utf-8"
        return files[path.relative_to(refs._RULES_DIR).as_posix()]

    for name in ("_read_text", "_index", "_notice"):
        monkeypatch.setattr(refs, name, getattr(refs, name).__wrapped__)
    monkeypatch.setattr(Path, "read_text", read_rule)

    assert refs_for(item_on(day, "T4")) == "\n\n".join((
        f"독점규제 및 공정거래에 관한 법률 가상법률 (시행 {day})",
        "법률 조문",
        f"독점규제 및 공정거래에 관한 법률 시행령 가상시행령 (시행 {day})",
        "시행령 조문",
        "고시 제목\n고시 번호",
        "Ⅲ. 기준\nⅣ. 의결일·의결서",
        "부과기준율 표",
    ))


@pytest.mark.parametrize("day", ["2014-12-31", "2015-10-06"])
def test_refs_reject_dates_before_first_notice(day):
    with pytest.raises(ValueError, match=f"열린책 참고 자료.*2015-10-07.*{day}"):
        refs_for(item_on(day, "T1"))


def test_refs_reject_notice_without_matching_sections(monkeypatch):
    monkeypatch.setattr(refs, "_notice", refs._notice.__wrapped__)
    monkeypatch.setattr(refs, "_read_text", lambda filename: "고시 제목\nⅢ. 기준\nⅤ. 뒷부분")
    with pytest.raises(ValueError, match="과징금 고시의 Ⅲ, Ⅳ를 찾을 수 없습니다: 2021-12-30"):
        refs._notice("2021-12-30")


def test_law_version_follows_effective_history():
    assert law_version_for("2015-01-01") == "제12708호"
    assert law_version_for("2021-12-29") == "제17290호"
    assert law_version_for("2021-12-30") == "제17799호"
    assert law_version_for("2025-10-01") == "제21066호"


@pytest.mark.parametrize(("day", "version"), [
    ("2021-05-19", "제16998호"),
    ("2021-05-20", "제17290호"),
    ("2022-06-28", "제17799호"),
    ("2022-06-29", "제18661호"),
    ("2022-12-29", "제18661호"),
    ("2022-12-30", "제17799호"),
])
def test_law_version_at_effective_date_boundaries(day, version):
    assert law_version_for(day) == version


@pytest.mark.parametrize("day", ["20211230", "2021/12/30", "2021-02-29"])
def test_law_version_rejects_invalid_date(day):
    with pytest.raises(ValueError):
        law_version_for(day)


@pytest.mark.parametrize("day", ["2014-12-31", "2027-01-01"])
def test_law_version_rejects_dates_outside_coverage(day):
    with pytest.raises(ValueError, match="법조문을 모은 기간을 벗어납니다"):
        law_version_for(day)


def test_refs_use_the_date_in_the_input_for_notice_and_tables():
    item = item_on("2026-04-29", "T3L1")
    item.input["rules_version"] = "제2017-21호"
    before = refs_for(item)
    item.input["decision_date"] = "2026-04-30"
    after = refs_for(item)
    assert "제2024-21호" in before and "15.0% 이상 20.0% 이하" in before
    assert "제2026-3호" in after and "18% 이상 20% 이하" in after
    assert "제50조(과징금)" in after and "3. 2차 조정" in after
