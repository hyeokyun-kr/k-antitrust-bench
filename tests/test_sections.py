from conftest import read_fixture
from kab.sections import split_sections, page_of, squash


def test_split_2026_002():
    s = split_sections(read_fixture("D2026-002.txt"))
    assert "과징금을 국고에 납부" in s.order
    assert s.basic_facts.lstrip().startswith("1. 기초사실")
    assert "인정사실" in s.found_facts[:40]
    assert "부과기준율 2%" in " ".join(s.penalty.split())
    assert "법 제40조 제1항 제1호 및 제3호에 해당" in s.conclusion.replace("\n", "")
    assert "과징금" not in s.found_facts[:200]


def test_split_2017_317():
    s = split_sections(read_fixture("D2017-317.txt"))
    assert "법 제19조 제1항 제1호에 위반" in s.conclusion.replace("\n", "")
    assert "1백만 원 단위 미만의 금액을 버린" in s.penalty.replace("\n", "")


def test_page_of():
    t = read_fixture("D2026-002.txt")
    assert page_of(t, t.index("<표 39>")) == 43


def test_squash():
    assert squash(" 광현레미\n콘 ") == "광현레미콘"


def test_roman_heading_and_no_false_conclusion():
    t = "주 문\n1. 과징금을 납부\n이 유\nⅠ. 기초사실\nA\nⅡ. 위법성 판단\n결론이 나오면 좋다\nⅢ. 처분\n나. 과징금\nX\nⅣ. 결론\nZ"
    s = split_sections(t)
    assert s.basic_facts.startswith("Ⅰ. 기초사실")
    assert s.penalty.startswith("나. 과징금") and "Z" not in s.penalty
    assert s.conclusion.startswith("Ⅳ. 결론")
    assert "결론이 나오면" in s.illegality


def test_conclusion_excludes_signature_and_attachments():
    body = "주 문\n과징금을 납부\n이 유\n1. 기초사실\nA\n2. 위법성 판단\nB\n3. 처분\n가. 시정조치\nC\n4. 결론\n"
    tail = "\n\n<별지 1>\n법 제45조 제1항 제1호\n"
    for sig in ("공정거래위원회는 위와 같이 의결하였다.", "공정거래위원회는 위와 같이\n의 결 하였다."):
        s = split_sections(body + "법 제40조 제1항 제1호에 해당\n" + sig + "\n2026. 1. 8.\n위원장 홍길동" + tail)
        assert "제40조" in s.conclusion and "제45조" not in s.conclusion
    s = split_sections(body + "법 제40조 제1항 제1호에 해당" + tail)  # no signature: cut at 별지
    assert "제40조" in s.conclusion and "제45조" not in s.conclusion
