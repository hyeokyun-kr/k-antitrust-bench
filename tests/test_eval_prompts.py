import json
import re
from dataclasses import replace
from itertools import islice

import pytest

from kab.codebook import END_BASIS, START_BASIS
from kab.eval_prompts import VARIANTS, build_prompt
from kab.items import ADJ, ITEMS_DIR, TASKS, Item


def dev_items(task):
    path = ITEMS_DIR / f"{task}.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as rows:
            for line in rows:
                row = json.loads(line)
                meta = row["meta"]
                if meta["split"] == "dev" and not (meta.get("long") or meta.get("excluded_by_review")):
                    yield Item(**row)


def fixture_item(task):
    inputs = {"decision_date": "2000-01-01"}
    if task.startswith("T5"):
        inputs.update(rules_version="제2021-50호", law_regime="new40", rounding_unit_krw=1_000_000,
                      related_sales_krw=15_000_000, base_rate_pct=2.5, base_fixed_krw=None)
        inputs.update({key: [] for key in ADJ})
    else:
        inputs.update(respondent="가상회사")
        if task == "T4":
            inputs.update(rules_version=None)
            inputs.update({f"{key}_passage": "조정 내용을 담은 문단." for key in ADJ})
        else:
            inputs["facts"] = "가상회사가 다른 회사들과 입찰 전에 여러 번 만났다."
        if task == "T3L2":
            inputs["reasoning"] = "경쟁에 미친 영향을 고려한다."
    answers = {
        "T1": {"articles": ["40-1-8"]},
        "T2": {"start": "1999-01-03", "end": "1999-02-28"},
        "T3L1": {"base_rate_pct": 2.75},
        "T3L2": {"base_rate_pct": 2.75},
        "T5syn": {"base": 375_000},
        "T5orig": {"base": 375_000},
    }
    return Item(f"{task}-fixture", task, "의결가상-001", inputs["decision_date"],
                "가려야 할 이름", inputs, answers.get(task, {}), {"split": "dev"})


def sample_items_all_tasks():
    for task in TASKS:
        yield from (list(islice(dev_items(task), 2)) or [fixture_item(task)])


def same_decision_items(left, right):
    first = next(dev_items(left), None)
    if first is not None:
        second = next((i for i in dev_items(right) if i.decision_no == first.decision_no), None)
        if second is not None:
            return first, second
    return fixture_item(left), fixture_item(right)


def answer_strings(item):
    # Labels in fixed choice lists are shared by all items and carry no case-specific answer.
    yield from item.answer.get("articles", ())
    for key in ("start", "end", "base_rate_pct"):
        if key in item.answer:
            yield str(item.answer[key])
    if item.task == "T4":
        for key in ADJ:
            for adjustment in item.answer.get(key, ()):
                yield str(float(adjustment["pct"]))
    if item.task.startswith("T5"):
        for value in item.answer.values():
            if value >= 1_000:
                yield f"{value:,}"
                yield str(value)


def test_prompt_has_no_meta_or_answer():
    for it in sample_items_all_tasks():
        for v in VARIANTS:
            p = build_prompt(it, v)
            text = p.system + p.cached_prefix + p.question
            assert it.decision_no not in text and it.item_id not in text
            for val in answer_strings(it):
                assert val not in p.question


def test_variants_share_identical_cached_prefix():
    it_t1, it_t3 = same_decision_items("T1", "T3L1")
    sibling = replace(it_t1, input={**it_t1.input, "respondent": "다른 가상회사"})
    for mode in ("closed", "open"):
        prefixes = {
            build_prompt(i, v, mode=mode, refs="[참고 조문]").cached_prefix
            for i in (it_t1, it_t3, sibling) for v in VARIANTS
        }
        assert len(prefixes) == 1


def test_t1_shows_decision_date_and_article_numbering():
    it = replace(fixture_item("T1"), decision_date="1999-12-31")
    for variant in VARIANTS:
        prompt = build_prompt(it, variant)
        assert f'의결일은 {it.input["decision_date"]}입니다.' in prompt.question.splitlines()
        assert it.input["decision_date"] not in prompt.cached_prefix
        assert it.decision_date not in prompt.question
        assert "공정위가 그 피심인에게 적용한 법의 조문 번호로 적으세요" in prompt.question
        assert "2020-12-29 전부개정" in prompt.question and "제19조 체계" in prompt.question
        assert "2021-12-30 시행" in prompt.question and "제40조 체계" in prompt.question
        assert "'조-항-호'" in prompt.question


@pytest.mark.parametrize("mode", ["closed", "open"])
def test_t1_format_example_preserves_cached_prefix(mode):
    it = fixture_item("T1")
    expected_system = "당신은 한국 공정거래법 사건을 판단하는 전문가입니다. 답은 JSON 객체 하나만 출력하세요."
    expected_prefix = "아래는 공정거래위원회 의결서의 사실 부분입니다.\n\n" + it.input["facts"]
    if mode == "open":
        expected_prefix += "\n\n참고할 법 조문과 고시입니다.\n\n[참고 조문]"
    for variant in VARIANTS:
        prompt = build_prompt(it, variant, mode, refs="[참고 조문]")
        assert prompt.system.encode() == expected_system.encode()
        assert prompt.cached_prefix.encode() == expected_prefix.encode()
        assert "숫자만 붙임표로" in prompt.question
        assert "제99조 제9항 제9호라면 '99-9-9'로" in prompt.question


def test_t2_explains_each_date_basis():
    question = build_prompt(fixture_item("T2"), "A").question
    start, end = question.split("- `end_basis`", 1)
    for instructions, labels in ((start, START_BASIS), (end, END_BASIS)):
        for label in labels:
            assert re.search(rf"^  - `{label}` — .+\.$", instructions, re.MULTILINE)
        assert "입찰 실시일이나 공고일" in instructions


@pytest.mark.parametrize("task, key", [("T3L1", "base_rate_pct"), ("T3L2", "base_rate_pct"), ("T4", "pct")])
def test_rate_format_has_no_numeric_example(task, key):
    for variant in VARIANTS:
        question = build_prompt(fixture_item(task), variant).question
        instruction = next(line for line in question.splitlines() if line.startswith(f"- `{key}`"))
        assert "퍼센트 기호 없이 숫자만" in instruction
        assert not re.search(r"\d", instruction)


def test_t4_other_requires_a_stated_unmatched_reason():
    question = build_prompt(fixture_item("T4"), "A").question
    assert "사유는 적혀 있으나 맞는 코드가 없으면 기타" in question
    assert "사유가 드러나지 않" not in question


@pytest.mark.parametrize("task", ["T5syn", "T5orig"])
def test_t5_states_calculation_conventions(task):
    it = fixture_item(task)
    refs = "[단계별 한도와 법정 상한 참고 자료]"
    for variant in VARIANTS:
        closed = build_prompt(it, variant, refs=refs)
        opened = build_prompt(it, variant, mode="open", refs=refs)
        assert "같은 단계의 조정 비율은 더해서 한 번만 적용" in closed.question
        assert "원 미만을 버리고, 다음 단계 계산에는 버리기 전 금액을 쓰세요" in closed.question
        assert "고시의 단계별 한도와 법정 상한을 적용" in closed.question
        assert not re.search(r"\d", re.sub(r"`[^`]+`|[12]차", "", closed.question))
        assert refs not in closed.cached_prefix
        assert opened.cached_prefix.startswith(closed.cached_prefix + "\n\n")
        assert refs in opened.cached_prefix
        assert opened.question == closed.question


def test_no_copyable_json_example():
    for task in ("T1","T2","T3L1","T3L2","T4","T5syn"):
        q = build_prompt(fixture_item(task), "A").question
        for m in re.finditer(r"\{[^{}]*\}", q):
            with pytest.raises(json.JSONDecodeError):
                json.loads(m.group(0))


def test_open_book_appends_refs_after_facts():
    it = fixture_item("T1"); p = build_prompt(it, "A", mode="open", refs="[참고 조문]")
    assert p.cached_prefix.index(it.input["facts"][:50]) < p.cached_prefix.index("[참고 조문]")


def test_prompt_omits_source_page_markers():
    it = fixture_item("T3L2")
    it.input["facts"] = "기초 사실\n- 40 -\n=== p.41 ===\n인정 사실"
    it.input["reasoning"] = "앞 문장\n=== p.42 ===\n뒤 문장\n- 42 -"
    p = build_prompt(it, "A")
    assert "기초 사실\n인정 사실" in p.cached_prefix
    assert "앞 문장\n뒤 문장" in p.question
    assert "- 42 -" not in p.question
