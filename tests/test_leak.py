import pytest

from kab.leak import (answer_findings, answerable_t2, leak_findings, mask_adjustments, mask_facts,
                      mask_rate_passage, natural_person_names, t2_end_derived)


# ---------------------------------------------------------------- brief Step 1 (verbatim)

def test_mask_facts_articles():
    assert "[조문]" in mask_facts("이는 법 제40조 제1항 제1호에 해당한다")


# ---------------------------------------------------------------- mask_facts

def test_mask_facts_article_chains_and_old_law():
    x = mask_facts("구 법 제19조 제1항 제1호 및 제3호, 같은 항 제8호와 법 시행령 제61조 제1항 [별표 2]")
    assert "19조" not in x and "제3호" not in x and "제8호" not in x and "61조" not in x
    assert x == "[적용법 가림]"


def test_mask_facts_keeps_evidence_numbers_and_dates():
    x = mask_facts("소갑 제1호증, 소갑 제12호증 내지 제13호증에 따르면 2021. 5. 17. 합의하였다")
    assert "제1호증" in x and "제12호증" in x and "2021. 5. 17." in x and "[조문]" not in x


def test_mask_facts_notice_clauses():
    x = mask_facts("과징금고시 Ⅳ. 3. 다. 2) 가) 나)의 규정에 따라, 고시 IV. 1. 다. (1) (마) 2) 규정")
    assert x == "과징금고시 [조문]의 규정에 따라, 고시 [조문] 규정"


def test_mask_facts_names_even_across_line_breaks():
    x = mask_facts("피심인 홍길동은 다라약품 대표이며 홍길\n동이 응찰하였다", names=["홍길동"])
    assert "홍길동" not in x.replace("\n", "") and x.count("○○") == 2


def test_natural_person_names_only_unmasked_people():
    text = ("피 심 인 1. 주식회사 가온\n2. 홍길동(다라약품 대표)\n3. 김철수(마바약품 대표) 인천\n"
            "주 문\n1. 피심인 주식회사 가온, 홍길동, 민○○는 ...")
    got = natural_person_names(["가온", "홍길동", "민○○", "도이치은행", "한성자동차 주식회사"], text)
    assert got == ["김철수", "홍길동"]          # 가온 is written '주식회사 가온'; 민○○ is already masked


# ---------------------------------------------------------------- task masks

def test_mask_rate_passage_hides_grade_rate_and_amounts():
    p = ("‘중대한 위반행위’에 해당되나 … ‘중대성이 약한 위반행위’에 해당하는 부과기준율 2%를 적용한다. "
         "벤츠코리아는 12억 원 이상 15억 원 미만을 적용하고 5.0～7.0%, 100분의 2, 4,972,056,889 원")
    x = mask_rate_passage(p)
    for leak in ("중대한", "중대성이 약한", "2%", "12억", "7.0%", "100분의 2", "4,972,056,889"):
        assert leak not in x, leak
    assert "[가림]" in x and "부과기준율" in x


def test_mask_adjustments_hides_pct_direction_and_amounts():
    p = "조사에 적극 협력하였으므로 100분의 20을 감경하고, 위반횟수 가중치 2.5점에 따라 10%를 가중한다. 13억 2천만 원 △20%"
    x = mask_adjustments(p)
    for leak in ("100분의 20", "감경", "10%", "13억", "△20%", "를 가중"):
        assert leak not in x, leak
    assert "가중치" in x and "조사에 적극 협력" in x


# ---------------------------------------------------------------- leak_findings

def test_leak_findings_t1_article_numbers():
    assert leak_findings("이는 법 19조 1항 1호의 행위이다", "T1")
    assert leak_findings("제40조제1항제1호", "T1")
    assert leak_findings(mask_facts("이는 법 제40조 제1항 제1호에 해당한다"), "T1") == []
    assert leak_findings("소갑 제1호증", "T1") == []


def test_leak_findings_t3_grade_and_rate_context():
    assert leak_findings("‘중대한 위반행위’에 해당한다", "T3L1")
    assert leak_findings("부과기준율 2%를 적용", "T3L2")
    assert leak_findings("2%의 부과기준율", "T3L1")
    assert leak_findings("시멘트 13.0%, 모래 38.4%의 비율로 혼합한다.", "T3L1") == []
    assert leak_findings("중대한 영향", "T3L1")          # R40: any word holding 중대 is a grade cue
    assert leak_findings("아래 표의 7건 중 대성이 간사로 들어간", "T3L1") == []   # 지어낸 문장: 중 + 대성(회사)
    assert leak_findings("위반행위의 중대\n성의 정도", "T3L1")


def test_leak_findings_t4_direction_words():
    assert leak_findings("100분의 20을 감경한다", "T4")
    assert leak_findings("위반횟수 가중치의 합산과 가중평균 가격", "T4") == []


def test_leak_findings_other_tasks_have_no_generic_patterns():
    assert leak_findings("법 제40조 제1항 제1호 100분의 20 감경", "T2") == []


# ---------------------------------------------------------------- answer values in the input

def test_answer_findings_t1_any_notation():
    assert answer_findings("법 40조 1항", "T1", {"articles": ["40-1-1"]})
    assert answer_findings("(40-1-1)", "T1", {"articles": ["40-1-1"]})
    assert answer_findings("시장 규모는 40조 원이다", "T1", {"articles": ["40-1-1"]}) == []
    assert answer_findings("[조문]", "T1", {"articles": ["19-1-1"]}) == []
    assert answer_findings("법 40조에 따라", "T1", {"articles": ["40-1-1"]})
    # paragraph number 19 followed by 조달청 (seen in 의결2018-149, 2020-176, 2020-185)
    assert answer_findings("등록하였다.\n19 조달청은 입찰을", "T1", {"articles": ["19-1-8"]}) == []


def test_answer_findings_t3_grade_word_and_rate_near_rate_word():
    ans = {"gravity": "중대성약함", "base_rate_pct": 2.0}
    assert answer_findings("‘중대성이 약한 위반행위’", "T3L1", ans)
    assert answer_findings("기준율은 100분의 2로 한다", "T3L1", ans)
    assert answer_findings("물량의 2%를 배분", "T3L1", ans) == []


def test_answer_findings_t4_pct_next_to_direction():
    ans = {"adj1": [], "adj2": [{"code": "조사협력", "direction": "-", "pct": 20.0}], "final_adj": []}
    assert answer_findings("산정기준의 100분의 20을 [가림]한다", "T4", ans)
    assert answer_findings("산정기준의 [가림]을 [가림]한다", "T4", ans) == []


def test_answer_findings_t5_amounts_in_text():
    ans = {"base": 248_602_844, "after_adj1": 248_602_844, "after_adj2": 248_602_844, "final": 248_000_000}
    assert answer_findings("부과과징금 248,000,000원", "T5orig", ans)
    assert answer_findings("관련매출액 4,972,056,889원", "T5orig", ans) == []


# ---------------------------------------------------------------- answerable_t2

def test_answerable_t2_any_date_notation():
    text = "합의는 '21. 5. 17. 공문을 보낸 날부터 2023년 9월 13일 현장조사 때까지 이어졌다"
    assert answerable_t2(text, "2021-05-17", "2023-09-13")
    assert answerable_t2("2021.05.17 ∼ 2023. 9. 13.", "2021-05-17", "2023-09-13")
    assert not answerable_t2(text, "2021-05-17", "2023-09-11")     # neither 9. 11. nor 9. 12. is there
    assert not answerable_t2("2021. 5. 17. 부터", "2021-05-01", "2021-05-17")   # 5.1 is not 5.17


def test_answerable_t2_end_the_day_before_a_date_in_the_facts():
    # R30, 의결2016-083 style: the facts give the 파기 date and the commission's end is the day before
    text = "피심인들은 2014. 3. 21. 사서증서 인증을 받았고, 2015. 3. 30. 명시적으로 공동결의문을 파기하였다."
    assert answerable_t2(text, "2014-03-21", "2015-03-29", "합의파기일") and t2_end_derived(text, "2015-03-29", "합의파기일")
    assert answerable_t2(text, "2014-03-21", "2015-03-30") and not t2_end_derived(text, "2015-03-30")
    assert not answerable_t2(text, "2014-03-20", "2015-03-29", "합의파기일")       # the start must be written as is
    assert not answerable_t2(text, "2014-03-21", "2015-03-28")       # neither the date nor the next day
    assert answerable_t2("2020. 2. 1.부터 2021년 1월 1일 실행 종료", "2020-02-01", "2020-12-31", "실행종료일")   # year end


def test_every_gravity_token_is_masked_and_checked():
    # R40: phrases like '매우 중대하다고 보기는 어려운' and '경미한 피해' were left in T3L2 reasoning
    for p in ('위반행위의 효과가 매우 중대하다고 보기는 어려운 점', '소비자에게 경미한 피해를 준 점', '중대성의\n정도가 크지 않은 점'):
        x = mask_rate_passage(p)
        assert '중대' not in x and '경미' not in x and '매우' not in x, x
        assert leak_findings(p, 'T3L2') and leak_findings(p, 'T3L1')
        assert leak_findings(x, 'T3L2') == []
    assert '중대형' in mask_rate_passage('중대형 트럭 시장') and leak_findings('중대형 트럭 시장', 'T3L1') == []


def test_t1_masks_applied_law_footnotes_and_sentences():
    text = (
        "12 피심인 새빛산업은 입찰에 참여했다.\n"
        "14) 새빛산업의 행위에는 구 「독점규제 및 공정거래에 관한 법률」\n"
        "(2020. 12. 29. 법률 제17880호로 전부개정되기 전의 것)을 적용한다.\n"
        "15) 입찰은 2020. 6. 7.에 공고되었다.\n"
        "이 사건에 적용되는 규정은 현행법에 따라 적용한다."
    )
    assert any('적용 법 버전' in s for s in leak_findings(text, 'T1'))
    cleaned = mask_facts(text)
    assert '제17880호' not in cleaned and '현행법' not in cleaned and '구 「독점규제' not in cleaned
    assert '입찰에 참여했다' in cleaned and '2020. 6. 7.에 공고되었다' in cleaned
    assert leak_findings(cleaned, 'T1') == []
    assert leak_findings('해당 피심인에게 전부개정 전 법에 따라 조치하였다.', 'T1')


@pytest.mark.parametrize("footnote", [
    "3) 2018. 9. 18. 법률 제15784호로 개정되어 2019. 3. 19. 시행되기 전의 것을 말하며, 이하 '법'이라 한다.",
    "8) 공정거래법(2020.12.29. 법률 제17880호로 전부 개정되어 2021. 12.\n30. 시행\n되기 전의 것)이다.",
    "4) 2017. 10. 31. 법률 [조문]로 개정되어 2018.10.31. 시행되기 전의 것을 말한다.",
    "5) 2020. 12. 29. 전부개정되기 전의 것을 적용한다.",
    "6) 2014. 2. 14. 개정되기 전의 것을 적용한다.",
    "7) 2019. 3. 19. 시행되기 전의 것을 적용한다.",
    "2) 2021. 12. 30. 시행되기 이전의 것을 말한다.",
    "2) 2020. 12. 29. 법률 [조문]로 개정되어 2021. 12. 30.에 시행된 것을 말한다.",
    "2) 2020. 12. 29. 법률 [조문] 개정된 것을 말하며, 이하 ‘법’이라 한다.",
    "5) 2022. 2. 3. 법률 [조문]로 일부 개정되어, 2022. 8. 4. 시행된 것을 말한다.",
    "2) 2015. 1. 20. 법률 [조문]로 일부 개정되어 시행된 것을 말하며, 이하 ‘법’이라 한다.",
    "2) 2015. 1. 20. 법률 제12345호로 일부개정되어 시행된 것을 말한다.",
])
def test_t1_masks_dotted_law_version_footnotes(footnote):
    before = "피심인은 2018. 6. 1. 입찰에 참여하였다."
    after = "9) 공고문은 별도로 게시하였다."
    text = f"{before}\n{footnote}\n{after}"
    assert any(finding.startswith("적용 법 버전: ") for finding in leak_findings(text, "T1"))
    cleaned = mask_facts(text)
    assert cleaned == f"{before}\n[적용법 가림]\n{after}"
    assert leak_findings(cleaned, "T1") == []


def test_t1_masks_only_inline_law_parenthesis_in_long_introduction():
    lead = '피심인은 2015. 1. 20.에 설립한 사업자로서 ' + '전국에서 다양한 물품을 수입하고 판매하는 업체이며 ' * 20
    note = '(2022. 2. 3. 법률 제12345호로 일부 개정되어 2022. 8. 4. 시행된 것을 말한다.)'
    tail = ' 국내 입찰에도 참가하였다.'
    text = lead + note + tail
    assert leak_findings(text, 'T1')
    assert mask_facts(text) == lead + '[적용법 가림]' + tail


def test_t1_law_sentence_keeps_facts_ended_by_a_numeric_period():
    before = '피심인의 수출 실적 지수는 1.25.'
    law = '이 사건에는 2022. 2. 3. 법률 [조문]로 일부개정되어 시행된 법을 적용한다.'
    after = '피심인은 2022. 8. 4. 다른 입찰에 참가했다.'
    assert mask_facts(f'{before} {law} {after}') == f'{before} [적용법 가림] {after}'


def test_t1_keeps_business_description_with_quoted_old_law_citation():
    text = '피심인은 포장 기계를 생산하는 업체로서 구「독점규제 및 공정거래에 관한 법률」2) 제2조 제1호의 사업자이다.'
    assert mask_facts(text) == '피심인은 포장 기계를 생산하는 업체로서 [적용법 가림]2) [조문]의 사업자이다.'
    assert leak_findings(mask_facts(text), 'T1') == []


def test_t1_keeps_table_respondents_and_masks_only_law_version_cells():
    head = '피심인에 관한 일반 현황\n연번 사건명 피심인명 적용법령'
    tail = '3 피심인은 설비 입찰에 참여했다.'
    text = (f'{head}\n가나산업 2018. 9. 18. 법률 제15784호로 개정되기 전의 것\n'
            f'다라산업\n2020. 12. 29. 법률 제17799호로 개정되어 2021. 12. 30. 시행되기 전의 것\n{tail}')
    assert mask_facts(text) == f'{head}\n가나산업 [적용법 가림]\n다라산업\n[적용법 가림]\n{tail}'
    assert leak_findings(mask_facts(text), 'T1') == []


def test_t2_rejects_dated_confirmation_and_contract_as_end_evidence():
    first = '2021. 4. 2. 협의를 시작했다.'
    confirmed = first + ' <표 12> 새빛업체 확인서(2023. 3. 10.)(발췌)'
    assert not answerable_t2(confirmed, '2021-04-02', '2023-03-09', '현장조사일')
    contracted = first + ' <표 8> 계약일 (2023. 8. 19.) 한빛업체 1,300,000'
    assert not answerable_t2(contracted, '2021-04-02', '2023-08-18', '실행종료일')
    ended = first + ' 새빛업체는 2023. 8. 19. 공동행위 실행을 중단하였다.'
    assert answerable_t2(ended, '2021-04-02', '2023-08-18', '실행종료일', names=['새빛업체'])
    assert not answerable_t2(ended, '2021-04-02', '2023-08-18', '합의파기일')
    assert not answerable_t2(ended, '2021-04-02', '2023-08-18', '실행종료일',
                             names=['한빛업체'], other_names=['새빛업체'])
