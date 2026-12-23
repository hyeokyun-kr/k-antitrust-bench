import pytest

from kab.codebook import (FREQ_CSV, classify_reason, load_reason_freq, map_article, reason_sentences,
                          CODEBOOK_VERSION, START_BASIS, END_BASIS)


def test_classify_known_phrases():
    assert classify_reason("조사단계부터 심리 종결 시까지 일관되게 행위 사실을 인정하면서 … 조사에 적극적으로 협력") == "조사협력"
    assert classify_reason("위반기간이 1년 초과 2년 이내에 해당하는 바, 기본 산정기준의 100분의 10") == "위반기간"


def test_other_codes():
    assert classify_reason("위반행위를 주도한 점을 고려하여 100분의 20을 가중한다") == "위반주도"
    assert classify_reason("과거 5년간 법위반으로 1회 이상 조치를 받고 위반횟수 가중치의 합산이 2점 이상인바 가중") == "반복위반"
    assert classify_reason("피심인들의 현실적 부담능력 등을 고려하여 2차 조정 산정기준의 10%를 감경") == "현실적부담능력"
    assert classify_reason("심리종결 전에 행위사실을 인정한 점 등을 감안하여 10%를 감경") == "심의협조"
    assert classify_reason("") == "UNCLASSIFIED"


def test_article_map_price_fixing():
    assert map_article("19-1-1") == "40-1-1" and map_article("40-1-3") == "40-1-3"


def test_article_map_all_items_and_info_exchange():
    assert [map_article(f"19-1-{i}") for i in range(1, 10)] == [f"40-1-{i}" for i in range(1, 10)]
    assert map_article("40-1-9") == "40-1-9"


def test_constants():
    assert CODEBOOK_VERSION == 'v4'
    assert START_BASIS[-1] == END_BASIS[-1] == '기타'


def test_unclassified_rate_is_low():
    if not FREQ_CSV.is_file():
        pytest.skip("로컬 사유 빈도표 reason_freq.csv가 없습니다. 시험 세트 정답을 포함해 Git에서 제외합니다.")
    rows = load_reason_freq()
    total = sum(r.count for r in rows)
    unc = sum(r.count for r in rows if classify_reason(r.text) == "UNCLASSIFIED")
    other = sum(r.count for r in rows if classify_reason(r.text) == "기타")
    print(f'기타 share: {other / total:.1%}')
    assert unc / total <= 0.02
    assert other / total <= 0.05


def test_negated_leader_is_not_aggravation():
    from kab.codebook import classify_reason as c
    assert c("피심인은 이 사건 합의를 주도하지 않고 관행적으로 참여한 점, 부당이득이 미미한 점 등을 고려하여 2차 조정 산정기준의 10%를 감경") != "위반주도"
    assert c("피심인은 강요에 의해 참여한 점을 고려하여 10%를 감경") != "위반주도"
    assert c("합의를 주도한 점을 고려하여 1차 조정 산정기준의 20%를 가중한다") == "위반주도"


def test_lossy_mapping():
    from kab.codebook import is_lossy_mapping
    assert is_lossy_mapping("19-1-9") and not is_lossy_mapping("19-1-1") and not is_lossy_mapping("40-1-9")


def test_additional_reduction_and_fragment_codes():
    from kab.codebook import classify_reason as c
    assert c("(2) 및 나. 1) 규정에 따라 중견기업을 제외한 피심인들의 2차 조정 산정기준에 100분의 10을 추가 감경한다.") == "추가감경"
    assert c("37)에 따라 1차 조정된 산정기준의 100분의 20을 감경한다.") == "사유문구없음"
    assert c("<표15>와 같이 1차 조정 산정기준의 20%를 감경한다.") == "사유문구없음"


def test_clause_fragment_alone_does_not_infer_additional_reduction():
    for fragment in ('(2) 규정에 따라 2차 조정 산정기준의 100분의 10을 감액한다.',
                     'Ⅳ.4.가.(2)에 따라 2차 조정 산정기준의 10%를 감경한다.'):
        assert classify_reason(fragment) == '사유문구없음'
    assert classify_reason('2차 조정 산정기준의 10%를 추가로 감경한다.') == '추가감경'


@pytest.mark.parametrize('phrase', ['추가적 자료', '추가적자료', '적자료', '구체적 자료', '객관적 자료'])
def test_collaboration_with_materials_is_not_a_deficit(phrase):
    assert classify_reason(f'조사에 적극 협력하고 {phrase}를 제출하였으므로 100분의 20을 감경') == '조사협력'
    assert classify_reason(f'{phrase}를 제출하였으므로 20%를 감경한다.') == '기타'


@pytest.mark.parametrize('phrase', [
    '적자를 기록한 점', '적자가 발생한 점', '적자 상태', '영업적자', '순적자',
    '적자 누적', '당기순손실', '적\n자이므로', '영업적자(△32,659백만 원)',
])
def test_financial_words_survive_pdf_wrapping_and_particles(phrase):
    assert classify_reason(f'{phrase} 등을 고려하여 100분의 20을 감경한다.') == '현실적부담능력'


@pytest.mark.parametrize(('phrase', 'expected'), [
    ('주도권에 관한 사정을 고려하여 20%를 가중한다.', '기타'),
    ('부당이득세율을 고려하여 20%를 감경한다.', '기타'),
    ('취사선택 과정을 반복문으로 설명한 점을 고려하여 20%를 가중한다.', '기타'),
    ('결과도 고려하여 20%를 감경한다.', '기타'),
    ('영세율 적용 여부를 고려하여 20%를 감경한다.', '기타'),
    ('위반을 반복한 점을 고려하여 20%를 가중한다.', '반복위반'),
    ('부당 이득이 미미한 점을 고려하여 10%를 감경한다.', '부당이득미미'),
    ('들러리사업자로만 참여하여 낙찰받은 건이 없', '부당이득미미'),
    # 사후 감사: '낙찰 받은 경우가 없'과 같은 뜻의 '낙찰 받은 사실이 없'
    ('요청에 따라 입찰에 단순 참여한 것으로 보이는 점, 관련 입찰에서 낙찰 받은 사실이 없는 점 등을 고려하여 '
     '10%를 감경하며', '부당이득미미'),
])
def test_other_short_cues_use_original_word_boundaries(phrase, expected):
    assert classify_reason(phrase) == expected


@pytest.mark.parametrize(('reason', 'expected'), [
    ('이익잉여금이 없고 부채가 과다하여 30% 감경', '현실적부담능력'),
    ('조사 결과 협력업체에 대한 피해가 크지 않아 10% 감경', '기타'),
    ('조사 협력사에 대한 피해가 크지 않아 10% 감경', '기타'),
    ('조사 단계에서 협력업체와 관련하여 10% 감경', '기타'),
    ('직거래시장의 여건을 조사한 점을 고려하여 10% 감경', '기타'),
    ('하위법위반으로 고발된 점을 고려하여 10% 감경', '기타'),
    ('중소기업청이 제시한 배경을 고려하여 10% 감경', '기타'),
    ('부적격심사에 관한 사정을 고려하여 10% 감경', '기타'),
    ('시장 여건을 고려하여 10% 감경', '시장경제여건악화'),
    ('건설경기의 침체를 고려하여 10% 감경', '시장경제여건악화'),
    ('법 위반으로 조치를 받은 전력을 고려하여 10% 가중', '반복위반'),
    ('중소기업으로서 불이익을 받은 점을 고려하여 10% 감경', '부당이득미미'),
    ('적격심사제가 적용된 점을 고려하여 10% 감경', '부당이득미미'),
    ('이익이 거의 없다는 점을 고려하여 10% 감경', '부당이득미미'),
    ('조사에 협조한 점을 고려하여 10% 감경', '조사협력'),
    ('심의의 신 속하고 효율적인 운영에 적극협조한 점을 고려하여 10% 감경', '심의협조'),
])
def test_adjustment_cues_do_not_match_inside_unrelated_words(reason, expected):
    assert classify_reason(reason) == expected


@pytest.mark.parametrize(('phrase', 'expected'), [
    ('영업적자 상태이나 조사에 협력하였으므로 100분의 20을 감경한다.', '조사협력'),
    ('조사에 협력했으나 영업적자 누적을 고려하여 10% 감경한다.', '현실적부담능력'),
    ('부채비율은 300%이나 심의에 적극 협조한 점을 고려하여 10%를 감경한다.', '심의협조'),
    ('조사협조 감경 없이 심의협조 감경만 적용하여 100분의 10을 감경한다.', '심의협조'),
    ('심사보고서 송부 이후 위반 중단을 주장하는 등 소극적으로 조사에 협조한 점을 고려하여 '
     '100분의 10을 감경한다.', '심의협조'),
    ('과징금 고시 Ⅳ. 3. 다. (3) (나)에 따라 행위사실을 인정하고 조사에 협력한 '
     '피심인은 100분의 10을 감경한다.', '심의협조'),
    ('조사에 협력한 점과 적자가 발생한 점을 고려하여 10%를 감경한다.', '사유문구없음'),
    ('영업적자 및 심의에 적극 협조한 점을 고려하여 10%를 감경한다.', '사유문구없음'),
    ('조사에 협력한 점과 자진 시정한 점이 있다.', '사유문구없음'),
])
def test_cooperation_and_other_reasons_use_rate_proximity(phrase, expected):
    assert classify_reason(phrase) == expected


@pytest.mark.parametrize('text', [
    '조사에 협력하여 20%를 감경하고 심의에 협조한 회사는 10%를 감경한다.',
    '조사협력 20%를, 심의협조 10%를 각각 감경한다.',
    '조사에 협력했으므로 20% 및 심의에 협력한 회사들은 10%를 감경한다.',
    '20% 감경(조사협력), 10% 감경(심의협조)',
    '100분의 20 감경 사유는 조사협력이고, 10% 감경 사유는 심의협조이다.',
    '과징금고시 Ⅳ. 3. 다. (3) (가)에 따라 100분의 20을 감경하고, '
    'Ⅳ. 3. 다. (3) (나)에 따라 100분의 10을 감경한다.',
    '3. 다. (3). (가)의 규정에 따라 20%를 감경하고, 그 외 피심인은 '
    '위원회 심리 종결 전에 행위사실을 인정한 점을 고려하여 10%를 감경한다.',
])
def test_mixed_reasons_classify_the_requested_rate(text):
    assert classify_reason(text, pct=20) == '조사협력'
    assert classify_reason(text, pct=10) == '심의협조'
    assert classify_reason(text, pct=15) == '사유문구없음'
    assert classify_reason(text) == '사유문구없음'


def test_leadership_in_a_separate_increase_clause():
    text = '조사협력으로 20%를 감경하고, 위반을 주도한 점을 고려하여 10%를 가중한다.'
    assert classify_reason(text, pct=20) == '조사협력'
    assert classify_reason(text, pct=10) == '위반주도'


_JOINT_STAGE_AWARDS = (
    '피심인 새길과 한울은 조사 단계부터 일관되게 사실을 인정하여 20%를 감경하고, '
    '피심인 다온은 위원회의 심리 종결 전에 행위사실을 인정하고 협력한 점을 감안하여 10%를 감경한다.'
)
_LABELED_AWARDS = (
    '피심인 B은행은 심의 단계에 이르러 행위사실을 인정하였음을 감안하여 '
    'A은행에 대하여는 조사협조 감경 20%를, B은행에 대하여는 조사협조 감경 10%를 인정한다.'
)


@pytest.mark.parametrize(('text', 'respondent', 'pct', 'expected'), [
    ('시설원은 조사에 적극 협력하여 고시 Ⅳ. 3. 다. (3) (가)16) 규정에 따\n'
     '15) 과거 5년간 2회 이상 조치된 위반행위의 횟수를 기재함.\n'
     '16) 심사보고서를 참조할 것.\n- 9 -\n=== p.10 ===\n라 100분의 20을 감액한다.',
     '시설원', 20, '조사협력'),
    ('새롬은 조사 단계 이후 위원회의 심리 종결 전에 행위사실을 새로이 인정하면서 '
     '위법성 판단에 필요한 추가적 자료를 제출한 것으로 인정된다.',
     '새롬', 10, '심의협조'),
    ('가람과 우림은 조사 단계 및 심의에 이르기까지 일관되게 행위사실을 인정하고 조사에 적극 협력했다.',
     '우림', 20, '조사협력'),
    (_JOINT_STAGE_AWARDS, '다온 주식회사', 10, '심의협조'),
    ('청림은 조사 단계부터 위원회 심리 종결시까지 일관되게 행위사실을 인정하면서 조사에 적극 협력하였으므로 '
     '고시 Ⅳ. 3. 다. (3). (가)에 따라 1차 조정 산 25) 들러리 사업자는 총 3개사이다. '
     '- 15 - === p.16 === 38 39 40 정기준의 20%를 감경하고,',
     '청림', 20, '조사협력'),
    (_LABELED_AWARDS, 'B은행', 10, '심의협조'),
    ('솔빛중공업과 이든은 조사 단계에서는 행위사실을 부인하였으나, '
     '위원회 심리 종결 전에 행위사실을 새로이 인정하여 조사에 협력하였으므로 고',
     '솔빛중공업', 10, '심의협조'),
], ids=['repeat-offense-footnotes', 'late-admission-with-documents', 'continuous-admission',
        'different-stages-and-rates', 'split-assessment-basis', 'named-rate-list', 'truncated-late-admission'])
def test_f19b_cooperation_regressions(text, respondent, pct, expected):
    assert classify_reason(text, pct=pct, respondent=respondent) == expected
    assert classify_reason(text, pct=pct) == expected


def test_named_awards_at_same_rate():
    text = _LABELED_AWARDS.replace('20%', '10%')
    assert classify_reason(text, pct=10, respondent='A은행') == '조사협력'
    assert classify_reason(text, pct=10, respondent='주식회사 B은행') == '심의협조'
    assert classify_reason(text, pct=10) == '사유문구없음'


def test_stage_reasons_preceding_named_awards_stay_with_their_subjects():
    text = ('B은행은 심의 단계에 이르러 사실을 인정하고, A은행은 조사 단계부터 일관되게 사실을 인정하였으므로 '
            'A은행에 대하여는 20%를, B은행에 대하여는 10%를 각각 감경한다.')
    assert classify_reason(text, pct=20) == '조사협력'
    assert classify_reason(text, pct=10) == '심의협조'


def test_stage_reasons_before_their_own_award_labels_are_kept():
    text = ('조사 단계부터 일관되게 사실을 인정한 A은행에 대해서는 20%를 감경하고, '
            '심의 과정에서 모든 행위사실을 인정한 B은행에 대해서는 10%를 감경한다.')
    assert classify_reason(text, respondent='A은행', pct=20) == '조사협력'
    assert classify_reason(text, respondent='B은행', pct=10) == '심의협조'


@pytest.mark.parametrize(('text', 'expected'), [
    ('고시 Ⅳ. 3. 다. (3). (가)에 따라 심의 단계에 이르러 사실을 인정한 점을 고려하여 10%를 감경한다.',
     '조사협력'),
    ('조사 단계부터 일관되게 사실을 인정한 점을 고려하여 10%를 감경한다(고시 Ⅳ. 3. 다. (3) (나)).',
     '심의협조'),
    ('조사 단계에서는 행위사실을 부인하였으나 이후 조사에 협력하였다.', '심의협조'),
    ('조사에 협조한 점을 고려하여 10%를 감경한다.', '조사협력'),
    ('심의의 신속하고 효율적인 운영에 적극 협조하고 심리 종결 시까지 행위사실을 인정하였으므로 '
     '10%를 감경한다.', '심의협조'),
    ('조사 단계에서 협력한 사실이 인정되나 일부 관여자가 혐의를 부인하였으므로 10%를 감경한다.',
     '조사협력'),
    ('20%를 감경한다.', '사유문구없음'),
])
def test_cooperation_citation_stage_and_wording_priority(text, expected):
    assert classify_reason(text, pct=10) == expected


def test_adjustment_evidence_uses_the_same_cleaned_quote_and_respondent():
    from kab.reconcile import adjustment_quote_status, parse_value

    raw = ('B은행에 대하여는 심의 단계에 이르러 사실을 인정한 점을 고려하여 1차 조정 산\n'
           '25) A은행의 의견서에 붙인 자료이다.\n- 4 -\n=== p.5 ===\n'
           '38 39 40 정기준의 10%를 감경하고, A은행은 조사에 협조하여 10%를 감경한다.')
    value = parse_value('adj2', [dict(reason_text=raw, pct=10, direction='-')], respondent='B은행')
    assert value[0]['reason_code'] == '심의협조'
    assert value[0]['reason_text'] == raw
    assert adjustment_quote_status(value, raw, respondent='B은행') == 'match'
    assert adjustment_quote_status(value, raw, respondent='A은행') == 'mismatch'


def test_numbered_adjustment_before_page_break_is_kept():
    quote = ('가. 감경사유 1) 한진은 조사에 적극 협력한 점을 감안하여 100분의 20을 감경한다. '
             '- 15 - === p.16 === 2) 기타')
    assert classify_reason(quote, pct=20, respondent='한진') == '조사협력'
    assert any('100분의 20을 감경한다' in sentence for sentence in reason_sentences(quote))


@pytest.mark.parametrize('word', ['감경', '감액', '가중', '협력', '산정\n기준'])
def test_page_footnote_cleanup_preserves_adjustment_words(word):
    quote = f'본문 1) 관련 {word} 문구를 검토한다. - 15 - === p.16 === 다음 문장'
    assert any(word in sentence for sentence in reason_sentences(quote))


def test_page_footnote_cleanup_removes_only_short_blocks():
    short = '원문에 붙인 자료이다.'
    long = '가' * 301
    for body, kept in ((short, False), (long, True)):
        quote = f'본문 1) {body}\n- 15 -\n=== p.16 ===\n계속'
        assert any(body in sentence for sentence in reason_sentences(quote)) == kept
