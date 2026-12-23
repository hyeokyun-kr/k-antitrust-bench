from conftest import D26_AMOUNTS, find_resp, load
from kab.corpus import Decision
from kab.gold_rules import extract_rules, normalize_article, parse_date, parse_krw
from kab.schema import from_json, to_json
from kab.sections import split_sections, squash


def test_amounts_across_page_break():
    rec = extract_rules(*load("D2026-002.txt"))
    got = {r.name: r.final_amount_krw for r in rec.respondents}
    assert got == D26_AMOUNTS and sum(got.values()) == 2_239_000_000


def test_rates_and_adjustments_2026_002():
    rec = extract_rules(*load("D2026-002.txt"))
    for r in rec.respondents:
        assert r.base_rate_pct == 2.0 and r.gravity == "중대성약함"
        assert r.adj1 == [] and [(a.direction, a.pct) for a in r.adj2] == [("-", 20.0)]
        assert r.related_sales_krw is None        # 영업비밀로 가려져 있음
    assert rec.rounding_unit_krw == 1_000_000 and rec.law_regime == "new40"


def test_articles_from_conclusion_only():
    rec = extract_rules(*load("D2026-002.txt"))
    assert all(sorted(r.articles) == ["40-1-1", "40-1-3"] for r in rec.respondents)


def test_per_respondent_groups():
    rec = extract_rules(*load("D2017-317.txt"))
    hansung, motorone, mbk = (find_resp(rec, k) for k in ("한성자동차", "모터원", "벤츠코리아"))
    assert hansung.final_amount_krw == 248_000_000 and motorone.final_amount_krw == 5_000_000
    assert hansung.base_rate_pct == 5.0 and hansung.gravity == "중대"
    assert mbk.base_fixed_krw == 1_200_000_000 and mbk.base_rate_pct is None
    assert [(a.direction, a.pct) for a in mbk.adj1] == [("+", 10.0)]
    assert mbk.final_amount_krw == 1_320_000_000 and len(rec.respondents) == 9
    assert sum(r.final_amount_krw for r in rec.respondents) == 1_788_000_000
    assert rec.law_regime == "old19" and all(r.articles == ["19-1-1"] for r in rec.respondents)


def test_period_2026_002():
    r = extract_rules(*load("D2026-002.txt")).respondents[0]
    assert (r.start, r.end) == ("2021-05-17", "2023-09-13")


def test_every_filled_field_has_evidence():
    rec = extract_rules(*load("D2026-002.txt"))
    for i, r in enumerate(rec.respondents):
        for f in ("final_amount_krw", "base_rate_pct", "gravity"):
            assert f"respondents[{i}].{f}" in rec.evidence


# --- added beyond the brief -------------------------------------------------

def quote_ok(quote: str, text: str) -> bool:      # same rule as Task 5's quote_in_source
    return bool(squash(quote)) and squash(quote) in squash(text)


def test_dealers_and_mbk_details_2017_317():
    rec = extract_rules(*load("D2017-317.txt"))
    dealers = [r for r in rec.respondents if "벤츠" not in r.name]
    assert len(dealers) == 8
    assert all(r.adj1 == [] and r.base_fixed_krw is None for r in dealers)
    assert all(r.start == "2009-05-22" for r in rec.respondents)
    mbk = find_resp(rec, "벤츠코리아")
    assert mbk.end == "2010-12-02" and mbk.gravity == "중대"
    assert all(r.end is None for r in dealers)     # each dealer ends on its own date; not read by rule
    assert find_resp(rec, "한성자동차").related_sales_krw is None   # only a 산정기준 table, not read
    assert rec.rounding_unit_krw == 1_000_000
    for i, r in enumerate(rec.respondents):          # "no adjustment" is a decided value
        assert r.adj2 == [] and r.final_adj == [] and f"respondents[{i}].adj2" in rec.evidence


def test_all_evidence_quotes_are_verbatim():
    for name in ("D2026-002.txt", "D2017-317.txt"):
        dec, sec = load(name)
        rec = extract_rules(dec, sec)
        assert rec.evidence
        for key, quote in rec.evidence.items():
            assert quote_ok(quote, dec.text), (name, key, quote)
        for r in rec.respondents:
            for a in r.adj1 + r.adj2 + r.final_adj:
                assert quote_ok(a.reason_text, dec.text)


def test_unreadable_field_stays_none():
    text = ("주 문\n1. 피심인 주식회사 가나는 담합하여서는 아니 된다.\n"
            "2. 피심인 주식회사 가나는 다음 각 호에 따라 과징금을 국고에 납부하여야 한다.\n"
            "가. 과징금액 : 5,000,000원\n나. 납부기한 : 60일 이내\n이 유\n")
    dec = Decision("의결2020-001", "2020-01-02", "", [], text)
    rec = extract_rules(dec, split_sections(text))
    (r,) = rec.respondents
    assert r.name == "주식회사 가나" and r.final_amount_krw == 5_000_000
    assert r.base_rate_pct is None and r.gravity is None and r.start is None and r.articles == []
    assert "respondents[0].adj1" not in rec.evidence
    assert rec.law_regime == "old19" and "law_regime" not in rec.evidence   # by date only


def test_mixed_groups_and_exclusion():
    text = ("주 문\n1. 피심인들은 담합하여서는 아니 된다.\n"
            "2. 피심인들은 다음 각 호에 따라 과징금을 국고에 납부하여야 한다.\n가. 과징금액\n"
            "1) 주식회사 가나 : 8,000,000원\n2) 다라 주식회사 : 9,000,000원\n3) 주식회사 마바 : 7,000,000원\n"
            "나. 납부기한 : 60일 이내\n이 유\n1. 기초사실\n2. 위법성 판단\n3. 처분\n가. 시정명령\n"
            "나. 과징금\n1) 산정기준\n나) 부과기준율\n10 피심인들의 행위는 ‘중대한 위반행위’에 해당하므로 "
            "3%의 부과기준율을 적용한다.\n2) 1차 조정\n11 피심인 가나는 위반횟수에 따라 산정기준의 10%를 "
            "가중한다. 나머지 피심인들은 해당사항이 없다.\n3) 2차 조정\n12 가나를 제외한 피심인들은 조사에 "
            "협력하였으므로 1차 조정 산정기준의 20%를 감경한다.\n4) 부과과징금의 결정\n13 백만 원 미만의 금액을 "
            "버린다.\n4. 결론\n14 피심인 가나, 다라의 행위는 법 제19조 제1항 제1호에, 피심인 마바의 행위는 "
            "같은 항 제8호에 위반된다.\n")
    dec = Decision("의결2020-002", "2020-01-02", "", [], text)
    rec = extract_rules(dec, split_sections(text))
    gana, dara, maba = rec.respondents
    assert [(a.direction, a.pct) for a in gana.adj1] == [("+", 10.0)] and dara.adj1 == [] == maba.adj1
    assert "respondents[1].adj1" in rec.evidence
    assert gana.adj2 == [] and "respondents[0].adj2" not in rec.evidence      # unknown, not "none"
    assert [(a.direction, a.pct) for a in dara.adj2] == [("-", 20.0)] == [(a.direction, a.pct) for a in maba.adj2]
    assert gana.articles == ["19-1-1"] == dara.articles and maba.articles == ["19-1-8"]
    assert all(r.base_rate_pct == 3.0 and r.gravity == "중대" for r in rec.respondents)


def test_normalize_article():
    assert normalize_article("법 제40조 제1항 제1호") == "40-1-1"
    assert normalize_article("제19조\n제1항 제8호") == "19-1-8"
    assert normalize_article("법 제26조 제1항") == "26-1"


def test_parse_krw_and_date():
    assert parse_krw("13억 2천만 원") == 1_320_000_000
    assert parse_krw("1,320,000,000원") == 1_320_000_000
    assert parse_krw("31,864백만 원") == 31_864_000_000
    assert parse_krw("12억 원") == 1_200_000_000
    assert parse_date("2021. 5. 17.") == "2021-05-17"
    assert parse_date("21. 5. 17.") == "2021-05-17"
    assert parse_date("2009. 5. 22") == "2009-05-22"


def test_json_round_trip():
    rec = extract_rules(*load("D2017-317.txt"))
    assert from_json(to_json(rec)) == rec


def test_fill_rates_count_evidence_not_values():
    from kab.gold_rules import fill_rates
    from kab.schema import GoldRecord, RespondentGold
    rec = GoldRecord("의결2020-003", "old19", None,
                     [RespondentGold("가"), RespondentGold("나")],
                     {"respondents[0].adj1": "q", "respondents[1].final_amount_krw": "q"})
    rows = {name: (filled, total) for name, filled, total in fill_rates([rec])}
    assert rows["adj1"] == (1, 2)               # [] with evidence = decided "none"; [] without = unknown
    assert rows["final_amount_krw"] == (1, 2) and rows["gravity"] == (0, 2)
    assert rows["rounding_unit_krw"] == (0, 1) and rows["law_regime (본문)"] == (0, 1)


# --- review fixes: period guard, footnote adjustments ------------------------

_PERIOD_HEAD = ("주 문\n1. 피심인들은 담합하여서는 아니 된다.\n"
                "2. 피심인들은 다음 각 호에 따라 과징금을 국고에 납부하여야 한다.\n가. 과징금액\n"
                "1) 주식회사 가나 : 8,000,000원\n2) 다라 주식회사 : 9,000,000원\n"
                "나. 납부기한 : 60일 이내\n이 유\n1. 기초사실\n2. 위법성 판단\n3. 처분\n가. 시정명령\n"
                "나. 과징금\n1) 산정기준\n가) 관련매출액\n")


def test_period_blocked_when_per_respondent_table_overrides_general_sentence():
    text = (_PERIOD_HEAD +
            "10 2014. 1. 25.을 위반행위의 종료일로 본다. 다만, 이보다 빠른 날을 마지막으로 합의한 피심인들은 "
            "그 날을 종료일로 본다.\n<표 101> 피심인별 위반행위 종료일\n가나 2009. 5. 1.\n다라 2014. 1. 25.\n"
            "나) 부과기준율\n11 중대한 위반행위에 해당하므로 3%의 부과기준율을 적용한다.\n4. 결론\n"
            "12 피심인들의 행위는 법 제19조 제1항 제1호에 위반된다.\n")
    rec = extract_rules(Decision("의결2020-003", "2020-01-02", "", [], text), split_sections(text))
    assert len(rec.respondents) == 2
    for i, r in enumerate(rec.respondents):
        assert r.start is None and r.end is None
        assert f"respondents[{i}].end" not in rec.evidence and f"respondents[{i}].start" not in rec.evidence


def test_period_blocked_for_per_respondent_period_table_alone():
    text = (_PERIOD_HEAD +
            "10 2015. 4. 1.을 위반행위의 종료일로 본다.\n<표 23> 피심인별 위반행위 기간\n가나 2013. 1. 1. ~ 2017. 11. 20.\n"
            "4. 결론\n12 피심인들의 행위는 법 제19조 제1항 제1호에 위반된다.\n")
    rec = extract_rules(Decision("의결2020-004", "2020-01-02", "", [], text), split_sections(text))
    assert all(r.start is None and r.end is None for r in rec.respondents)


def test_footnote_is_not_a_final_stage_adjustment():
    text = (_PERIOD_HEAD +
            "나) 부과기준율\n11 중대한 위반행위에 해당하므로 3%의 부과기준율을 적용한다.\n"
            "2) 1차 조정\n12 해당사항이 없다.\n3) 2차 조정\n13 해당사항이 없다.\n"
            "4) 부과과징금의 결정\n14 부과과징금 조정사유에 해당하는 사항이 없으므로 산정기준과 같다.\n"
            "34) 위 <표 6> 연번 6의 계약금액에 해당하는 ■■■■■에 대해서는 10분의 1 감액한다.\n"
            "4. 결론\n15 피심인들의 행위는 법 제19조 제1항 제1호에 위반된다.\n")
    rec = extract_rules(Decision("의결2020-005", "2020-01-02", "", [], text), split_sections(text))
    for i, r in enumerate(rec.respondents):
        assert r.final_adj == [] and f"respondents[{i}].final_adj" in rec.evidence
        assert "10분의" not in rec.evidence[f"respondents[{i}].final_adj"]
