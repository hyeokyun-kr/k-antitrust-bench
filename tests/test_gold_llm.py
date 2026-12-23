import copy
import hashlib
import json
import subprocess

import pytest

from conftest import D26_AMOUNTS, load, read_fixture
from kab import gold_llm
from kab.codebook import END_BASIS, START_BASIS
from kab.corpus import Decision
from kab.gold_llm import build_prompt, drop_unquoted, parse_llm_json, run_claude
from kab.schema import Adj, GoldRecord, RespondentGold
from kab.sections import split_sections


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    monkeypatch.setattr(gold_llm, "RETRY_WAIT_S", 0)


def test_parse_llm_json_fixture():
    raw = read_fixture("llm_out_D2026-002.json")   # Step 3에서 실제 1회 호출 결과를 저장한 것
    rec = parse_llm_json(raw, "의결2026-002")
    assert {r.name for r in rec.respondents} == set(D26_AMOUNTS)


def test_drop_unquoted_nulls_field():
    rec = parse_llm_json(read_fixture("llm_out_D2026-002.json"), "의결2026-002")
    rec.evidence["respondents[0].base_rate_pct"] = "지어낸 문장"
    rec2, dropped = drop_unquoted(rec, read_fixture("D2026-002.txt"))
    assert rec2.respondents[0].base_rate_pct is None and "respondents[0].base_rate_pct" in dropped


# --- added beyond the brief -------------------------------------------------

def test_fixture_agrees_with_rule_gold_2026_002():
    """Step 3 comparison, frozen: the saved real call gives the Task 3 test values."""
    rec, dropped = drop_unquoted(parse_llm_json(read_fixture("llm_out_D2026-002.json"), "의결2026-002"),
                                 read_fixture("D2026-002.txt"))
    assert dropped == [] and rec.extractor == "llm"
    assert {r.name: r.final_amount_krw for r in rec.respondents} == D26_AMOUNTS
    assert rec.rounding_unit_krw == 1_000_000 and rec.law_regime == "new40"
    for i, r in enumerate(rec.respondents):
        assert r.base_rate_pct == 2.0 and r.gravity == "중대성약함" and r.base_fixed_krw is None
        assert r.adj1 == [] and f"respondents[{i}].adj1" in rec.evidence
        assert [(a.direction, a.pct, a.reason_code) for a in r.adj2] == [("-", 20.0, "조사협력")]
        assert r.final_adj == [] and f"respondents[{i}].final_adj" in rec.evidence
        assert sorted(r.articles) == ["40-1-1", "40-1-3"]
        assert (r.start, r.end) == ("2021-05-17", "2023-09-13") and r.end_basis == "현장조사일"
        assert r.related_sales_krw is None                     # 영업비밀로 가려져 있음


SYNTH = ("주 문\n1. 피심인들은 담합하여서는 아니 된다.\n"
         "2. 피심인들은 다음 각 호에 따라 과징금을 국고에 납부하여야 한다.\n가. 과징금액\n"
         "1) 주식회사 가나 : 8,000,000원\n2) 다라 주식회사 : 9,000,000원\n나. 납부기한 : 60일 이내\n이 유\n"
         "1. 기초사실\n가나와 다라는 서울에서 레미콘을 판다.\n"
         "2. 위법성 판단\n가. 인정사실\n10 피심인들은 2019. 3. 2. 가격을 올리기로 합의하였다.\n"
         "11 피심인들이 합의한 2019. 3. 2.을 위반행위의 개시일로, 현장조사일인 2020. 6. 1.을 종료일로 본다.\n"
         "나. 위법성\n12 경쟁을 제한한다.\n"
         "3. 처분\n가. 시정명령\n13 다시 하지 말라.\n나. 과징금\n1) 산정기준\n"
         "14 중대한 위반행위에 해당하므로 3%의 부과기준율을 적용한다.\n2) 1차 조정: 해당사항 없음\n"
         "3) 2차 조정\n15 피심인 가나는 조사에 적극 협력하였으므로 1차 조정 산정기준의 100분의 20을 감경한다.\n"
         "4) 부과과징금의 결정\n16 백만 원 미만의 금액을 버린다.\n"
         "4. 결론\n17 피심인들의 행위는 법 제19조 제1항 제1호에 위반된다.\n")
SYNTH_DEC = Decision("의결2020-009", "2020-01-02", "", [], SYNTH)

Q_PERIOD = "2019. 3. 2.을 위반행위의 개시일로, 현장조사일인 2020. 6. 1.을 종료일로 본다."


def synth_out() -> dict:
    """A model answer for SYNTH in the prompt's output shape (quote ids, per-respondent evidence)."""
    resp = {"name": "주식회사 가나", "articles": ["19-1-1"], "start": "2019-03-02", "start_basis": "합의일",
            "end": "2020-06-01", "end_basis": "현장조사일", "gravity": "중대", "base_rate_pct": 3,
            "base_fixed_krw": None, "adj1": [], "adj2": [{"reason_text": "q_adj2", "direction": "-", "pct": 20}],
            "final_adj": None, "final_amount_krw": 8000000, "related_sales_krw": None,
            "evidence": {"name": "1) 주식회사 가나 : 8,000,000원", "articles": "q_law", "start": "q_period",
                         "start_basis": "q_period", "end": "q_period", "end_basis": "q_period",
                         "gravity": "q_rate", "base_rate_pct": "q_rate", "adj1": "q_adj1",
                         "final_amount_krw": "1) 주식회사 가나 : 8,000,000원"}}
    other = copy.deepcopy(resp)
    other.update(name="다라 주식회사", adj2=[], final_amount_krw=9000000)
    other["evidence"].update(name="2) 다라 주식회사 : 9,000,000원", final_amount_krw="2) 다라 주식회사 : 9,000,000원")
    return {"decision_no": "의결2020-009", "law_regime": "old19", "rounding_unit_krw": 1000000,
            "quotes": {"q_law": "17 피심인들의 행위는 법 제19조 제1항 제1호에 위반된다.",
                       "q_round": "백만 원 미만의 금액을 버린다.",
                       "q_rate": "중대한 위반행위에 해당하므로 3%의 부과기준율을 적용한다.",
                       "q_adj1": "1차 조정: 해당사항 없음",
                       "q_adj2": "피심인 가나는 조사에 적극 협력하였으므로 1차 조정 산정기준의 100분의 20을 감경한다.",
                       "q_period": Q_PERIOD},
            "evidence": {"law_regime": "q_law", "rounding_unit_krw": "q_round"},
            "respondents": [resp, other]}


def test_parse_resolves_quote_ids_and_fills_reason_code():
    rec = parse_llm_json(json.dumps(synth_out(), ensure_ascii=False), "의결2020-009")
    gana, dara = rec.respondents
    assert rec.extractor == "llm" and rec.law_regime == "old19" and rec.rounding_unit_krw == 1_000_000
    assert rec.evidence["respondents[0].gravity"] == "중대한 위반행위에 해당하므로 3%의 부과기준율을 적용한다."
    assert rec.evidence["respondents[1].start"] == Q_PERIOD and rec.evidence["law_regime"].startswith("17 ")
    assert gana.base_rate_pct == 3.0 and isinstance(gana.base_rate_pct, float)
    (adj,) = gana.adj2
    assert adj.reason_text.startswith("피심인 가나는") and (adj.direction, adj.pct, adj.reason_code) == ("-", 20.0, "조사협력")
    assert rec.evidence["respondents[0].adj2"] == adj.reason_text      # a stated adjustment quotes itself
    assert gana.final_adj is None and "respondents[0].final_adj" not in rec.evidence
    assert dara.adj2 == [] and "respondents[1].adj2" not in rec.evidence


def test_parse_takes_decision_no_from_caller_and_reads_fenced_json():
    out = synth_out()
    out["decision_no"] = "의결1999-999"
    raw = "다음과 같습니다.\n```json\n" + json.dumps(out, ensure_ascii=False) + "\n```\n"
    assert parse_llm_json(raw, "의결2020-009").decision_no == "의결2020-009"
    with pytest.raises(ValueError):
        parse_llm_json("JSON이 아닌 답", "의결2020-009")


def test_parse_normalizes_or_rejects_values():
    out = synth_out()
    r = out["respondents"][0]
    r.update(gravity="아주중대", start_basis="모름", start="2019. 3. 2.", articles=["법 제19조 제1항 제1호"],
             final_amount_krw="8,000,000원", end="2020년 여름")
    rec = parse_llm_json(json.dumps(out, ensure_ascii=False), "의결2020-009")
    g = rec.respondents[0]
    assert g.gravity is None and "respondents[0].gravity" not in rec.evidence
    assert g.start_basis is None and "respondents[0].start_basis" not in rec.evidence
    assert g.start == "2019-03-02" and g.articles == ["19-1-1"] and g.final_amount_krw == 8_000_000
    assert g.end is None and "respondents[0].end" not in rec.evidence


def test_drop_unquoted_empty_list_needs_its_quote():
    rec = parse_llm_json(json.dumps(synth_out(), ensure_ascii=False), "의결2020-009")
    rec2, dropped = drop_unquoted(rec, SYNTH)
    gana, dara = rec2.respondents
    assert gana.adj1 == [] and "respondents[0].adj1" in rec2.evidence           # quoted "none" stays decided
    assert dara.adj2 is None and "respondents[1].adj2" in dropped               # unquoted [] -> unknown
    assert "respondents[1].adj2" not in rec2.evidence
    assert gana.adj2[0].pct == 20.0 and "respondents[0].adj2" not in dropped
    assert dropped == ["respondents[1].adj2"]
    assert rec.respondents[1].adj2 == []                                       # input record untouched


def test_drop_unquoted_checks_reason_text_and_record_fields():
    out = synth_out()
    out["respondents"][0]["adj2"][0]["reason_text"] = "가나는 위반을 주도하여 20%를 가중한다."
    out["quotes"]["q_law"] = "피심인들의 행위는 법 제40조 제1항 제1호에 위반된다."
    rec2, dropped = drop_unquoted(parse_llm_json(json.dumps(out, ensure_ascii=False), "의결2020-009"), SYNTH)
    assert rec2.respondents[0].adj2 is None and "respondents[0].adj2" in dropped
    assert rec2.law_regime is None and "law_regime" in dropped
    assert rec2.respondents[0].articles is None and "respondents[0].articles" in dropped
    assert rec2.rounding_unit_krw == 1_000_000 and "rounding_unit_krw" not in dropped


def test_name_without_quote_quotes_itself_and_is_checked():
    out = synth_out()
    del out["respondents"][0]["evidence"]["name"]
    out["respondents"][1]["name"] = "지어낸 주식회사"
    del out["respondents"][1]["evidence"]["name"]
    rec = parse_llm_json(json.dumps(out, ensure_ascii=False), "의결2020-009")
    assert rec.evidence["respondents[0].name"] == "주식회사 가나"
    rec2, dropped = drop_unquoted(rec, SYNTH)
    assert rec2.respondents[0].name == "주식회사 가나" and "respondents[0].name" not in dropped
    assert rec2.respondents[1].name is None and "respondents[1].name" in dropped


def test_widen_reasons_restores_the_reason_of_a_fragment():
    out = synth_out()
    out["respondents"][0]["adj2"][0]["reason_text"] = "1차 조정 산정기준의 100분의 20을 감경한다."
    rec = parse_llm_json(json.dumps(out, ensure_ascii=False), "의결2020-009")
    assert rec.respondents[0].adj2[0].reason_code == "사유문구없음"
    rec2 = gold_llm.widen_reasons(rec, SYNTH)
    (a,) = rec2.respondents[0].adj2
    assert a.reason_text.startswith("15 피심인 가나는 조사에 적극 협력하였으므로") and a.reason_code == "조사협력"
    assert (a.direction, a.pct) == ("-", 20.0) and rec.respondents[0].adj2[0].reason_code == "사유문구없음"


def test_widen_reasons_stops_at_a_clause_and_skips_repeated_fragments():
    text = ("31 가나는 조사에 협력한 점을 감안하여 20%를 감경하고, 다라는 심리 종결 전에 행위사실을 인정한 점을\n"
            "감안하여 10%를 감경한다.\n32 마바는 조사에 협력하여 5%를 감경한다. 사바는 협력하여 5%를 감경한다.\n")
    rec = GoldRecord("의결2020-013", "old19", None, [RespondentGold(
        "다라", adj2=[Adj("10%를 감경한다.", "사유문구없음", "-", 10.0)],
        final_adj=[Adj("5%를 감경한다.", "사유문구없음", "-", 5.0)])])
    rec2 = gold_llm.widen_reasons(rec, text)
    assert rec2.respondents[0].adj2[0].reason_text.startswith("다라는 심리 종결 전에")
    assert rec2.respondents[0].adj2[0].reason_code == "심의협조"
    assert rec2.respondents[0].final_adj[0].reason_text == "5%를 감경한다."        # twice in the text: left as is


def test_widen_reasons_also_widens_a_quote_cut_in_mid_sentence():
    text = ("41 가나는 이 사건 합의를 주도하지 않고 관행적으로 참여한 점 등을 고려할 때 2차 조정된\n"
            "산정기준이 과중하다고 인정되므로 100분의 10을 감액한다.\n")
    frag = "2차 조정된 산정기준이 과중하다고 인정되므로 100분의 10을 감액한다."
    rec = GoldRecord("의결2099-014", "new40", None, [RespondentGold("가나", final_adj=[Adj(frag, "부당이득미미", "-", 10.0)])],
                     {"respondents[0].final_adj": frag})
    rec2 = gold_llm.widen_reasons(rec, text)
    (a,) = rec2.respondents[0].final_adj
    assert a.reason_text.startswith("41 가나는 이 사건 합의를 주도하지 않고") and a.reason_code == "비주도"
    assert rec2.evidence["respondents[0].final_adj"] == a.reason_text


def test_asserted_fields_counts_values_not_nulls():
    rec = parse_llm_json(json.dumps(synth_out(), ensure_ascii=False), "의결2020-009")
    keys = gold_llm.asserted_fields(rec)
    assert "law_regime" in keys and "respondents[0].adj1" in keys and "respondents[1].adj2" in keys
    assert "respondents[0].final_adj" not in keys and "respondents[0].related_sales_krw" not in keys


def test_build_prompt_takes_only_the_listed_parts():
    p = build_prompt(SYNTH_DEC, split_sections(SYNTH))
    for part in ("1) 주식회사 가나 : 8,000,000원", "3%의 부과기준율을 적용한다", "법 제19조 제1항 제1호",
                 "현장조사일인 2020. 6. 1.을 종료일로 본다", "의결2020-009"):
        assert part in p
    for left_out in ("서울에서 레미콘을", "12 경쟁을 제한한다", "13 다시 하지 말라"):
        assert left_out not in p
    assert all(b in p for b in START_BASIS + END_BASIS)
    assert "{{" not in p
    assert "적어도 2명이 들어가야 한다" in p                      # count from the 주문 lines


def test_build_prompt_without_countable_order_lines_states_no_count():
    text = SYNTH.replace("1) 주식회사 가나 : 8,000,000원\n2) 다라 주식회사 : 9,000,000원\n",
                         "피심인들은 각 8,000,000원\n")
    p = build_prompt(Decision("의결2020-012", "2020-01-02", "", [], text), split_sections(text))
    assert "적어도" not in p and "{{" not in p


def test_build_prompt_states_the_gold_rules():
    p = build_prompt(*load("D2026-002.txt"))
    assert "주문의 금액" in p and "null" in p              # R12: 주문 wins over the table; unknown -> null
    assert "해당사항 없음" in p                              # R13: an empty list needs its quote
    assert "312,000,000원" in p and "21. 5. 17.을 위반행위" in p and "현장조사일인 2023. 9. 13.로" in p
    assert len(p) < gold_llm.MAX_PROMPT_CHARS


def test_period_paragraphs_from_illegality_subsection():
    text = (SYNTH.replace("나. 위법성\n12 경쟁을 제한한다.\n",
                          "나. 위법성\n12 경쟁을 제한한다.\n라) 공동행위의 시기와 종기\n"
                          "20 각 피심인이 최초 투찰한 2018. 1. 5.을 시기로 본다.\n<표 3> 피심인별 시기 및 종기\n"
                          "1 가나 2018. 1. 5. 2018. 9. 1.\n2 다라 2018. 1. 5. 2018. 9. 3.\n"
                          "21 위 합의는 시장을 나눈다.\n"))
    p = build_prompt(Decision("의결2020-010", "2020-01-02", "", [], text), split_sections(text))
    assert "최초 투찰한 2018. 1. 5.을 시기로" in p and "2 다라 2018. 1. 5. 2018. 9. 3." in p
    assert "21 위 합의는 시장을 나눈다" not in p


# --- run_claude: two backends and the cache (no network, no claude) ----------

def _sha(model_id: str, prompt: str) -> str:
    return hashlib.sha256((model_id + "\n" + prompt).encode("utf-8")).hexdigest()


class FakeRun:
    def __init__(self, *outs):
        self.outs, self.calls = list(outs), []

    def __call__(self, args, **kw):
        self.calls.append((args, kw))
        out = self.outs.pop(0) if len(self.outs) > 1 else self.outs[0]
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(out, ensure_ascii=False), stderr="")


def cli_out(text: str, is_error: bool = False) -> dict:
    return {"type": "result", "is_error": is_error, "result": text,
            "usage": {"input_tokens": 10, "output_tokens": 5}}


@pytest.fixture
def cache(monkeypatch, tmp_path):
    monkeypatch.setattr(gold_llm, "CACHE_DIR", tmp_path / "claude")
    monkeypatch.delenv("KAB_LLM_BACKEND", raising=False)
    return tmp_path / "claude"


def test_run_claude_cli_backend_writes_cache_and_hits_it(monkeypatch, cache):
    fake = FakeRun(cli_out('{"a": 1}'))
    monkeypatch.setattr(gold_llm.subprocess, "run", fake)
    assert run_claude("프롬프트") == '{"a": 1}'
    (args, kw), = fake.calls
    assert args == ["claude", "-p", "--output-format", "json", "--model", "claude-sonnet-5-5"]
    assert kw["input"] == "프롬프트"
    saved = json.loads((cache / f"{_sha('claude-sonnet-5-5', '프롬프트')}.json").read_text(encoding="utf-8"))
    assert saved["text"] == '{"a": 1}' and saved["usage"]["output_tokens"] == 5
    assert run_claude("프롬프트") == '{"a": 1}' and len(fake.calls) == 1         # cache hit: no call
    run_claude("프롬프트", model="haiku")                                         # other model: new call
    assert len(fake.calls) == 2 and fake.calls[1][0][-1] == "claude-haiku-5-5"


def test_run_claude_cli_error_raises_and_caches_nothing(monkeypatch, cache):
    monkeypatch.setattr(gold_llm.subprocess, "run", FakeRun(cli_out("rate limited", is_error=True)))
    with pytest.raises(gold_llm.LLMError):
        run_claude("프롬프트")
    assert not (cache / f"{_sha('claude-sonnet-5-5', '프롬프트')}.json").exists()


class FakeResp:
    def __init__(self, body: dict):
        self.body = json.dumps(body).encode("utf-8")

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def api_body(stop_reason="end_turn", content=None) -> dict:
    return {"model": "claude-opus-5-5", "stop_reason": stop_reason,
            "content": content if content is not None else
            [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "첫"}, {"type": "text", "text": "둘"}],
            "usage": {"input_tokens": 100, "output_tokens": 50}}


@pytest.fixture
def api(monkeypatch, cache):
    monkeypatch.setenv("KAB_LLM_BACKEND", "api")
    monkeypatch.setenv("KAB_ANTHROPIC_API_KEY", "test-key-123")
    calls = []

    def install(body):
        def fake_urlopen(req, timeout=None):
            calls.append((req, timeout))
            return FakeResp(body)
        monkeypatch.setattr(gold_llm.urllib.request, "urlopen", fake_urlopen)
        return calls
    return install


def test_run_claude_api_backend_request_and_text(api, cache):
    calls = api(api_body())
    assert run_claude("질문", model="opus") == "첫둘"
    (req, timeout), = calls
    assert req.full_url == "https://api.anthropic.com/v1/messages" and timeout == 900
    assert req.get_header("X-api-key") == "test-key-123"
    assert req.get_header("Anthropic-version") == "2026-10-21"
    assert req.get_header("Anthropic-beta") == "server-side-fallback-2026-07-01"
    assert req.get_header("Content-type") == "application/json"
    body = json.loads(req.data.decode("utf-8"))
    assert body == {"model": "claude-opus-5-5", "max_tokens": 32000, "output_config": {"effort": "medium"},
                    "fallbacks": "default", "messages": [{"role": "user", "content": "질문"}]}
    saved = json.loads((cache / f"{_sha('claude-opus-5-5', '질문')}.json").read_text(encoding="utf-8"))
    assert saved["usage"] == {"input_tokens": 100, "output_tokens": 50} and saved["text"] == "첫둘"
    assert "test-key-123" not in json.dumps(saved)
    assert run_claude("질문", model="claude-opus-5-5") == "첫둘" and len(calls) == 1   # full id = same cache


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_run_claude_api_refusal_or_cutoff_raises(api, cache, stop):
    api(api_body(stop_reason=stop))
    with pytest.raises(gold_llm.LLMError) as e:
        run_claude("질문")
    assert stop in str(e.value) and "test-key-123" not in str(e.value)
    assert not (cache / f"{_sha('claude-sonnet-5-5', '질문')}.json").exists()


def test_run_claude_api_needs_its_own_key_variable(monkeypatch, api):
    calls = api(api_body())
    monkeypatch.delenv("KAB_ANTHROPIC_API_KEY")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "standard-key")
    with pytest.raises(gold_llm.LLMError) as e:
        run_claude("질문")
    assert "KAB_ANTHROPIC_API_KEY" in str(e.value) and calls == []


def test_model_id_aliases():
    assert gold_llm.model_id("sonnet") == "claude-sonnet-5-5"
    assert gold_llm.model_id("opus") == "claude-opus-5-5" and gold_llm.model_id("haiku") == "claude-haiku-5-5"
    assert gold_llm.model_id("claude-sonnet-5") == "claude-sonnet-5"


# --- the run over many decisions: retries, bad answers, too-long prompts ----

def test_extract_many_retries_then_succeeds(monkeypatch):
    answers = [gold_llm.LLMError("boom"), gold_llm.LLMError("boom"), json.dumps(synth_out(), ensure_ascii=False)]
    calls = []

    def fake(prompt, model="sonnet"):
        calls.append(model)
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(gold_llm, "run_claude", fake)
    (res,) = gold_llm.extract_many([SYNTH_DEC])
    assert res.status == "ok" and res.attempts == 3 and len(calls) == 3
    assert res.dropped == ["respondents[1].adj2"] and "respondents[0].adj1" in res.asserted
    assert res.record.respondents[1].adj2 is None


def test_extract_many_gives_up_after_three_retries(monkeypatch):
    calls = []

    def fake(prompt, model="sonnet"):
        calls.append(1)
        raise gold_llm.LLMError("down")
    monkeypatch.setattr(gold_llm, "run_claude", fake)
    (res,) = gold_llm.extract_many([SYNTH_DEC])
    assert res.status == "failed" and len(calls) == 4 and "down" in res.error and res.record is None


def test_extract_many_discards_a_cached_bad_answer(monkeypatch, cache):
    fake = FakeRun(cli_out("JSON이 아님"), cli_out(json.dumps(synth_out(), ensure_ascii=False)))
    monkeypatch.setattr(gold_llm.subprocess, "run", fake)
    (res,) = gold_llm.extract_many([SYNTH_DEC])
    assert res.status == "ok" and res.attempts == 2 and len(fake.calls) == 2
    assert len(list(cache.glob("*.rejected-*.json"))) == 1                   # kept aside for the cost sum


def one_respondent_out() -> str:
    out = synth_out()
    out["respondents"] = out["respondents"][:1]
    return json.dumps(out, ensure_ascii=False)


def test_order_fine_count():
    assert gold_llm.order_fine_count(split_sections(SYNTH).order) == 2
    assert gold_llm.order_fine_count("가. 과징금액 : 총 17,000,000원\n14) 주식회사 선앤엘 606,000,000원\n"
                                     "1) 가나(신설법인) ： 9,000원\n") == 2


def test_extract_many_asks_again_when_respondents_are_missing(monkeypatch):
    answers = [one_respondent_out(), json.dumps(synth_out(), ensure_ascii=False)]
    monkeypatch.setattr(gold_llm, "run_claude", lambda p, model="sonnet": answers.pop(0))
    (res,) = gold_llm.extract_many([SYNTH_DEC])
    assert res.status == "ok" and res.attempts == 2 and res.warning == ""
    assert len(res.record.respondents) == 2


def test_extract_many_keeps_a_short_answer_on_the_last_try_with_a_warning(monkeypatch):
    calls = []

    def fake(p, model="sonnet"):
        calls.append(1)
        return one_respondent_out()
    monkeypatch.setattr(gold_llm, "run_claude", fake)
    (res,) = gold_llm.extract_many([SYNTH_DEC])
    assert len(calls) == 4 and res.status == "ok" and len(res.record.respondents) == 1
    assert res.warning == "answer lists 1 of 2 respondents in the 주문"


def test_extract_many_reports_too_long_prompt_without_calling(monkeypatch):
    monkeypatch.setattr(gold_llm, "MAX_PROMPT_CHARS", 100)
    monkeypatch.setattr(gold_llm, "run_claude", lambda *a, **k: pytest.fail("must not call"))
    (res,) = gold_llm.extract_many([SYNTH_DEC])
    assert res.status == "too_long" and res.prompt_chars > 100


def test_cli_gold_llm_only(monkeypatch, tmp_path, capsys):
    from dataclasses import asdict
    from kab import cli, paths
    work = tmp_path / "work"
    work.mkdir()
    other = Decision("의결2020-011", "2020-01-02", "", [], SYNTH)
    (work / "decisions.jsonl").write_text(
        "\n".join(json.dumps(asdict(d), ensure_ascii=False) for d in (SYNTH_DEC, other)) + "\n", encoding="utf-8")
    monkeypatch.setattr(cli, "WORK", work)
    monkeypatch.setattr(paths, "DATA", tmp_path)
    monkeypatch.setattr(gold_llm, "run_claude", lambda p, model="sonnet": json.dumps(synth_out(), ensure_ascii=False))
    assert cli.main(["gold-llm", "--only", "의결2020-009"]) == 0
    files = sorted(p.name for p in (tmp_path / "gold" / "llm").glob("*.json"))
    assert files == ["의결2020-009.json"]
    saved = json.loads((tmp_path / "gold" / "llm" / "의결2020-009.json").read_text(encoding="utf-8"))
    assert saved["extractor"] == "llm" and saved["respondents"][1]["adj2"] is None
    out = capsys.readouterr().out
    assert "인용 탈락" in out and "1/" in out
    run = json.loads((tmp_path / "gold" / "llm_run.json").read_text(encoding="utf-8"))
    assert run["results"][0]["dropped"] == ["respondents[1].adj2"]

    def down(p, model="sonnet"):
        raise gold_llm.LLMError("down")
    monkeypatch.setattr(gold_llm, "run_claude", down)
    assert cli.main(["gold-llm", "--only", "의결2020-009"]) == 0
    assert not (tmp_path / "gold" / "llm" / "의결2020-009.json").exists()     # no stale record
    assert "실패 1" in capsys.readouterr().out
