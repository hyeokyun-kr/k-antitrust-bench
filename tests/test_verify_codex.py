import json
import threading
import time
from pathlib import Path

import pytest

from conftest import fixture_path, load, read_fixture
from kab import gold_llm, paths, verify_codex
from kab.evidence import quote_in_source
from kab.reconcile import FieldStatus
from kab.verify_codex import judge, make_batch, parse_verdicts, read_jsonl, run_batch, run_batches, source_parts


# --- the brief's test ---------------------------------------------------------

def test_parse_verdicts_fixture():
    vs = parse_verdicts(fixture_path("verdicts_sample.jsonl"))   # 5 lines of the first real batch (Step 5)
    assert {v.verdict for v in vs} <= {"correct", "wrong", "unclear"}
    assert len(vs) == 5 and all(v.decision_no == "의결2017-317" and v.field for v in vs)
    text = read_fixture("D2017-317.txt")
    assert all(quote_in_source(v.quote, text) for v in vs)          # the verifier's own quotes are verbatim
    assert {v.field: v.value for v in vs}["base_fixed_krw"] == 1_200_000_000


# --- helpers ------------------------------------------------------------------

def fs(no, who, field, rule, llm, status):
    return FieldStatus(no, who, field, rule, llm, status)


def parts(n_chars, tag="x"):
    return {"주문": tag * (n_chars // 2), "결론": tag * (n_chars - n_chars // 2)}


def manifest_of(prompt: Path) -> dict:
    return json.loads(prompt.with_suffix(".json").read_text(encoding="utf-8"))


# --- make_batch ---------------------------------------------------------------

def test_make_batch_packs_whole_decisions_by_chars_and_count(tmp_path):
    statuses = [fs(no, f"회사{k}", "final_amount_krw", 1, 2, "disagree") for no in ("의결A", "의결B", "의결C")
                for k in range(3)]
    secs = {"의결A": parts(50_000), "의결B": parts(40_000), "의결C": parts(10_000)}
    out = make_batch(statuses, secs, out_dir=tmp_path)
    assert [p.name for p in out] == ["batch_001.md", "batch_002.md"]
    assert [manifest_of(p)["decisions"] for p in out] == [["의결A"], ["의결B", "의결C"]]   # 50k+40k > 80k
    for p in out:                                                                         # never split
        m = manifest_of(p)
        assert len(m["items"]) == 3 * len(m["decisions"])
    out = make_batch(statuses, secs, batch_size=1, out_dir=tmp_path)
    assert [manifest_of(p)["decisions"] for p in out] == [["의결A"], ["의결B"], ["의결C"]]
    assert not (tmp_path / "batch_004.md").exists() and sorted(x.name for x in tmp_path.glob("batch_*")) == \
        ["batch_001.json", "batch_001.md", "batch_002.json", "batch_002.md", "batch_003.json", "batch_003.md"]


def test_make_batch_one_long_decision_gets_its_own_batch(tmp_path):
    statuses = [fs("의결A", "가", "gravity", "중대", "중대", "agree"), fs("의결B", "나", "gravity", "중대", None, "llm_missing")]
    out = make_batch(statuses, {"의결A": parts(90_000), "의결B": parts(100)}, out_dir=tmp_path)
    assert [manifest_of(p)["decisions"] for p in out] == [["의결A"], ["의결B"]]


def test_make_batch_is_blind_and_skips_both_missing(tmp_path):
    statuses = [fs("의결A", f"회사{k}", "final_amount_krw", 1000 + k, 2000 + k, "disagree") for k in range(20)]
    statuses += [fs("의결A", "회사0", "gravity", "중대", "중대", "agree"),
                 fs("의결A", "회사0", "base_rate_pct", None, None, "both_missing"),
                 fs("의결A", "", "law_regime", None, "new40", "rule_missing")]
    p = make_batch(statuses, {"의결A": parts(1_000)}, out_dir=tmp_path)[0]
    m, text = manifest_of(p), p.read_text(encoding="utf-8")
    assert {i["field"] for i in m["items"]} == {"final_amount_krw", "gravity", "law_regime"}   # no both_missing
    grav = [i for i in m["items"] if i["field"] == "gravity"][0]
    assert grav["candidates"] == ["중대"]                                   # agreeing values shown once
    orders = {tuple(i["candidates"]) == (1000 + k, 2000 + k)
              for k, i in enumerate(x for x in m["items"] if x["field"] == "final_amount_krw")}
    assert orders == {True, False}                                         # shuffled, not rule-first
    assert make_batch(statuses, {"의결A": parts(1_000)}, out_dir=tmp_path)[0].read_text(encoding="utf-8") == text
    for word in ("rule", "llm", "LLM", "규칙", "rules"):
        assert word not in text.replace("rule_missing", "")
    assert "rule_missing" not in text and "disagree" not in text


def test_prompt_states_the_order_amount_and_no_file_rules(tmp_path):
    p = make_batch([fs("의결A", "가", "final_amount_krw", 1, 2, "disagree")], {"의결A": parts(10)}, out_dir=tmp_path)[0]
    text = "".join(p.read_text(encoding="utf-8").split())
    assert "부과과징금표와주문이다르면주문" in text                    # R12
    assert "파일을열거나명령·도구를쓰지않는다" in text
    assert "6글자미만" in text and "그항목의비율" in text                   # R22 asks the same of the verifier


def test_source_parts_are_what_the_llm_saw():
    dec, sec = load("D2026-002.txt")
    got = source_parts(dec)
    prompt = gold_llm.build_prompt(dec, sec)
    assert list(got) == ["주문", "처분 — 과징금", "결론", "인정사실·위법성 판단 중 위반기간 문단"]
    for text in got.values():
        assert text in prompt


# --- reading the verifier's answer --------------------------------------------

def test_read_jsonl_skips_and_counts_non_json_lines():
    rows, bad = read_jsonl('설명입니다\n```json\n{"ids": ["c1"], "value": 1}\n[1, 2]\n\n{"id": "c2"}\n```\n')
    assert rows == [{"ids": ["c1"], "value": 1}, {"id": "c2"}] and bad == 4


def test_judge_lets_code_decide_the_verdict():
    manifest = {"items": [
        {"id": "c1", "decision_no": "의결A", "respondent": "가", "field": "final_amount_krw",
         "candidates": [321_000_000, 312_000_000]},
        {"id": "c2", "decision_no": "의결A", "respondent": "가", "field": "base_rate_pct", "candidates": [2.0]},
        {"id": "c3", "decision_no": "의결A", "respondent": "가", "field": "articles", "candidates": [["40-1-1"]]},
        {"id": "c4", "decision_no": "의결A", "respondent": "가", "field": "adj1", "candidates": [[]]},
        {"id": "c5", "decision_no": "의결A", "respondent": "", "field": "law_regime", "candidates": ["new40"]},
        {"id": "c6", "decision_no": "의결A", "respondent": "나", "field": "gravity", "candidates": ["중대"]},
    ]}
    raw = "\n".join([
        '{"ids": ["c1"], "value": "312,000,000", "quote": "가 : 312,000,000원", "verdict": "wrong"}',
        '{"ids": ["c2"], "value": 2.5, "quote": "2.5%를 적용"}',
        '{"ids": ["c3", "c5"], "value": null, "why": "발췌에 없음"}',
        '{"id": "c6", "value": "아주 중대", "quote": "아주 중대"}',
        '{"ids": ["c2", "c99"], "value": 2.0, "quote": "다시"}',
        "끝.",
    ])
    verdicts, stats = judge(manifest, raw)
    got = {(v.field, v.respondent): (v.verdict, v.value, v.quote) for v in verdicts}
    assert got[("final_amount_krw", "가")] == ("correct", 312_000_000, "가 : 312,000,000원")   # its own label ignored
    assert got[("base_rate_pct", "가")] == ("wrong", 2.5, "2.5%를 적용")                        # first answer kept
    assert got[("articles", "가")][0] == "unclear" and got[("law_regime", "")][0] == "unclear"
    assert got[("gravity", "나")][:2] == ("unclear", None)                                       # unreadable value
    assert ("adj1", "가") not in got
    assert stats["bad_lines"] == 1 and stats["missing_ids"] == ["c4"] and stats["unknown_ids"] == 1
    assert stats["duplicate_ids"] == 1 and stats["unreadable"] == 1
    assert stats["verdicts"] == {"correct": 1, "wrong": 1, "unclear": 3}


def test_judge_adjustments_coded_from_the_verifiers_quote():
    reason = "피심인은 조사에 협력한 점을 고려하여 1차 조정 산정기준의 100분의 20을 감경한다."
    cand = [{"reason_text": reason, "reason_code": "조사협력", "direction": "-", "pct": 20.0}]
    manifest = {"items": [{"id": "c1", "decision_no": "의결A", "respondent": "가", "field": "adj2", "candidates": [cand]}]}
    v, _ = judge(manifest, json.dumps({"ids": ["c1"], "value": [{"reason_text": reason, "direction": "-", "pct": 20}]},
                                      ensure_ascii=False))
    assert v[0].verdict == "correct" and v[0].quote == reason and v[0].value[0]["reason_code"] == "조사협력"
    frag = "1차 조정 산정기준의 100분의 20을 감경한다."                       # reason dropped -> other code
    v, _ = judge(manifest, json.dumps({"ids": ["c1"], "value": [{"reason_text": frag, "direction": "-", "pct": 20}]},
                                      ensure_ascii=False))
    assert v[0].verdict == "wrong"


# --- running codex ------------------------------------------------------------

@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_codex, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-codex")
    statuses = [fs("의결A", "가", "final_amount_krw", 312_000_000, 321_000_000, "disagree"),
                fs("의결A", "가", "gravity", "중대", "중대", "agree")]
    return make_batch(statuses, {"의결A": parts(10)}, out_dir=tmp_path / "verify")[0]


EXEC_BLOCK = "exec\n/bin/zsh -lc 'cat data/verify/statuses.jsonl' in /tmp/x\n succeeded in 3ms:\n{}\n\n"


class FakeCodex:
    """Stands in for subprocess.run: writes the answer to -o and a codex-like log (header, the prompt
    echoed after 'user', then `between` -- e.g. an exec block -- and the answer)."""

    def __init__(self, answer: str, returncode: int = 0, between: str = ""):
        self.answer, self.returncode, self.between, self.calls = answer, returncode, between, []

    def __call__(self, args, stdin=None, stdout=None, stderr=None, env=None, timeout=None, **kw):
        workdir = Path(args[args.index("-C") + 1])
        prompt = stdin.read()
        self.calls.append({"args": args, "prompt": prompt, "env": env, "workdir_files": sorted(workdir.iterdir())})
        if self.returncode == 0:
            Path(args[args.index("-o") + 1]).write_text(self.answer, encoding="utf-8")
        stdout.write(f"OpenAI Codex v0.169.0\n--------\nworkdir: {workdir}\n--------\nuser\n{prompt}\n"
                     f"{self.between}codex\n{self.answer}\ntokens used\n9\n{self.answer}\n")

        class Done:
            returncode = self.returncode
        return Done()


def answer_for(prompt: Path, value=312_000_000) -> str:
    ids = {i["field"]: i["id"] for i in manifest_of(prompt)["items"]}
    return "\n".join([json.dumps({"ids": [ids["final_amount_krw"]], "value": value, "quote": "가 : 312,000,000원"}),
                      json.dumps({"ids": [ids["gravity"]], "value": "중대", "quote": "중대한 위반행위"},
                                 ensure_ascii=False)])


def test_run_batch_command_env_and_cache(monkeypatch, batch):
    fake = FakeCodex(answer_for(batch))
    monkeypatch.setattr(verify_codex.subprocess, "run", fake)
    out = run_batch(batch)
    assert out.name == "out_001.jsonl" and out.parent == batch.parent
    call = fake.calls[0]
    workdir, o = call["args"][call["args"].index("-C") + 1], call["args"][call["args"].index("-o") + 1]
    assert call["args"] == ["codex", "exec", "--skip-git-repo-check", "-C", workdir, "-s", "read-only",
                            "-o", o, "-"]
    # R21: a fresh empty folder outside the repo, gone afterwards; nothing labelled is reachable from it
    assert call["workdir_files"] == [] and Path(o).parent == Path(workdir)
    assert not Path(workdir).resolve().is_relative_to(paths.REPO) and not Path(workdir).exists()
    assert call["prompt"] == batch.read_text(encoding="utf-8")                 # prompt goes in on stdin
    assert call["env"]["CODEX_HOME"] == str(verify_codex.codex_home()) and "OPENAI_API_KEY" not in call["env"]
    vs = parse_verdicts(out)
    assert sorted((v.field, v.verdict) for v in vs) == [("final_amount_krw", "correct"), ("gravity", "correct")]
    meta = json.loads(batch.with_name("out_001.meta.json").read_text(encoding="utf-8"))
    assert meta["bad_lines"] == 0 and meta["missing_ids"] == [] and meta["from_cache"] is False
    run_batch(batch)                                                           # same prompt: no second call
    assert len(fake.calls) == 1
    assert json.loads(batch.with_name("out_001.meta.json").read_text(encoding="utf-8"))["from_cache"] is True


def test_run_batch_rejects_a_run_that_used_a_command(monkeypatch, batch):
    """R21: a verifier that ran anything may have read labelled files: nothing of the run is kept."""
    fake = FakeCodex(answer_for(batch), between=EXEC_BLOCK)
    monkeypatch.setattr(verify_codex.subprocess, "run", fake)
    with pytest.raises(verify_codex.CodexError, match="command"):
        run_batch(batch)
    assert not list(verify_codex.CACHE_DIR.glob("*.txt")) and not batch.with_name("out_001.jsonl").exists()
    assert not Path(fake.calls[0]["args"][fake.calls[0]["args"].index("-C") + 1]).exists()


def test_commands_in_log_scans_only_after_the_prompt_echo():
    prompt = "확인할 칸\nexec\n- c1 gravity\n"                    # a prompt line that looks like a block
    log = f"OpenAI Codex v0.169.0\n--------\nuser\n{prompt}\ncodex\n{{\"ids\": [\"c1\"]}}\ntokens used\n9\n"
    assert verify_codex.commands_in_log(log, prompt) == []
    log2 = log.replace("\ncodex\n", "\n" + EXEC_BLOCK + "codex\n", 1)
    assert verify_codex.commands_in_log(log2, prompt) == ["exec", " succeeded in 3ms:"]
    patch = log.replace("\ncodex\n", "\ncodex\nI will edit.\napply_patch\n*** Begin Patch\n", 1)
    assert verify_codex.commands_in_log(patch, prompt) == ["apply_patch"]


def test_run_batch_failure_raises_and_keeps_no_answer(monkeypatch, batch):
    monkeypatch.setattr(verify_codex.subprocess, "run", FakeCodex("", returncode=1))
    with pytest.raises(verify_codex.CodexError):
        run_batch(batch)
    assert not batch.with_name("out_001.jsonl").exists() and not list((verify_codex.CACHE_DIR).glob("*.txt"))
    monkeypatch.setattr(verify_codex.subprocess, "run", FakeCodex("모르겠다\n"))       # no JSON line at all
    with pytest.raises(verify_codex.CodexError):
        run_batch(batch)
    assert not list((verify_codex.CACHE_DIR).glob("*.txt"))


def test_make_batch_removes_a_stale_answer_when_the_prompt_changes(monkeypatch, batch):
    monkeypatch.setattr(verify_codex.subprocess, "run", FakeCodex(answer_for(batch)))
    out = run_batch(batch)
    make_batch([fs("의결A", "가", "gravity", "중대", "중대", "agree")], {"의결A": parts(10)}, out_dir=batch.parent)
    assert not out.exists()                                                    # batch 001 is now another prompt


def test_run_batches_at_most_two_at_once(monkeypatch, tmp_path):
    live, peak, lock = [0], [0], threading.Lock()

    def fake(p):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05)
        with lock:
            live[0] -= 1
        return p
    monkeypatch.setattr(verify_codex, "run_batch", fake)
    ps = [tmp_path / f"batch_{k:03d}.md" for k in range(1, 6)]
    results = run_batches(ps, workers=5)
    assert peak[0] == 2 and [r[0] for r in results] == ps and all(r[2] is None for r in results)


def test_codex_home_comes_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("KAB_CODEX_HOME", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    assert verify_codex.codex_home() == Path.home() / ".codex"          # codex's standard folder
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "a"))
    assert verify_codex.codex_home() == tmp_path / "a"
    monkeypatch.setenv("KAB_CODEX_HOME", str(tmp_path / "b"))
    assert verify_codex.codex_home() == tmp_path / "b"
    assert "." + "codex" + "-work" not in Path(verify_codex.__file__).read_text(encoding="utf-8")   # a local tool folder
