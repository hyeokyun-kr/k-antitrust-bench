import json
from pathlib import Path

import pytest

from kab import articles_fix, gold_llm, verify_codex
from kab.articles_fix import (Reading, agreed, build_prompt, decide, mixed_cells, parse_readings, run_fix,
                              source_parts)
from kab.corpus import Decision
from kab.corrections import load_final
from kab.reconcile import FinalField, to_row
from kab.sections import squash

NO = '의결2099-999'
SHARED = '피심인들의 위 행위는 법 제40조 제1항 제8호 또는 구법 제19조 제1항 제8호에 위반되므로'
NOTE = '가나, 다라에 대하여는 구「독점규제 및 공정거래에 관한 법률」(2020. 12. 29. 법률 제17799호로 개정되기 전의 것)을 각 적용한다.'
ROW = '마바 2021.03.15. 2022.04.20. 2020.12.29., 17799'
BOTH = '사아에 대하여는 법과 구법을 각각 적용한다'
ALIAS = '이하 사아 주식회사는 ‘사아’로 약칭한다.'
TEXT = f"""주 문
1. 피심인 가나 주식회사, 다라 주식회사, 마바 주식회사, 사아 주식회사는 입찰에서 낙찰예정자를 공동으로 결정하는 행위를 다시 하여서는 아니 된다.
2. 과징금을 국고에 납부하여야 한다.
이 유
1. 기초사실
가. 피심인들의 지위
1 피심인 가나 주식회사, 다라 주식회사, 마바 주식회사 및 사아 주식회사1)는 가구 제조업자다.
1) {NOTE}
- 1 -
=== p.2 ===
나. 시장 현황
2 가구 시장은 크다. 이 문단은 적용 법과 관계없다.
3 시장 규모는 매년 늘었다.
4 수요처는 건설사다.
5 공급자는 여럿이다.
6 가격은 입찰로 정해진다.
7 이 문단도 관계없다.
7-1 공급자 수는 해마다 달랐다.
7-2 가격 변동도 컸다.
7-3 이 문단도 관계없다.
7-4 {ALIAS}
2. 위법성 판단
8 {SHARED} 위법하다.
9 {BOTH}.
3. 처분
가. 과징금
10 부당한 공동행위에 적용할 법령은 당해 부당한 공동행위가 종료된 시점에 시행되고 있던 법령이다.
4. 결론
11 {SHARED} 주문과 같이 의결한다.
공정거래위원회는 위와 같이 의결하였다.
<별지 1> 관련 법 규정
제40조(부당한 공동행위의 금지) 사업자는 공동으로 부당하게 경쟁을 제한하는 행위를 할 것을 합의하여서는 아니 된다.
<별지 2> 피심인별 공동행위 시기, 종기 및 적용법령
피심인 시기 종기 법
{ROW}
"""
DEC = Decision(NO, '2024-12-01', '가구 입찰 담합', [], TEXT)
WHO = ['가나 주식회사', '다라 주식회사', '마바 주식회사', '사아 주식회사']


def cell(who, value=('19-1-8', '40-1-8'), field='articles', no=NO, source='auto'):
    return FinalField(no, who, field, list(value) if isinstance(value, tuple) else value, source, SHARED)


# ---------------------------------------------------------------- selecting the cells

def test_mixed_cells_takes_only_auto_articles_with_both_laws():
    final = [cell('가나 주식회사'), cell('다라 주식회사', ('40-1-8',)), cell('마바 주식회사', ('19-1-1', '19-1-8')),
             cell('사아 주식회사', ('19-1-3', '19-1-8', '40-1-3', '40-1-8')),
             cell('가나 주식회사', '2021-01-01', field='start'), cell('자차', source='human')]
    assert [(c.respondent, c.value) for c in mixed_cells(final)] == [
        ('가나 주식회사', ['19-1-8', '40-1-8']), ('사아 주식회사', ['19-1-3', '19-1-8', '40-1-3', '40-1-8'])]


# ---------------------------------------------------------------- what the readers see

def test_source_parts_hold_law_notes_and_law_tables_but_not_the_order():
    parts = source_parts(DEC)
    blob = '\n'.join(parts.values())
    assert squash(NOTE) in squash(blob)                     # footnote in the basic facts
    assert squash(ROW) in squash(blob)                      # <별지 2> row with the respondent's law
    assert squash(BOTH) in squash(blob) and squash(SHARED) in squash(blob)
    assert '종료된 시점에 시행되고 있던 법령' in blob
    assert ALIAS in blob                                     # short-name definition
    assert '다시 하여서는 아니 된다' not in blob               # 주문
    assert '관련 법 규정' not in blob and '합의하여서는 아니 된다' not in blob   # <별지 1> statute text
    assert '시장 규모는 매년 늘었다' not in blob               # facts with no law or period wording


def test_prompts_are_blind_to_the_current_value():
    a = [cell(w) for w in WHO]
    b = [cell(w, ('19-1-8',)) for w in WHO]
    for verifier in (False, True):
        pa, pb = build_prompt(DEC, a, verifier=verifier), build_prompt(DEC, b, verifier=verifier)
        assert pa == pb
        assert all(f'r{k}: {w}' in pa for k, w in enumerate(WHO, 1))
    assert build_prompt(DEC, a) != build_prompt(DEC, a, verifier=True)
    assert '명령' in build_prompt(DEC, a, verifier=True)     # the verifier is told not to use tools


# ---------------------------------------------------------------- answers

def test_parse_readings_normalizes_and_keeps_the_first_answer():
    raw = '\n'.join(['```json',
                     json.dumps({'id': 'r1', 'articles': ['40-1-8', '19-1-8'], 'quotes': ['q가', 'q나'], 'why': '까닭'}),
                     json.dumps({'id': 'r2', 'articles': '구법 제19조 제1항 제8호', 'quotes': 'q다'}, ensure_ascii=False),
                     json.dumps({'id': 'r3', 'articles': None, 'quotes': [], 'why': '모름'}, ensure_ascii=False),
                     json.dumps({'id': 'r1', 'articles': ['40-1-1'], 'quotes': ['x']}),
                     json.dumps({'id': 'r9', 'articles': ['40-1-1'], 'quotes': ['x']}),
                     '```'])
    got = parse_readings(raw, 3)
    assert got['r1'] == Reading(['19-1-8', '40-1-8'], ['q가', 'q나'], '까닭')
    assert got['r2'].articles == ['19-1-8'] and got['r2'].quotes == ['q다']
    assert got['r3'].articles is None and set(got) == {'r1', 'r2', 'r3'}


SQ = squash(TEXT)


def test_agreement_rule():
    note, row = Reading(['19-1-8'], [NOTE], ''), Reading(['19-1-8'], ['가나, 다라에 대하여는 구「독점규제'], '')
    assert agreed(note, row, SQ) == (['19-1-8'], 'agree')
    assert agreed(Reading(['40-1-8', '19-1-8'], [BOTH], ''), Reading(['19-1-8', '40-1-8'], [BOTH], ''), SQ)[0] == \
        ['19-1-8', '40-1-8']                                                       # order free
    assert agreed(note, Reading(['19-1-8', '40-1-8'], [BOTH], ''), SQ) == (None, 'disagree')
    assert agreed(note, Reading(None, [], '모름'), SQ) == (None, 'verifier_null')
    assert agreed(None, note, SQ) == (None, 'llm_null')
    assert agreed(Reading(None, [], ''), Reading(None, [], '모름'), SQ) == (None, 'both_null')
    assert agreed(note, Reading(['19-1-8'], ['원문에 없는 문장입니다'], ''), SQ) == (None, 'quote_not_in_source')
    assert agreed(note, Reading(['19-1-8'], ['가나'], ''), SQ) == (None, 'quote_not_in_source')      # too short
    assert agreed(note, Reading(['19-1-8'], [], ''), SQ) == (None, 'quote_not_in_source')            # no quote
    assert agreed(note, Reading(['19-1-8'], [NOTE, '없는 문장입니다'], ''), SQ) == (None, 'quote_not_in_source')


def test_decide_replace_keep_unknown():
    ok = Reading(['19-1-8'], [NOTE], '')
    c = decide(cell('가나 주식회사'), ok, Reading(['19-1-8'], [NOTE[:30]], ''), SQ)
    assert (c.action, c.new_value, c.quote) == ('replace', ['19-1-8'], NOTE[:30])     # the verifier's quote
    both = Reading(['19-1-8', '40-1-8'], [BOTH], '')
    c = decide(cell('사아 주식회사'), both, both, SQ)
    assert (c.action, c.new_value, c.old_value) == ('keep', ['19-1-8', '40-1-8'], ['19-1-8', '40-1-8'])
    c = decide(cell('다라 주식회사'), ok, both, SQ)
    assert (c.action, c.new_value, c.reason) == ('unknown', None, 'disagree')
    assert c.llm_value == ['19-1-8'] and c.verifier_value == ['19-1-8', '40-1-8'] and c.verifier_quotes == [BOTH]
    q = articles_fix.overflow_item(c)
    assert q.key == c.key and sorted(map(tuple, q.candidates)) == [('19-1-8',), ('19-1-8', '40-1-8')]
    assert set(q.quotes) == {NOTE, BOTH}


# ---------------------------------------------------------------- end to end (no network, no codex)

def llm_answer(prompt):
    assert 'r4: 사아 주식회사' in prompt
    rows = [{'id': 'r1', 'articles': ['19-1-8'], 'quotes': [NOTE], 'why': '각주'},
            {'id': 'r2', 'articles': ['19-1-8'], 'quotes': [NOTE], 'why': '각주'},
            {'id': 'r3', 'articles': ['40-1-8'], 'quotes': [ROW], 'why': '별지'},
            {'id': 'r4', 'articles': ['19-1-8', '40-1-8'], 'quotes': [BOTH], 'why': '두 법'}]
    return '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows)


VERIFIER = '\n'.join(json.dumps(r, ensure_ascii=False) for r in [
    {'id': 'r1', 'articles': ['19-1-8'], 'quotes': ['가나, 다라에 대하여는 구「독점규제 및 공정거래에 관한 법률」'], 'why': '각주'},
    {'id': 'r2', 'articles': None, 'quotes': [], 'why': '정할 수 없음'},
    {'id': 'r3', 'articles': ['40-1-8'], 'quotes': [ROW], 'why': '별지 2'},
    {'id': 'r4', 'articles': ['40-1-8', '19-1-8'], 'quotes': [BOTH], 'why': '본문'}])


class FakeCodex:
    """Stands in for subprocess.run inside verify_codex: answers on -o and writes a clean log."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def __call__(self, args, stdin=None, stdout=None, stderr=None, env=None, timeout=None, **kw):
        workdir = Path(args[args.index('-C') + 1])
        prompt = stdin.read()
        self.calls.append({'args': args, 'prompt': prompt, 'files': sorted(workdir.iterdir())})
        Path(args[args.index('-o') + 1]).write_text(self.answer, encoding='utf-8')
        stdout.write(f'OpenAI Codex\n--------\nuser\n{prompt}\ncodex\n{self.answer}\ntokens used\n9\n')

        class Done:
            returncode = 0
        return Done()


@pytest.fixture
def offline(monkeypatch, tmp_path):
    calls = []

    def fake_claude(prompt, model='sonnet'):
        calls.append(model)
        return llm_answer(prompt)
    monkeypatch.setattr(gold_llm, 'run_claude', fake_claude)
    fake = FakeCodex(VERIFIER)
    monkeypatch.setattr(verify_codex.subprocess, 'run', fake)
    monkeypatch.setattr(verify_codex, 'CACHE_DIR', tmp_path / 'cache' / 'codex')
    monkeypatch.setattr(gold_llm, 'CACHE_DIR', tmp_path / 'cache' / 'claude')
    return calls, fake


def test_end_to_end_writes_corrections_and_overflow(offline, tmp_path):
    llm_calls, codex = offline
    gold = tmp_path / 'gold'
    gold.mkdir()
    final = [cell(w) for w in WHO] + [cell('가나 주식회사', '2021-03-15', field='start')]
    (gold / 'final_auto.jsonl').write_text(''.join(json.dumps(to_row(f), ensure_ascii=False) + '\n' for f in final),
                                           encoding='utf-8')
    overflow = tmp_path / 'review' / 'overflow.jsonl'
    overflow.parent.mkdir()
    old = {'key': '의결2099-998|갑|start', 'decision_no': '의결2099-998', 'respondent': '갑', 'field': 'start',
           'candidates': ['2016-01-01'], 'quotes': []}
    overflow.write_text(json.dumps(old, ensure_ascii=False) + '\n', encoding='utf-8')
    out = gold / 'corrections' / 'articles_mixed_v1.jsonl'
    for _ in range(2):                                           # a rerun gives the same files
        corrections, stats = run_fix(final, {NO: DEC}, out, overflow, tmp_path / 'work')
    assert llm_calls == ['opus', 'opus'] and len(codex.calls) == 1        # codex answer cached by prompt hash
    call = codex.calls[0]
    assert call['files'] == [] and call['args'][call['args'].index('-s') + 1] == 'read-only'
    assert '19-1-8' not in call['prompt'].split('# 의결서')[1]             # no candidate value in the case part
    assert {c.respondent: c.action for c in corrections} == {
        '가나 주식회사': 'replace', '다라 주식회사': 'unknown', '마바 주식회사': 'replace', '사아 주식회사': 'keep'}
    assert stats['actions'] == {'replace': 2, 'unknown': 1, 'keep': 1} and stats['cells'] == 4
    rows = [json.loads(l) for l in out.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 4 and {'key', 'old_value', 'new_value', 'llm_quotes', 'verifier_quotes'} <= set(rows[0])
    ov = [json.loads(l) for l in overflow.read_text(encoding='utf-8').splitlines()]
    assert [r['key'] for r in ov] == [old['key'], f'{NO}|다라 주식회사|articles']    # appended once, old row kept
    db, st = load_final(gold / 'final_auto.jsonl')
    by = {f.key: f.value for f in db}
    assert by[f'{NO}|가나 주식회사|articles'] == ['19-1-8'] and by[f'{NO}|마바 주식회사|articles'] == ['40-1-8']
    assert by[f'{NO}|사아 주식회사|articles'] == ['19-1-8', '40-1-8'] and f'{NO}|다라 주식회사|articles' not in by
    assert by[f'{NO}|가나 주식회사|start'] == '2021-03-15' and len(db) == 4


def test_targets_single_law_conflicting_with_date_or_named_law_table():
    from dataclasses import replace
    from kab.articles_fix import target_cells
    dec = replace(DEC, text=TEXT + "\n<표 12> 피심인별 적용법령\n피심인 시기 종기 적용법령\n"
                  "새빛산업안전\n본부 2015.2.1. 2019.12.29. 구법 제22조\n"
                  "다른회사 2015.2.1. 2022.8.30. 현행법")
    final = [cell('새빛산업안전본부 주식회사', ('40-1-1', '40-1-4')),
             cell('다른회사', ('40-1-1',)),
             cell('가나 주식회사', ('40-1-8',)), cell('다라 주식회사'),
             cell('가나 주식회사', '2019-12-29', field='end')]
    assert target_cells(final, {NO: dec}) == [final[0], final[2], final[3]]


def test_verifier_v2_shares_no_decision_hints_with_fixer():
    fixer = articles_fix.PROMPT_FILE.read_text()
    verifier = articles_fix.VERIFY_PROMPT_FILE.read_text()
    for hint in ('17799', '18661', '공통 문장', '시행되던 법', '2021. 12. 30.'):
        assert hint in fixer and hint not in verifier
    assert articles_fix.VERIFY_PROMPT_VERSION == 'articles_verify_v2'
    assert articles_fix.CORRECTIONS_PATH.name == 'articles_mixed_v2.jsonl'
