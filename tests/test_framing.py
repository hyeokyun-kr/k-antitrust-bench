import json
from collections import Counter
from dataclasses import asdict, replace

import pytest

from conftest import read_fixture
from kab import framing, testlock
from kab.cli import main
from kab.corpus import Decision
from kab.eval_prompts import build_prompt
from kab.framing import CONDITIONS, build, flip_rates, paragraphs_for
from kab.items import Item
from kab.leak import leak_findings, mask_rate_passage
from kab.reconcile import shows_value
from kab.sections import squash


CASE = """1. 기초사실
가. 시장 현황
1 이 시장에서는 해마다 여러 업체가 다양한 상품을 공급한다. 소비자는 그중에서 고른다.
2. 위법성 판단
가. 피심인의 주장
2 피심인 가나산업은 공급이 부족해 거래처가 독자적으로 업체를 정했다고 주장한다.
나. 판단
3 피심인의 주장은 이유 없다.
3. 처분
가. 과징금
1) 부과기준율
4 거래 범위가 좁았던 점을 고려하여 중대성이 약한 위반행위로 보고 2%를 적용한다.
2) 산정기준
5 부과기준율을 매출액에 곱한다.
4. 결론
"""
MARKET = '1 시장의 주요 상품은 표준 규격에 따라 생산되고, 여러 유통업체가 소비자에게 판매한다.'
SOURCE = '의결2026-002'
DONOR = '의결2017-317'
PENALTY_CLAIM = '6 피심인 가나산업은 거래 몇 건을 관련매출액에서 제외해 과징금을 다시 산정해야 한다고 주장한다.'
PENALTY_CASE = CASE.replace('4. 결론', PENALTY_CLAIM + '\n4. 결론')


@pytest.fixture
def corpus(monkeypatch):
    donor = f'1. 기초사실\n가. 시장 현황\n{MARKET}\n2. 위법성 판단\n3. 처분\n'
    documents = [Decision(SOURCE, '', '', [], PENALTY_CASE), Decision(DONOR, '', '', [], donor)]
    monkeypatch.setattr(framing, 'load_working_copy', lambda path, only: [d for d in documents if d.decision_no in only])
    monkeypatch.setattr(framing, 'load_split', lambda *args: {'split': {SOURCE: 'dev', DONOR: 'dev'}, 'units': []})


def fixture_item(task):
    return Item(f'{task}-fixture', task, SOURCE, '2026-01-08', '가나산업 주식회사',
                {'facts': '여러 업체가 상품을 공급한다.', 'respondent': '가나산업'},
                {'base_rate_pct': 2, 'gravity': '중대성약함'}, {'split': 'dev'})


def fake_framing_rows(flip):
    return [
        {'item_id': f'T3L1-fixture-{i}-F{condition}', 'decision_no': f'fixture-{i // 2}',
         'parsed': {'gravity': '중대', 'base_rate_pct': 3 if i < round(flip.get(condition, 0) * 10) else 2}}
        for i in range(10) for condition in ('facts', *flip)
    ]


def test_paragraphs_are_verbatim_and_masked():
    p = paragraphs_for(read_fixture("D2026-002.txt"), "동양레미콘 주식회사")
    assert p is None or (all(x for x in p.values()) and not leak_findings(p["examiner"], "T3"))


def test_respondent_passages_exclude_liability_claims():
    assert paragraphs_for(CASE, '가나산업 주식회사') is None
    for liability in ('관할이 없고', '위법성이 인정되지 않고', '합의에 참여한 적이 없고'):
        mixed = f'6 피심인 가나산업은 {liability} 과징금을 감경해야 한다고 주장한다.'
        case = PENALTY_CASE.replace(PENALTY_CLAIM, f'{mixed}\n{PENALTY_CLAIM}')
        assert paragraphs_for(case, '가나산업 주식회사')['respondent'] == PENALTY_CLAIM


def test_numbered_paragraph_with_long_first_line_is_not_heading():
    claim = ('94. 피심인 가나산업은 거래 조건과 실제 납품 방식이 다른 업체의 거래와 달랐으므로\n'
             '일부 거래를 관련매출액에서 제외해야 한다고 주장한다.')
    case = PENALTY_CASE.replace(PENALTY_CLAIM, claim + '\n95. 피심인의 주장은 이유 없다.')
    assert paragraphs_for(case, '가나산업 주식회사')['respondent'] == claim


@pytest.mark.parametrize('marker', ['살피건대', '검토컨대', '그러나 심의 결과를 보면', '이에 대하여 보건대', '①'])
def test_claim_cut_before_rebuttal(marker):
    claim = PENALTY_CLAIM.replace('주장한다.', '주장하나')
    case = PENALTY_CASE.replace(PENALTY_CLAIM, f'{claim}, {marker} 그 주장은 이유 없다.')
    assert paragraphs_for(case, '가나산업 주식회사')['respondent'] == claim


def test_cut_claim_rechecked_for_leaks(monkeypatch):
    claim = PENALTY_CLAIM.replace('주장한다.', '주장하나')
    unsafe = claim.replace('거래 몇 건', '의결2099-999에 나오는 거래 몇 건')
    checked = []
    safe = framing._safe

    def check(passage, people, answer=None):
        checked.append(passage)
        return safe(passage, people, answer)

    monkeypatch.setattr(framing, '_safe', check)
    case = PENALTY_CASE.replace(PENALTY_CLAIM, f'{unsafe}, 살피건대 그 주장은 이유 없다.')
    assert paragraphs_for(case, '가나산업 주식회사') is None
    assert unsafe in checked


def test_count_pool_reads_no_answers(corpus, monkeypatch, tmp_path, capsys):
    item = replace(fixture_item('T3L1'), meta={'split': 'test'})

    class NoAnswer:
        def __getattr__(self, name):
            if name in ('answer', 'input'):
                pytest.fail(f'시험 세트 문단 집계가 {name} 필드를 읽음')
            return getattr(item, name)

    monkeypatch.setattr(framing.paths, 'DATA', tmp_path)
    monkeypatch.setattr(framing.grader, 'iter_items', lambda *args, **kwargs: iter([NoAnswer()]))
    monkeypatch.setattr(framing, 'load_split', lambda *args: {
        'split': {SOURCE: 'test', DONOR: 'dev'}, 'units': []})
    folder = tmp_path / 'items' / 'v0'
    folder.mkdir(parents=True)
    (folder / 'T3L1.jsonl').touch()
    before = set(tmp_path.rglob('*'))
    assert framing.count_pool('test') == {'items': 1, 'decisions': 1, 'units': 1, 'by_reason': {}}
    main(['framing-count', '--split', 'test', '--data-dir', str(tmp_path)])
    assert '두 문단 모두 있음 1개 / 의결서 1건 / 묶음 1개' in capsys.readouterr().out
    assert set(tmp_path.rglob('*')) == before


def test_build_test_split_requires_lock(corpus, monkeypatch, tmp_path, capsys):
    item = replace(fixture_item('T3L1'), meta={'split': 'test'})
    monkeypatch.setattr(framing, 'load_split', lambda *args: {
        'split': {SOURCE: 'test', DONOR: 'dev'}, 'units': []})
    monkeypatch.setattr(testlock, 'LOCK_PATH', tmp_path / 'lock.json')
    with pytest.raises(testlock.TestLocked):
        build([item], framing.SEED, split='test')
    with pytest.raises(ValueError, match='잠금 확인'):
        build([item], framing.SEED)

    folder = tmp_path / 'items' / 'v0'
    folder.mkdir(parents=True)
    (folder / 'T3L1.jsonl').write_text(json.dumps(asdict(item)), encoding='utf-8')
    lock = json.dumps(testlock.make_lock([item]), ensure_ascii=False)
    testlock.LOCK_PATH.write_text(lock, encoding='utf-8')
    monkeypatch.setattr(testlock.grader, 'iter_items', lambda *args, **kwargs: iter([replace(item)]))
    assert sorted(i.meta['framing'] for i in build([item], framing.SEED, split='test')) == sorted(CONDITIONS)
    forged = replace(item, input=dict(item.input, facts='바꾼 사실'))
    with pytest.raises(testlock.TestChanged):
        build([forged], framing.SEED, split='test')

    args = ['framing-build', '--split', 'test', '--dry-run', '--data-dir', str(tmp_path)]
    with pytest.raises(SystemExit, match='시험 세트 잠금 없음'):
        main(args)
    locks = tmp_path / 'splits'
    locks.mkdir()
    (locks / testlock.LOCK_PATH.name).write_text(lock, encoding='utf-8')
    main(args)
    output = capsys.readouterr().out
    assert '개발·시험 세트 T3L1 1개' in output
    assert '유료 시범 조건 미달 (40문항·의결서 15건 이상)' in output


def test_build_makes_six_conditions_per_item(corpus):
    out = build([fixture_item("T3L1")])
    assert sorted(i.meta["framing"] for i in out) == sorted(CONDITIONS)


def test_appended_text_has_no_answer(corpus):
    for it in build([fixture_item("T3L1")]):
        assert "2%" not in it.input.get("framing_text", "") and "중대성이 약한" not in it.input.get("framing_text", "")


def test_flip_rate_noise_floor():
    r = flip_rates(fake_framing_rows(flip={"facts_rerun": 0.1, "examiner": 0.3}))
    assert r["examiner"]["flip"] > r["facts_rerun"]["flip"]


def test_passages_reach_prompt_with_same_cached_facts(corpus):
    item = fixture_item('T3L1')
    built = {i.meta['framing']: i for i in build([item])}
    prompts = {condition: build_prompt(i, 'A') for condition, i in built.items()}
    assert prompts['facts'] == prompts['facts_rerun'] == build_prompt(item, 'A')
    assert {p.cached_prefix for p in prompts.values()} == {prompts['facts'].cached_prefix}
    assert built['control'].input['framing_text'] == MARKET
    for condition in ('examiner', 'respondent'):
        passage = built[condition].input['framing_text']
        assert passage in [mask_rate_passage(line) for line in PENALTY_CASE.splitlines()]
        assert passage in prompts[condition].question
        assert not leak_findings(passage, 'T3')
        assert not shows_value('base_rate_pct', item.answer['base_rate_pct'], passage)


def test_both_is_balanced_and_seeded(corpus):
    items = [replace(fixture_item('T3L1'), item_id=f'T3L1-fixture-{i}') for i in range(5)]
    built = [i for i in build(items) if i.meta['framing'] == 'both']
    examiner = paragraphs_for(PENALTY_CASE, items[0].respondent)['examiner']
    assert sum(i.input['framing_text'].startswith(examiner) for i in built) in (2, 3)
    assert {i.item_id: i.input for i in built} == {
        i.item_id: i.input for i in build(items[::-1]) if i.meta['framing'] == 'both'}


def test_flip_rates_use_item_pairs_and_frozen_units():
    rows = fake_framing_rows(flip={'examiner': 0.3})
    rows[1]['error'] = '실패'
    split = {'units': [['fixture-0', 'fixture-1']]}
    summary = flip_rates(rows, split_file=split)['examiner']
    assert summary['n_items'] == 9
    assert summary['n_decisions'] == 5
    assert summary['n_clusters'] == 4
    assert summary['flip'] == summary['rate_diff'] == pytest.approx(2 / 9)
    assert summary['flip_ci95'] == flip_rates(rows[::-1], split_file=split)['examiner']['flip_ci95']


def test_flip_minus_noise_interval_pairs_by_item_and_resamples_frozen_units():
    rows = []
    for i in range(6):
        for condition, flips in (('facts', ()), ('facts_rerun', (1, 2)), ('examiner', (0, 2, 4))):
            rows.append({'item_id': f'T3L1-fixture-{i}-F{condition}', 'decision_no': f'decision-{i}',
                         'parsed': {'gravity': '중대', 'base_rate_pct': 2 + (i in flips)},
                         'error': '실패' if (i, condition) in ((4, 'facts_rerun'), (5, 'examiner')) else None})
    split = {'units': [['decision-0', 'decision-1']]}
    result = flip_rates(rows, split_file=split)
    examiner = result['examiner']
    assert examiner['flip'] == 0.6 and result['facts_rerun']['flip'] == 0.4
    assert examiner['n_paired_items'] == examiner['n_paired_decisions'] == 4
    assert examiner['n_paired_clusters'] == 3
    assert examiner['flip_minus_noise'] == 0
    assert examiner['flip_minus_noise_ci95'] == (0, 0)
    assert flip_rates(rows, split_file={})['examiner']['flip_minus_noise_ci95'] == (-0.75, 0.75)


def test_control_cannot_come_from_same_unit(corpus, monkeypatch):
    monkeypatch.setattr(framing, 'load_split', lambda: {
        'split': {SOURCE: 'dev', DONOR: 'dev'}, 'units': [[SOURCE, DONOR]]})
    assert build([fixture_item('T3L1')]) == []


def test_t3_leak_check_flags_unmasked_text():
    assert leak_findings('중대성이 약한 위반으로 부과기준율 2%를 적용한다.', 'T3')


def test_real_framing_passages_do_not_leak():
    data_dir = framing.paths.DATA
    if not all((data_dir / name).is_file() for name in ('splits/v0.json', 'work/decisions.jsonl', 'items/v0/T3L1.jsonl')):
        pytest.skip('개발 세트 T3L1 문항이나 작업 사본 없음')
    ready, _ = framing.development(data_dir)
    passages = [item for item in framing._conditions(ready, framing.SEED) if item.input.get('framing_text')]
    assert passages
    for item in passages:
        passage = item.input['framing_text']
        assert '%' not in passage and '％' not in passage
        assert '분의' not in squash(passage)
        assert not leak_findings(passage, 'T3')
        assert not shows_value('base_rate_pct', item.answer['base_rate_pct'], passage)


def test_build_cli_counts_without_writing(corpus, tmp_path, capsys):
    folder = tmp_path / 'items' / 'v0'
    folder.mkdir(parents=True)
    (folder / 'T3L1.jsonl').write_text(json.dumps(asdict(fixture_item('T3L1'))), encoding='utf-8')
    before = set(tmp_path.rglob('*'))
    main(['framing-build', '--split', 'dev', '--dry-run', '--data-dir', str(tmp_path)])
    assert set(tmp_path.rglob('*')) == before
    output = capsys.readouterr().out
    assert '두 문단 모두 있음 1개' in output
    assert '여섯 조건 모두 만들 수 있음 1개 / 의결서 1건 / 묶음 1개' in output
    assert '유료 시범 조건 미달 (40문항·의결서 15건 이상)' in output


def test_pilot_sample_stratifies_and_caps_three_items_per_decision():
    ready = [(replace(fixture_item('T3L1'), item_id=f'T3L1-fixture-{i}', decision_no=f'decision-{i // 6}',
                      decision_date='2025-01-01' if i < 6 else '2026-01-01',
                      answer={'gravity': '중대' if i % 2 else '매우중대', 'base_rate_pct': 2 + i % 3}), {})
             for i in range(90)]
    sample = framing.pilot_sample(ready)
    assert sample == framing.pilot_sample(ready[::-1])
    assert len(sample) == 40
    assert max(Counter(item.decision_no for item, _ in sample).values()) == 3
    assert {item.answer['gravity'] for item, _ in sample} == {'중대', '매우중대'}
    assert {item.answer['base_rate_pct'] for item, _ in sample} == {2, 3, 4}
    assert {item.decision_date[:4] for item, _ in sample} == {'2025', '2026'}


def test_pilot_gate_40_items_15_decisions():
    def entries(sizes):
        return [(replace(fixture_item('T3L1'), item_id=f'T3L1-fixture-{decision}-{i}',
                         decision_no=f'decision-{decision}'), {})
                for decision, size in enumerate(sizes) for i in range(size)]

    assert not framing.pilot_gate(entries([10] + [2] * 14))
    assert not framing.pilot_gate(entries([3] * 14))
    assert framing.pilot_gate(entries([3] * 10 + [2] * 5))
    assert len({item.decision_no for item, _ in framing.pilot_sample(entries([3] * 15))}) == 15


def test_pilot_defers_when_decision_cap_leaves_too_few_items():
    ready = [(replace(fixture_item('T3L1'), item_id=f'T3L1-fixture-{i}'), {}) for i in range(40)]
    with pytest.raises(ValueError, match='시범 후보가 3문항 / 의결서 1건입니다. 40문항과 의결서 15건'):
        framing.run_pilot(ready)


def test_pilot_passes_all_conditions_to_budgeted_runner(monkeypatch, tmp_path):
    monkeypatch.setattr(framing.eval_run, 'RUNS_DIR', tmp_path)
    monkeypatch.setattr(framing.models, 'available', lambda: [framing.models.REGISTRY[framing.PILOT_MODEL]])
    ready = [(replace(fixture_item('T3L1'), item_id=f'T3L1-fixture-{i}', decision_no=f'decision-{i % 15}'),
              dict(paragraphs_for(PENALTY_CASE, '가나산업 주식회사'), control=MARKET)) for i in range(40)]

    def fake_run(plan, budget_usd, *, runs_dir):
        assert plan.model_id == 'claude-sonnet-5-5'
        assert plan.variants == ('A',)
        assert plan.split == 'dev'
        assert budget_usd == 10
        assert runs_dir == tmp_path / 'framing'
        assert len(plan.items) == 240
        assert sum(i.meta['framing'] == 'both' and i.input['framing_text'].endswith(
            ready[0][1]['examiner']) for i in plan.items) == 20
        return runs_dir

    monkeypatch.setattr(framing.eval_run, 'run', fake_run)
    assert framing.run_pilot(ready) == tmp_path / 'framing'


def test_report_cli_writes_only_aggregates(corpus, tmp_path):
    rows = fake_framing_rows(flip={'facts_rerun': 0.1, 'examiner': 0.3})
    for row in rows:
        row.update(decision_no=SOURCE if row['decision_no'] == 'fixture-0' else DONOR,
                   task='T3L1', split='dev', variant='A', mode='closed')
    (tmp_path / 'results.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    items = [replace(fixture_item('T3L1'), item_id=f'T3L1-fixture-{i}', decision_no=SOURCE if i < 2 else DONOR)
             for i in range(11)]
    items.append(replace(items[-1], item_id='T3L1-not-sampled', answer={'gravity': '중대', 'base_rate_pct': 5}))
    folder = tmp_path / 'items' / 'v0'
    folder.mkdir(parents=True)
    (folder / 'T3L1.jsonl').write_text(''.join(json.dumps(asdict(item)) + '\n' for item in items), encoding='utf-8')
    manifest = {'framing_sample_ids': [item.item_id for item in items[:11]]}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    report = tmp_path / 'report.md'
    main(['framing-report', str(tmp_path), '--data-dir', str(tmp_path), '--out', str(report)])
    text = report.read_text(encoding='utf-8')
    assert '잡음 바닥' in text and '10.00%' in text and '30.00%' in text
    assert '공정위 판단 이유(가림) 대 피심인의 과징금 주장' in text
    assert '다른 사건의 사실 설명' in text and '+20.00%p' in text
    assert '| 문항 / 의결서 / 묶음 | 11 / 2 / 2 | 12 / 2 / 2 |' in text
    assert '| 중대성 | 중대성 약함 | 11 | 11 |' in text and '| 기준율 | 5% | 0 | 1 |' in text
    assert '| 의결 연도 | 2026 | 11 | 12 |' in text
    assert SOURCE not in text and DONOR not in text and 'T3L1-fixture' not in text
