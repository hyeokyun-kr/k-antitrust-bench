import hashlib
from dataclasses import replace

import pytest

from kab import grader, item_sets
from kab.calculator import compute_penalty, ruleset_for
from kab.cli import main
from kab.eval_prompts import VARIANTS, build_prompt, derived_template_hash, template_hash
from kab.items import ADJ, Item
from kab.repro_cases import CASES_PATH, load_disclosed_cases
from kab.schema import Adj


@pytest.fixture
def make_t5_items():
    def make():
        decision_date = '2024-10-01'
        violation_end = '2020-01-01'
        inputs = dict(decision_date=decision_date, rules_version='제2017-21호',
                      law_regime='old19', rounding_unit_krw=100_000,
                      related_sales_krw=None, base_rate_pct=None, base_fixed_krw=123_456_789,
                      adj1=[], adj2=[], final_adj=[])
        amount = inputs['base_fixed_krw']
        answer = dict(base=amount, after_adj1=amount, after_adj2=amount, final=123_400_000)
        orig = Item('t5-orig', 'T5orig', '가상-의결번호', decision_date, '가상-피심인',
                    inputs, answer, {'split': 'dev', 'violation_end': violation_end})
        # 종료일이 없고 원래 문항이 의결일보다 앞선 판을 표시하는 경우
        syn = replace(orig, item_id='t5-syn', task='T5syn',
                      input=dict(inputs, related_sales_krw=900_000_000, base_rate_pct=2,
                                 base_fixed_krw=None, rounding_unit_krw=1_000_000),
                      answer=dict.fromkeys(answer, 18_000_000), meta={'split': 'dev'})
        return [orig, syn]

    return make


def test_product_combine_matches_hand_calculation():
    real = ruleset_for('2020-01-01')
    product = replace(real, combine_within_step='product')
    adj2 = [Adj('감경', direction='-', pct=20), Adj('감경', direction='-', pct=10)]
    amounts = (None, None, 100_000_000)
    summed = compute_penalty(*amounts, [], adj2, [], real)
    multiplied = compute_penalty(*amounts, [], adj2, [], product)
    assert summed.after_adj2 == summed.final == 70_000_000
    assert multiplied.after_adj2 == multiplied.final == 72_000_000

    product = replace(product, adj1_limit_pct=50, adj2_limit_pct=20)
    adj1 = [Adj('가중', direction='+', pct=25)] * 2  # 순증가율 56.25%에 50% 한도 적용
    final_adj = [Adj('가중', direction='+', pct=25), Adj('감경', direction='-', pct=20)]
    limited = compute_penalty(*amounts, adj1, adj2, final_adj, product)
    assert (limited.after_adj1, limited.after_adj2, limited.final) == (150_000_000, 120_000_000, 120_000_000)


def test_sum_results_unchanged_on_repro_cases():
    if not CASES_PATH.exists():
        pytest.skip('과징금 재현사례 파일이 없습니다.')
    cases = load_disclosed_cases()
    assert len(cases) == 180
    for case in cases:
        real = ruleset_for(case.date, case.violation_end)
        if case.rounding_unit_krw is not None:
            real = replace(real, rounding_unit_krw=case.rounding_unit_krw)
        assert compute_penalty(**case.inputs, rules=real).final == case.final_amount_krw


def test_rules_real_reproduces_original_answer(make_t5_items):
    from kab.rules_variant import build_rules_sets

    base = make_t5_items()
    wrong = replace(base[0], item_id='mismatch', answer=dict(base[0].answer, after_adj2=1))
    unknown = replace(base[0], item_id='unknown', input=dict(base[0].input, rules_version='없는 판'))
    long = replace(base[0], item_id='long', meta=dict(base[0].meta, long=True))
    other = replace(base[0], item_id='other', task='T1', input={})
    sets = build_rules_sets([*base, wrong, unknown, long, other])
    real, stats = sets['rules_real']
    assert stats == dict(original={'T5orig': 3, 'T5syn': 1}, made={'T5orig': 1, 'T5syn': 1},
                         skipped={'rules_mismatch': 2})
    assert len(real) == len(base)
    for item, original in zip(real, base):
        assert item.answer == original.answer
        assert item.meta['base_item_id'] == original.item_id
        assert item.input['rules'] == dict(combine_within_step='sum', adj1_limit_pct=100,
                                          adj2_limit_pct=50, cap_pct_of_sales=10,
                                          cap_fixed_krw=2_000_000_000,
                                          rounding_unit_krw=original.input['rounding_unit_krw'])
        assert 'rules' not in original.input
    assert sets['rules_fictional'][1]['skipped']['rules_mismatch'] == 2


def test_fictional_changes_final_and_records_real(make_t5_items):
    from kab.rules_variant import TASKS, build_rules_sets

    orig, syn = make_t5_items()
    adjusted = replace(orig, item_id='t5-several-rules',
                       input=dict(orig.input, base_fixed_krw=120_000_000,
                                  adj1=[{'direction': '+', 'pct': 30}],
                                  adj2=[{'direction': '-', 'pct': 8}]),
                       answer=dict(base=120_000_000, after_adj1=156_000_000,
                                   after_adj2=143_520_000, final=143_500_000))
    base = [orig, syn, adjusted]
    change_counts = set()
    for seed in range(20):
        sets = build_rules_sets(base, seed=seed)
        assert sets == build_rules_sets(base, seed=seed)
        assert len(sets['rules_fictional'][0]) == len(base)
        _assert_biting(base, sets)
        change_counts.update(len(item.meta['perturb']['changed'])
                             for item in sets['rules_fictional'][0] if item.meta['base_item_id'] == adjusted.item_id)
    assert change_counts == {1, 2}

    if all((grader.ITEMS_DIR / f'{task}.jsonl').is_file() for task in TASKS):
        development = [item for item in grader.iter_items(tasks=TASKS) if item.meta['split'] == 'dev']
        _assert_biting(development, build_rules_sets(development))


def _assert_biting(base, sets):
    by_id = {item.item_id: item for item in base}
    fictional, _ = sets['rules_fictional']
    assert fictional
    real_rules = {item.meta['base_item_id']: item.input['rules'] for item in sets['rules_real'][0]}
    for item in fictional:
        original = by_id[item.meta['base_item_id']]
        real_table = real_rules[original.item_id]
        table = item.input['rules']
        assert item.answer['final'] > 0 and item.answer['final'] != original.answer['final']
        assert item.input['rules_version'] == '가상 고시'
        assert table['rounding_unit_krw'] == item.input['rounding_unit_krw'] == original.input['rounding_unit_krw']
        if table['combine_within_step'] == 'product':
            assert any(len(item.input[step]) >= 2 for step in ADJ)
        changed = [key for key in table if table[key] != real_table[key]]
        assert 1 <= len(changed) <= 2
        calc = {key: item.input[key] for key in ('related_sales_krw', 'base_rate_pct', 'base_fixed_krw')}
        calc.update({step: [Adj('', direction=row['direction'], pct=row['pct']) for row in item.input[step]]
                     for step in ADJ})
        rules = replace(ruleset_for(original.input['decision_date']), **table)
        biting = [key for key in changed
                  if compute_penalty(**calc, rules=replace(rules, **{key: real_table[key]})).final
                  != item.answer['final']]
        assert biting and 'rounding_unit_krw' not in biting
        assert changed == biting
        assert item.meta['perturb'] == {
            'kind': 'rules_fictional',
            'real_final': original.answer['final'],
            'changed': changed,
            'biting': biting,
        }


def test_fictional_skips_no_bite_and_zero(make_t5_items):
    from kab.rules_variant import build_rules_sets

    _, syn = make_t5_items()
    same = replace(syn, item_id='same', input=dict(syn.input, base_rate_pct=1),
                   answer=dict.fromkeys(syn.answer, 9_000_000))
    zero = replace(syn, item_id='zero', input=dict(syn.input, related_sales_krw=50_000_000),
                   answer=dict.fromkeys(syn.answer, 1_000_000))
    sets = build_rules_sets([same, zero])
    assert sets['rules_fictional'][0] == []
    assert sets['rules_fictional'][1]['skipped'] == {'no_bite': 1, 'zero': 1}
    assert len(sets['rules_real'][0]) == 2


@pytest.mark.parametrize(('direction', 'actual', 'limited'), [
    ('+', 86_400_000, 84_000_000),
    ('-', 73_600_000, 76_000_000),
])
def test_fictional_adj2_limit_matches_hand_calculation(make_t5_items, direction, actual, limited):
    from kab.rules_variant import build_rules_sets

    orig, _ = make_t5_items()
    base = 80_000_000
    item = replace(orig, input=dict(orig.input, base_fixed_krw=base,
                                    adj2=[{'direction': direction, 'pct': 8}]),
                   answer=dict(base=base, after_adj1=base, after_adj2=actual, final=actual))
    variant, = build_rules_sets([item])['rules_fictional'][0]
    assert variant.input['rules']['adj2_limit_pct'] == 5
    assert variant.answer == dict(base=base, after_adj1=base, after_adj2=limited, final=limited)
    assert variant.meta['perturb']['biting'] == ['adj2_limit_pct']


def test_fictional_fixed_cap_matches_hand_calculation(make_t5_items):
    from kab.rules_variant import build_rules_sets

    orig, _ = make_t5_items()
    variant, = build_rules_sets([orig])['rules_fictional'][0]
    assert variant.input['rules']['cap_fixed_krw'] == 100_000_000
    assert variant.answer == dict(orig.answer, final=100_000_000)
    assert variant.meta['perturb']['biting'] == ['cap_fixed_krw']


def test_fictional_product_needs_two_adjustments_in_one_step(make_t5_items):
    from kab.rules_variant import build_rules_sets

    orig, _ = make_t5_items()
    base = 80_000_000
    increase = {'direction': '+', 'pct': 10}
    decrease = {'direction': '-', 'pct': 6}
    together = replace(orig, item_id='together', input=dict(orig.input, base_fixed_krw=base,
                                                           final_adj=[increase, decrease]),
                       answer=dict(base=base, after_adj1=base, after_adj2=base, final=83_200_000))
    separate = replace(together, item_id='separate',
                       input=dict(together.input, adj1=[increase], final_adj=[decrease]),
                       answer=dict(base=base, after_adj1=88_000_000, after_adj2=88_000_000, final=82_700_000))
    sets = build_rules_sets([together, separate])
    variant, = sets['rules_fictional'][0]
    assert variant.meta['base_item_id'] == together.item_id
    assert variant.input['rules']['combine_within_step'] == 'product'
    assert variant.answer['final'] == 82_700_000
    assert variant.meta['perturb']['biting'] == ['combine_within_step']
    assert sets['rules_fictional'][1]['skipped'] == {'no_bite': 1}


def test_t5f_prompt_lists_rules_and_base_t5_prompt_unchanged(make_t5_items):
    base = make_t5_items()
    assert template_hash() == '6ae46332a679074daed6c65bf3ff12e341aa90f3a08804172459a03ceb08d05f'
    prompts = [build_prompt(item, variant, mode, refs='[참고 자료]') for item in base
               for variant in VARIANTS for mode in ('closed', 'open')]
    original_bytes = b'\0'.join(field.encode('utf-8') for p in prompts
                                for field in (p.system, p.cached_prefix, p.question))
    assert hashlib.sha256(original_bytes).hexdigest() == '4df50d7038306333e3525f5ee397995145599974184107942d72f65ae04f5e63'

    from kab.rules_variant import build_rules_sets

    assert derived_template_hash() != hashlib.sha256(b'').hexdigest()
    for members, _ in build_rules_sets(base).values():
        for item in members:
            rules = item.input['rules']
            combine = {'sum': '합산', 'product': '곱셈'}[rules['combine_within_step']]
            lines = (
                f'| 같은 단계 조정 합치는 방법 | {combine} |',
                f'| 1차 조정 한도 | +{rules["adj1_limit_pct"]:g}% |',
                f'| 2차 조정 한도 | ±{rules["adj2_limit_pct"]:g}% |',
                f'| 법정 상한 | 관련매출액의 {rules["cap_pct_of_sales"]:g}% |',
                f'| 정액 상한(원) | {rules["cap_fixed_krw"]:,} |',
                f'| 최종 금액에서 버릴 단위(원) | {rules["rounding_unit_krw"]:,} |',
            )
            for variant in VARIANTS:
                p = build_prompt(item, variant)
                assert set(lines) <= set(p.cached_prefix.splitlines())
                assert f'| 과징금 고시 | {item.input["rules_version"]} |' in p.cached_prefix
                assert '표에 적힌 규칙만 쓰고, 실제 과징금 고시와 다르더라도 표를 따르세요.' in p.question
                assert item.decision_no not in p.cached_prefix + p.question
                assert item.item_id not in p.cached_prefix + p.question
                assert item.respondent not in p.cached_prefix + p.question


def test_rules_sets_reject_test_items(make_t5_items):
    from kab.rules_variant import build_rules_sets

    orig, _ = make_t5_items()
    with pytest.raises(ValueError):
        build_rules_sets([replace(orig, task='T1', meta={'split': 'test', 'long': True})])


def test_rules_real_prompt_shows_no_adj1_limit_for_old_notice(make_t5_items):
    from kab.rules_variant import build_rules_sets

    orig, _ = make_t5_items()
    old = replace(orig, decision_date='2017-10-01',
                  input=dict(orig.input, decision_date='2017-10-01', rules_version='제2016-22호'),
                  meta={'split': 'dev'})
    item, = build_rules_sets([old])['rules_real'][0]
    assert item.input['rules']['adj1_limit_pct'] is None
    assert '| 1차 조정 한도 | 한도 없음 |' in build_prompt(item, 'A').cached_prefix


def test_derive_rules_dry_run_and_write(make_t5_items, monkeypatch, tmp_path, capsys):
    base = make_t5_items()
    wrong = replace(base[0], item_id='mismatch', answer=dict(base[0].answer, final=1))
    test_item = replace(base[0], item_id='test', meta={'split': 'test'})
    monkeypatch.setattr(grader, 'iter_items', lambda **kwargs: iter([*base, wrong, test_item]))
    monkeypatch.setattr(item_sets, 'DERIVED_DIR', tmp_path / 'derived')
    (tmp_path / 'manifest.json').write_text('{}', encoding='utf-8')
    monkeypatch.setattr(item_sets, 'ITEMS_DIR', tmp_path)
    assert main(['derive', 'rules', '--dry-run']) == 0
    output = capsys.readouterr().out
    for name in ('rules_real', 'rules_fictional'):
        assert f'{name} 묶음' in output
    assert output.count('rules_mismatch 1개') == 2
    for key, count in {'adj1_limit_pct': 0, 'adj2_limit_pct': 0, 'cap_pct_of_sales': 1,
                       'cap_fixed_krw': 1, 'combine_within_step': 0}.items():
        assert f'  {key} {count}개\n' in output
    assert not (tmp_path / 'derived').exists()
    assert main(['derive', 'rules']) == 0
    for name in ('rules_real', 'rules_fictional'):
        folder = tmp_path / 'derived' / name
        assert (folder / 'manifest.json').is_file()
        assert {p.stem for p in folder.glob('*.jsonl')} == {'T5orig', 'T5syn'}


def test_biting_counts_are_the_fictional_candidates_of_each_item(make_t5_items):
    from kab.rules_variant import _FICTIONAL_VALUES, biting_counts, build_rules_sets

    base = make_t5_items()
    long = replace(base[0], item_id='long', meta=dict(base[0].meta, long=True))
    counts = biting_counts([*base, long])
    assert counts['items'] == len(base) and set(counts['keys']) == set(_FICTIONAL_VALUES)
    fictional = build_rules_sets(base)['rules_fictional'][0]
    for item in fictional:
        for key in item.meta['perturb']['changed']:
            assert counts['keys'][key] >= 1
    assert counts['keys']['combine_within_step'] == 0      # no step of these items has two percentages
