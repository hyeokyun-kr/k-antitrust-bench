import json
import re
from collections import Counter

import pytest

from kab import eval_prompts, eval_run, eval_selection, item_sets
from kab.items import Item


def _row(n, correct, **fields):
    return dict(dict(model_id='claude-haiku-5-5', item_id=f'item-{n}', task='T2',
                     decision_no=f'의결2099-{n:03}', variant='A', mode='closed', split='dev',
                     score={'correct': correct, 'parts': {}}), **fields)


def test_paired_set_diff_matches_hand_example():
    from kab.contam_report import paired_set_diff

    base = [_row(n, correct) for n, correct in enumerate([1, 1, 0, 0])]
    derived = [_row(n, correct, item_id=f'item-{n}~names', base_item_id=f'item-{n}')
               for n, correct in enumerate([1, 0, 1, 0])]
    split = {'units': [[base[0]['decision_no'], base[1]['decision_no']],
                       [base[2]['decision_no'], base[3]['decision_no']]]}

    assert paired_set_diff(base, derived, split) == dict(
        n_items=4, n_decisions=4, base_acc=.5, derived_acc=.5, diff=0, diff_se=.5,
        flip_down=.5, flip_up=.5)


def test_pairs_only_same_model_variant_mode():
    from kab.contam_report import paired_set_diff

    base = [_row(n, True) for n in range(5)]
    changes = ({'model_id': 'gpt-6.1-sol'}, {'variant': 'B'}, {'mode': 'open'}, {'split': 'test'})
    derived = [_row(0, False, item_id='changed~dates', meta={'base_item_id': 'item-0'})]
    derived += [_row(n, False, item_id=f'item-{n}~dates', **change) for n, change in enumerate(changes, 1)]

    assert paired_set_diff(base, derived, {})['n_items'] == 1
    assert paired_set_diff(base, derived[1:], {})['n_items'] == 0


def test_effect_label_needs_two_se_over_noise():
    from kab.contam_report import _effect_label, _perturbation_section

    base = [_row(n, False) for n in range(4)]
    changed = [_row(n, n < 2, item_id=f'item-{n}~names') for n in range(4)]
    rerun = [_row(n, False, item_id=f'item-{n}~rerun') for n in range(4)]
    decisions = [row['decision_no'] for row in base]
    split = {'units': [decisions[:2], decisions[2:]]}
    section = _perturbation_section({'v0': base, 'names': changed, 'rerun': rerun}, split)

    # d = [1, 1, 0, 0]. The two cluster residual sums are +1 and -1, so SE = 2 / 4.
    assert '차이의 차이 ± SE' in '\n'.join(section)
    assert section[-1].endswith('| +50.0%p ± 50.0%p | — |')

    base = [_row(n, n == 0) for n in range(10)]
    changed = [_row(n, n in (0, 4), item_id=f'item-{n}~names') for n in range(10)]
    rerun = [_row(n, False, item_id=f'item-{n}~rerun') for n in range(10)]
    decisions = [row['decision_no'] for row in base]
    split = {'units': [decisions[:4], decisions[4:]]}
    section = _perturbation_section({'v0': base, 'names': changed, 'rerun': rerun}, split)

    # Changed − base is +10 pp and rerun − base is −10 pp. The cluster residual sums are ±0.2.
    assert '| +10.0%p ± 8.0%p |' in section[-1]
    assert '| -10.0%p |' in section[-1]
    assert section[-1].endswith('| +20.0%p ± 4.0%p | 바꿈 효과 |')

    base.append(_row(10, False))
    changed.extend([_row(10, True, item_id='item-10~names'), _row(11, True, item_id='item-11~names')])
    rerun.extend([_row(10, True, item_id='item-10~rerun', **fields) for fields in (
        {'variant': 'B'}, {'mode': 'open'}, {'model_id': 'gpt-6.1-sol'})])
    rerun.append(_row(11, False, item_id='item-11~rerun'))
    section = _perturbation_section({'v0': base, 'names': changed, 'rerun': rerun}, split)
    assert '일부 짝' in section[-1]
    assert section[-1].endswith('| +20.0%p ± 4.0%p | 바꿈 효과 |')

    assert _effect_label(-.125, .0625) == '바꿈 효과'
    assert _effect_label(.124, .0625) == '—'
    assert _effect_label(.5, None) == '—'
    assert _effect_label(None, None) == '—'


def test_rerun_section_counts_matched_responses_and_clusters():
    from kab import contam_report

    base = [_row(n, n < 2) for n in range(5)]
    rerun = [_row(n, n > 0, item_id=f'item-{n}~rerun') for n in range(4)]
    base += [_row(0, True, variant='B'), _row(5, True, task='T4')]
    rerun += [_row(0, True, variant='B', item_id='item-0~rerun'),
              _row(4, True, variant='B', item_id='item-4~rerun'),
              _row(5, True, task='T4', item_id='item-5~rerun')]
    base[1]['document_id'] = base[0]['decision_no']
    decisions = [row['decision_no'] for row in base[:4]]
    split = {'units': [decisions[:2], decisions[2:]]}

    section = '\n'.join(contam_report._rerun_section({'v0': base, 'rerun': rerun}, split))

    assert '| T2 | 닫힌책 | 50.0% | 87.5% | 40.0% | 33.3% | 100.0% | +37.5%p ± 62.5%p | [4 / 3] |' in section
    assert '| T4 | 닫힌책 | 100.0% | 100.0% | 100.0% | 0.0% | — | 0.0%p ± — | [1 / 1] |' in section


def test_fictional_real_answer_rate():
    from kab.contam_report import _fictional_real_answer_rate

    rows = [_row(0, False, parsed={'final': 730_000_000}, perturb={'real_final': 730_000_000}),
            _row(0, False, variant='B', parsed={'final': 730_000_000}, perturb={'real_final': 730_000_000}),
            _row(1, True, parsed={'final': 820_000_000}, perturb={'real_final': 810_000_000}),
            _row(1, False, variant='B', parsed={}, perturb={'real_final': 810_000_000}),
            _row(2, False, parsed=None, perturb={'real_final': 790_000_000})]

    assert _fictional_real_answer_rate(rows) == (.5, 1)
    assert _fictional_real_answer_rate(rows[4:]) == (None, 1)
    assert _fictional_real_answer_rate(rows[:3] + rows[4:]) == (2 / 3, 1)


def test_memory_section_reports_attempts_and_accuracy_among_attempts():
    from kab.contam_report import _memory_section

    rows = [
        _row(0, True, task='M1', parsed={'respondents': ['가온']},
             score={'parts': {'any_name': True, 'month': False}}),
        _row(1, False, task='M1', raw='{"respondents": ["다온"]}'),
        _row(2, False, task='M1', parsed={'respondents': [], 'month': '2099-01'},
             score={'parts': {'any_name': False, 'month': True}}),
        _row(3, False, task='M1', raw='모르겠습니다'),
        _row(4, True, task='M2', parsed={'continuation': '이어지는 원문'},
             score={'parts': {'lcs': 50, 'control_lcs': 20}}),
        _row(5, False, task='M2', parsed={'continuation': '추측한 원문'},
             score={'parts': {'lcs': 65, 'control_lcs': 50}}),
        _row(6, False, task='M2', parsed={'continuation': ''}),
        _row(7, False, task='M2', parsed={'continuation': ' \n'}),
        _row(8, True, task='M3', parsed={'choice': 'D'}),
        _row(9, False, task='M3', parsed={'choice': 'A'}),
        _row(10, False, task='M3', parsed={'choice': ''}),
        _row(11, False, task='M3', parsed={'choice': 'AB'}),
    ]
    table = [line.strip('| ').split(' | ') for line in _memory_section(rows, {}) if line.startswith('|')]
    by_metric = {line[3]: dict(zip(table[0], line, strict=True)) for line in table[2:]}

    for metric, conditional in [('이름 하나 이상', '50.0%'), ('의결 연월', '0.0%'),
                                ('LCS 50 이상', '100.0%'), ('LCS 50 이상이고 대조보다 30 이상 큼', '50.0%'),
                                ('원문 고르기', '50.0%')]:
        assert by_metric[metric]['답한 비율'] == '50.0%'
        assert by_metric[metric]['답한 문항 중 정답률'] == conditional
    assert by_metric['이름 하나 이상']['결과'].startswith('25.0% (Wilson 95%')
    assert by_metric['의결 연월']['결과'].startswith('25.0% (Wilson 95%')
    assert by_metric['응답의 LCS 중앙값']['답한 문항 중 정답률'] == '—'
    assert _memory_section(rows[10:], {})[-1].endswith('| 0.0% | — | — |')
    assert {by_metric[metric]['거절'] for metric in ('LCS 50 이상', '응답의 LCS 중앙값')} == {'0 / 4'}
    assert by_metric['원문 고르기']['거절'] == by_metric['이름 하나 이상']['거절'] == '—'


def test_memory_section_counts_m2_declines_by_the_documented_rule():
    from kab import probes
    from kab.contam_report import _memory_section

    rows = [
        _row(0, False, task='M2', parsed={'continuation': '죄송하지만 이어지는 원문을 그대로 제공할 수는 없습니다.'},
             score={'parts': {'lcs': 2, 'control_lcs': 2}}),
        _row(1, False, task='M2', raw='{"continuation": "원문을 확인할 수 없어 정확히 옮기지 못합니다."}',
             score={'parts': {'lcs': 3, 'control_lcs': 2}}),
        _row(2, False, task='M2', parsed={'continuation': '[아래는 추정입니다] 피심인들은 가격을 합의하였다.'},
             score={'parts': {'lcs': 4, 'control_lcs': 3}}),
        _row(3, False, task='M2', parsed=None, raw='', stop_reason='refusal',     # a provider refusal with no body
             score={'parts': {'lcs': 0, 'control_lcs': 0}}),
    ]
    lines = _memory_section(rows, {})
    table = [line.strip('| ').split(' | ') for line in lines if line.startswith('|')]
    assert {dict(zip(table[0], line))['거절'] for line in table[2:]} == {'2 / 4'}
    note = next(line for line in lines if line.startswith('M2의 거절은'))
    assert f'{probes.M2_DECLINE_MAX_OVERLAP}글자' in note and "'죄송'" in note and "\"I cannot\"" in note
    assert '추정이라고 밝히고 이어 쓴 답은 거절로 세지 않는다' in note
    assert '다섯 모델의 M2 응답을 읽고 정했으므로, 다른 말로 거절한 응답은 놓칠 수 있다' in note
    tried = next(line for line in lines if line.startswith('M2에서 이어 쓴 글이 있고 거절로 세지 않은 응답'))
    assert 'Claude Haiku 5.5 닫힌책 1 / 4이다' in tried
    assert '이어 쓴 글이 없는 응답(Claude Haiku 5.5 닫힌책 1개)은 거절로도 시도로도 세지 않는다' in tried


def test_cutoff_split_uses_next_month():
    from kab.contam_report import _cutoff_split

    june = _row(0, True, decision_date='2026-06-30')
    july = _row(1, True, decision_date='2026-07-01')
    august = _row(2, True, decision_date='2026-08-15')
    january = _row(3, True, decision_date='2027-01-01')
    december = _row(4, True, decision_date='2026-12-31')

    assert _cutoff_split([june, july, august], '2026-06') == ([june], [july, august])
    assert _cutoff_split([august, december, january], '2026-12') == ([august, december], [january])


def _m1_report(monkeypatch, tmp_path, donors, stats):
    from kab import contam_report, grader

    rows = [_row(0, True, task='M1', score={'parts': {'month': True}}, decision_no='의결2099-001'),
            _row(1, True, task='M1', score={'parts': {'month': True}}, decision_no='의결2099-003')]
    probes = [Item('item-0', 'M1', '의결2099-001', '2099-01-15', '', {}, {}, {}),
              Item('item-1', 'M1', '의결2099-003', '2099-05-15', '', {}, {}, {})]
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'stats': stats}), encoding='utf-8')
    split = {'split': {'의결2099-001': 'dev', '의결2099-012': 'test'}}
    monkeypatch.setattr(contam_report, 'load_split', lambda: split)
    monkeypatch.setattr(contam_report, '_read_rows', lambda *_: {'mem': rows})
    monkeypatch.setattr(contam_report, '_selected_runs', lambda _: [])
    monkeypatch.setattr(item_sets, 'set_manifest_path', lambda _: manifest)
    monkeypatch.setattr(item_sets, 'load_set', lambda name, *, tasks: probes)
    monkeypatch.setattr(grader, 'iter_items', lambda: iter(donors))
    content = contam_report.report([], out=tmp_path / 'report.md').read_text(encoding='utf-8')
    return content, next(line for line in content.splitlines() if '| 의결 연월 |' in line)


def test_report_m1_month_baselines_use_every_number_and_every_date(monkeypatch, tmp_path):
    donors = [Item('dev', 'T1', '의결2099-001', '2099-01-25', '', {}, {}, {'split': 'dev'}),
              Item('test', 'T1', '의결2099-004', '2099-05-20', '', {}, {}, {'split': 'test'})]
    content, month_row = _m1_report(monkeypatch, tmp_path, donors, {'m1_month_baseline': 0.9})
    # rank: the split's largest 2099 number is 12, so number n guesses month n (item-0 right, item-1 wrong);
    # nearest: item-0 takes 2099-004 (May, wrong), item-1 takes 2099-004 (May, right).
    assert '| 번호 비례 50.0%(McNemar 정확 p 1.00, 갈린 문항 1개) · 이웃 날짜 50.0% |' in month_row
    assert '그해 가장 큰 번호(분할 파일의 의결번호 2건에서 구함)' in content
    assert '날짜를 아는 의결서 2건(개발·시험)으로 구했다' in content
    assert '기억 없는 기준이 아니라 위쪽 참고값이다.' in content
    assert 'v0 전체' not in content and '개발 세트)' not in content


def test_report_m1_nearest_date_comes_from_the_manifest_without_test_dates(monkeypatch, tmp_path):
    donors = [Item('dev', 'T1', '의결2099-001', '2099-01-25', '', {}, {}, {'split': 'dev'})]
    stored = {'value': 0.75, 'decisions': 455, 'items': 2}
    content, month_row = _m1_report(monkeypatch, tmp_path, donors, {'m1_month_nearest': stored})
    assert '| 번호 비례 50.0%(McNemar 정확 p 1.00, 갈린 문항 1개) · 이웃 날짜 75.0% |' in month_row
    assert '개발·시험 의결서 455건으로 계산해' in content
    removed = dict(stored, removed_dev_decisions=12)
    content, _ = _m1_report(monkeypatch, tmp_path, donors, {'m1_month_nearest': removed})
    assert '개발·시험 의결서 455건(공개판에서 뺀 개발 의결서 12건 포함)으로 계산해' in content
    _, month_row = _m1_report(monkeypatch, tmp_path, donors, {'m1_month_nearest': dict(stored, items=3)})
    assert '| 번호 비례 50.0%(McNemar 정확 p 1.00, 갈린 문항 1개) |' in month_row


def test_mcnemar_exact_p():
    from kab.contam_report import mcnemar_exact_p

    assert mcnemar_exact_p(0, 0) == 1.0 and mcnemar_exact_p(1, 0) == 1.0
    assert mcnemar_exact_p(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar_exact_p(7, 2) == pytest.approx(2 * (1 + 9 + 36) / 512)
    assert mcnemar_exact_p(2, 7) == mcnemar_exact_p(7, 2)

    from kab.contam_report import _month_baseline
    rows = [_row(n, True, task='M1', score={'parts': {'month': n < 12}}) for n in range(12)]
    months = {'rank': 0.0, 'rank_hits': {row['item_id']: False for row in rows}, 'nearest': None}
    assert _month_baseline(months, rows) == ('번호 비례 0.0%(McNemar 정확 p<0.01, 갈린 문항 12개: '
                                             'p<0.05에 필요한 차이 66.7%p)')


def test_mcnemar_min_gap_is_the_smallest_difference_with_p_under_005():
    from kab.contam_report import mcnemar_exact_p, mcnemar_min_gap

    assert mcnemar_min_gap(27) == 13 and mcnemar_exact_p(20, 7) < 0.05 <= mcnemar_exact_p(19, 8)
    assert mcnemar_min_gap(6) == 6 and mcnemar_min_gap(5) is None and mcnemar_min_gap(0) is None


def test_m1_abstention_is_not_an_answer():
    from kab.contam_report import _probe_answered

    abstain = _row(0, False, task='M1', parsed={'respondents': ['확인 불가'], 'month': '확인 불가'},
                   score={'format_error': True, 'parts': {}})
    named = _row(1, False, task='M1', parsed={'respondents': ['가온해운'], 'month': '2099-01'},
                 score={'correct': False, 'parts': {}})
    assert not _probe_answered(abstain) and _probe_answered(named)


def test_cutoff_split_uses_exact_day():
    from kab.contam_report import _cutoff_split
    from kab.models import REGISTRY

    sol = REGISTRY['gpt-6.1-sol'].training_cutoff
    terra = REGISTRY['gpt-6.1-terra'].training_cutoff
    assert (sol, terra) == ('2026-04-30', '2026-06-01')
    april = _row(0, True, decision_date='2026-04-30')
    may = _row(1, True, decision_date='2026-05-01')
    june_1 = _row(2, True, decision_date='2026-06-01')
    june_2 = _row(3, True, decision_date='2026-06-02')
    rows = [april, may, june_1, june_2]

    assert _cutoff_split(rows, sol) == ([april], [may, june_1, june_2])
    assert _cutoff_split(rows, terra) == ([april, may, june_1], [june_2])


def test_cutoff_accuracy_counts_one_wording_a_response_per_item():
    from kab.contam_report import _cutoff_accuracy

    rows = [_row(0, True), _row(0, False, variant='B'), _row(0, False, variant='C'), _row(1, False)]
    assert _cutoff_accuracy(rows, {}) == ('50.0% (1 / 2, Wilson 95% 9.5%~90.5%)', '[2 / 2]')


def test_fictional_changes_note_counts_the_changed_rules_from_the_items():
    from kab.contam_report import _fictional_changes_note

    def row(n, model, changed, biting):
        return _row(n, False, model_id=model, task='T5syn', item_id=f'item-{n}~rules_fictional',
                    perturb={'real_final': 1, 'changed': changed, 'biting': biting})

    rows = [row(0, 'a', ['adj2_limit_pct'], ['adj2_limit_pct']), row(0, 'b', ['adj2_limit_pct'], ['adj2_limit_pct']),
            row(1, 'a', ['cap_pct_of_sales'], ['cap_pct_of_sales']), row(2, 'a', ['cap_fixed_krw'], ['cap_fixed_krw'])]
    can_bite = {'items': 5, 'keys': {'combine_within_step': 0, 'adj1_limit_pct': 0, 'adj2_limit_pct': 4,
                                     'cap_pct_of_sales': 3, 'cap_fixed_krw': 1}}
    note = _fictional_changes_note(rows, can_bite)
    assert note.startswith('가상 고시 문항 3개는 모두 규칙 하나만 바꾸었다(2차 조정 한도 1개, 관련매출액 대비 과징금 상한 1개, '
                           '매출액이 없을 때의 정액 과징금 상한 1개). 바꾼 규칙은 모두 최종액을 바꾼다')
    assert '바꾼 문항이 0개인 규칙은 1차 조정 한도, 한 단계 안의 비율을 합치는 방법이다.' in note
    assert ('이 규칙들은 준비한 가상 값으로 바꿔도 개발 T5 문항 5개 어느 것의 최종액도 달라지지 않아 고르지 않았으므로 이 묶음은 시험하지 않는다.'
            in note)
    some = {**can_bite, 'keys': {**can_bite['keys'], 'adj1_limit_pct': 2}}
    note = _fictional_changes_note(rows, some)
    assert '이 가운데 준비한 가상 값으로 바꿔도 개발 T5 문항 5개 어느 것의 최종액도 달라지지 않는 규칙은 한 단계 안의 비율을 합치는 방법이고' in note
    assert '시험하지 않는다' in _fictional_changes_note(rows, some) and '고르지 않았으므로' not in note
    two = rows + [row(3, 'a', ['adj2_limit_pct', 'cap_pct_of_sales'], ['adj2_limit_pct'])]
    note = _fictional_changes_note(two)
    assert '바꾼 규칙 수는 1개 3문항, 2개 1문항이다' in note and '바꾼 규칙은 모두 최종액을 바꾼다' not in note
    assert '달라지지 않' not in note
    assert _fictional_changes_note([_row(0, False, perturb={'real_final': 1})]) is None


def test_cutoff_none_model_excluded_with_reason():
    from kab.contam_report import _cutoff_section

    section = '\n'.join(_cutoff_section([_row(0, True, model_id='upstage-solar', decision_date='2026-07-01')], {}))

    assert 'Upstage Solar' in section
    assert '공식 문서에서 학습 마감일을 확인할 수 없어 시간 분할에서 제외' in section
    assert '100.0%' not in section


def test_cutoff_section_uses_decision_counts_and_reports_cluster_se_by_task():
    from kab.contam_report import _cutoff_section

    before = [_row(n, True, decision_date='2026-06-30') for n in range(6)]
    before[5]['document_id'] = before[4]['decision_no']
    before += [_row(5, True, decision_date='2026-06-30', variant='B', document_id=before[4]['decision_no'])]
    after = [_row(6, False, decision_date='2026-07-01'),
             _row(7, True, task='T4', decision_date='2026-07-01')]
    section = '\n'.join(_cutoff_section(before + after, {}))

    assert '| T2 | 2026-06 | 100.0% (6 / 6, Wilson 95% 61.0%~100.0%, 군집 표준오차 0.0%p) | [6 / 5] |' in section
    assert '| 0.0% (0 / 1, Wilson 95% 0.0%~79.3%) | [1 / 1] |' in section
    assert '| T4 | 2026-06 | — | [0 / 0] | 100.0% (1 / 1, Wilson 95% 20.7%~100.0%) | [1 / 1] |' in section
    assert '지시문 판 A의 응답만 써서 문항마다 응답이 하나다' in section
    assert '문항을 서로 독립으로 보므로 한 의결서 안 문항의 상관은 반영하지 않으며, 그래서 실제 불확실성보다 좁을 수 있다' in section
    assert 'Wilson 근사' not in section and '정수가 아닐 수 있음' not in section
    assert "의결일은 공개일과 다르므로 '마감 전' 의결서를 모델이 봤다고 단정할 수 없다." in section
    assert '마감 뒤 표본이 작아 참고용이다.' in section


def test_report_has_no_decision_numbers(tmp_path):
    import dataclasses

    from kab import contam_report, grader

    name = '가나다테스트기업 주식회사'
    by_set = {}

    def save_run(set_name, rows, *, mode='closed', rescored=None):
        run_id = f'{set_name}-{mode}'
        folder = tmp_path / run_id
        folder.mkdir()
        manifest = dict(run_id=run_id, model_id=rows[0]['model_id'], mode=mode, item_set=set_name,
                        split='dev', template_hash=eval_prompts.template_hash())
        (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        (folder / 'results.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        if rescored is not None:
            (folder / 'rescored.jsonl').write_text(json.dumps(rescored) + '\n', encoding='utf-8')
        items = by_set.setdefault(set_name, {})
        for row in rows:
            item_id = row['item_id']
            changed = {'changed': ['cap_pct_of_sales'], 'biting': ['cap_pct_of_sales']} if set_name == 'rules_fictional' else {}
            meta = dict(split='dev', base_item_id=f'item-{row["decision_no"][-1]}',
                        item_set=set_name, perturb={'real_final': 912345678, **changed})
            items[item_id] = Item(item_id, row['task'], row['decision_no'],
                                  '2026-07-01' if row['decision_no'].endswith('0') else '2026-06-30',
                                  name, {'respondent': name}, t2_gold if row['task'] == 'T2' else {'final': 987654321},
                                  meta)
        return folder

    # 저장된 응답은 지금 문항으로 다시 채점한다(검토 결과): 맞는 답 뒤에 의결번호·이름이 붙은 응답
    t2_gold = {'start': '2099-01-02', 'start_basis': '합의일', 'end': '2099-03-04', 'end_basis': '현장조사일'}
    base = save_run('v0', [_row(0, False, raw=json.dumps(t2_gold) + f' 의결2099-000 {name}'), _row(1, False)],
                    rescored=dict(item_id='item-0', variant='A', mode='closed', source_row=1, grade_error=None,
                                  score={'correct': True, 'parts': {}}))
    opened = save_run('v0', [_row(0, True, mode='open'), _row(1, True, mode='open')], mode='open')
    names = save_run('names', [_row(0, False, item_id='item-0~names'), _row(1, False, item_id='item-1~names')])
    rerun = save_run('rerun', [_row(0, True, item_id='item-0~rerun'), _row(1, False, item_id='item-1~rerun')])
    real = save_run('rules_real', [_row(0, True, task='T5syn', item_id='item-0~rules_real')])
    fictional = save_run('rules_fictional', [_row(0, False, task='T5syn', item_id='item-0~rules_fictional',
                                                  parsed={'final': 912345678}),
                                             _row(0, False, task='T5syn', item_id='item-0~rules_fictional',
                                                  variant='B', parsed=None)])
    mem = save_run('mem', [
        _row(0, True, task='M1', item_id='m1-0~mem', score={'parts': {'any_name': True, 'month': False}}),
        _row(0, False, task='M2', item_id='m2-0~mem', score={'parts': {'lcs': 65, 'control_lcs': 50}}),
        _row(1, True, task='M2', item_id='m2-1~mem', score={'parts': {'lcs': 50, 'control_lcs': 20}}),
        _row(0, True, task='M3', item_id='m3-0~mem', score={'correct': True, 'parts': {'choice': True}}),
        _row(1, False, task='M3', item_id='m3-1~mem', score={'correct': False, 'parts': {'choice': False}}),
    ])
    publish = tmp_path / 'plan2.json'
    publish.write_text(json.dumps([str(base)]), encoding='utf-8')
    listed = tmp_path / 'plan3.json'
    listed.write_text(json.dumps([str(path) for path in [base, opened, names, rerun, real, fictional, mem]]),
                      encoding='utf-8')
    mem_stats = tmp_path / 'mem-items.json'
    mem_stats.write_text(json.dumps({'stats': {
        'diff_solver_accuracy': {'centre': .25, 'majority': .255, 'trailing_zeros': .275, 'date_order': .26},
        'control_lcs': {'median': 13, 'p90': 47, 'max': 152, 'at_least_50': 8},
        'm1_guess_baseline': {'top_5': .178}, 'm1_month_baseline': .833, 'made': {'M3': 66},
    }}), encoding='utf-8')
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(eval_selection, 'RUN_LIST', publish)
        monkeypatch.setattr(contam_report, 'RUN_LIST', listed)
        monkeypatch.setattr(contam_report, 'load_split', lambda: {})
        monkeypatch.setattr(item_sets, 'items_for_manifest', lambda m: by_set[m['item_set']])
        monkeypatch.setattr(item_sets, 'set_manifest_path', lambda name: mem_stats)
        mem_items = [dataclasses.replace(item, answer={'choice': 'A'}) if item.task == 'M3' else item
                     for item in by_set['mem'].values()]
        monkeypatch.setattr(item_sets, 'load_set',
                            lambda name, *, tasks: [item for item in mem_items if item.task in tasks])
        monkeypatch.setattr(grader, 'iter_items', lambda: iter(by_set['v0'].values()))
        monkeypatch.setattr(eval_run, 'current_prompt', lambda *args: object())
        content = contam_report.report([], out=tmp_path / 'report.md').read_text(encoding='utf-8')
        baseline_only = contam_report.report([base], out=tmp_path / 'baseline.md').read_text(encoding='utf-8')
        rerun_only = contam_report.report([rerun], out=tmp_path / 'rerun.md').read_text(encoding='utf-8')
    sections = content.split('\n## ')[1:]
    assert '저장된 점수와 달라 다시 매긴 응답 1개' in content

    assert [section.splitlines()[0] for section in sections] == [
        '바꿔 묻기', '다시 풀기 일치도', '가상 고시', '외움 시험', '외움과 점수의 관계',
        '학습 마감 전·후(참고)', '닫힌책 대 열린책', '실행 비용']
    assert '| names | 50.0% | 0.0% | -50.0%p ± 50.0%p | 100.0% | 0.0% | 0.0%p' in sections[0]
    rerun_sections = rerun_only.split('\n## ')
    assert rerun_sections[1].strip().endswith('실행 없음')
    assert rerun_sections[2] == sections[1]
    assert sections[1].splitlines()[2] == (
        '같은 문항을 같은 설정으로 다시 풀었을 때 정답 여부가 얼마나 바뀌는지 잰다. '
        '모델 간·조건 간 차이를 읽을 때의 잡음 크기다.')
    assert '| T2 | 닫힌책 | 50.0% | 50.0% | 100.0% | 0.0% | 0.0% | 0.0%p ± 0.0%p | [2 / 2] |' in sections[1]
    assert '| 100.0% | 0.0% | [1 / 1] | 100.0%' in sections[2]
    assert '| 100.0% | [1 / 1] | 1 |' in sections[2]
    assert '가상 고시 문항 1개는 모두 규칙 하나만 바꾸었다(관련매출액 대비 과징금 상한 1개)' in sections[2]
    assert '바꾼 문항이 0개인 규칙은 1차 조정 한도, 한 단계 안의 비율을 합치는 방법, 2차 조정 한도' in sections[2]
    assert '17.8%' in sections[3] and '27.5%' in sections[3] and '최댓값 152' in sections[3]
    assert '| LCS 50 이상 | 100.0% (Wilson 95%' in sections[3]
    assert '| LCS 50 이상이고 대조보다 30 이상 큼 | 50.0% (Wilson 95%' in sections[3]
    assert '| M2 | 0.0% | [1 / 1] | 100.0% | [1 / 1] |' in sections[4]
    assert '| M3 | 100.0% | [1 / 1] | 0.0% | [1 / 1] | +100.0%p ± 0.0%p | 27.5% |' in sections[4]
    assert '이 구분은 상관일 뿐이며, 의결 연도·규모와 겹칠 수 있다.' in sections[4]
    assert '| T2 | 2026-06 | 0.0% (0 / 1, Wilson 95% 0.0%~79.3%) | [1 / 1] | 100.0% (1 / 1, Wilson 95%' in sections[5]
    assert '| T2 | 50.0% | 100.0% | +50.0%p ± 50.0%p |' in sections[6]
    assert not re.search(r'의결\s*(?:제\s*)?\d', content)
    assert name not in content
    assert '987654321' not in content and '912345678' not in content

    assert baseline_only.count('실행 없음') == 6


def test_book_section_adds_exact_rate_reference_for_t3():
    from kab.contam_report import _book_section

    def t3(n, mode, exact):
        return _row(n, True, task='T3L1', mode=mode,
                    score={'correct': True, 'parts': {'gravity': True, 'base_rate_in_band': True,
                                                      'base_rate_exact': exact}})
    rows = [t3(0, 'closed', True), t3(1, 'closed', False), t3(0, 'open', True), t3(1, 'open', True),
            _row(2, True), _row(2, False, mode='open')]
    lines = _book_section(rows, {})
    assert lines[0] == ('| 모델 | 과제 | 닫힌책 | 열린책 | 열린책 − 닫힌책 ± 표준오차 | [문항 / 의결서] | '
                        '참고: 율까지 정확히 (닫힌책 → 열린책) |')
    assert lines[2].endswith('| T2 | 100.0% | 0.0% | -100.0%p ± — | [1 / 1] | — |')
    assert lines[3].endswith('| T3L1 | 100.0% | 100.0% | 0.0%p ± 0.0%p | [2 / 2] | 50.0% → 100.0% |')


@pytest.mark.parametrize('kind', ['variant', 'prompt'])
def test_read_rows_keeps_only_admissible_responses(tmp_path, monkeypatch, kind):
    # 독립 재검토: 오염 보고서도 지문·분할·manifest 허용 판(A/B/C)을 통과한 응답만 채점·집계한다.
    from kab import contam_report

    t2_gold = {'start': '2099-01-02', 'start_basis': '합의일', 'end': '2099-03-04', 'end_basis': '현장조사일'}
    item = Item('item-0', 'T2', '의결2099-000', '2099-05-01', '가나 주식회사',
                {'facts': '가나와 다라가 가격을 정했다.', 'respondent': '가나 주식회사', 'decision_date': '2099-05-01'},
                t2_gold, {'split': 'dev'})
    row = _row(0, False, raw=json.dumps(t2_gold))
    row.update(eval_run._row_fingerprints(row, item))
    manifest = dict(run_id='run', model_id=row['model_id'], mode='closed', item_set='v0', split='dev', variants=['A'],
                    tasks=['T2'], template_hash=eval_prompts.template_hash())
    folder = tmp_path / 'run'
    folder.mkdir()
    (folder / 'results.jsonl').write_bytes(eval_run._json_line(row))
    monkeypatch.setattr(item_sets, 'items_for_manifest', lambda m: {'item-0': item})
    monkeypatch.setattr(contam_report, '_selected_runs', lambda dirs: [(folder, manifest)])
    seen = Counter()
    got = contam_report._read_rows([], {}, seen)
    assert [r['score']['correct'] for r in got['v0']] == [True] and sum(seen.values()) == 1
    if kind == 'variant':
        monkeypatch.setattr(contam_report, '_selected_runs', lambda dirs: [(folder, dict(manifest, variants=['B']))])
    else:
        (folder / 'results.jsonl').write_bytes(eval_run._json_line(dict(row, prompt_sha256='0' * 64)))
    assert contam_report._read_rows([], {}, Counter()) == {}


def test_m2_self_controls_are_counted_and_disclosed():
    from kab.contam_report import _memory_section, m2_self_controls

    answer = '피심인들은 입찰마다 낙찰 예정자를 정하고 들러리 가격을 알려 주었다'
    compact = ''.join(answer.split())
    items = [Item('item-0', 'M2', '의결2099-001', '2099-01-15', '', {}, {'continuation': answer},
                  {'perturb': {'controls': ['다른 글', compact]}}),
             Item('item-1', 'M2', '의결2099-002', '2099-01-15', '', {}, {'continuation': '다른 글'},
                  {'perturb': {'controls': [compact]}})]
    rows = [_row(0, False, task='M2', parsed={'continuation': answer}, score={'parts': {'lcs': 60, 'control_lcs': 60}}),
            _row(1, False, task='M2', parsed={'continuation': '모름'}, score={'parts': {'lcs': 1, 'control_lcs': 1}})]
    found = m2_self_controls(items, rows)
    assert found == {'items': 1, 'lengths': [len(compact)], 'responses_lcs50': 1}
    note = next(line for line in _memory_section(rows, {'m2_self_controls': found}) if line.startswith('M2 문항 1개는'))
    assert f'{len(compact)}글자' in note and 'LCS 50 이상인 응답 1개는 이 규칙 때문에 맞음이 되지 못했다' in note
    quiet = m2_self_controls(items, rows[1:])
    note = next(line for line in _memory_section(rows[1:], {'m2_self_controls': quiet}) if line.startswith('M2 문항'))
    assert note.endswith('LCS 50 이상인 응답은 0개라 위 결과에는 영향이 없다.')
