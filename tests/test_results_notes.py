import json
from dataclasses import asdict

import pytest

from kab import grader, results_notes as rn
from kab.items import Item

HAIKU, SONNET, OPUS, SOL, TERRA = rn.MODELS


def make_item(item_id, task, decision, answer, *, date='2018-05-02', meta=None):
    return Item(item_id, task, decision, date, 'X', {'decision_date': date}, answer, meta or {})


def make_row(item, model, mode, raw, *, variant='A', document=None):
    return dict(model_id=model, item_id=item.item_id, base_item_id=item.item_id, task=item.task, mode=mode,
                variant=variant, decision_no=item.decision_no, document_id=document or item.decision_no,
                decision_date=item.decision_date, raw=raw, parsed=grader.parse_answer(raw, item.task),
                score=asdict(grader.score(item, raw)), error=None, grade_error=None, stop_reason='end_turn',
                split='dev')


def articles(*values):
    return json.dumps({'articles': list(values)}, ensure_ascii=False)


@pytest.fixture
def tiny():
    """A tiny synthetic run: a few saved responses for each cell the notes read."""
    t1_old = make_item('T1-2018-901-r01', 'T1', '의결2018-901', {'articles': ['19-1-8']})
    t1_new = make_item('T1-2023-902-r01', 'T1', '의결2023-902', {'articles': ['40-1-8']}, date='2023-03-02')
    band = {'low': 3.0, 'high': 7.0, 'high_inclusive': False, 'version': '제2017-21호'}
    t3 = {task: make_item(f'{task}-2018-901-r01', task, '의결2018-901', {'gravity': '중대', 'base_rate_pct': 5.0},
                          meta={'rate_band': band}) for task in rn.T3}
    adj = {'code': '조사협력', 'direction': '-', 'pct': 10.0}
    t4 = make_item('T4-2018-901-r01', 'T4', '의결2018-901', {'adj1': [adj], 'adj2': [], 'final_adj': []})
    items = {item.item_id: item for item in (t1_old, t1_new, *t3.values(), t4)}
    v0 = [
        make_row(t1_old, HAIKU, 'closed', articles('19-1-8', '22')),       # strict: format error; new: right
        make_row(t1_new, HAIKU, 'closed', articles('40-1-7')),             # wrong under both, 제8호 missing
        make_row(t1_old, SONNET, 'closed', articles('19-1-8')),
        make_row(t1_old, SONNET, 'open', articles('19-1-8', '22')),
        make_row(t1_new, SONNET, 'closed', articles('40-1-8')),
        make_row(t1_new, SONNET, 'open', articles('40-1-8', '43')),
        make_row(t4, TERRA, 'closed', json.dumps({'adj1': [adj], 'adj2': [], 'final_adj': []}, ensure_ascii=False)),
        make_row(t4, TERRA, 'open', json.dumps({'adj1': [dict(adj, pct=None)], 'adj2': [], 'final_adj': []},
                                               ensure_ascii=False)),
    ]
    for task, item in t3.items():
        v0.append(make_row(item, HAIKU, 'closed', '{"gravity": "매우중대", "base_rate_pct": 20}'))
        v0.append(make_row(item, HAIKU, 'open', '{"gravity": "중대", "base_rate_pct": 5}'))
        for model in (OPUS, SOL):
            v0.append(make_row(item, model, 'closed', '{"gravity": "중대", "base_rate_pct": 5}'))
            v0.append(make_row(item, model, 'open', '{"gravity": "매우중대", "base_rate_pct": 10}'))
    rerun = [dict(make_row(t3['T3L1'], OPUS, 'closed', '{"gravity": "중대", "base_rate_pct": 5}'))]
    mem = []
    for decision, correct in (('의결2018-901', True), ('의결2023-902', False)):
        mem.append(dict(model_id=SOL, item_id=f'M3-{decision}', task='M3', mode='closed', variant='A',
                        decision_no=decision, document_id=decision, raw='{"choice": "A"}', parsed={'choice': 'A'},
                        score={'correct': correct, 'parts': {}, 'parse_fail': False, 'format_error': False},
                        error=None, grade_error=None, stop_reason='end_turn', split='dev'))
    v0.append(make_row(t1_new, SOL, 'closed', articles('40-1-8')))
    v0.append(make_row(t1_old, SOL, 'closed', articles('19-1-1')))
    return dict(sets={'v0': v0, 'rerun': rerun, 'mem': mem}, items=items, split_file={}, closings=None,
                m3_items=[])


def test_compute_strict_and_new_t1_on_a_tiny_run(tiny):
    values = rn.compute(tiny)
    assert values['h1_n'] == '2'
    assert values['h1_strict_correct'] == '0개(0.0%)' and values['h1_strict_fe'] == '1개(50.0%)'
    assert values['h1_new_correct'].startswith('1개(50.0%, Wilson 95% ') and values['h1_new_fe'] == '0개(0.0%)'
    assert values['h1_strict_bad'] == "'22' 1번" and values['h1_no8'] == '1' and values['h1_has7'] == '1'
    assert values['t1_up'] == '3' and values['t1_down'] == '0'               # Haiku closed, both Sonnet open
    assert values['pair_sonnet_strict'].startswith('2 | 100.0% → 0.0% | ')
    assert values['pair_sonnet_new'].startswith('2 | 100.0% → 100.0% | ')
    assert values['t_lost'] == '맞다가 틀린 1개 모두 사유와 방향은 맞고 비율만 null이다.'
    assert values['m_docs'] == '2' and values['m_correct'] == '1'
    assert values['o_rerun'].startswith('1짝에서 ')


def test_render_and_check_round_trip(tiny, tmp_path, capsys):
    values = rn.compute(tiny)
    assert set(rn.fields()) - set(values) == rn.TEXT_FIELDS      # no decision texts in this tree
    filled = dict(values, closing_apply='81건 모두가', closing_old_both='3', closing_leniency='0')
    doc = tmp_path / 'notes.md'
    doc.write_text(rn.render(filled), encoding='utf-8')
    assert rn.main(check_only=True, doc=doc, data=tiny) == 0
    assert '원문이 없어 확인하지 않은 칸' in capsys.readouterr().out
    changed = rn.render(dict(filled, h1_n='3'))
    doc.write_text(changed, encoding='utf-8')
    assert rn.main(check_only=True, doc=doc, data=tiny) == 1
    problems, _ = rn.check(changed, values)
    assert any(line.startswith('h1_n:') for line in problems)
    problems, _ = rn.check(changed.replace('## 2. 열린책', '## 2. 닫힌책'), values)
    assert problems
    with pytest.raises(ValueError):
        rn.render(values)                                        # --write needs the decision texts


def test_statistics_helpers():
    assert rn.mcnemar_p(7, 1) == pytest.approx(0.0703125)
    assert rn.mcnemar_p(0, 0) == 1.0
    assert rn.hypergeom_upper(15, 20, 37, 75) == pytest.approx(0.0070, abs=5e-4)
    scores = [('a', 'a', 1.0), ('b', 'b', 0.0), ('c', 'c', 0.0), ('d', 'd', 1.0)]
    labels = {'a': True, 'b': True, 'c': False, 'd': False}
    first = rn.permutation_p(scores, labels, 0.0, seed=1, shuffles=50)
    assert first == rn.permutation_p(scores, labels, 0.0, seed=1, shuffles=50) == 1.0


def test_closing_articles_reads_the_last_application_sentence():
    text = ('… 법 제19조 제1항 제8호에 위반되므로 시정조치에 대하여는 법 제21조, 과징금 부과에 대하여는 '
            '법 제22조의 규정을 각각 적용하여 주문과 같이 의결한다.')
    assert rn.closing_articles(text) == {'21', '22'}                  # from '위반되므로' on
    assert rn.closing_articles('주문 없음') == set()


def test_order_changes_tell_swaps_ties_and_splits_apart():
    before = {'a': 0.5, 'b': 0.3, 'c': 0.3, 'd': 0.2, 'e': 0.1}
    after = {'a': 0.2, 'b': 0.3, 'c': 0.4, 'd': 0.2, 'e': 0.05}
    changes = rn.order_changes(('a', 'b', 'c', 'd', 'e'), before, after)
    assert ('바뀜', 'a', 'b') in changes and ('바뀜', 'a', 'c') in changes   # a ahead → behind
    assert ('갈림', 'b', 'c') in changes                                    # tied → apart
    assert ('같아짐', 'a', 'd') in changes                                  # apart → tied
    assert len(changes) == 4
    assert all(pair[1:] != ('d', 'e') for pair in changes)                   # same order kept
    assert rn.order_changes(('a', 'b'), {'a': 0.1, 'b': 0.2}, {'a': 0.3, 'b': 0.4}) == []


def test_glossary_conditional_notes(tiny):
    values = rn.compute(tiny)
    assert values['h1_24'] == ''                                  # no '24' among the counted values
    assert values['m3_chance'] == '25%'
    assert '섞기 p' in values['m_direction'] or values['m_direction'] == '맞힌 쪽의 점수가 더 낮지 않다.'


def test_m3_reading_calls_it_noise_only_inside_both_bounds():
    """'잡음 범위 안' only when |z| < 1.96 and the shuffle p ≥ 0.05; otherwise both numbers and the direction."""
    cause, direction = rn.m3_reading(-0.15, 0.1, 0.2)            # z −1.5, p 0.20
    assert '잡음 범위 안' in direction and 'z −1.5' in direction and '섞기 p 0.20으로' in direction and '잡음' in cause
    assert '섞기 p 0.12로' in rn.m3_reading(-0.15, 0.1, 0.12)[1]
    for diff, se, perm in ((-0.204, 0.097, 0.06), (-0.15, 0.1, 0.03)):   # z −2.1 / p 0.03
        cause, direction = rn.m3_reading(diff, se, perm)
        assert '잡음' not in cause + direction and '반대' in cause and '외움의 증거는 아니다' in direction
        assert f'z {diff / se:.1f}'.replace('-', rn.MINUS) in direction and f'섞기 p {perm:.2f}' in direction
    cause, direction = rn.m3_reading(0.05, 0.1, 0.5)
    assert direction == '맞힌 쪽의 점수가 더 낮지 않다.' and '외움' not in cause


def test_a_public_clone_without_the_private_lists_drops_nothing(tmp_path, monkeypatch):
    from kab import release
    monkeypatch.setattr(release, 'RELEASE_DATA', tmp_path / 'absent')
    assert rn.drop_list() == set()
    (tmp_path / 'partial').mkdir()
    (tmp_path / 'partial' / 'drop_manual.json').write_text('{"decisions": []}', encoding='utf-8')
    monkeypatch.setattr(release, 'RELEASE_DATA', tmp_path / 'partial')
    with pytest.raises(ValueError):
        rn.drop_list()
