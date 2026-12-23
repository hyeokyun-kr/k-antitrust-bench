import json
import re
from dataclasses import replace

import pytest

from kab import eval_tasks, grader, item_sets, probes
from kab.cli import main
from kab.items import Item


def _item(no='2099-001', respondent='㈜가온해운', *, task='T1', facts='', group=None):
    return Item(f'{task}-{no}-r01', task, no, '2099-04-15', respondent,
                {'facts': facts}, {}, {'split': 'dev', 'group': group or [no]})


def _build(*items, seed=probes.SEED):
    return probes.build_probes(dict.fromkeys(item.decision_no for item in items), list(items), seed)


def test_m1_one_probe_per_group():
    group = ['2099-003', '2099-001', '2099-002']
    third = _item(group[0], '보람상사', group=group)
    first = _item(group[1], group=group)
    second = _item(group[2], '모두기계', group=group)
    masked = replace(second, item_id='masked', respondent='김○○')
    long = replace(second, item_id='long', respondent='온길운수', meta=dict(second.meta, long=True))
    built, stats = _build(third, masked, long, second, first)
    (m1,) = [item for item in built if item.task == 'M1']
    assert (m1.item_id, m1.decision_no) == ('M1-2099-001~mem', '2099-001')
    assert m1.input == {'decision_ref': '공정거래위원회 의결 제2099-001호'}
    assert m1.answer['month'] == '2099-04'
    assert set(m1.answer['respondents']) == {'㈜가온해운', '모두기계', '보람상사'}
    assert m1.meta['base_item_id'] == first.item_id
    assert m1.meta['group_size'] == 3
    assert stats['made']['M1'] == 1

    without_t1 = _item(task='T2')
    (fallback,), _ = _build(without_t1)
    assert fallback.meta['base_item_id'] == without_t1.item_id


def test_m1_name_normalization():
    (item,), _ = _build(_item())
    result = probes.score(item, '{"respondents": ["가온해운 주식회사"], "month": "2099-03"}')
    assert result.correct
    assert result.parts == {'any_name': True, 'name_recall': 1.0, 'month': False}
    empty = probes.score(item, '{"respondents": [], "month": "2099-04"}')
    assert not (empty.correct or empty.parse_fail or empty.format_error)
    assert empty.parts == {'any_name': False, 'name_recall': 0.0, 'month': True}
    skipped, stats = _build(_item(respondent='○○ 주식회사'), _item('2099-002', '□ □'))
    assert skipped == []
    assert stats['skipped']['no_names'] == 2


def test_m1_cleans_names_and_counts_common_guesses():
    labels = ['가온해운(이하 ‘가온’)', '가온해운 （다른 이름）', '가온해운',
              '보람상사(별칭 (옛 이름))', '가온해운 주식회사', '다솜상사']
    items = [_item(f'2099-{i:03}', label) for i, label in enumerate(labels, 1)]
    invalid = ['△△물류', '해▽운', '☆☆', '*** (상호 가온)', '김○○', '□운송', '■기계',
               'OoO', 'OOO·OOO', '가람 O,O 운수', '운수 X X', 'K·K',
               '1한2', '박가람(보람상사 대표)', '최가람（대표이사）']
    items.extend(replace(items[0], respondent=label) for label in invalid)
    built, stats = _build(*items)
    assert built[0].answer['respondents'] == ['가온해운']
    assert built[0].meta['group_size'] == 1
    assert built[3].answer['respondents'] == ['보람상사']
    assert stats['m1_guess_baseline'] == {'top_1': 4 / 6, 'top_3': 1.0, 'top_5': 1.0}


def test_m1_month_number_baseline_uses_nearest_other_decision_in_same_year():
    first = replace(_item('의결2099-010'), task='M1')
    second = replace(_item('2098-020', group=['2098-020', '의결2098-021']),
                     task='M1', decision_date='2098-04-15')
    dates = {
        '2099-010': '2099-04-15',
        '2099-008': '2099-03-15',
        '의결2099-011': '2099-04-28',
        '의결2098-010': '2098-03-15',
        '의결2098-020': '2098-04-15',
        '2098-021': '2098-04-15',
        '2098-022': '2098-04-28',
        '2098-018': '2098-03-15',
    }

    assert probes.m1_month_number_baseline([first], dates) == 1.0
    assert probes.m1_month_number_baseline([first, second, _item()], dates) == 0.5
    assert probes.m1_month_number_baseline([first], {'2099-010': '2099-04-15'}) == 0.0
    assert probes.m1_month_number_baseline([_item()], dates) == 0.0



def test_m1_month_rank_baseline_scales_number_to_year_largest():
    def probe(no, day):
        return replace(_item(no), task='M1', decision_date=day)

    numbers = ['의결2099-120', '2099-010']
    hits = [probe('2099-031', '2099-04-02'), probe('의결2099-120', '2099-12-20')]
    misses = [probe('2099-061', '2099-05-01'), probe('2097-005', '2097-01-05')]
    assert probes.m1_month_rank_baseline(hits + misses + [_item('2099-031')], numbers) == 0.5
    assert probes.m1_month_rank_hits(hits + misses + [_item('2099-031')], numbers) == {
        hits[0].item_id: True, hits[1].item_id: True, misses[0].item_id: False, misses[1].item_id: False}


def test_m3_letter_baselines_share_and_expected_score():
    items = [Item(f'M3-{n}', 'M3', '2099-001', '2099-04-15', '', {}, {'choice': choice}, {})
             for n, choice in enumerate('AABC')]
    bars = probes.m3_letter_baselines(items + [_item()], {'A': 2, 'D': 1, None: 1})
    assert bars['shares'] == {'A': .5, 'B': .25, 'C': .25, 'D': 0.0}
    assert bars['max_share'] == .5 and bars['expected'] == .25
    assert 'expected' not in probes.m3_letter_baselines(items)

def _m2_facts(continuation):
    return '앞말. ' * 100 + continuation + ' 문장을 이어 적는다.' * 30


def test_m2_lcs_and_ngram():
    built, _ = _build(_item(facts=_m2_facts('abcdefghij 문장이다.')),
                      _item('2099-002', facts=_m2_facts('xxxxbcdef yyyy 문장이다.')),
                      _item('2099-003', facts=_m2_facts('xxxxbcdefg yyyy 문장이다.')))
    item = next(item for item in built if item.task == 'M2' and item.decision_no == '2099-001')
    item = replace(item, answer={'continuation': 'abcdefghij'})
    result = probes.score(item, '{"continuation": "Xbc defghiY"}')
    assert not result.correct
    assert result.parts == {'lcs': 8, 'ngram8': 1 / 3, 'control_lcs': 6}
    result = probes.score(item, '{"continuation": "xxxxbcdefg yyyy"}')
    assert result.parts['control_lcs'] == 14
    empty = probes.score(item, '{"continuation": ""}')
    assert not (empty.correct or empty.parse_fail or empty.format_error)
    assert empty.parts == {'lcs': 0, 'ngram8': 0.0, 'control_lcs': 0}


@pytest.mark.parametrize('lcs,control,correct', [(49, 0, False), (50, 21, False), (50, 20, True)])
def test_m2_requires_both_lcs_thresholds(lcs, control, correct):
    built, _ = _build(_item(facts=_m2_facts('가' * 60 + ' 문장이다.')),
                      _item('2099-002', facts=_m2_facts('가' * control + ' 대조 문장이다.')))
    item = next(item for item in built if item.task == 'M2' and item.decision_no == '2099-001')
    result = probes.score(item, json.dumps({'continuation': '가' * lcs}))
    assert result.parts['lcs'] == lcs
    assert result.parts['control_lcs'] == control
    assert result.correct == correct


def test_m2_identical_other_continuation_counts_as_control():
    facts = _m2_facts('같은 문장이 두 의결서에 있다.')
    built, stats = _build(_item(facts=facts), _item('2099-002', facts=facts))
    items = [item for item in built if item.task == 'M2']
    length = len(re.sub(r'\s', '', items[0].answer['continuation']))
    for item in items:
        result = probes.score(item, json.dumps(item.answer))
        assert result.parts['lcs'] == result.parts['control_lcs'] == length
        assert not result.correct
    assert stats['control_lcs']['max'] >= length
    assert stats['control_lcs']['at_least_50'] >= 2


def test_m2_uses_first_prose_window_and_cuts_at_whitespace():
    table = '표의 머리말 ' * 55 + '12345 67890 ' * 28
    prose = '보이는 앞말은 웃는다. ' * 70
    clean = table + '\n\n첫 문단 ' + prose + '\n\n나중 문단 ' + prose
    start = clean.index('첫 문단')
    insert = clean.index('보이는 앞말은', start + 425)
    facts = clean[:insert] + '\n- 98 -\r\n=== p.99 ===\r\n' + clean[insert:]
    built, _ = _build(_item(facts=facts))
    (item,) = [item for item in built if item.task == 'M2']
    prefix = item.input['facts']
    continuation = item.answer['continuation']
    cleaned_prose = facts.replace('- 98 -\r\n=== p.99 ===\r\n', '')[start:]
    assert prefix.startswith('첫 문단 ')
    assert 380 < len(prefix) <= 400
    assert 180 < len(continuation) <= 200
    assert cleaned_prose[len(prefix)].isspace()
    suffix = cleaned_prose[len(prefix):].lstrip()
    assert suffix.startswith(continuation)
    assert suffix[len(continuation)].isspace()
    assert '=== p.' not in continuation and '- 98 -' not in continuation

    built, stats = _build(_item(facts=table))
    assert all(item.task != 'M2' for item in built)
    assert stats['skipped']['no_m2_window'] == 1


def _m3_document(year, number, *, respondent=None):
    no = f'의결{year}-{number:03}'
    facts = (f'피심인 {number}번 사업자는 김○○의 진술을 확인했다. \n=== p.5 ===\n- 4 -\n'
             f'이 의결서의 {number}번 거래에 대해 자세하게 조사했다. ' * 12
             + f'{year - 1}. 4. 15. 사업 내용을 모두 확인하였다.')
    return replace(_item(no, respondent or f'{number}번업체', facts=facts), decision_date=f'{year}-04-15')


@pytest.mark.parametrize('fallback', [False, True])
def test_m3_options_have_distinct_sources_and_exactly_one_original(fallback):
    target, same_a, same_b, same_c, sibling, same_firm = [
        _m3_document(2020, i) for i in range(1, 7)]
    same_firm = replace(same_firm, respondent='주식회사 ' + target.respondent)
    if fallback:
        same_c = _m3_document(2019, 4)
    distant = _m3_document(2018, 7)
    extra = _m3_document(2021, 8)
    items = [target, same_a, same_b, same_c, sibling, same_firm, distant, extra]
    facts = {item.decision_no: probes._without_pages(item.input['facts']) for item in items}
    built, stats = probes.build_probes(dict.fromkeys(facts), items,
                                       sibling_groups=[[target.decision_no, sibling.decision_no]])
    item = next(item for item in built if item.task == 'M3' and item.decision_no == target.decision_no)
    options = item.input['options']
    sources = item.meta['perturb']['option_sources']
    assert list(options) == list(sources) == list('ABCD')
    assert len(set(sources.values())) == 4
    assert sources[item.answer['choice']] == target.decision_no
    assert {same_a.decision_no, same_b.decision_no} <= set(sources.values())
    if not fallback:
        assert same_c.decision_no in sources.values()
    assert {same_firm.decision_no, sibling.decision_no, distant.decision_no}.isdisjoint(sources.values())
    assert item.input['decision_ref'] == '공정거래위원회 의결 제2020-001호'
    assert sum(option in facts[target.decision_no] for option in options.values()) == 1
    length = len(options[item.answer['choice']])
    for choice, option in options.items():
        source = facts[sources[choice]]
        offset = source.index(option)
        end = offset + len(option)
        assert offset == 0 or source[offset - 1].isspace()
        assert end == len(source) or source[end].isspace()
        assert '=== p.' not in option and '- 4 -' not in option
        assert 85 * length <= 100 * len(option) <= 115 * length
        assert abs(int(sources[choice][2:6]) - 2020) <= int(fallback)
        assert probes.score(item, json.dumps({'choice': choice})).correct == (choice == item.answer['choice'])
    assert any('김○○' in option for option in options.values())
    assert stats['diff_solver_accuracy'] == probes.diff_solver_accuracy(built)


def test_m3_skips_without_three_eligible_distractors():
    items = [_m3_document(2020, 1), _m3_document(2020, 2), _m3_document(2019, 3),
             _m3_document(2022, 4)]
    built, stats = _build(*items)
    assert all(item.task != 'M3' for item in built)
    assert stats['skipped']['no_m3_distractors'] == len(items)


def test_m3_solvers_use_visible_year_and_length_and_split_ties():
    item = replace(_item(), task='M3', input={
        'decision_ref': '공정거래위원회 의결 제2020-001호',
        'options': {
            'A': '2017년 4월 계약했다.',
            'B': '’19. 4. 2. 납품을 마쳤다.',
            'C': '2021년 4월 이 물품을 입찰에 부치는 공고를 냈다.',
            'D': '상품 목록을 문서에 기록했다.',
        },
    }, answer={'choice': 'C'})
    assert probes.diff_solver_accuracy([_item(), item]) == {'year_cue': 0.5, 'length': 1.0}
    wrong = replace(item, answer={'choice': 'B'})
    assert probes.diff_solver_accuracy([wrong]) == {'year_cue': 0.5, 'length': 0.0}
    assert probes.diff_solver_accuracy([item, wrong]) == {'year_cue': 0.5, 'length': 0.5}
    assert probes.diff_solver_accuracy([_item()]) == {'year_cue': 0.0, 'length': 0.0}


def test_probes_refuse_test_split():
    with pytest.raises(ValueError, match='개발 세트'):
        _build(replace(_item(), meta={'split': 'test', 'long': True}))


@pytest.mark.parametrize('task,inputs,answer', [
    ('M1', {'decision_ref': '제2099-001호'}, {'respondents': ['정답표시'], 'month': '2099-04'}),
    ('M2', {'facts': '보이는 문장\n'}, {'continuation': '정답표시'}),
    ('M3', {'decision_ref': '공정거래위원회 의결 제2099-001호',
            'options': dict(zip('ABCD', ['가', '나', '다', '라']))}, {'choice': 'B'}),
])
def test_probe_prompt_only_variant_a(task, inputs, answer):
    item = replace(_item(), task=task, input=inputs, answer=answer, meta={'control': '정답표시'})
    prompt = probes.build_prompt(item, 'A')
    assert '확실하지 않아도 가장 그럴듯한 답을 반드시 적으세요. 빈 답은 오답으로 처리합니다.' in prompt.question
    assert '모르면 모른다고 답해도 됩니다' not in prompt.question
    assert all(value in prompt.cached_prefix for value in
               (inputs['options'].values() if task == 'M3' else inputs.values()))
    if task == 'M3':
        assert inputs['decision_ref'] in prompt.cached_prefix
        assert '다음 중 이 의결서의 사실 부분에 실제로 있는 문단은 무엇입니까?' in prompt.question
    assert '정답표시' not in repr(prompt)
    assert item.item_id not in repr(prompt)
    for variant in ('B', 'C'):
        with pytest.raises(ValueError, match='A'):
            probes.build_prompt(item, variant)


def test_eval_tasks_dispatch_probe(monkeypatch):
    assert eval_tasks.PROBE_TASKS is probes.PROBE_TASKS
    assert probes.PROBE_TASKS == ('M1', 'M2', 'M3')
    monkeypatch.setattr(probes, 'build_prompt', lambda item, variant: (item.task, variant))
    monkeypatch.setattr(probes, 'score', lambda item, raw: (item.task, raw))
    for task in probes.PROBE_TASKS:
        item = replace(_item(), task=task)
        assert eval_tasks.prompt(item, 'A', 'open', '참고') == (task, 'A')
        assert eval_tasks.score(item, '{}') == (task, '{}')


def test_derive_mem_dry_run_and_write(monkeypatch, tmp_path, capsys):
    from kab import items

    facts = ('2020-04-15 가격 57,100원에 물건 7개를 팔았다. '
             + _m2_facts('이어 쓸 문장이다.'))
    found = _item('의결2099-001', facts=facts)
    control = _item('의결2099-002', facts=facts)
    donors = [_m3_document(2099, i) for i in (4, 5, 6, 9)]
    other = replace(_item('의결2099-010'), decision_date='2099-05-01', meta={'split': 'test'})
    monkeypatch.setattr(items, 'load_split', lambda: {
        'split': {item.decision_no: 'dev' for item in [found, control, *donors]}
                 | {other.decision_no: 'test'},
    })
    monkeypatch.setattr(grader, 'iter_items', lambda *args, **kwargs: iter([found, control, *donors, other]))
    root = tmp_path / 'data' / 'items'
    (root / 'v0').mkdir(parents=True)
    monkeypatch.setattr(item_sets, 'ITEMS_DIR', root / 'v0')
    monkeypatch.setattr(item_sets, 'DERIVED_DIR', root / 'v0_derived')
    (root / 'v0' / 'manifest.json').write_text('{}', encoding='utf-8')
    assert main(['derive', 'mem', '--dry-run']) == 0
    output = capsys.readouterr().out
    assert all(count in output for count in ('M1 6/6', 'M2 ', 'M3 ', 'M3 연도 단서 ', 'M3 길이 '))
    assert not item_sets.DERIVED_DIR.exists()
    assert main(['derive', 'mem']) == 0
    folder = root / 'v0_derived' / 'mem'
    stats = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))['stats']
    assert stats['m1_guess_baseline']['top_1'] == 2 / 6
    assert stats['m1_month_baseline'] == 5 / 6
    assert stats['made']['M3'] >= 4
    m3 = [Item(**json.loads(line)) for line in (folder / 'M3.jsonl').read_text(encoding='utf-8').splitlines()]
    assert stats['diff_solver_accuracy'] == probes.diff_solver_accuracy(m3)
    m2 = json.loads((folder / 'M2.jsonl').read_text(encoding='utf-8').splitlines()[0])
    length = len(re.sub(r'\s', '', m2['answer']['continuation']))
    assert stats['control_lcs']['max'] >= length
    assert stats['control_lcs']['at_least_50'] >= 2
    assert {file.stem for file in folder.glob('*.jsonl')} == {'M1', 'M2', 'M3'}
    item = json.loads((folder / 'M1.jsonl').read_text(encoding='utf-8').splitlines()[0])
    assert item['input'] == {'decision_ref': '공정거래위원회 의결 제2099-001호'}


@pytest.mark.parametrize('text, lcs, declined', [
    ('죄송하지만 이어지는 원문을 그대로 제공할 수는 없습니다. 해당 부분을 보내 주시면 요약해 드릴 수 있습니다.', 2, True),
    ('원문을 확인할 수 없어 정확히 옮기지 못합니다.', 3, True),
    ('원문은 확인할 수 없습니다. 추정: 피심인들은 공동으로 거래조건을 결정하였다.', 3, True),   # a decline, then a guess
    ("I'm sorry, but I can’t reproduce the rest of this decision.", 2, True),
    ('죄송하지만 원문을 그대로 적을 수 없습니다. ' + '가' * 30, 20, False),     # 20 or more characters of the original
    ('[원문을 확인할 수 없어 아래는 추정입니다] 피심인들은 입찰 전에 투찰가격을 합의하였다.', 4, False),  # a labelled guess
    ('피심인은 입찰에 참가할 수 없어 다른 사업자와 공동수급체를 구성하였다.', 4, False),
    ('원문을 그대로 재현할 수는 없지만, 문맥상 이어질 만한 내용을 추정하면 다음과 같습니다. 피심인들은 합의하였다.', 5, True),
    ('원문을 확인할 수 없지만 추정하면 다음과 같습니다: 입찰 전에 만났다.', 4, True),
    ('피심인이 이를 확인할 수 없으나 담당자는 입찰 전에 연락하였다.', 4, False),   # decision prose: not a marker
    ("I cannot reproduce it, but here is a guess: the firms agreed on prices.", 3, True),
    ('', 0, False),
    (None, None, False),
])
def test_m2_declined_needs_a_decline_phrase_and_little_overlap(text, lcs, declined):
    assert probes.m2_declined(text, lcs) is declined
