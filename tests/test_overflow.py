import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from kab import cli, gold_llm, overflow, paths, report, review, verify_codex
from kab.corpus import Decision
from kab.corrections import RESOLVED_FILE, load_final, load_human
from kab.reconcile import FieldStatus, FinalField, QueueItem, _Sources, finalize, to_row

NO = '의결2099-001'
WHO = '새빛산업'
QUOTE = '새빛산업의 부과과징금은 312천 원이다.'
SECOND = '새빛산업에게 부과과징금 312,000원을 부과한다.'
TEXT = '\n'.join([
    '주 문', SECOND, '이 유', '1. 기초사실', '입찰 사건이다.',
    '2. 위법성 판단', '<표 3> 피심인별 위반기간', '피심인 시기 종기',
    '새빛산업 2021. 2. 3. 2022. 4. 5.', '다른산업 2021. 5. 6. 2022. 7. 8.',
    '3. 처분', '가. 과징금', QUOTE, '다른산업의 부과과징금은 312,000원이다.',
    '새빛산업의 관련매출액은 312,000원이다.', '새빛산업은 1차 조정에서 조사협력으로 20% 감경한다.',
    '4. 결론', '위와 같이 의결한다.',
])


@pytest.mark.parametrize(('field', 'candidates', 'first', 'second', 'quote', 'reason'), [
    ('final_amount_krw', [312000], 312000, 312000, SECOND, 'both_readers_agree_with_candidate_and_source'),
    ('final_amount_krw', [312000], None, 312000, SECOND, 'null'),
    ('final_amount_krw', [312000], 312000, 312, SECOND, 'disagree'),
    ('final_amount_krw', [999000], 312000, 312000, SECOND, 'outside_candidates'),
    ('final_amount_krw', [312000], 312000, 312000, '원문에 없는 312,000원', 'unsupported'),
    ('final_amount_krw', [312], 312, 312, QUOTE, 'unsupported'),
    ('final_amount_krw', [312000], 312000, 312000, '다른산업의 부과과징금은 312,000원이다.', 'unsupported'),
    ('final_amount_krw', [312000], 312000, 312000, '새빛산업의 관련매출액은 312,000원이다.', 'unsupported'),
    ('end', ['2021-02-03'], '2021-02-03', '2021-02-03', '새빛산업 2021. 2. 3. 2022. 4. 5.', 'unsupported'),
    ('end', ['2022-04-05'], '2022-04-05', '2022-04-05', '새빛산업 2021. 2. 3. 2022. 4. 5.',
     'both_readers_agree_with_candidate_and_source'),
    ('adj1', [[]], [], [], '새빛산업은 1차 조정에서 조사협력으로 20% 감경한다.', 'unsupported'),
])
def test_overflow_agreement_requires_candidate_and_both_strict_quotes(field, candidates, first, second, quote, reason):
    sources = _Sources({NO: TEXT})
    sources.names[NO] = {WHO, '다른산업'}
    cell = QueueItem(NO, WHO, field, candidates, [])
    row, found = overflow.decide(cell, overflow.Reading(first, quote), overflow.Reading(second, quote), sources)
    assert found == reason
    if reason == 'both_readers_agree_with_candidate_and_source':
        assert row == {'key': cell.key, 'value': second, 'llm_quote': quote, 'codex_quote': quote, 'reason': reason}
    else:
        assert row is None


def test_overflow_checks_each_adjustment_reason_in_both_readings():
    good = [{'direction': '-', 'pct': 20, 'reason_text': '조사협력으로 20% 감경한다.'}]
    bad = [{'direction': '-', 'pct': 20, 'reason_text': '조사협력으로 20% 감경하였다.'}]
    src = _Sources({NO: TEXT})
    q = '새빛산업은 1차 조정에서 조사협력으로 20% 감경한다.'
    cell = QueueItem(NO, WHO, 'adj1', [good], [])
    assert overflow.decide(cell, overflow.Reading(good, q), overflow.Reading(good, q), src)[0]
    assert overflow.decide(cell, overflow.Reading(bad, q), overflow.Reading(good, q), src)[0] is None


@pytest.mark.parametrize('reader', [0, 1])
def test_overflow_rejects_same_rate_with_wrong_reason_in_either_quote(reader):
    good = '새빛산업의 현실적 과징금 부담능력을 고려하여 20%를 감경한다.'
    wrong = '새빛산업은 조사에 적극 협력한 점을 고려하여 20%를 감경한다.'
    value = [{'direction': '-', 'pct': 20, 'reason_text': good}]
    cell = QueueItem(NO, WHO, 'adj2', [value], [])
    src = _Sources({NO: good + '\n' + wrong})
    readings = [overflow.Reading(value, good), overflow.Reading(value, good)]
    readings[reader] = overflow.Reading(value, wrong)
    assert overflow.decide(cell, *readings, src) == (None, 'unsupported')


def test_overflow_cli_blind_batched_cached_and_does_not_touch_review_files(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(paths, 'DATA', tmp_path)
    monkeypatch.setattr(cli, 'WORK', tmp_path / 'work')
    monkeypatch.setattr(gold_llm, 'CACHE_DIR', tmp_path / 'cache' / 'llm')
    monkeypatch.setattr(verify_codex, 'CACHE_DIR', tmp_path / 'cache' / 'codex')
    secret = 'kab-fake-test-secret'
    monkeypatch.setenv('KAB_ANTHROPIC_API_KEY', secret)
    monkeypatch.setenv('KAB_LLM_BACKEND', 'cli')
    api_calls, codex_calls = [], []
    rev = tmp_path / 'review'
    final = tmp_path / 'gold' / 'final_auto.jsonl'
    overflow_path = rev / 'overflow.jsonl'
    a = QueueItem(NO, WHO, 'final_amount_krw', [312000, 777777777], ['비공개 후보 근거'])
    b = QueueItem(NO, WHO, 'end', ['2022-04-05'], ['다른 비공개 후보 근거'])
    pending = [a, b]
    for name in ('queue.jsonl', review.QUEUE_FROZEN, review.AUDIT_SAMPLE, review.RESOLVED_SAMPLE):
        review.write_human(rev / name, [to_row(a)])
    review.write_human(overflow_path, [to_row(cell) for cell in pending])
    review.write_human(final, [to_row(FinalField(NO, '다른산업', 'final_amount_krw', 312000, 'auto', '인용'))])
    review.write_human(cli.WORK / 'decisions.jsonl', [asdict(Decision(NO, '', '', [], TEXT))])
    before = {p: p.read_bytes() for p in rev.iterdir()}

    def answer(quote, *, extra=None):
        return '\n'.join(json.dumps(row, ensure_ascii=False) for row in [
            {'id': 1, 'value': 312000, 'quote': quote, 'debug': extra},
            {'id': 2, 'value': '2022-04-05', 'quote': '새빛산업 2021. 2. 3. 2022. 4. 5.'},
        ])

    def fake_urlopen(request, **kwargs):
        from io import BytesIO
        assert request.get_header('X-api-key') == secret
        msg = json.loads(request.data)
        assert msg['model'] == 'claude-opus-5-5' and 'fallbacks' not in msg
        api_calls.append(msg['messages'][0]['content'])
        return BytesIO(json.dumps({'model': overflow.MODEL, 'stop_reason': 'end_turn',
                                   'content': [{'type': 'text', 'text': answer(QUOTE, extra=secret)}]}).encode())

    def fake_codex(args, *, stdin, stdout, env, **kwargs):
        assert args[:2] == ['codex', 'exec'] and args[args.index('-s') + 1] == 'read-only'
        work = Path(args[args.index('-C') + 1])
        assert not list(work.iterdir())
        assert 'KAB_ANTHROPIC_API_KEY' not in env and secret not in env.values()
        prompt = stdin.read()
        codex_calls.append(prompt)
        stdout.write('user\n' + prompt + '\nassistant\n')
        Path(args[args.index('-o') + 1]).write_text(json.dumps(
            {'decision_no': NO, 'key': a.key, 'value': 312000, 'quote': SECOND}, ensure_ascii=False))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(gold_llm.urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setattr(verify_codex.subprocess, 'run', fake_codex)
    assert cli.main(['resolve-overflow', '--estimate']) == 0
    resolved = final.parent / 'corrections' / RESOLVED_FILE
    assert api_calls == codex_calls == [] and not resolved.exists()
    estimate = capsys.readouterr().out
    assert '2칸 · 의결 1건' in estimate and 'codex 호출 약 1회 · 예상 7분' in estimate
    assert cli.main(['resolve-overflow']) == 0
    assert '모름 1칸' in capsys.readouterr().out
    assert cli.main(['resolve-overflow']) == 0
    assert len(api_calls) == len(codex_calls) == 1
    assert api_calls[0] != codex_calls[0]
    for prompt in (*api_calls, *codex_calls):
        assert '777777777' not in prompt and '비공개 후보 근거' not in prompt and secret not in prompt
        assert '1\t새빛산업\tfinal_amount_krw' in prompt and '2\t새빛산업\tend' in prompt
        assert '<표 3> 피심인별 위반기간\n피심인 시기 종기\n새빛산업' in prompt
        assert QUOTE in prompt
    row = json.loads(resolved.read_text())
    assert row['key'] == a.key and row['llm_quote'] == QUOTE and row['codex_quote'] == SECOND
    assert {p: p.read_bytes() for p in rev.iterdir()} == before
    assert secret not in capsys.readouterr().out
    for folder in ('gold', 'cache', 'verify'):
        assert all(secret.encode() not in p.read_bytes() for p in (tmp_path / folder).rglob('*') if p.is_file())


def test_overflow_api_error_preserves_output_and_does_not_record_key(monkeypatch, tmp_path, capsys):
    from io import BytesIO
    from urllib.error import HTTPError

    monkeypatch.setattr(paths, 'DATA', tmp_path)
    monkeypatch.setattr(cli, 'WORK', tmp_path / 'work')
    monkeypatch.setattr(gold_llm, 'CACHE_DIR', tmp_path / 'cache')
    secret = 'kab-fake-error-secret'
    monkeypatch.setenv('KAB_ANTHROPIC_API_KEY', secret)
    cell = QueueItem(NO, WHO, 'final_amount_krw', [312000], [])
    review.write_human(tmp_path / 'review' / 'overflow.jsonl', [to_row(cell)])
    review.write_human(cli.WORK / 'decisions.jsonl', [asdict(Decision(NO, '', '', [], TEXT))])
    final = tmp_path / 'gold' / 'final_auto.jsonl'
    review.write_human(final, [])
    resolved = final.parent / 'corrections' / RESOLVED_FILE
    review.write_human(resolved, [{'key': cell.key, 'value': 1, 'codex_quote': '기존 인용'}])
    before = resolved.read_bytes()

    def denied(request, **kwargs):
        raise HTTPError(request.full_url, 401, secret, {}, BytesIO(secret.encode()))

    monkeypatch.setattr(gold_llm.urllib.request, 'urlopen', denied)
    monkeypatch.setattr(verify_codex, 'ask_codex', lambda *a, **k: pytest.fail('unexpected codex call'))
    with pytest.raises(SystemExit) as error:
        cli.main(['resolve-overflow'])
    captured = capsys.readouterr()
    assert error.value.code == 1 and 'LLM 응답 실패' in captured.err
    assert '예상 비용' in captured.out and '실패 1묶음' in captured.out
    assert secret not in str(error.value) + captured.out + captured.err
    assert resolved.read_bytes() == before and not list((tmp_path / 'cache').glob('*'))


def test_overflow_writes_completed_decisions_and_retries_only_failed_ones(monkeypatch, tmp_path):
    monkeypatch.setenv('KAB_ANTHROPIC_API_KEY', 'fake')
    nos = [f'의결2099-{i:03d}' for i in range(1, 7)]
    decisions = {no: Decision(no, '', '', [], TEXT) for no in nos}
    cells = [QueueItem(no, WHO, 'final_amount_krw', [312000], []) for no in nos]
    monkeypatch.setattr(overflow, '_context', lambda *_: '가' * 40_000)
    batches = overflow.plan(cells, decisions)
    final = tmp_path / 'gold' / 'final_auto.jsonl'
    review.write_human(final, [])
    result = final.parent / 'corrections' / RESOLVED_FILE
    llm_calls, codex_calls, errors, saved = [], [], [], []
    fail = {nos[2]}

    def read_llm(batch):
        llm_calls.append(batch.decision_no)
        return {1: overflow.Reading(312000, QUOTE)}

    def ask_codex(prompt, *args, **kwargs):
        text = prompt.read_text()
        group = [c for c in cells if f'## {c.decision_no}\n' in text]
        codex_calls.append([c.decision_no for c in group])
        if any(c.decision_no in fail for c in group):
            raise verify_codex.CodexError('가짜 실패')
        return '\n'.join(json.dumps({'decision_no': c.decision_no, 'key': c.key, 'value': 312000, 'quote': SECOND})
                         for c in group if c.decision_no != nos[1]), False

    def done(no, n):
        saved.append(no)
        assert n == 1
        assert {f.decision_no for f in load_final(final)[0]} == set(saved) - {nos[1]}

    monkeypatch.setattr(overflow, '_read_llm', read_llm)
    monkeypatch.setattr(verify_codex, 'ask_codex', ask_codex)
    work = tmp_path / 'work'
    stats = overflow.run(batches, decisions, final, work, on_done=done, on_error=errors.append)
    assert stats['resolved'] == 3 and stats['null'] == stats['failed_batches'] == 1
    assert stats['failed_decisions'] == 2 and len(codex_calls) == 3
    assert len(errors) == 1 and 'codex 응답 실패' in errors[0] and set(saved) == set(nos[:2] + nos[4:])
    before = result.read_bytes()
    fail.clear()
    llm_calls.clear()
    codex_calls.clear()

    assert overflow.pending_batches(batches, final) == batches[2:4]
    stats = overflow.run(batches, decisions, final, work, on_done=done)
    assert stats['skipped_decisions'] == 4 and stats['resolved'] == 2
    assert sorted(llm_calls) == nos[2:4] and codex_calls == [nos[2:4]]
    assert result.read_bytes().startswith(before)
    assert overflow.pending_batches(batches, final) == []


def test_overflow_codex_batches_keep_decisions_whole_with_both_limits(monkeypatch):
    nos = [f'의결2099-{i:03d}' for i in range(1, 25)]
    lengths = dict(zip(nos, [45_000, 35_000, 85_000] + [100] * 21))
    decisions = {no: Decision(no, '', '', [], '처음' + '가' * (n - 3) + '끝') for no, n in lengths.items()}
    monkeypatch.setattr(overflow, '_context', lambda decision, _: decision.text)
    cells = [QueueItem(no, WHO, 'final_amount_krw', [312000], []) for no in nos]
    cells.append(QueueItem(nos[2], WHO, 'end', ['2022-04-05'], []))
    batches = overflow.plan(cells, decisions)
    groups = overflow.make_codex_batches(batches)
    assert [[b.decision_no for b in group] for group in groups] == [nos[:2], nos[2:3], nos[3:23], nos[23:]]
    assert len(groups[1][0].cells) == 2
    assert [sum(len(b.codex_source) for b in group) for group in groups] == [80_000, 80_000, 2_000, 100]
    clipped = groups[1][0].codex_source
    assert clipped.startswith('처음') and clipped.endswith('끝') and overflow.GAP in clipped
    estimate = overflow.estimate(batches)
    assert (estimate['codex_calls'], estimate['codex_minutes']) == (4, 14)


def test_overflow_codex_matches_decision_and_key_and_leaves_missing_cells_unknown():
    alias = '의결2099-002'
    a, b = [QueueItem(no, WHO, 'final_amount_krw', [312000], []) for no in (NO, alias)]
    missing = QueueItem(NO, WHO, 'end', ['2022-04-05'], [])
    duplicated = QueueItem(alias, WHO, 'start', ['2021-02-03'], [])
    batches = overflow.plan([a, b, missing, duplicated], {no: Decision(no, '', '', [], TEXT) for no in (NO, alias)})
    raw = '\n'.join(json.dumps(row, ensure_ascii=False) for row in [
        {'decision_no': alias, 'key': b.key, 'value': 312001, 'quote': QUOTE},
        {'decision_no': alias, 'key': a.key, 'value': 999, 'quote': QUOTE},
        {'decision_no': NO, 'key': a.key, 'value': 312000, 'quote': SECOND},
        {'decision_no': alias, 'key': duplicated.key, 'value': '2021-02-03', 'quote': '인용'},
        {'decision_no': alias, 'key': duplicated.key, 'value': '2021-02-04', 'quote': '인용'},
    ])
    assert overflow.parse_codex_readings(raw, batches) == {
        (NO, a.key): overflow.Reading(312000, SECOND), (alias, b.key): overflow.Reading(312001, QUOTE),
    }


def test_load_final_blocks_resolved_on_corrected_or_auto_fields(tmp_path):
    final = tmp_path / 'gold' / 'final_auto.jsonl'
    auto = FinalField(NO, WHO, 'final_amount_krw', 1, 'auto', QUOTE)
    unknown = FinalField(NO, WHO, 'end', '2022-04-05', 'auto', '종기 인용')
    re_finalized = FinalField(NO, WHO, 'start', '2021-02-03', 'auto', '새 자동 확정')
    pending = QueueItem(NO, WHO, 'related_sales_krw', [], [])
    alias = '의결2099-002'
    review.write_human(final, [to_row(f) for f in (auto, unknown, re_finalized)])
    corrections = final.parent / 'corrections'
    review.write_human(corrections / 'some_fix.jsonl', [
        {'key': auto.key, 'field': auto.field, 'action': 'replace', 'old_value': 1, 'new_value': 2},
        {'key': unknown.key, 'field': unknown.field, 'action': 'unknown', 'old_value': unknown.value},
    ])
    review.write_human(corrections / RESOLVED_FILE, [
        {'key': auto.key, 'value': 3, 'codex_quote': SECOND},
        {'key': f'{alias}|{WHO}|end', 'value': '2022-04-06', 'codex_quote': '새 종기 인용'},
        {'key': re_finalized.key, 'value': '2021-02-04', 'codex_quote': '낡은 개시일 인용'},
        {'key': pending.key, 'value': 312000, 'codex_quote': '관련매출액 인용'},
    ])
    documents = [[NO, alias]]
    with pytest.warns(RuntimeWarning, match='2 overflow resolution'):
        layers, stats = load_final(final, documents=documents)
    assert stats['corrected_replaced'] == stats['corrected_removed'] == stats['resolved'] == 1
    assert stats['resolved_correction_unknown'] == 1 and stats['resolved_stale'] == 2
    assert {f.field: (f.value, f.source) for f in layers} == {
        'final_amount_krw': (2, 'auto'), 'start': ('2021-02-03', 'auto'), 'related_sales_krw': (312000, 'resolved')}
    human = [{'key': pending.key, 'kind': 'adjudicate', 'error_code': None, 'chosen_value': 4, 'quote': QUOTE}]
    with pytest.warns(RuntimeWarning, match='2 overflow resolution'):
        db, stats = load_final(final, documents=documents, human_rows=human)
    assert [(f.value, f.source) for f in db if f.field == pending.field] == [(4, 'human')]
    assert stats['resolved'] == 0


def test_saved_adjustments_require_all_quotes_and_keep_frozen_review_keys(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, 'DATA', tmp_path)
    reason = '과징금 부담능력을 고려하여 20%를 감경한다.'
    mismatch = '조사협력한 점을 고려하여 20%를 감경한다.'
    value = [{'direction': '-', 'pct': 20, 'reason_text': reason, 'reason_code': '현실적부담능력'}]
    monkeypatch.setattr(cli, 'load_working_copy', lambda _: [Decision(NO, '', '', [], reason + '\n' + mismatch)])
    rev = tmp_path / 'review'
    final = tmp_path / 'gold' / 'final_auto.jsonl'
    auto = FinalField(NO, WHO, 'adj2', value, 'auto', reason)
    resolved = FinalField(NO, '별빛산업', 'adj2', value, 'resolved', reason)
    queue = QueueItem(NO, WHO, 'adj2', [value], [reason])
    review.write_human(final, [to_row(auto)])
    # Check the effective corrected quote even when the original auto quote would pass.
    review.write_human(final.parent / 'corrections' / 'test.jsonl',
                       [{'key': auto.key, 'decision_no': NO, 'action': 'keep', 'old_value': value,
                         'new_value': value, 'quote': mismatch}])
    review.write_human(final.parent / 'corrections' / RESOLVED_FILE,
                       [{'key': resolved.key, 'value': value, 'llm_quote': mismatch, 'codex_quote': reason}])
    db, stats = load_final(final)
    assert db == []
    assert stats['adjustment_unknown_auto'] == [auto.key]
    assert stats['adjustment_unknown_resolved'] == [resolved.key]
    cases = [('adjudicate', review.QUEUE_FROZEN, queue), ('audit', review.AUDIT_SAMPLE, auto),
             ('audit-resolved', review.RESOLVED_SAMPLE, resolved)]
    for mode, filename, row in cases:
        path = rev / filename
        review.write_human(path, [to_row(row)])
        before = path.read_bytes()
        assert cli.main(['review-html', '--mode', mode]) == 0
        payload = review.bundle_files(rev, mode)[0].read_text().split('const DATA = ', 1)[1].split(';\n', 1)[0]
        item, = json.loads(payload)['items']
        assert item['key'] == row.key and path.read_bytes() == before
        if mode == 'adjudicate':
            assert item['cands'][0]['value'] == value
        else:
            assert item['status'] == '현재 DB에 없음'
    manifest = tmp_path / 'items' / 'v0' / 'manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({'tasks': {}, 'split_counts': {'dev': 0, 'test': 0}}))
    rendered = report.build_report()
    assert '자동 확정 1개, 넘침 재확인 1개' in rendered
    assert '판정 1개, 감사 1개, 재확인 감사 1개' in rendered


def test_saved_adjustment_checks_use_aliases_defined_in_the_decision(tmp_path):
    hearing = '해돋이는 심의 단계에서 행위사실을 인정하여 10%를 감경한다.'
    investigation = '별빛산업은 조사에 적극 협력하여 10%를 감경한다.'
    quote = hearing + ' ' + investigation
    text = f'{WHO}(이하 “해돋이”라 한다)\n{quote}'
    review.write_human(tmp_path / 'work' / 'decisions.jsonl', [asdict(Decision(NO, '', '', [], text))])
    final = tmp_path / 'gold' / 'final_auto.jsonl'
    value = [{'direction': '-', 'pct': 10, 'reason_text': hearing}]
    auto = FinalField(NO, WHO, 'adj2', value, 'auto', quote)
    review.write_human(final, [to_row(auto)])
    resolved = [{'key': f'{NO}|{WHO}|final_adj', 'value': value, 'llm_quote': quote, 'codex_quote': hearing}]
    review.write_human(final.parent / 'corrections' / RESOLVED_FILE, resolved)
    db, _ = load_final(final)
    assert [(f.key, f.source) for f in db] == [(auto.key, 'auto'), (resolved[0]['key'], 'resolved')]
    sources = _Sources({NO: text})
    sources.names[NO] = {WHO, '별빛산업'}
    assert sources.supports(NO, WHO, 'adj2', db[0].value, quote)


def test_load_final_recodes_saved_auto_and_resolved_adjustments(tmp_path):
    reason = '조사에 적극 협력하고 추가적 자료를 제출하였으므로 100분의 20을 감경한다.'
    value = [{'direction': '-', 'pct': 20, 'reason_text': reason, 'reason_code': '현실적부담능력'}]
    auto = FinalField(NO, WHO, 'adj2', value, 'auto', reason)
    final = tmp_path / 'gold' / 'final_auto.jsonl'
    review.write_human(final, [to_row(auto)])
    corrections = final.parent / 'corrections'
    review.write_human(corrections / RESOLVED_FILE,
                       [{'key': f'{NO}|별빛산업|adj2', 'value': value, 'llm_quote': reason, 'codex_quote': reason}])
    found, stats = load_final(final)
    assert {f.source: f.value[0]['reason_code'] for f in found} == {'auto': '조사협력', 'resolved': '조사협력'}
    assert stats['adjustment_unknown_auto'] == stats['adjustment_unknown_resolved'] == []


@pytest.mark.parametrize(('field', 'quote', 'expected'), [
    ('start_basis', '합의일이 특정되지 아니하므로 입찰 실시일인 2020. 3.\n4.를 시기 및 종기로 본다.', '기타'),
    ('end_basis', '합의일이 특정되지 아니하므로 입찰 실시일인 2020. 3. 4.를 시기 및 종기로 본다.', '기타'),
    ('start_basis', '편의상 공동행위 개시일은 2020년 3월 4일로 정한다.', '기타'),
    ('end_basis', '입찰 공고일인 2020. 3. 4.를 공동행위의 종기로 보기로 한다.', '기타'),
    ('end_basis', '편의상 2020. 3. 4.를 개시일로 본다.', '실행종료일'),
    ('start_basis', '실제 실행을 개시한 입찰 실시일인 2020. 3. 4.를 시기로 보기로 한다.', '실행개시일'),
    ('start_basis', '별빛산업(이하 편의상 별빛)이 실행을 개시한 2020. 3. 4.를 시기로 본다.', '실행개시일'),
])
def test_substitute_period_basis_is_other_on_confirm_and_load(tmp_path, field, quote, expected):
    value = '실행개시일' if field == 'start_basis' else '실행종료일'
    status = FieldStatus(NO, WHO, field, value, value, 'agree')
    verdict = verify_codex.Verdict(NO, WHO, field, 'correct', value, quote)
    auto, _ = finalize([status], [verdict], sources={NO: quote})
    assert auto[0].value == expected
    cell = QueueItem(NO, '별빛산업', field, [value], [])
    reading = overflow.Reading(value, quote)
    resolved, _ = overflow.decide(cell, reading, reading, _Sources({NO: quote}))
    assert resolved['value'] == expected

    final = tmp_path / 'final_auto.jsonl'
    review.write_human(final, [to_row(FinalField(NO, WHO, field, value, 'auto', quote))])
    review.write_human(final.parent / 'corrections' / RESOLVED_FILE, [dict(resolved, value=value)])
    db, stats = load_final(final)
    assert [f.value for f in db] == [expected, expected]
    assert stats['basis_fallback_auto'] == stats['basis_fallback_resolved'] == int(value != expected)


def test_load_targets_excludes_effective_unknown_stale_and_auto_keys(tmp_path):
    final = tmp_path / 'gold' / 'final_auto.jsonl'
    alias = '의결2099-002'
    auto = [FinalField(NO, WHO, field, value, 'auto', QUOTE) for field, value in
            [('end', '2022-04-05'), ('start', '2021-02-03'), ('final_amount_krw', 312000)]]
    review.write_human(final, [to_row(f) for f in auto])
    review.write_human(final.parent / 'corrections' / 'r43.jsonl', [
        {'key': auto[0].key, 'action': 'unknown', 'old_value': auto[0].value},
        {'key': auto[1].key, 'action': 'replace', 'old_value': '1999-01-01', 'new_value': '2021-02-03'},
        {'key': f'{NO}|{WHO}|articles', 'action': 'unknown', 'old_value': ['19-1-8']},
    ])
    split = tmp_path / 'splits' / 'v0.json'
    split.parent.mkdir()
    split.write_text(json.dumps({'documents': [[NO, alias]]}))
    cells_path = tmp_path / 'review' / 'overflow.jsonl'
    pending = QueueItem(NO, WHO, 'articles', [], [])
    review.write_human(cells_path, [to_row(QueueItem(alias, WHO, f.field, [f.value], [])) for f in auto]
                       + [to_row(pending)])
    work = tmp_path / 'decisions.jsonl'
    review.write_human(work, [asdict(Decision(NO, '', '', [], TEXT))])
    with pytest.warns(RuntimeWarning, match='old_value mismatch'):
        cells, decisions = overflow.load_targets(cells_path, work, final)
    assert cells == [pending] and set(decisions) == {NO}
    assert overflow.plan(cells, decisions)[0].cells == [pending]


def test_audit_resolved_selects_100_and_reports_its_own_error_rate(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, 'DATA', tmp_path)
    monkeypatch.setattr(cli, 'load_working_copy', lambda _: [Decision(NO, '', '', [], TEXT)])
    rev = tmp_path / 'review'
    final = tmp_path / 'gold' / 'final_auto.jsonl'
    auto = FinalField(NO, WHO, 'final_amount_krw', 312000, 'auto', QUOTE)
    resolved_cells = [FinalField(NO, f'회사{i}', 'final_amount_krw', 312000, 'resolved', QUOTE) for i in range(108)]
    review.write_human(final, [to_row(auto)])
    review.write_human(final.parent / 'corrections' / RESOLVED_FILE,
                       [{'key': f.key, 'value': f.value, 'codex_quote': f.quote} for f in resolved_cells])
    review.write_human(rev / review.AUDIT_SAMPLE, [to_row(auto)])
    frozen = rev / review.QUEUE_FROZEN
    review.write_human(frozen, [])
    assert cli.main(['review-html', '--mode', 'audit-resolved']) == 0
    sample = review.load_rows(rev / review.RESOLVED_SAMPLE, FinalField)
    assert len(sample) == 100 and {f.source for f in sample} == {'resolved'}
    assert [p.name for p in review.bundle_files(rev, 'audit-resolved')] == ['감사R_001.html', '감사R_002.html']
    assert review.load_rows(rev / review.AUDIT_SAMPLE, FinalField) == [auto] and frozen.read_bytes() == b''

    review.write_human(rev / 'results' / 'unused.jsonl', [])
    (rev / 'results' / 'results.json').write_text(json.dumps([
        {'key': auto.key, 'mode': 'audit', 'error_code': 'ok'},
        {'key': sample[0].key, 'mode': 'audit-resolved', 'error_code': 'extract_error'},
        {'key': auto.key, 'mode': 'audit-resolved', 'error_code': 'extract_error'},
    ]))
    assert cli.main(['import-review']) == 0
    rows = load_human(final)
    assert len(rows) == 2
    assert '0/1' in report._audit_section(rows, 'audit')
    assert '1/1' in report._audit_section(rows, 'audit-resolved')
    db, stats = load_final(final)
    assert len(db) == 108 and stats['resolved'] == 107
    manifest = tmp_path / 'items' / 'v0' / 'manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({'tasks': {}, 'split_counts': {'dev': 0, 'test': 0}}))
    monkeypatch.setattr(report, '_calc_numbers', lambda: None)
    rendered = report.build_report()
    assert '자동 확정 층화 표본 1칸\n\n- 전체: 0/1' in rendered
    assert '넘침 재확인 층화 표본 100칸\n\n- 전체: 1/1' in rendered
    assert '확정 108칸(자동 1 · 재확인 107 · 사람 0)' in rendered


def _llm_cells(n=3):
    return [QueueItem(NO, WHO, 'final_amount_krw', [312000], []) for _ in range(n)]


def _jsonl(*rows):
    return '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows)


def test_parse_readings_ignores_prose_fences_and_blank_lines():
    raw = ('```json\n' + _jsonl({'id': 1, 'value': 312000, 'quote': SECOND}, {'id': 2, 'value': None}) +
           '\n```\n\n종료일 근거의 분류는 해석이 들어간 판단입니다.\n')
    got = overflow.parse_readings(raw, _llm_cells(2))
    assert got == {1: overflow.Reading(312000, SECOND), 2: overflow.Reading(None, '')} and got.bad == 0


def test_parse_readings_nulls_only_the_malformed_missing_or_duplicate_cell():
    raw = _jsonl({'id': 1, 'value': 312000, 'quote': SECOND}, {'id': 2, 'value': 'abc', 'quote': 'x'},
                 {'id': 4, 'value': 1, 'quote': 'x'})
    got = overflow.parse_readings(raw, _llm_cells(3))
    assert got == {1: overflow.Reading(312000, SECOND), 2: overflow.Reading(None, ''),
                   3: overflow.Reading(None, '')} and got.bad == 2
    dup = _jsonl({'id': 1, 'value': 312000, 'quote': SECOND}, {'id': 2, 'value': 312000, 'quote': SECOND},
                 {'id': 2, 'value': 312001, 'quote': SECOND})
    got = overflow.parse_readings(dup, _llm_cells(2))
    assert got == {1: overflow.Reading(312000, SECOND), 2: overflow.Reading(None, '')} and got.bad == 1


def test_parse_readings_fails_only_when_no_usable_row():
    for raw in ('', '해석이 들어간 판단입니다.\n```\n[1, 2]\n```', _jsonl({'id': 9, 'value': 1})):
        with pytest.raises(ValueError):
            overflow.parse_readings(raw, _llm_cells(2))
