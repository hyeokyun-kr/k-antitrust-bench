import argparse
import json
import sys
from pathlib import Path

from . import paths
from .select import load_listing, select_targets
from .corpus import build_working_copy, load_working_copy
from .sections import split_sections

WORK = paths.DATA / 'work'


def cmd_select(_):
    rows = load_listing(paths.source_root() / '03_의결서목록' / '의결서목록.jsonl')
    targets = select_targets(rows)
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / 'targets.jsonl', 'w', encoding='utf-8') as f:
        for t in targets:
            f.write(json.dumps(t, ensure_ascii=False) + '\n')
    print(f'targets: {len(targets)}')


def cmd_build_copy(_):
    rows = load_listing(WORK / 'targets.jsonl')
    n = build_working_copy(rows, WORK / 'decisions.jsonl')
    skipped = load_listing(WORK / 'skipped.jsonl')
    reasons = {}
    for s in skipped:
        reasons[s['reason']] = reasons.get(s['reason'], 0) + 1
    print(f'built: {n}, skipped: {len(skipped)} {reasons}')


def cmd_sections_report(_):
    decs = load_working_copy(WORK / 'decisions.jsonl')
    fields = ['order', 'basic_facts', 'found_facts', 'illegality', 'disposition', 'penalty', 'conclusion']
    empty = {f: [] for f in fields}
    for d in decs:
        s = split_sections(d.text)
        for f in fields:
            if not getattr(s, f).strip():
                empty[f].append(d.decision_no)
    print(f'decisions: {len(decs)}')
    for f in fields:
        print(f'{f}: empty {len(empty[f])} ({len(empty[f]) / len(decs):.1%}) e.g. {empty[f][:5]}')


def cmd_gold_rules(_):
    from .gold_rules import RESP_FIELDS, extract_rules, fill_rates
    from .schema import to_json
    decs = load_working_copy(WORK / 'decisions.jsonl')
    out = paths.DATA / 'gold' / 'rules'
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for d in decs:
        rec = extract_rules(d, split_sections(d.text))
        (out / f'{d.decision_no}.json').write_text(
            json.dumps(to_json(rec), ensure_ascii=False, indent=1), encoding='utf-8')
        recs.append(rec)
    print(f'decisions: {len(recs)}, respondents: {sum(len(r.respondents) for r in recs)} -> {out}')
    print('| 칸 | 채움 | 전체 | 비율 |')
    print('|---|---:|---:|---:|')
    for name, filled, total in fill_rates(recs):
        print(f'| {name} | {filled} | {total} | {filled / total:.1%} |' if total else f'| {name} | 0 | 0 | - |')
    empty = sorted(((sum(f'respondents[{i}].{f}' not in r.evidence for i in range(len(r.respondents))
                         for f in RESP_FIELDS), r.decision_no, len(r.respondents)) for r in recs), reverse=True)
    print('빈 칸이 많은 의결:', ', '.join(f'{no}(빈 칸 {k}, 피심인 {m})' for k, no, m in empty[:5]))


def cmd_gold_llm(a):
    import unicodedata
    from collections import Counter
    from . import gold_llm
    from .schema import to_json
    decs = load_working_copy(WORK / 'decisions.jsonl')
    if a.only:
        want = {unicodedata.normalize('NFC', x) for x in a.only}
        missing = sorted(want - {d.decision_no for d in decs})
        if missing:
            print('작업 사본에 없는 의결:', ', '.join(missing))
        decs = [d for d in decs if d.decision_no in want]
    out = paths.DATA / 'gold' / 'llm'
    out.mkdir(parents=True, exist_ok=True)
    print(f'decisions: {len(decs)}, model: {gold_llm.model_id(a.model)}, workers: {gold_llm.WORKERS}', flush=True)

    def done(r):
        fp = out / f'{r.decision_no}.json'
        if r.status == 'ok':
            fp.write_text(json.dumps(to_json(r.record), ensure_ascii=False, indent=1), encoding='utf-8')
        elif fp.exists():
            fp.unlink()                      # no stale record from an earlier run
        print(f'{r.decision_no}: {r.status}, 시도 {r.attempts}, 탈락 {len(r.dropped)}/{len(r.asserted)}'
              + (f', {r.error}' if r.error else '') + (f', 경고: {r.warning}' if r.warning else ''), flush=True)

    results = gold_llm.extract_many(decs, model=a.model, on_done=done)
    by = Counter(r.status for r in results)
    too_long = [r.decision_no for r in results if r.status == 'too_long']
    print(f'결과: ok {by["ok"]} / {len(results)}, 실패 {by["failed"]}, '
          f'프롬프트가 {gold_llm.MAX_PROMPT_CHARS:,}자 넘음 {len(too_long)} {too_long}')
    short = [r.decision_no for r in results if r.warning]
    if short:
        print(f'피심인 일부만 답한 의결(마지막 시도 결과를 경고와 함께 저장) {len(short)}: {short}')
    ok = [r for r in results if r.status == 'ok']
    n_drop, n_val = sum(len(r.dropped) for r in ok), sum(len(r.asserted) for r in ok)
    print(f'인용 탈락 칸 {n_drop}/{n_val} ({n_drop / n_val:.1%})' if n_val else '인용 탈락 칸 0/0')
    per_field = Counter(k.split('.', 1)[-1] for r in ok for k in r.dropped)
    if per_field:
        print('탈락 칸별:', ', '.join(f'{f} {n}' for f, n in per_field.most_common()))
    tin, tout = sum(r.usage.get('input_tokens', 0) for r in results), sum(r.usage.get('output_tokens', 0) for r in results)
    cost = gold_llm.usd({'input_tokens': tin, 'output_tokens': tout}, a.model)
    print(f'토큰(이 프롬프트들로 한 모든 호출, 캐시에 남은 것 포함): 입력 {tin:,}, 출력 {tout:,} '
          f'(호출 {sum(r.usage.get("calls", 0) for r in results)}회), 비용 ${cost:.2f}')
    run = {'model': gold_llm.model_id(a.model), 'prompt_version': gold_llm.PROMPT_VERSION,
           'results': [{'decision_no': r.decision_no, 'status': r.status, 'attempts': r.attempts,
                        'prompt_chars': r.prompt_chars, 'asserted': len(r.asserted), 'dropped': r.dropped,
                        'error': r.error, 'warning': r.warning, 'usage': r.usage} for r in results]}
    (paths.DATA / 'gold' / 'llm_run.json').write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding='utf-8')


def cmd_reason_freq(_):
    import csv
    import re
    from collections import Counter
    from .codebook import CODEBOOK_DIR, FREQ_CSV, classify_reason
    cnt = Counter()
    for fp in sorted((paths.DATA / 'gold' / 'rules').glob('*.json')):
        for r in json.loads(fp.read_text(encoding='utf-8'))['respondents']:
            for k in ('adj1', 'adj2', 'final_adj'):
                for a in r[k]:
                    cnt[re.sub(r'\s+', ' ', a['reason_text']).strip()] += 1
    CODEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    with open(FREQ_CSV, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['count', 'text'])
        for t, n in cnt.most_common():
            w.writerow([n, t])
    by_code = Counter()
    for t, n in cnt.items():
        by_code[classify_reason(t)] += n
    total = sum(cnt.values())
    print(f'distinct reasons: {len(cnt)}, total: {total} -> {FREQ_CSV}')
    for c, n in by_code.most_common():
        print(f'{c}: {n} ({n / total:.1%})')


def _gold_statuses(decs):
    """compare() for every decision with a rule record and an LLM record, in decision-number order.
    A decision whose LLM run failed (llm_run.json; returned in `llm_failed`) is compared with an empty
    LLM record, so its rule values are still checked; one with no LLM record yet is left out
    (returned in `waiting`) so a batch never holds a half-done decision."""
    from .reconcile import compare, pair_respondents
    from .schema import GoldRecord, from_json
    gold = paths.DATA / 'gold'
    run_fp = gold / 'llm_run.json'
    failed = {r['decision_no'] for r in json.loads(run_fp.read_text(encoding='utf-8'))['results']
              if r['status'] != 'ok'} if run_fp.exists() else set()
    statuses, unpaired, waiting, llm_failed = [], [], [], []
    for d in sorted(decs, key=lambda d: d.decision_no):
        rule_fp, llm_fp = gold / 'rules' / f'{d.decision_no}.json', gold / 'llm' / f'{d.decision_no}.json'
        if not rule_fp.exists():
            continue
        if llm_fp.exists():
            llm = from_json(json.loads(llm_fp.read_text(encoding='utf-8')))
        elif d.decision_no in failed:
            llm = GoldRecord(d.decision_no, None, None, [], {}, 'llm')
            llm_failed.append(d.decision_no)
        else:
            waiting.append(d.decision_no)
            continue
        rule = from_json(json.loads(rule_fp.read_text(encoding='utf-8')))
        if llm.respondents:
            p = pair_respondents(rule, llm)
            unpaired += [(d.decision_no, '규칙', n) for n in p.unpaired_rule]
            unpaired += [(d.decision_no, 'LLM', n) for n in p.unpaired_llm]
        statuses += compare(rule, llm)
    return statuses, unpaired, waiting, llm_failed


def _print_compare(statuses, unpaired, waiting, llm_failed):
    from collections import Counter
    nos = {s.decision_no for s in statuses}
    by = Counter(s.status for s in statuses)
    print(f'비교한 의결 {len(nos)}건, 칸 {len(statuses):,}개: '
          + ', '.join(f'{k} {by[k]:,}' for k in ('agree', 'disagree', 'rule_missing', 'llm_missing', 'both_missing')))
    if waiting:
        print(f'LLM 결과가 아직 없어 뺀 의결 {len(waiting)}건')
    if llm_failed:
        print(f'LLM 추출이 실패해 규칙 값만 확인하는 의결 {len(llm_failed)}건: {llm_failed}')
    if unpaired:
        print(f'짝이 없는 피심인 {len(unpaired)}명: ' + ', '.join(f'{no} {side} {n}' for no, side, n in unpaired[:10])
              + (' …' if len(unpaired) > 10 else ''))


def cmd_verify(a):
    from . import verify_codex
    from .reconcile import to_row
    decs = load_working_copy(WORK / 'decisions.jsonl')
    by_no = {d.decision_no: d for d in decs}
    statuses, unpaired, waiting, llm_failed = _gold_statuses(decs)
    _print_compare(statuses, unpaired, waiting, llm_failed)
    verify_codex.VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    with open(verify_codex.VERIFY_DIR / 'statuses.jsonl', 'w', encoding='utf-8') as f:
        for s in statuses:
            f.write(json.dumps(to_row(s), ensure_ascii=False) + '\n')
    parts = {no: verify_codex.source_parts(by_no[no]) for no in dict.fromkeys(s.decision_no for s in statuses)}
    prompts = verify_codex.make_batch(statuses, parts, batch_size=a.batch_size)
    todo = prompts[:a.batches] if a.batches else prompts
    print(f'배치 {len(prompts)}개 (확인할 칸 {sum(s.status != "both_missing" for s in statuses):,}개), '
          f'이번에 돌릴 배치 {len(todo)}개, 동시 {min(a.workers, verify_codex.MAX_WORKERS)}개', flush=True)

    def done(p, out, err):
        if err:
            print(f'{p.name}: 실패 — {err}', flush=True)
            return
        m = json.loads(out.with_name(out.name.replace('.jsonl', '.meta.json')).read_text(encoding='utf-8'))
        print(f"{p.name}: 의결 {m['decisions']}건, 칸 {m['checks']}개, 원문 {m['section_chars']:,}자, "
              f"답 {m['answered']}개 (빠짐 {len(m['missing_ids'])}), 판정 {m['verdicts']}, JSON 아닌 줄 {m['bad_lines']}, "
              f"codex {m['codex_wall_s']}초" + (' (캐시)' if m['from_cache'] else ''), flush=True)

    results = verify_codex.run_batches(todo, workers=a.workers, on_done=done)
    failed = [p.name for p, _, err in results if err]
    print(f'끝: 성공 {len(results) - len(failed)} / {len(results)}' + (f', 실패 {failed}' if failed else ''))


def cmd_finalize(a):
    from collections import Counter
    from . import verify_codex
    from .corrections import correction_overflow, corrections_dir, load_corrections
    from .reconcile import drop_over_cap, overflow_over_cap, settle, to_row
    decs = load_working_copy(WORK / 'decisions.jsonl')
    by_no = {d.decision_no: d for d in decs}
    statuses, unpaired, waiting, llm_failed = _gold_statuses(decs)
    _print_compare(statuses, unpaired, waiting, llm_failed)
    verdicts, verified = [], set()
    for man in sorted(verify_codex.VERIFY_DIR.glob('batch_*.json')):
        out = man.with_name(man.name.replace('batch_', 'out_').replace('.json', '.jsonl'))
        if out.exists():
            batch_nos, batch_verdicts = verify_codex.checked_verdicts(man, out)
            if verified & batch_nos or batch_nos - by_no.keys():
                raise ValueError(f'{man.name}: unexpected or duplicate verification decisions')
            verdicts.extend(batch_verdicts)
            verified.update(batch_nos)
    all_nos = {s.decision_no for s in statuses}
    todo = [s for s in statuses if s.decision_no in verified]
    final, queue = settle(todo, verdicts, {no: by_no[no].text for no in verified})
    if a.overflow == 'decisions':
        final, queue, dropped = drop_over_cap(final, queue, a.cap)
        overflow = []
    else:
        final, queue, overflow = overflow_over_cap(final, queue, a.cap)
        dropped = []
    out_final, out_queue = paths.DATA / 'gold' / 'final_auto.jsonl', paths.DATA / 'review' / 'queue.jsonl'
    rows = load_corrections(corrections_dir(out_final))
    overflow.extend(correction_overflow(final, rows, {q.key for q in queue + overflow},
                                       {no: by_no[no].text for no in verified}))
    out_queue.parent.mkdir(parents=True, exist_ok=True)
    out_final.parent.mkdir(parents=True, exist_ok=True)
    for fp, rows in ((out_final, final), (out_queue, queue)):
        with open(fp, 'w', encoding='utf-8') as f:
            for x in rows:
                f.write(json.dumps(to_row(x), ensure_ascii=False) + '\n')
    if overflow or a.overflow == 'fields':
        with open(out_queue.parent / 'overflow.jsonl', 'w', encoding='utf-8') as f:
            for x in overflow:
                f.write(json.dumps(to_row(x), ensure_ascii=False) + '\n')
    else:
        (out_queue.parent / 'overflow.jsonl').unlink(missing_ok=True)       # no stale file from a fields run
    (out_queue.parent / 'dropped_decisions.json').write_text(json.dumps(dropped, ensure_ascii=False, indent=1),
                                                            encoding='utf-8')
    print(f'검증 끝난 의결 {len(verified & all_nos)} / {len(all_nos)}건 (검증 전인 의결은 이번 확정에서 뺌), '
          f'판정 {len(verdicts):,}개 {dict(Counter(v.verdict for v in verdicts))}')
    auto_keys, queue_keys = {f.key for f in final}, {q.key for q in queue}
    out_keys = {s.key for s in todo if s.decision_no in {d["decision_no"] for d in dropped}}
    print('| 상태 | 칸 | 자동 확정 | 대기열 | 뺀 의결 |')
    print('|---|---:|---:|---:|---:|')
    for st in ('agree', 'disagree', 'rule_missing', 'llm_missing'):
        ks = [s.key for s in todo if s.status == st]
        print(f'| {st} | {len(ks):,} | {sum(k in auto_keys for k in ks):,} | {sum(k in queue_keys for k in ks):,} | '
              f'{sum(k in out_keys for k in ks):,} |')
    print(f'자동 확정 칸 {len(final):,} -> {out_final}')
    print(f'대기열 {len(queue)} (상한 {a.cap}) -> {out_queue}')
    if overflow or a.overflow == 'fields':
        print(f'넘친 칸 {len(overflow)} (모름으로 둠, 의결 {len({q.decision_no for q in overflow})}건에 걸침) '
              f'-> {out_queue.parent / "overflow.jsonl"}')
    print(f'뺀 의결서 {len(dropped)}건 (대기열 {sum(d["queue_items"] for d in dropped)}, '
          f'자동 확정 칸 {sum(d["auto_fields"] for d in dropped)}) -> {out_queue.parent / "dropped_decisions.json"}')


GUIDE = """# 사람 검토 안내

화면 파일(HTML)은 이 폴더에 있습니다. 더블클릭하면 브라우저(크롬 권장)에서 열립니다. 인터넷은 필요 없습니다.

## 순서
1. 판정 묶음 먼저: {adj_files} ({adj_n}건)
   - 자동 대조가 갈린 칸입니다. 원문(왼쪽, 인용한 곳은 노란색)을 보고 맞는 값을 큰 버튼으로 고릅니다.
   - 후보가 모두 틀리면 '직접 입력', 원문만으로 정할 수 없으면 '원문으로 정할 수 없음'을 누릅니다.
2. 감사 묶음 다음: {aud_files} ({aud_n}건)
   - 자동 확정된 값을 무작위로 뽑아 다시 보는 것입니다. 값 하나를 보고 1~5번(맞음 / 정답 추출 오류 / 입력에 답 누출 / 사실만으로 답이 안 정해짐 / 정답이 여럿) 중 하나를 누릅니다.
   - 문항 오류(3~5번)는 실제 입력과 채점 필드를 펼쳐 본 뒤 대상 문항을 골라 표시합니다.
   - 이 결과로 자동 확정의 오류율을 재므로, 대충 넘기지 말고 원문과 꼭 대조해 주세요.
{resolved_guide}
## 걸리는 시간
한 묶음(50건)에 약 50~100분입니다. 한 번에 한 묶음씩, 주 2~3시간 안에서 나눠 하면 됩니다.

## 저장
- 버튼을 누르면 바로 다음 건으로 넘어가고, 진행 상황은 이 브라우저에 자동 저장됩니다(같은 파일을 같은 브라우저에서 다시 열면 이어서 합니다. 시크릿 창이나 다른 브라우저에서는 이어지지 않습니다).
- 묶음을 끝냈거나 쉬기 전에 '결과 내려받기'를 눌러 JSON 파일을 받습니다(파일 이름: 판정_001_결과.json 등). 중간에 받아도 되고, 다시 받으면 덮어씁니다.
- 받은 JSON 파일은 이 폴더(data/review/results/)에 넣어 주세요.
"""


def cmd_review_html(a):
    import unicodedata
    from . import review
    from .corrections import documents_for, load_final
    from .reconcile import FinalField, QueueItem, to_row
    rev = paths.DATA / 'review'
    final_path = paths.DATA / 'gold' / 'final_auto.jsonl'
    audit = a.mode != 'adjudicate'
    resolved = a.mode == 'audit-resolved'
    sample_paths = {'adjudicate': review.QUEUE_FROZEN, 'audit': review.AUDIT_SAMPLE,
                    'audit-resolved': review.RESOLVED_SAMPLE}
    frozen = rev / sample_paths[a.mode]
    use_frozen = frozen.is_file() and not a.resample
    if not use_frozen and not a.resample and review.bundle_files(rev, a.mode):
        raise SystemExit(f'{a.mode} 묶음이 있지만 고정 파일 {frozen.name}이 없습니다. '
                         '고정 파일을 복구하거나, 다시 뽑으려면 --resample을 지정하세요.')
    final, _ = load_final(final_path)
    documents = documents_for(final_path)
    queue_path = rev / 'queue.jsonl'
    queue = review.load_rows(queue_path, QueueItem) if queue_path.is_file() else []
    if use_frozen:
        items = review.load_rows(frozen, FinalField if audit else QueueItem)
    else:
        if not audit and not queue_path.is_file():
            raise SystemExit('판정 대기열 파일을 찾을 수 없습니다.')
        default_n = 100 if resolved else 300
        exclude = {q.key for q in review.review_queue(queue_path)} if a.mode == 'audit' else set()
        items = review.sample_audit(final, n=a.n if a.n is not None else default_n, exclude=exclude,
                                    documents=documents, source='resolved' if resolved else 'auto') if audit else queue
    if not items:
        print(f'{a.mode}: 검토할 칸이 0건입니다. 기존 묶음과 고정 파일을 유지합니다.')
        return
    if not use_frozen:
        review.write_human(frozen, [to_row(x) for x in items])
    current = {q.key: q for q in queue} if not audit else {}
    for f in final:
        if resolved and f.source != 'resolved' or not audit and f.source == 'human' and f.key in current:
            continue
        current[f.key] = f
    nos = {i.decision_no for i in items if not audit or i.key in current}
    decs = {d.decision_no: d for d in load_working_copy(WORK / 'decisions.jsonl') if d.decision_no in nos}
    inputs = {}
    if audit:
        from .grader import load_items
        inputs = review.audit_item_inputs(load_items(paths.DATA / 'items' / 'v0', include_excluded=True), documents)
    files = review.write_bundles(items, decs, rev, a.mode, item_inputs=inputs,
                                 documents=documents, current=current)
    print(f'{a.mode}: {len(items)}건 -> 묶음 {len(files)}개 ' + ', '.join(p.name for p in files))
    print(f'현재 DB에 없음 {sum(i.key not in current for i in items)}건')
    if not audit:
        print(f'이미 자동 확정됨 {sum(isinstance(f := current.get(i.key), FinalField) and f.source == "auto" for i in items)}건')
    # The guide names the bundles that exist now.
    def names(mode):
        fs = review.bundle_files(rev, mode)
        return ', '.join(unicodedata.normalize('NFC', p.name) for p in fs)
    adj, aud, res = (names(mode) for mode in sample_paths)
    fixed_queue, fixed_audit = rev / review.QUEUE_FROZEN, rev / review.AUDIT_SAMPLE
    n_adj = len(review.load_rows(fixed_queue, QueueItem)) if fixed_queue.is_file() else len(queue)
    n_aud = len(review.load_rows(fixed_audit, FinalField)) if fixed_audit.is_file() else 0
    fixed_resolved = rev / review.RESOLVED_SAMPLE
    n_res = len(review.load_rows(fixed_resolved, FinalField)) if fixed_resolved.is_file() else 0
    resolved_guide = f'3. 재확인층 감사 묶음: {res} ({n_res}건)\n   - 같은 방법으로 재확인층 값을 원문과 대조합니다.\n' if res else ''
    (rev / '00_안내.md').write_text(GUIDE.format(adj_files=adj or '(아직 없음)', adj_n=n_adj,
                                                aud_files=aud or '(아직 없음)', aud_n=n_aud,
                                                resolved_guide=resolved_guide), encoding='utf-8')


def cmd_calc_cases(_):
    """Calculator reproduction cases (R5): rules = LLM on sales, rate and final amount."""
    from .calculator import compute_penalty, ruleset_for
    from .repro_cases import CASES_PATH, MANUAL_PATH, build_disclosed_cases, load_manual, write_cases
    from .schema import from_json
    decs = load_working_copy(WORK / 'decisions.jsonl')
    gold, pairs = paths.DATA / 'gold', []
    for d in sorted(decs, key=lambda d: d.decision_no):
        rule_fp, llm_fp = gold / 'rules' / f'{d.decision_no}.json', gold / 'llm' / f'{d.decision_no}.json'
        if rule_fp.exists() and llm_fp.exists():
            pairs.append((from_json(json.loads(rule_fp.read_text(encoding='utf-8'))),
                          from_json(json.loads(llm_fp.read_text(encoding='utf-8')))))
    manual = load_manual()
    cases, left = build_disclosed_cases(pairs, {d.decision_no: d.text for d in decs},
                                        {d.decision_no: d.date for d in decs}, manual)
    write_cases(cases)
    match = {c.key for c in cases
             if compute_penalty(**c.inputs, rules=ruleset_for(c.date)).final == c.final_amount_krw}
    kept = [c for c in cases if not c.excluded]
    print(f'의결 {len(pairs)}건 -> 사례 {len(cases)}건 ({CASES_PATH.name}), 원문 확인 {len(manual)}건 ({MANUAL_PATH.name}), '
          f'뺀 후보: 인용이 원문에 없음 {left["quote_not_in_source"]}, 조정 목록 원문 미확인 {left["not_read"]}')
    print(f'재현율(빼기 전) {len(match)}/{len(cases)}, 재현율(뺀 뒤) {sum(c.key in match for c in kept)}/{len(kept)} '
          f'(뺀 사례 {len(cases) - len(kept)}건)')
    for c in cases:
        if c.key not in match and not c.excluded:
            print(f'  안 맞음: {c.key}')


def cmd_split(a):
    """Dev/test split over the whole working copy (R34-R39); --freeze writes data/splits/v0.json once.
    Decisions with an identical item input under the confirmed DB (built once with a provisional split)
    are joined into one split unit."""
    from collections import Counter
    from . import items
    decs = load_working_copy(WORK / 'decisions.jsonl')
    links, final = [], paths.DATA / 'gold' / 'final_auto.jsonl'
    if final.exists():
        db, _ = items.load_db(final)
        _, st = items.build_items(db, {d.decision_no: d for d in decs}, split=items.make_split(decs))
        links = sorted({(g[0], n) for g in st['identical_inputs'] for n in g[1:]})
        print(f'확정 DB로 같은 입력을 가진 의결 묶음 {len(st["identical_inputs"])}개 -> 잇기 {len(links)}쌍', flush=True)
    if a.freeze:
        try:
            sp = items.freeze_split(decs, a.out, force=a.force, links=links)
        except FileExistsError as e:
            raise SystemExit(f'덮어쓰지 않음: {e}')
        print(f'고정함 -> {a.out}')
    else:
        sp = items.make_split(decs, links=links)
        if Path(a.out).exists():
            print('고정된 파일과 ' + ('같음' if items.load_split(a.out) == sp else '다름') + f': {a.out}')
    dev = sum(v == 'dev' for v in sp['split'].values())
    print(f"의결 {sp['decisions']}건: dev {dev}, test {sp['decisions'] - dev}; 한 의결서 여러 번호 {len(sp['documents'])}묶음 "
          f"({sum(map(len, sp['documents']))}번호), 같은 사건번호 {len(sp['same_case'])}묶음, 비슷한 의결 잇기 "
          f"{dict(Counter(x[2] for x in sp['near_duplicates']))}, 연속 입찰 잇기 "
          f"{dict(Counter(x[2] for x in sp['serial_bids']))}, 분할 단위(2건 이상) {len(sp['units'])}개, "
          f"dev 고정 {len(sp['pinned_dev'])}건")
    years = sorted({n[2:6] for n in sp['split']})
    print('연도별 dev/test: ' + ', '.join(f"{y} {sum(v == 'dev' for n, v in sp['split'].items() if n[2:6] == y)}/"
                                         f"{sum(v == 'test' for n, v in sp['split'].items() if n[2:6] == y)}" for y in years))
    straddle = [u for u in sp['units'] if len({sp['split'][n] for n in u}) > 1]
    cross = [(x, b, v) for x, b, v in items.facts_overlaps({d.decision_no: items.facts_shingles(d.text) for d in decs},
                                                            least=0.0) if sp['split'][x] != sp['split'][b]]
    top = max(cross, key=lambda t: t[2], default=None)
    print(f'점검: 두 쪽에 걸친 단위 {len(straddle)}개; dev와 test 사이 사실 부분 최대 겹침 '
          + (f'{top[2]:.3f} ({top[0]}–{top[1]})' if top else '없음'))


def cmd_self_check(a):
    """Self-check: every item's own answer fed back as the response (plain, wrapped, T5 +1 원)."""
    from . import grader
    res = grader.self_check(grader.load_items(a.items))
    names = {'plain': '정답 JSON 그대로', 'wrapped': '설명글 + ```json 울타리', 't5_off_by_one': 'T5 final +1원(0%여야 함)'}
    bad = False
    for v, rows in res.items():
        print(f'## {names[v]}')
        print('| 과제 | 문제 수 | 정답 | 정답률 | parse_fail |')
        print('|---|---:|---:|---:|---:|')
        for t, r in rows.items():
            print(f"| {t} | {r['items']} | {r['correct']} | {r['correct'] / r['items']:.1%} | {r['parse_fail']} |")
            want = 0 if v == 't5_off_by_one' else r['items']
            bad |= r['correct'] != want or (v != 't5_off_by_one' and r['parse_fail'] > 0)
        if 'T1' in rows:
            t1 = rows['T1']
            counts = ' · '.join(f'{k} {t1[k]}/{t1["items"]} ({t1[k] / t1["items"]:.1%})' for k in ('mapped', 'exact'))
            print(f'T1 {counts}')
            bad |= any(t1[k] != t1['items'] for k in ('mapped', 'exact'))
        print()
    print('통과' if not bad and res['plain'] else '실패')
    if bad or not res['plain']:
        sys.exit(1)


def cmd_import_review(_):
    from . import review
    from .corrections import documents_for
    from .reconcile import FinalField, QueueItem
    rev, gold = paths.DATA / 'review', paths.DATA / 'gold'
    files = sorted((rev / 'results').glob('*.json'))
    queue_path, audit_path = rev / 'queue.jsonl', rev / review.AUDIT_SAMPLE
    queue = review.review_queue(queue_path)
    audit = review.load_rows(audit_path, FinalField) if audit_path.is_file() else []
    res_path = rev / review.RESOLVED_SAMPLE
    resolved = review.load_rows(res_path, FinalField) if res_path.is_file() else []
    if files and not any(p.is_file() for p in (queue_path, rev / review.QUEUE_FROZEN, audit_path, res_path)):
        raise SystemExit('판정 대기열과 감사 표본 파일을 찾을 수 없습니다.')
    texts = {d.decision_no: d.text for d in load_working_copy(WORK / 'decisions.jsonl')} if files else {}
    rows, errors = review.resolve_reviews(files, queue, audit, documents_for(gold / 'final_auto.jsonl'), texts,
                                          audit_resolved=resolved)
    out = gold / 'human.jsonl'
    review.write_human(out, rows)
    print(f'판정 결과 {len(files)}파일 · 유효 {len(rows)}건 · 키 불일치 {errors["unmatched"]}건 · '
          f'해석할 수 없는 결과 {errors["unparsed"]}건 -> {out}')


def cmd_items(a):
    """Benchmark items T1-T5 from the confirmed DB (+ review results) -> data/items/v0/."""
    from . import items
    decs = {d.decision_no: d for d in load_working_copy(WORK / 'decisions.jsonl')}
    db, db_stats = items.load_db(paths.DATA / 'gold' / 'final_auto.jsonl', a.results or [],
                                 paths.DATA / 'review' / 'queue.jsonl', texts={no: d.text for no, d in decs.items()})
    its, stats = items.build_items(db, decs, item_reviews=db_stats['item_reviews'])
    man = items.write_items(its, stats, db_stats, a.out)
    shown = {k: v for k, v in man.items() if k != 'split'}
    print(json.dumps(shown, ensure_ascii=False, indent=1))
    print(f'문제 {len(its):,}개 -> {a.out} (과제별 jsonl, manifest.json; 분할 지도는 manifest의 split)')
    empty = [t for t in items.TASKS if not man['tasks'][t]['items']]
    if empty:
        print(f'문제가 0개인 과제: {empty}')


def cmd_derive(a):
    from . import grader, item_sets, perturb, probes, rules_variant
    from .items import load_split

    try:
        if a.refresh_gold:
            if a.kind not in item_sets.GOLD_KEPT:
                raise ValueError(f'--refresh-gold는 {", ".join(item_sets.GOLD_KEPT)} 묶음에만 씁니다.')
            base = {item.item_id: item for item in grader.iter_items(include_excluded=True)}
            item_sets.check_base_counts(base)       # 원래 과제 파일이 빠지거나 덜 쓰였으면 멈춤
            item_sets.check_set_counts(a.kind)      # 파생 과제 파일이 빠지거나 덜 읽혔으면 멈춤(--dry-run에서도)
            print(f'원래 문항 {len(base):,}개에서 {a.kind} 묶음의 정답을 다시 받음')
            if not a.dry_run:
                n = item_sets.refresh_gold(a.kind, base)
                print(f"정답 다시 받음 · 문항 {n['items']:,} · 정답 바뀜 {n['answer_changed']:,} · "
                      f"meta 바뀜 {n['meta_changed']:,} · 원래 문항 없어 뺌 {n['base_missing']:,}")
            return
        if a.kind == 'mem':
            split_file = load_split()
            decisions = {no: None for no, split in split_file['split'].items() if split == 'dev'}
            base, dates = [], {}
            for item in grader.iter_items(include_excluded=True):
                if not item.meta.get('excluded_by_review'):
                    dates[item.decision_no] = item.decision_date
                if item.meta.get('split') == 'dev':
                    base.append(item)
            built, stats = probes.build_probes(decisions, base, sibling_groups=split_file.get('units', ()))
            stats['m1_month_baseline'] = probes.m1_month_number_baseline(built, dates)
            sets = {'mem': (built, stats)}
            print(f'개발 세트 의결번호 {len(decisions):,}개')
        else:
            source = grader.iter_items(tasks=rules_variant.TASKS) if a.kind == 'rules' else grader.iter_items()
            base = [item for item in source if item.meta.get('split') == 'dev'
                    and (a.kind in ('names', 'all') or not item.meta.get('long'))]
            sets = (rules_variant.build_rules_sets(base) if a.kind == 'rules'
                    else {a.kind: perturb.build_set(a.kind, base)})
        reasons = {
            'region_survived': '원래 지역이 남음', 'name_survived': '원래 이름이 남음', 'name_pool': '쓸 수 있는 가상 회사 이름이 부족함',
            'boundary': '법이나 고시 시행일을 넘음', 'future': '옮긴 날짜가 오늘(UTC) 이후임',
            'date_count': '날짜 수가 맞지 않음', 'leak': '입력에서 정답이 드러남',
            'year_unsure': '연도 없는 날짜의 해를 알 수 없음', 'stale_date': '원래 날짜가 남을 수 있음',
            'invalid_day': '옮긴 달에 해당 날짜가 없음', 'year_rollover': '연도 없는 날짜의 해가 바뀜',
            'money_table': '금액 표의 범위나 금액 칸을 알 수 없음', 'no_change': '바뀐 내용이 없음',
            'rules_mismatch': '원래 고시와 정답을 확인할 수 없음',
            'no_bite': '최종 금액을 바꾸는 가상 규칙이 없음', 'zero': '가상 규칙의 최종 금액이 0원임',
            'no_base_item': '쓸 수 있는 원래 문항이 없음', 'no_names': '확인할 수 있는 피심인 이름이 없음',
            'no_t1': '쓸 수 있는 T1 문항이 없음', 'no_m2_window': '이어 쓸 문장 구간이 없음',
            'no_m3_window': '사실 부분에 쓸 수 있는 문장 구간이 없음',
            'no_m3_distractors': '조건에 맞는 다른 의결서 세 건의 보기가 없음',
        }
        for name, (items, stats) in sets.items():
            print(f'{name} 묶음 · 만든 문항 수 / 원래 문항 수')
            for task, count in stats['original'].items():
                print(f'{task} {stats["made"][task]:,}/{count:,}')
            print(f'합계 {len(items):,}/{sum(stats["original"].values()):,}')
            if 'biting' in stats:
                print('최종 금액을 바꾼 규칙별 문항 수')
                for key, count in stats['biting'].items():
                    print(f'  {key} {count:,}개')
            print(f'건너뛴 문항 {sum(stats["skipped"].values()):,}개')
            for reason, count in sorted(stats['skipped'].items(), key=lambda entry: (-entry[1], entry[0])):
                label = reasons.get(reason)
                print(f'  {reason} {count:,}개' + (f' · {label}' if label else ''))
            if name == 'mem':
                solvers = {'year_cue': '연도 단서', 'length': '길이'}
                for solver, label in solvers.items():
                    print(f'M3 {label} {stats["diff_solver_accuracy"][solver]:.2%}')
                control = stats['control_lcs']
                print(f'M2 control_lcs 중앙값 {control["median"]:g} · p90 {control["p90"]} · '
                      f'최댓값 {control["max"]} · 50 이상 {control["at_least_50"]}개')
                guesses = stats['m1_guess_baseline']
                print('M1 흔한 이름으로 맞히는 비율 · '
                      + ' · '.join(f'{k}개 {guesses[f"top_{k}"]:.2%}' for k in (1, 3, 5)))
            if not a.dry_run:
                print(f'저장 폴더 {item_sets.write_set(name, items, stats)}')
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


def cmd_fix_articles(a):
    """R43: re-decide the auto articles cells that mix 19-* and 40-* (LLM + blind codex, code compares)."""
    import unicodedata
    from . import articles_fix
    from .review import load_rows
    from .reconcile import FinalField
    final = load_rows(paths.DATA / 'gold' / 'final_auto.jsonl', FinalField)      # pre-correction record
    only = {unicodedata.normalize('NFC', x) for x in a.only} if a.only else None
    decs = {d.decision_no: d for d in load_working_copy(WORK / 'decisions.jsonl')
            if only is None or d.decision_no in only}
    cells = articles_fix.target_cells([f for f in final if f.decision_no in decs], decs)
    nos = {c.decision_no for c in cells}
    print(f'적용 조문 재검토 {len(cells)}칸(의결 {len(nos)}건), 모델 {articles_fix.gold_llm.model_id(articles_fix.MODEL)}', flush=True)
    def done(step, r):
        if step == 'llm':
            print(f'{r.decision_no} LLM: 시도 {r.llm_attempts}' + (f', {r.llm_error}' if r.llm_error else ''), flush=True)
        else:
            print(f'{r.decision_no} codex: ' + ('캐시' if r.verifier_from_cache else '실행')
                  + (f', {r.verifier_error}' if r.verifier_error else ''), flush=True)

    out = articles_fix.CORRECTIONS_PATH if only is None else articles_fix.WORK_DIR / 'trial' / articles_fix.CORRECTIONS_PATH.name
    over = articles_fix.OVERFLOW_PATH if only is None else articles_fix.WORK_DIR / 'trial' / 'overflow.jsonl'
    if only is not None:
        print(f'--only 시험 실행: 결과는 {out.parent}에만 씀(확정 DB의 고침 층과 넘침 파일은 그대로)')
    try:
        _, st = articles_fix.run_fix(final, decs, out, over, only=only, on_done=done)
    except RuntimeError as e:
        raise SystemExit(str(e))
    print(json.dumps(st, ensure_ascii=False, indent=1))
    print(f'고침 {out}\n넘침 {over}')


def cmd_report(a):
    from . import report
    n = report.write_db()
    report.write_report(run_log=a.run_log)
    print(f'의결서DB {n}줄 -> {report.DB_CSV}\n보고서 -> {report.REPORT_PATH}')


def cmd_resolve_overflow(a):
    from . import overflow
    data = paths.DATA
    final_path = data / 'gold' / 'final_auto.jsonl'
    cells, decisions = overflow.load_targets(data / 'review' / 'overflow.jsonl', WORK / 'decisions.jsonl', final_path)
    batches = overflow.plan(cells, decisions)
    pending = overflow.pending_batches(batches, final_path)
    size = overflow.estimate(pending)
    print(f'넘침 재확인 {size["cells"]:,}칸 · 의결 {size["decisions"]:,}건 · '
          f'지시문 LLM {size["llm_chars"]:,}자 / codex {size["codex_chars"]:,}자', flush=True)
    print(f'codex 호출 약 {size["codex_calls"]:,}회 · 예상 {size["codex_minutes"]:,}분 '
          f'(묶음당 {overflow.CODEX_MINUTES_PER_BATCH}분, 동시 {overflow.verify_codex.MAX_WORKERS}개, 캐시 미반영)',
          flush=True)
    if len(pending) != len(batches):
        print(f'이전 실행에서 완료된 의결 {len(batches) - len(pending):,}건은 건너뜁니다.', flush=True)
    print(f'Opus 5.5 예상 비용 ${size["usd"]:.2f} · 입력 약 {size["input_tokens"]:,} 토큰($4/M) · '
          f'출력 약 {size["output_tokens"]:,} 토큰($20/M) · 캐시 미반영', flush=True)
    if a.estimate:
        return
    try:
        counts = overflow.run(batches, decisions, final_path, data / 'verify' / overflow.VERSION,
                              on_done=lambda no, n: print(f'{no} {n}칸 읽기 완료', flush=True),
                              on_error=lambda message: print(message, file=sys.stderr, flush=True))
    except RuntimeError as e:
        raise SystemExit(str(e)) from None
    print(f'재확인 확정 {counts["resolved"]:,}칸 · 모름 {counts["completed_cells"] - counts["resolved"]:,}칸 · '
          f'실패 {counts["failed_batches"]:,}묶음 / 의결 {counts["failed_decisions"]:,}건 / {counts["failed_cells"]:,}칸')
    print(json.dumps(counts, ensure_ascii=False))
    if counts['failed_decisions']:
        raise SystemExit(1)


def cmd_eval_ping(a):
    from .models import REGISTRY, available
    from .providers import ModelMismatch, Prompt, ProviderError, call

    spec = REGISTRY[a.model]
    if spec not in available():
        raise SystemExit('이 모델을 쓰는 데 필요한 설정이 없습니다.')
    prompt = Prompt(system='짧은 JSON으로 답해.', cached_prefix='연결 확인용 문장이다.',
                    question='{"ok": true}로 답해.')
    try:
        c = call(spec, prompt, max_tokens=128)
    except (ModelMismatch, ProviderError) as e:
        raise SystemExit(str(e)) from None
    print(f'응답 모델(served_model) {c.served_model} · 종료 사유 {c.stop_reason}')
    print(f'토큰 입력 {c.input_tokens} · 출력 {c.output_tokens} · 캐시 읽기 {c.cache_read_tokens} '
          f'· 캐시 쓰기 {c.cache_write_tokens} · 비용 ${c.cost_usd:.6f}')


def cmd_eval_prompt(a):
    from . import items as items_mod
    from . import refs
    from .eval_prompts import template_hash
    from .eval_tasks import prompt as build_prompt
    from .items import Item

    if a.all and a.out is None:
        raise SystemExit('--all에는 --out 파일 경로가 필요합니다.')
    try:
        rows = (items_mod.ITEMS_DIR / f'{a.task}.jsonl').open(encoding='utf-8')
    except FileNotFoundError:
        raise SystemExit('이 과제의 문항 파일이 없습니다.') from None
    if a.all:
        with rows:
            count = _write_prompts(rows, a.variant, a.mode, a.out)
        print(f'{a.task} {a.variant}판 {a.mode} 지시문 {count:,}개 -> {a.out}')
        return

    with rows:
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row['meta']
            if meta['split'] == 'dev' and not (meta.get('long') or meta.get('excluded_by_review')):
                item = Item(**row)
                prompt = build_prompt(item, a.variant, a.mode, refs.refs_for(item) if a.mode == 'open' else None)
                break
        else:
            raise SystemExit('출력할 개발 세트 문항이 없습니다.')

    if a.show:
        print('\n\n'.join((prompt.system, prompt.cached_prefix, prompt.question)))
    else:
        print(f'지시문 파일 SHA-256 {template_hash()}')
        print(f'{a.task} {a.variant}판 {a.mode} · 지시문 {len(prompt.system)}자 · '
              f'공통 자료 {len(prompt.cached_prefix)}자 · 문항 {len(prompt.question)}자')


def _write_prompts(rows, variant: str, mode: str, out: Path) -> int:
    """One JSON line per published development item (not left out by review): the prompt as the evaluation sends
    it (system, user = shared part + question), the prompt hash the saved runs record, and whether the item is one
    of the long ones the baseline runs skipped."""
    from . import eval_run, refs
    from .eval_tasks import prompt as build_prompt
    from .items import Item

    lines = []
    for line in rows:
        if not line.strip():
            continue
        item = Item(**json.loads(line))
        if item.meta.get('split') != 'dev' or item.meta.get('excluded_by_review'):
            continue
        prompt = build_prompt(item, variant, mode, refs.refs_for(item) if mode == 'open' else None)
        user = f'{prompt.cached_prefix}\n\n{prompt.question}' if prompt.cached_prefix else prompt.question
        lines.append(json.dumps(dict(item_id=item.item_id, task=item.task, variant=variant, mode=mode,
                                     long=bool(item.meta.get('long')), system=prompt.system, user=user,
                                     prompt_sha256=eval_run._fingerprints('', prompt)['prompt_sha256']),
                                ensure_ascii=False) + '\n')
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(''.join(lines), encoding='utf-8')
    return len(lines)


def cmd_test_lock(a):
    from . import testlock

    try:
        if a.write:
            lock = testlock.write_lock(force=a.force)
            print(f'시험 세트 잠금 저장 · 문항 {len(lock["items"]):,}개 · SHA-256 {lock["sha256"]}')
        else:
            items = testlock.load_checked_items()
            print(f'시험 세트 잠금 확인 · 문항 {len(items):,}개')
    except (OSError, ValueError, testlock.TestLocked, testlock.TestChanged) as error:
        raise SystemExit(str(error)) from None


def cmd_eval(a):
    from . import eval_run, eval_tasks, item_sets, models, testlock
    from .eval_prompts import VARIANTS
    from .items import TASKS

    def print_preflight(done, remaining, estimate):
        print(f'문항 {len(plan.items):,}개 · 끝남 {done:,}회 · 남음 {remaining:,}회 · 예상 비용 ${estimate:.4f}',
              flush=True)

    try:
        derived = a.item_set != item_sets.BASE
        if derived and a.split != 'dev':
            raise ValueError('파생 문항 묶음은 개발 세트에서만 평가할 수 있습니다.')
        if derived and a.pilot is not None:
            raise ValueError('비용 시험은 v0 문항 묶음에서만 할 수 있습니다.')
        default_tasks = eval_tasks.PROBE_TASKS if a.item_set == 'mem' else TASKS
        tasks = a.tasks.split(',') if a.tasks is not None else list(default_tasks)
        default_variants = ('A',) if derived or a.pilot is not None else VARIANTS
        variants = tuple(a.variants.split(',')) if a.variants is not None else default_variants
        if a.pilot is None:
            if a.smoke and (a.split != 'dev' or a.per_task is None):
                raise ValueError('smoke에는 개발 세트와 --per-task가 필요합니다.')
            if derived:
                plan = eval_run.plan_set(a.model, a.item_set, tasks, a.per_task, variants, a.mode)
                plan.smoke = a.smoke
            else:
                plan = eval_run.plan_split(a.model, a.split, tasks, a.per_task, variants, a.mode, smoke=a.smoke)
        else:
            if a.split != 'dev' or a.smoke:
                raise ValueError('비용 시험은 개발 세트에서만 할 수 있습니다.')
            if len(tasks) != len(TASKS) or set(tasks) != set(TASKS):
                raise ValueError('비용 시험에는 모든 과제가 필요합니다.')
            plan = eval_run.plan_pilot(a.model, a.pilot, variants, a.mode)
        if not plan.items:
            raise ValueError('평가할 문항이 없습니다.')
        if models.REGISTRY[a.model] not in models.available():
            raise ValueError('이 모델을 쓰는 데 필요한 설정이 없습니다.')
        out = eval_run.run(plan, a.budget_usd, workers=a.workers, on_preflight=print_preflight)
    except (ValueError, testlock.TestLocked, testlock.TestChanged) as error:
        raise SystemExit(str(error)) from None
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    print(f'결과 {out / "results.jsonl"} · 비용 확인액 ${manifest["actual_cost_usd"]:.4f} · '
          f'예산에 센 금액 ${manifest["budget_cost_usd"]:.4f}')
    if manifest['stopped'] == 'budget':
        print('예산을 넘기지 않도록 새 호출을 멈췄습니다.')
    elif manifest['stopped'] == 'budget_preflight':
        print('이미 쓴 금액과 남은 호출의 예상 비용이 예산을 넘어 시작하지 않았습니다.')
    elif manifest['stopped'] == 'errors':
        print('제공자 오류가 다섯 번 이어져 새 호출을 멈췄습니다.')


def cmd_eval_rescore(a):
    from . import eval_run, testlock

    try:
        out = eval_run.rescore(a.run_dir)
    except (OSError, ValueError, testlock.TestLocked, testlock.TestChanged) as error:
        raise SystemExit(str(error)) from None
    print(f'재채점 결과 {out}')


def cmd_eval_backfill_hashes(a):
    from .eval_run import backfill_hashes

    try:
        for folder in a.run_dirs:
            stats = backfill_hashes(folder, write=a.write)
            action = '기록' if a.write else '기록 예정'
            print(f'{folder.name} · 해시 {action} {stats["updated"]:,}줄 · 확인 불가 {stats["missing"]:,}줄')
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None


def cmd_privacy_scan(a):
    from . import grader, privacy, release
    out = a.out
    if out is None:
        out = release.RELEASE_DATA
        if not release.has_private_lists(out):       # a public clone: never create the private lists there
            raise SystemExit('privacy-scan: 비공개 목록 폴더(data/release/)가 없는 곳(공개 저장소)에는 쓰지 않습니다. '
                             '--out으로 다른 폴더를 주세요.')
    items = grader.load_items()
    mine = [it for it in items if it.meta.get('split') == a.split]
    hits = privacy.scan_items(mine)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'privacy_hits.jsonl', 'w', encoding='utf-8') as f:
        for no, hs in sorted(hits.items()):
            for h in hs:
                f.write(json.dumps({'decision_no': no, **h}, ensure_ascii=False) + '\n')
    dropped = sum(1 for it in mine if it.decision_no in hits)
    (out / 'drop_decisions.json').write_text(json.dumps(
        {'decisions': sorted(hits), 'reason': 'natural-person names in facts',
         'items_dropped': dropped, 'dev_items': len(mine)}, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'decisions: {len(hits)}, hits: {sum(len(v) for v in hits.values())}, '
          f'items_dropped/{a.split}_items: {dropped}/{len(mine)}')


def _needs_working_files(cmd: str, shown: str) -> SystemExit:
    return SystemExit(f'{cmd}: 이 명령은 공개판에 없는 작업 파일이 필요합니다({shown}). 원본 저장소에서만 돌아갑니다.')


def _source_drop(cmd: str) -> set[str]:
    """Every removed decision (both drop lists) for the commands that sample development items for a person to read;
    in a public clone (no private lists) the command does not run."""
    from . import release
    if not release.has_private_lists(release.RELEASE_DATA):
        raise _needs_working_files(cmd, 'data/release/')
    return release.load_drop(release.RELEASE_DATA)


def cmd_label_audit_pack(a):
    from . import grader, items, label_audit
    drop = _source_drop('label-audit-pack')
    try:
        decs = {d.decision_no: d for d in load_working_copy(WORK / 'decisions.jsonl')}
        sample = label_audit.sample_items(grader.load_items(items.ITEMS_DIR), a.per_task, a.seed, drop)
        db, _ = items.load_db(paths.DATA / 'gold' / 'final_auto.jsonl', [], paths.DATA / 'review' / 'queue.jsonl',
                              texts={no: d.text for no, d in decs.items()})
        label_audit.write_packets(sample, decs, db, a.out)
    except FileNotFoundError:
        raise                                       # main() says which working file is missing
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
    for task in items.TASKS:
        print(f'{task}: {sum(1 for i in sample if i.task == task)}문항')
    print(f'감사 묶음 {len(sample)}문항 -> {a.out}')


def _spot_name(round_: int) -> str:
    from . import review
    return f'{review.PREFIX["spot"]}_{round_:03d}'


def cmd_spot_pack(a):
    from . import grader, items, label_audit, release, review
    drop = _source_drop('spot-pack')
    name = _spot_name(a.round)
    html_path, cells_path = a.out / f'{name}.html', a.out / f'{name}_cells.json'
    if (a.out / 'spot_results' / f'{name}.jsonl').exists():
        raise SystemExit(f'spot-pack: {name}의 확인 결과를 이미 들였습니다. 다른 --round를 주세요.')
    if (html_path.exists() or cells_path.exists()) and not a.replace:
        raise SystemExit(f'spot-pack: {name} 화면이 이미 있습니다. 다시 만들려면 --replace를 주세요.')
    try:
        decs = {d.decision_no: d for d in load_working_copy(WORK / 'decisions.jsonl')}
        sample = label_audit.sample_items(grader.load_items(items.ITEMS_DIR), 30, label_audit.SEED, drop)
        db, _ = items.load_db(paths.DATA / 'gold' / 'final_auto.jsonl', [], paths.DATA / 'review' / 'queue.jsonl',
                              texts={no: d.text for no, d in decs.items()})
        texts = {no: d.text for no, d in decs.items()}
        cells = review.spot_cells(sample, db, n=a.n, seed=a.seed, texts=texts)
        reps = review.spot_item_ids(sample, db, texts)
        a.out.mkdir(parents=True, exist_ok=True)
        masked = [name for listed in release.load_mask_names(release.RELEASE_DATA).values() for name in listed]
        review.make_review_html(cells, {no: decs[no] for no in {c.decision_no for c in cells} if no in decs},
                                html_path, 'spot', mask_names=masked)
    except FileNotFoundError:
        raise                                       # main() says which working file is missing
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
    sidecar = [{'cell': f'C{i:02d}', 'key': c.key, 'field': c.field, 'value': c.value, 'item_id': reps[c.key]}
               for i, c in enumerate(cells, 1)]
    cells_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=1), encoding='utf-8')
    kinds = {}
    for c in cells:
        kinds[c.field] = kinds.get(c.field, 0) + 1
    print(f'확인 칸 {len(cells)}개, 의결서 {len({c.decision_no for c in cells})}건 -> {html_path}')
    print(', '.join(f'{k} {v}' for k, v in sorted(kinds.items())))
    print(f'화면에서 내려받는 결과 파일: {name}_결과.json (spot-import --round {a.round} --file로 들임)')


def cmd_spot_import(a):
    from . import review
    name = _spot_name(a.round)
    cells_path = a.dir / f'{name}_cells.json'
    try:
        cells = {c['key']: c for c in json.loads(cells_path.read_text(encoding='utf-8'))}
        rows = json.loads(a.file.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    latest = {}
    for r in rows:
        if r.get('key') not in cells:
            raise SystemExit(f'확인 칸에 없는 키: {r.get("key")}')
        if r.get('error_code') not in review.SPOT_CODES:
            raise SystemExit(f'알 수 없는 선택: {r.get("error_code")}')
        old = latest.get(r['key'])
        if old is None or (r.get('reviewed_at') or '') >= (old.get('reviewed_at') or '') and (
                r.get('reviewed_at') or not old.get('reviewed_at')):
            latest[r['key']] = r
    out = [{'cell': cells[k]['cell'], 'key': k, 'field': cells[k]['field'], 'item_id': cells[k]['item_id'],
            'error_code': r['error_code'], 'note': r.get('note', ''), 'reviewed_at': r.get('reviewed_at', '')}
           for k, r in latest.items()]
    out.sort(key=lambda r: r['cell'])
    dest = a.dir / 'spot_results' / f'{name}.jsonl'
    review.write_human(dest, out)
    counts = {c: sum(r['error_code'] == c for r in out) for c in review.SPOT_CODES}
    print(f'{len(out)}/{len(cells)}칸 -> {dest}')
    print(', '.join(f'{review.SPOT_LABELS[c]} {n}' for c, n in counts.items()))


def cmd_label_audit_report(a):
    from . import label_audit
    try:
        packets = [json.loads(x) for x in (a.dir / 'packets.jsonl').read_text(encoding='utf-8').splitlines() if x]
        adj_path = a.dir / 'adjudicated.jsonl'
        adjudicated = [json.loads(x) for x in adj_path.read_text(encoding='utf-8').splitlines() if x] \
            if adj_path.is_file() else []
        claude = label_audit.read_results(a.dir / 'results' / 'claude')
        codex = label_audit.read_results(a.dir / 'results' / 'codex')
        summary = label_audit.summarize(claude, codex, adjudicated, packets)
        defects_path = a.dir / 'input_defects.jsonl'
        defects = [json.loads(x) for x in defects_path.read_text(encoding='utf-8').splitlines() if x] \
            if defects_path.is_file() else []
        from . import release
        details = label_audit.report_details(claude, codex, adjudicated, packets, defects,
                                             label_audit._report_items(a.items), drop=release.checkout_drop())
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(label_audit.report_markdown(summary, details), encoding='utf-8')
    except FileNotFoundError:
        raise                                       # main() says which working file is missing
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
    print(f'{label_audit.summary_line(summary)} -> {a.out}')
    if any(s['pending'] for s in summary.values()):
        print(f"경고: 판정이 끝나지 않은 문항 {sum(s['pending'] for s in summary.values())}개가 보류로 남아 있습니다.")


def cmd_audit_t3(a):
    from . import audit_t3, grader
    from collections import Counter

    counts = Counter()
    try:
        items = grader.iter_items(tasks=audit_t3.TASKS)
        print('분할\t문항\t의결번호\t의결일\t고시 시행일\t정답 등급\t정답 기준율')
        for item, effective in audit_t3.off_table(items):
            split = item.meta['split']
            if a.split is not None and split != a.split:
                continue
            counts[split, item.task] += 1
            print(f'{split}\t{item.item_id}\t{item.decision_no}\t{item.decision_date}\t{effective}\t'
                  f'{item.answer["gravity"]}\t{item.answer["base_rate_pct"]:g}%')
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    for split in [a.split] if a.split else ['dev', 'test']:
        for task in audit_t3.TASKS:
            print(f'{split} {task} · 표 밖 {counts[split, task]:,}문항')


def cmd_eval_report(a):
    from .eval_report import REPORT_PATH, report_runs

    try:
        out = report_runs(a.run_dirs, a.out or REPORT_PATH)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    print(f'개발 세트 보고서 {out}')


def cmd_score(a):
    from . import eval_report
    from . import items as items_mod
    from .grader import load_items
    from .score_preds import format_table, score_file

    try:
        items = {item.item_id: item for item in load_items(a.items)}
        if not items:
            raise ValueError(f'{a.items}에서 문항을 찾지 못함')
        common = eval_report.common_items([], a.common) if a.common else None
        result = score_file(a.preds, items, items_mod.load_split(), common=common)
        if not any(row['answered'] for row in result['tasks'].values()):
            skipped = (f', A판이 아닌 줄 {result["other_variants"]:,}개(--common은 A판만 셈), '
                       f'공통 문항 밖 줄 {result["outside_common"]:,}개' if a.common else '')
            raise ValueError(f'채점한 줄이 없음: 문항 목록에 없는 id {len(result["unknown_ids"])}개, '
                             f'시험 세트 id {len(result["test_ids"])}개, 알 수 없는 variant {result["invalid_variants"]:,}줄, '
                             f'형식이 틀린 줄 {result["malformed"]:,}개{skipped} (개발 세트 문항에 대한 답이 있어야 함)')
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    print(json.dumps(result, ensure_ascii=False, indent=2) if a.json else format_table(result, a.common))


def cmd_eval_cost(a):
    from .eval_cost import REPORT_PATH, report_runs

    try:
        out = report_runs(a.run_dirs, a.out or REPORT_PATH)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    print(f'평가 비용 보고서 {out}')


def cmd_contam_report(a):
    from .contam_report import REPORT_PATH, report

    try:
        out = report(a.run_dirs, a.out or REPORT_PATH)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    print(f'오염 시험 보고서 {out}')


def cmd_results_notes(a):
    from . import results_notes

    try:
        code = results_notes.main(write=a.write, check_only=a.check, doc=a.doc or results_notes.DOC_PATH)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    if code:
        raise SystemExit(code)



def cmd_release_export(a):
    from . import release

    try:
        drop, names = release.load_drop(), release.load_names()     # fail closed: no export without these lists
        mask = release.load_mask_names()
        summary = release.export(a.out, drop=drop, run_ids=release.load_run_ids(), reports=True, mask=mask)
        left = release.files_with_names(a.out, names)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    if left:
        raise SystemExit(f'공개 나무의 파일 {len(left)}개에 금지 이름이 있습니다(release-check로 위치 확인).')
    items = ', '.join(f'{task} {row["items"]:,}' for task, row in summary['items'].items())
    print(f'문항(개발 세트, 뺀 의결서 {len(drop)}건 제외) {sum(r["items"] for r in summary["items"].values()):,}개: {items}')
    for name, counts in summary['derived'].items():
        print(f'파생 묶음 {name}: ' + ', '.join(f'{task} {n:,}' for task, n in counts.items()))
    if summary['quoting_removed']:
        print(f'뺀 의결서의 글을 보기로 쓴 파생 문항 {len(summary["quoting_removed"])}개와 그 응답도 뺌')
    rows = sum(r['rows'] for r in summary['runs'].values())
    total = sum(r['of'] for r in summary['runs'].values())
    print(f'실행 {len(summary["runs"])}개: 응답 {rows:,}/{total:,}줄')
    if summary.get('masked'):
        m = summary['masked']
        print(f'가린 이름: 의결서 {m["decisions"]}건의 {m["names"]}개, 문항 {m["item_rows"]:,}줄(v0 {m["v0_item_rows"]:,}줄)과 '
              f'응답 {m["response_rows"]:,}줄에서 ○로 씀; 가린 문항 가운데 {m["item_rows_with_saved_responses"]:,}줄에 저장된 '
              f'응답 {m["saved_responses_to_masked_rows"]:,}줄(가리기 전 글로 만든 응답)')
    print(f'시험 세트 잠금: {summary["test_lock"]["count"]:,}문항 sha256 {summary["test_lock"]["sha256"]}')
    print(f'규칙·코드북 {summary["rules"]["files"]}개 (뺀 의결서 항목을 지운 파일: {", ".join(summary["rules"]["filtered"]) or "없음"})')
    print(f'평가 보고서 {len(summary["reports"])}개를 공개 나무 안에서 다시 만듦: {", ".join(summary["reports"])}')
    print(f'코드·시험 파일 {summary["code_files"]}개 -> {a.out}')


def cmd_release_check(a):
    from . import release

    try:
        problems, ran = release.check_release(a.tree, secrets=release.load_secrets(a.secrets_env))
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    for line in ran:
        print(f'- {line}')
    for problem in problems:
        print(problem)
    skipped = not release.has_private_lists()
    print(f'문제 {len(problems)}개' + ('(건너뛴 검사 제외)' if skipped else ''))
    if problems:
        raise SystemExit(1)

_FRAMING_REASONS = {
    'missing_source': '의결서 원문 없음',
    'missing_both': '판단 문단과 주장 문단 모두 없음',
    'missing_examiner': '판단 문단만 없음',
    'missing_respondent': '주장 문단만 없음',
    'unsafe': '가린 뒤에도 답이나 식별 정보가 남음',
    'no_control': '두 문단은 있고 길이가 맞는 다른 사건의 사실 설명 없음',
    'long': '입력이 너무 김',
}


def cmd_framing_count(a):
    from .framing import count_pool

    try:
        counts = count_pool(a.split, data_dir=a.data_dir)
    except FileNotFoundError:
        raise                                       # main() says which working file is missing
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    label = '개발 세트에서 여섯 조건 모두 만들 수 있음' if a.split == 'dev' else '시험 세트에서 두 문단 모두 있음'
    print(f'{label} {counts["items"]:,}개 / 의결서 {counts["decisions"]:,}건 / 묶음 {counts["units"]:,}개')
    for key, label in _FRAMING_REASONS.items():
        if key in counts['by_reason']:
            print(f'{label} {counts["by_reason"][key]:,}개')


def cmd_framing_build(a):
    from . import framing, testlock

    if a.pilot and a.split == 'test':
        raise SystemExit('개발·시험 세트의 유료 실행은 관리자 몫입니다. --dry-run으로 실행 조건을 확인하세요.')
    try:
        ready, counts = framing.prepare_experiment(a.split, a.data_dir)
        label = '개발 세트' if a.split == 'dev' else '개발·시험 세트'
        print(f'{label} T3L1 {counts["items"]:,}개 / 의결서 {counts["items_decisions"]:,}건 / '
              f'묶음 {counts["items_units"]:,}개 · 가림 검사를 통과한 두 문단 모두 있음 {counts["both"]:,}개')
        for key, label in _FRAMING_REASONS.items():
            print(f'{label} {counts[key]:,}개')
        print(f'여섯 조건 모두 만들 수 있음 {counts["ready"]:,}개 / 의결서 {counts["ready_decisions"]:,}건 / '
              f'묶음 {counts["ready_units"]:,}개')
        capacity, decisions = framing.pilot_capacity(ready)
        print(f'의결서당 {framing.PILOT_DECISION_CAP}문항 상한을 적용한 시범 후보 '
              f'{capacity:,}개 / 의결서 {decisions:,}건')
        requirement = f'{framing.PILOT_MIN}문항·의결서 {framing.PILOT_MIN_DECISIONS}건 이상'
        if framing.pilot_gate(ready):
            print(f'유료 시범 조건 충족 ({requirement})')
        else:
            print(f'유료 시범 조건 미달 ({requirement})')
        if a.pilot:
            print(f'시범 결과 {framing.run_pilot(ready)}')
    except (OSError, ValueError, testlock.TestLocked, testlock.TestChanged) as error:
        raise SystemExit(str(error)) from None


def cmd_framing_report(a):
    from .framing import REPORT_PATH, report_run

    try:
        out = report_run(a.run_dir, a.out or REPORT_PATH, data_dir=a.data_dir)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    print(f'공정위 판단 이유와 피심인의 과징금 주장 시범 보고서 {out}')


def main(argv=None):
    from .eval_prompts import VARIANTS
    from .item_sets import BASE, SET_NAMES
    from .items import ITEMS_DIR, TASKS
    from .models import REGISTRY
    from .perturb import KINDS

    ap = argparse.ArgumentParser(prog='kab')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('select', help='의결서 목록(KAB_SOURCE_ROOT)에서 대상 의결 고르기(data/work/targets.jsonl)'
                   ).set_defaults(fn=cmd_select)
    sub.add_parser('build-copy', help='고른 의결서 원문으로 작업 사본 만들기(data/work/decisions.jsonl)'
                   ).set_defaults(fn=cmd_build_copy)
    sub.add_parser('sections-report', help='작업 사본의 절(주문·사실·위법성·처분 등) 나누기 결과 집계'
                   ).set_defaults(fn=cmd_sections_report)
    sub.add_parser('gold-rules', help='규칙으로 정답 칸 뽑기(data/gold/rules/), 칸별 채움 비율 표 출력'
                   ).set_defaults(fn=cmd_gold_rules)
    sub.add_parser('reason-freq', help='과징금 조정 사유 문구 빈도와 코드표 분류 집계'
                   ).set_defaults(fn=cmd_reason_freq)
    g = sub.add_parser('gold-llm', help='LLM으로 정답 칸 뽑기(data/gold/llm/, Anthropic API 키 필요)')
    g.add_argument('--only', nargs='+', metavar='의결번호', help='이 의결만 (예: 의결2026-002)')
    g.add_argument('--model', default='sonnet', help='sonnet | opus | haiku | 모델 id')
    g.set_defaults(fn=cmd_gold_llm)
    v = sub.add_parser('verify', help='codex 새 세션이 원문과 다시 대조 (배치마다, 답은 캐시; 설정 폴더는 KAB_CODEX_HOME, 없으면 CODEX_HOME·~/.codex)')
    v.add_argument('--batches', type=int, default=0, metavar='N', help='앞에서부터 N개 배치만 (기본: 전부)')
    v.add_argument('--batch-size', type=int, default=20, help='배치당 의결 수 상한 (원문 80,000자 상한과 함께)')
    v.add_argument('--workers', type=int, default=2, help='동시에 돌릴 codex 수 (최대 2)')
    v.set_defaults(fn=cmd_verify)
    f = sub.add_parser('finalize', help='자동 확정 칸과 사람 판정 대기열로 나눔')
    f.add_argument('--cap', type=int, default=150, help='대기열 상한')
    f.add_argument('--overflow', choices=('fields', 'decisions'), default='fields',
                   help='상한을 넘으면: fields=넘친 대기열 칸만 모름(overflow.jsonl, 기본) / decisions=의결서째 뺌')
    f.set_defaults(fn=cmd_finalize)
    r = sub.add_parser('review-html', help='사람 검토 화면(HTML 묶음, 50건씩) 만들기')
    r.add_argument('--mode', choices=('adjudicate', 'audit', 'audit-resolved'), required=True)
    r.add_argument('--n', type=int, help='감사 표본 크기(기본 자동 300, 재확인 100)')
    r.add_argument('--resample', action='store_true', help='현재 DB에서 표본이나 대기열의 키를 다시 고정')
    r.set_defaults(fn=cmd_review_html)
    sub.add_parser('import-review', help='사람 판정 JSON을 검증해 확정 DB에 반영').set_defaults(fn=cmd_import_review)
    sub.add_parser('calc-cases', help='계산기 재현 사례 만들기(data/rules/재현사례.jsonl)').set_defaults(fn=cmd_calc_cases)
    sp = sub.add_parser('split', help='개발/시험 분할 만들기(작업 사본 전체, 의결서 묶음 단위); --freeze로 data/splits/v0.json에 고정')
    sp.add_argument('--freeze', action='store_true', help='파일로 고정 (없을 때만)')
    sp.add_argument('--force', action='store_true', help='이미 있는 파일을 덮어씀')
    sp.add_argument('--out', type=Path, default=paths.DATA / 'splits' / 'v0.json', help='분할 파일')
    sp.set_defaults(fn=cmd_split)
    tl = sub.add_parser('test-lock', help='시험 세트 문항을 잠그거나 잠금과 대조')
    lock_action = tl.add_mutually_exclusive_group(required=True)
    lock_action.add_argument('--write', action='store_true', help='현재 시험 세트의 문항 해시를 저장')
    lock_action.add_argument('--check', action='store_true', help='현재 시험 세트가 잠금과 같은지 확인')
    tl.add_argument('--force', action='store_true', help='--write로 이미 있는 잠금 파일을 덮어씀')
    tl.set_defaults(fn=cmd_test_lock)
    it = sub.add_parser('items', help='문제 만들기(T1~T5)·누출 검사·개발/시험 분할 -> data/items/v0/')
    it.add_argument('--results', action='append', metavar='판정_결과.json',
                    help='사람 검토 결과 JSON (여러 번 줄 수 있음; 가져온 결과에 이 실행에서 추가)')
    it.add_argument('--out', type=Path, default=paths.DATA / 'items' / 'v0', help='출력 폴더')
    it.set_defaults(fn=cmd_items)
    derive = sub.add_parser('derive', help='개발 세트에서 바꿔 묻기, 다시 풀기, 가상 고시, 외움 시험 문항 만들기')
    derive.add_argument('kind', choices=(*KINDS, 'rules', 'mem'), help='바꿀 항목, 다시 풀기, 고시 규칙 또는 외움 시험')
    derive.add_argument('--dry-run', action='store_true', help='파일을 쓰지 않고 수만 셈')
    derive.add_argument('--refresh-gold', action='store_true',
                        help='새로 만들지 않고 저장된 묶음의 정답·meta만 지금 원래 문항에서 다시 받음(rerun·names·numbers·dates·all)')
    derive.set_defaults(fn=cmd_derive)
    sc = sub.add_parser('self-check', help='채점기 점검: 각 문제의 정답을 응답으로 넣어 채점(모두 100%%여야 함)')
    sc.add_argument('--items', type=Path, default=paths.DATA / 'items' / 'v0', help='문제 폴더')
    sc.set_defaults(fn=cmd_self_check)
    fx = sub.add_parser('fix-articles', help='R43: 혼합 조문과 종기·적용법령과 충돌하는 조문을 다시 정함')
    fx.add_argument('--only', nargs='+', metavar='의결번호', help='이 의결만 시험(결과는 data/verify/articles_mixed_v2/trial/)')
    fx.set_defaults(fn=cmd_fix_articles)
    ro = sub.add_parser('resolve-overflow', help='넘침 칸을 두 독자가 다시 읽어 확정')
    ro.add_argument('--estimate', action='store_true', help='읽을 칸, codex 호출 수·예상 시간과 API 비용만 계산')
    ro.set_defaults(fn=cmd_resolve_overflow)
    rp = sub.add_parser('report', help='의결서 DB(CSV)와 docs/데이터v0_보고.md 만들기')
    rp.add_argument('--run-log', type=Path, help='실행 비용·시간 문장을 옮길 로컬 작업 기록 파일(공개 나무에는 없음)')
    rp.set_defaults(fn=cmd_report)
    ping = sub.add_parser('eval-ping', help='짧은 요청을 보내 평가 모델 연결과 비용 확인')
    ping.add_argument('--model', required=True, choices=REGISTRY, help='확인할 모델 ID')
    ping.set_defaults(fn=cmd_eval_ping)
    ep = sub.add_parser('eval-prompt', help='개발 세트 문항의 평가 지시문 확인')
    ep.add_argument('--task', required=True, choices=TASKS, help='확인할 과제')
    ep.add_argument('--variant', default='A', choices=VARIANTS, help='지시문 판 (기본: A)')
    ep.add_argument('--show', action='store_true', help='지시문 전체 출력')
    ep.add_argument('--all', action='store_true', help='공개 개발 문항 전체의 지시문을 --out 파일(JSONL)로 쓰기')
    ep.add_argument('--mode', choices=('closed', 'open'), default='closed',
                    help='방식 (기본 closed; open은 의결일 시행 법령·고시 발췌를 넣음)')
    ep.add_argument('--out', type=Path, help='--all의 출력 파일')
    ep.set_defaults(fn=cmd_eval_prompt)
    ev = sub.add_parser('eval', help='평가를 실행하고 결과와 비용을 저장')
    ev.add_argument('--model', required=True, choices=REGISTRY, help='평가할 모델 ID')
    ev.add_argument('--split', choices=('dev', 'test'), default='dev', help='문항 분할 (기본 dev)')
    ev.add_argument('--item-set', metavar='NAME', choices=(BASE, *SET_NAMES), default=BASE,
                    help='문항 묶음 (기본 v0, 파생 묶음은 개발 세트만)')
    ev.add_argument('--tasks', help='쉼표로 나눈 과제 목록 (기본 전체)')
    sample = ev.add_mutually_exclusive_group()
    sample.add_argument('--per-task', type=int, help='과제별 표본 수 (기본 전체)')
    sample.add_argument('--pilot', type=int, help='비용 시험의 목표 문항 수 (의결서 단위로 표집)')
    ev.add_argument('--smoke', action='store_true', help='연결·동작 점검 실행으로 기록 (--per-task 필요)')
    ev.add_argument('--variants', help='쉼표로 나눈 지시문 판 (파생 묶음·비용 시험 기본 A, 그 밖의 평가 기본 A,B,C)')
    ev.add_argument('--mode', choices=('closed', 'open'), default='closed', help='닫힌책 또는 열린책 (기본 closed)')
    ev.add_argument('--budget-usd', type=float, required=True, help='실행 예산 (미국 달러). 토큰 수와 가격표로 추산한 비용으로 멈추며, 제공자 청구액의 상한은 아님')
    ev.add_argument('--workers', type=int, default=4, help='동시에 처리할 의결서 수 (기본 4)')
    ev.set_defaults(fn=cmd_eval)
    ers = sub.add_parser('eval-rescore', help='저장한 응답을 현재 정답으로 다시 채점')
    ers.add_argument('run_dir', type=Path, help='평가 결과 폴더')
    ers.set_defaults(fn=cmd_eval_rescore)
    eb = sub.add_parser('eval-backfill-hashes', help='이전 평가 응답에 입력·지시문 해시 채우기')
    eb.add_argument('run_dirs', type=Path, nargs='+', help='평가 결과 폴더')
    eb.add_argument('--write', action='store_true', help='결과 파일에 기록 (기본은 건수만 확인)')
    eb.set_defaults(fn=cmd_eval_backfill_hashes)
    audit = sub.add_parser('audit-t3', help='의결일 고시의 부과기준율표 밖에 있는 T3 정답 확인')
    audit.add_argument('--split', choices=('dev', 'test'), help='확인할 분할 (기본 개발·시험 모두)')
    audit.set_defaults(fn=cmd_audit_t3)
    lp = sub.add_parser('label-audit-pack', help='공개 전 정답 감사에 쓸 무작위 문항 묶음 만들기')
    lp.add_argument('--per-task', type=int, default=30, help='과제별 문항 수 (기본 30)')
    lp.add_argument('--seed', default='20261221', help='무작위 시드 (기본 20261221)')
    lp.add_argument('--out', type=Path, default=paths.DATA / 'review' / 'label_audit', help='묶음 폴더')
    lp.set_defaults(fn=cmd_label_audit_pack)
    sp_ = sub.add_parser('spot-pack', help='사람이 직접 확인할 30칸 화면(확인_00N.html) 만들기: 공개판에 남은 개발 문항만')
    sp_.add_argument('--round', type=int, default=2, help='화면 번호 N (기본 2: 확인_002)')
    sp_.add_argument('--replace', action='store_true', help='결과를 들이지 않은 같은 번호의 화면을 다시 만듦')
    sp_.add_argument('--seed', default='20261221|spot', help='칸 고르기 시드')
    sp_.add_argument('--n', type=int, default=30, help='칸 수 (기본 30)')
    sp_.add_argument('--out', type=Path, default=paths.DATA / 'review' / 'label_audit', help='묶음 폴더')
    sp_.set_defaults(fn=cmd_spot_pack)
    si = sub.add_parser('spot-import', help='사용자 확인 결과 JSON을 검증해 spot_results/에 저장')
    si.add_argument('--file', type=Path, required=True, help='내려받은 확인_00N_결과.json')
    si.add_argument('--round', type=int, default=2, help='화면 번호 N (기본 2: 확인_002)')
    si.add_argument('--dir', type=Path, default=paths.DATA / 'review' / 'label_audit', help='묶음 폴더')
    si.set_defaults(fn=cmd_spot_import)
    lr = sub.add_parser('label-audit-report', help='정답 감사 결과로 docs/label_audit.md 작성')
    lr.add_argument('--dir', type=Path, default=paths.DATA / 'review' / 'label_audit', help='묶음 폴더')
    lr.add_argument('--out', type=Path, default=paths.REPO / 'docs' / 'label_audit.md', help='보고서 파일 경로')
    lr.add_argument('--items', type=Path, default=paths.DATA / 'items' / 'v0',
                    help='고친 정답을 셀 문항 폴더 (기본 data/items/v0)')
    lr.set_defaults(fn=cmd_label_audit_report)
    ps = sub.add_parser('privacy-scan', help='개발 세트 입력의 사람 이름을 찾아 뺄 의결서 목록 작성')
    ps.add_argument('--split', choices=('dev', 'test'), default='dev', help='점검할 분할 (기본 dev)')
    ps.add_argument('--out', type=Path, default=None,
                    help='결과 폴더 (기본: 원본 저장소의 data/release/. 공개 저장소에서는 꼭 주어야 함)')
    ps.set_defaults(fn=cmd_privacy_scan)
    er = sub.add_parser('eval-report', help='저장한 개발 세트 결과로 점수 보고서 작성')
    er.add_argument('run_dirs', type=Path, nargs='*', metavar='평가 폴더',
                    help='평가 결과 폴더 또는 실행 ID (생략하면 docs/평가_실행목록.json)')
    er.add_argument('--out', type=Path, help='보고서 파일 경로 (기본값은 docs/평가_개발세트.md)')
    er.set_defaults(fn=cmd_eval_report)
    sc_ = sub.add_parser('score', help='아무 모델의 답 파일(jsonl)을 개발 세트로 채점')
    sc_.add_argument('--preds', type=Path, required=True, help='답 파일: 한 줄에 item_id, variant, raw(또는 answer)')
    sc_.add_argument('--items', type=Path, default=ITEMS_DIR, help='문항 폴더 (기본 data/items/v0)')
    sc_.add_argument('--json', action='store_true', help='표 대신 JSON 출력')
    sc_.add_argument('--common', nargs='?', const='closed', choices=('closed', 'open'),
                     help='분모를 공통 문항(같은 방식에서 모든 기준 모델에 A판 기록이 있는 문항, README 결과 표와 같은 문항)으로: '
                          'closed(기본) 또는 open')
    sc_.set_defaults(fn=cmd_score)
    ec = sub.add_parser('eval-cost', help='저장한 개발 세트 결과로 비용 보고서 작성')
    ec.add_argument('run_dirs', type=Path, nargs='*', metavar='평가 폴더',
                    help='평가 결과 폴더 또는 실행 ID (생략하면 docs/평가_실행목록.json)')
    ec.add_argument('--out', type=Path, help='보고서 파일 경로 (기본값은 docs/평가_비용.md)')
    ec.set_defaults(fn=cmd_eval_cost)
    cr = sub.add_parser('contam-report', help='저장한 개발 세트 결과로 오염 시험과 열린책 평가 보고서 작성')
    cr.add_argument('run_dirs', type=Path, nargs='*', metavar='평가 폴더',
                    help='평가 결과 폴더 또는 실행 ID (생략하면 docs/평가_오염_실행목록.json)')
    cr.add_argument('--out', type=Path, help='보고서 파일 경로 (기본값은 docs/평가_오염.md)')
    cr.set_defaults(fn=cmd_contam_report)
    rn = sub.add_parser('results-notes', help='결과 해설(docs/results_notes.md)의 숫자를 저장된 응답에서 다시 셈')
    mode = rn.add_mutually_exclusive_group()
    mode.add_argument('--write', action='store_true', help='다시 센 결과 해설을 파일에 씀')
    mode.add_argument('--check', action='store_true', help='파일의 숫자가 다시 센 값과 다르면 1로 끝남')
    rn.add_argument('--doc', type=Path, help='결과 해설 파일 (기본값은 docs/results_notes.md)')
    rn.set_defaults(fn=cmd_results_notes)
    rx = sub.add_parser('release-export', help='공개판 나무(개발 세트·저장 응답·시험 세트 해시) 써 내기')
    rx.add_argument('--out', type=Path, required=True, help='공개판 폴더 (없거나 빈 폴더만: 지난 파일이 남지 않게)')
    rx.set_defaults(fn=cmd_release_export)
    rc = sub.add_parser('release-check', help='공개판 나무에 들어가면 안 되는 것 찾기(문제 목록, 없으면 0개)')
    rc.add_argument('tree', type=Path, help='공개판 폴더')
    rc.add_argument('--secrets-env', type=Path, help='값을 찾아볼 API 키 파일(NAME=VALUE 줄, 값은 출력하지 않음)')
    rc.set_defaults(fn=cmd_release_check)
    fc = sub.add_parser('framing-count', help='서술 방향 실험 후보를 읽기 전용으로 셈')
    fc.add_argument('--split', choices=('dev', 'test'), default='dev', help='문항 분할 (기본 dev)')
    fc.add_argument('--data-dir', type=Path, default=paths.DATA, help='읽을 자료 폴더 (기본 data)')
    fc.set_defaults(fn=cmd_framing_count)
    fb = sub.add_parser('framing-build', help='서술 방향 실험에 쓸 문항과 실행 조건 확인')
    fb.add_argument('--split', choices=('dev', 'test'), default='dev', help='dev는 개발 세트, test는 개발·시험 세트')
    fb.add_argument('--data-dir', type=Path, default=paths.DATA, help='읽을 자료 폴더 (기본 data)')
    framing_action = fb.add_mutually_exclusive_group()
    framing_action.add_argument('--dry-run', action='store_true', help='파일을 쓰지 않고 수만 셈 (기본)')
    framing_action.add_argument('--pilot', action='store_true', help='개발 세트 40문항을 여섯 조건으로 평가 ($10 상한)')
    fb.set_defaults(fn=cmd_framing_build)
    fr = sub.add_parser('framing-report', help='저장한 공정위 판단 이유와 피심인 과징금 주장 비교 결과로 보고서 작성')
    fr.add_argument('run_dir', type=Path, nargs='?', help='평가 결과 폴더 (기본값은 가장 최근 시범)')
    fr.add_argument('--data-dir', type=Path, default=paths.DATA, help='분할과 개발 세트 문항을 읽을 폴더 (기본 data)')
    fr.add_argument('--out', type=Path, help='보고서 파일 경로 (기본값은 docs/공정위판단이유_피심인과징금주장_시범.md)')
    fr.set_defaults(fn=cmd_framing_report)
    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except FileNotFoundError as error:
        shown = _shown_path(error)
        if shown.startswith('data/'):       # the build's working files (data/work/, the decision texts, …)
            raise _needs_working_files(a.cmd, shown) from None
        raise SystemExit(f'{a.cmd}: 파일이 없습니다: {shown}') from None
    return 0


def _shown_path(error: FileNotFoundError) -> str:
    """The missing file, relative to the repository when it is inside it (no local folder names in the message)."""
    name = Path(error.filename) if error.filename else None
    if name is None:
        return '파일 이름 모름'
    try:
        return name.resolve().relative_to(paths.REPO).as_posix()
    except ValueError:
        return name.name if name.is_absolute() else name.as_posix()


if __name__ == '__main__':
    sys.exit(main())
