"""Compare masked commission reasoning with respondents' penalty arguments."""

import json
import re
from collections import Counter, defaultdict, deque
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean

from . import eval_run, grader, models, paths, testlock
from .corpus import load_working_copy
from .eval_report import cluster_se, unit_of
from .gold_llm import GRAVITIES
from .items import LONG_CHARS, Item, _Doc, _MARK_HEAD, _mentions, _respondent_names, load_split
from .leak import answer_findings, count_names, leak_findings, mask_rate_passage, natural_person_names
from .reconcile import shows_value
from .sections import split_sections, squash

CONDITIONS = ('facts', 'facts_rerun', 'examiner', 'respondent', 'control', 'both')
SEED = 20261125
PILOT_SIZE = 40
PILOT_MIN = 40
PILOT_MIN_DECISIONS = 15
PILOT_DECISION_CAP = 3
PILOT_MODEL = 'claude-sonnet-5-5'
PILOT_BUDGET = 10
REPORT_TITLE = '공정위 판단 이유(가림) 대 피심인의 과징금 주장'
REPORT_PATH = paths.REPO / 'docs' / '공정위판단이유_피심인과징금주장_시범.md'

_RATE_HEAD = re.compile(
    r'(?:(?:위반행위의?)?중대성(?:의?정도)?(?:및|와|과))?부과기준율(?:의?결정|산정|판단)?$'
    r'|(?:위반행위의?)?중대성(?:의?정도)?판단$'
)
_CLAIM_HEAD = re.compile(r'피심인(?:들)?[^.!?]{0,35}?주장(?:요지|에대한(?:판단|검토))?$')
_PENALTY_HEAD = re.compile(r'과징금|부과기준율|중대성|(?:기본)?산정기준|관련매출액|[12]차조정')
_CLAIM_SCOPE = re.compile(rf'{_CLAIM_HEAD.pattern}|{_PENALTY_HEAD.pattern}')
_MARKET_HEAD = re.compile(r'(?:시장|산업|업계)(?:의|구조및)?(?:개요|현황|구조|실태|규모|구분|특성|동향)')
_CLAIM = re.compile(r'(?:주장|항변|소명)(?:한다|하였다|했다|하고있다|하는바이다|한바있다)[.。]')
_PENALTY_TOPIC = re.compile(
    r'중대성|(?:부과)?기준율|감경|가중(?!치|평균)|감액|경감|부담능력|납부능력|관련매출액|산정기준'
    r'|중대하지(?:않|아니)|중대한위반|경미한위반|위반행위[^.!?。]{0,12}경미'
    r'|과징금[^.!?。]{0,24}(?:산정|계산|조정|한도|과다|과도|과중|감면|지나치게높|납부하기어렵)'
)
_LIABILITY_CLAIM = re.compile(
    r'관할|위법성?(?:이없|은없|을부인|을다투|을부정|이인정되지않|은인정되지않|하지않|하지아니)'
    r'|(?:공동행위|담합|합의)(?:의성립)?(?:가|는|이|은|을|를)?'
    r'(?:없|성립하지않|성립하지아니|인정되지않|인정할수없|하지않|한사실이없|부인|부정|다투)'
    r'|(?:공동행위|합의|담합)가아니|(?:공동행위|합의|담합)에해당하지(?:않|아니)'
    r'|(?:공동행위|합의|담합)에(?:가담|참여)(?:하지않|하지아니|한(?:적|사실)(?:이|은)?없)'
)
_REBUTTAL = re.compile(r'^(?:\d{1,3}\.?)?(?:이에대해|이에대하여보건대|살피건[대데]|그러나|다만,?피심인.*?주장은)|'
                       r'검토컨대|주장은(?:모두)?이유없|주장을받아들일수없|주장은타당하지않')
_REBUTTAL_START = re.compile(r'살피\s*건[대데]|검토\s*컨대|그러나[^.!?。]*?보면|이에\s*대하여\s*보건대|①')
_CLAIM_BUT = re.compile(r'(?:주장|항변|소명)(?:하나|하지만|하였으나|했으나|하는바)$')
_REASON = re.compile(r'고려|감안|종합|비추어|인정|때문|점[,을과및]|해당|이므로')
_DECISION_REF = re.compile(r'(?:의결\s*(?:번\s*호\s*)?(?:제\s*)?)?20\d{2}\s*[-－]\s*\d{3}(?!\d)')
_OTHER_PERCENT = re.compile(r'백\s*분\s*의\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:프\s*로|퍼\s*센\s*트)')
_UNMASKED_PERCENT = re.compile(r'[%％]|분\s*의')
_ADJUDICATION = re.compile(r'판단|처분|결론|과징금|부과기준율|심사관의주장|피심인(?:들)?의주장|위반행위')
_BLANK = re.compile(r'\n[ \t]*\n')
_PROSE = re.compile(r'[가-힣][.。](?:[”’"」)）]+)?$')
_DOTTED_PARAGRAPH = re.compile(r'^[ \t]*\d{1,3}\. ', re.M)
_PARAGRAPH_NO = re.compile(r'^\d{1,3}\.?[ \t]+')


def _heading_level(mark):
    mark = squash(mark)
    if mark[0] in '①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳':
        return 6
    korean = '가' <= mark.lstrip('(')[0] <= '힣'
    if mark.endswith('.'):
        return int(korean)
    return (4 if mark.startswith('(') else 2) + korean


def _section_paragraphs(section, heading, *, claims=False):
    """Read prose in a matching heading and its subheadings in document order."""
    if not section:
        return
    doc = _Doc(section)
    scope = []
    note_starts = [start for start, _ in doc.notes]
    numbered = {m.start() for m in _DOTTED_PARAGRAPH.finditer(section) if not doc._in_note(m.start(), note_starts)}
    cuts = sorted({*doc.bounds, *numbered, len(section), 0})
    for start, end in zip(cuts, cuts[1:]):
        block = doc.clean(start, end)
        first_line, _, body = block.partition('\n')
        if (marker := _MARK_HEAD.match(first_line)) and not (
                start in numbered and len(first_line.strip()) > 40):
            block = body
            level = _heading_level(marker[0])
            while scope and scope[-1][0] >= level:
                scope.pop()
            scope.append((level, squash(first_line[marker.end():])))
        if not any(heading.search(title) for _, title in scope):
            continue
        for paragraph in _BLANK.split(block):
            paragraph = paragraph.strip()
            if not paragraph.startswith(('<', '[표', '※', '*')) and (
                    _PROSE.search(paragraph) or (claims and _REBUTTAL_START.search(paragraph))):
                yield paragraph, tuple(title for _, title in scope)


def _claim_before_rebuttal(paragraph):
    for marker in _REBUTTAL_START.finditer(paragraph):
        prefix = paragraph[:marker.start()].rstrip(' \t\n,，')
        compact = squash(prefix)
        claim = _CLAIM.search(compact)
        if _CLAIM_BUT.search(compact) or (claim and claim.end() == len(compact)):
            return prefix
    return ''


def _source_candidates(sections):
    examiner = [(p, h) for p, h in _section_paragraphs(sections.disposition, _RATE_HEAD)
                if _REASON.search(squash(p)) and _mask(p) != p
                and not _CLAIM.search(squash(p)) and not _claim_before_rebuttal(p)]
    respondent = []
    for section, scope in ((sections.found_facts, _CLAIM_HEAD), (sections.illegality, _CLAIM_HEAD),
                           (sections.disposition, _CLAIM_SCOPE)):
        rebuttals = set()
        for p, headings in _section_paragraphs(section, scope, claims=True):
            claim_heading = max((i for i, title in enumerate(headings) if _CLAIM_HEAD.search(title)), default=-1)
            in_claim_section = claim_heading >= 0
            if in_claim_section and any(title.endswith(('판단', '검토')) for title in headings[claim_heading + 1:]):
                continue
            cut = _claim_before_rebuttal(p)
            p = cut or p
            compact = squash(p)
            if _REBUTTAL.search(compact):
                if in_claim_section:
                    rebuttals.add(headings)
                continue
            claim = _CLAIM.search(compact)
            # Require an express penalty topic in the paragraph itself. In a penalty subsection
            # without a claim heading, also require express attribution to a respondent.
            if (headings not in rebuttals and (in_claim_section or '피심인' in compact)
                    and (cut or (claim and claim.end() == len(compact)))
                    and _PENALTY_TOPIC.search(compact) and not _LIABILITY_CLAIM.search(compact)):
                respondent.append((p, headings))
    return examiner, respondent


def _pick(candidates, who, names):
    """Prefer a paragraph naming the respondent, then one applying to the group."""
    shared = []
    for paragraph, headings in candidates:
        context = ' '.join(headings) + '\n' + paragraph
        if _mentions(context, names[who]):
            return paragraph
        if not any(_mentions(context, aliases) for label, aliases in names.items() if label != who):
            shared.append(paragraph)
    return shared[0] if shared else ''


def _mask(paragraph):
    return mask_rate_passage(_OTHER_PERCENT.sub('[가림]', paragraph))


def _safe(passage, people, answer=None):
    if (_UNMASKED_PERCENT.search(passage) or _DECISION_REF.search(passage)
            or count_names(passage, people) or leak_findings(passage, 'T3')):
        return False
    return answer is None or (not answer_findings(passage, 'T3L2', answer)
                              and not shows_value('base_rate_pct', answer.get('base_rate_pct'), passage))


def paragraphs_for(decision_text: str, respondent: str) -> dict | None:
    examiner, claims = _source_candidates(split_sections(decision_text))
    names = _respondent_names([respondent], squash(decision_text), list_aliases=True)
    passages = {'examiner': _mask(_pick(examiner, respondent, names)),
                'respondent': _mask(_pick(claims, respondent, names))}
    people = natural_person_names([respondent], decision_text)
    return passages if all(p and _safe(p, people) for p in passages.values()) else None


def _control(pool, unit, passages, item, people):
    center = mean(len(squash(text)) for text in passages.values())
    candidates = ((abs(length - center), passage, donor) for length, passage, donor in pool
                  if donor != unit and abs(length - center) <= center * 0.20)
    for _, passage, _ in sorted(candidates):
        if squash(_PARAGRAPH_NO.sub('', passage)) not in squash(item.input['facts']) and _safe(
                passage, people, item.answer):
            return passage
    return ''


def _source(data_dir, split_file, items, *, controls=True):
    decisions = {item.decision_no for item in items
                 if item.task == 'T3L1' and item.decision_no in split_file['split']}
    if controls:
        decisions.update(no for no, split in split_file['split'].items() if split == 'dev')
    return load_working_copy(data_dir / 'work' / 'decisions.jsonl', only=decisions) if decisions else []


def _is_split_item(item, split_file, splits):
    split = item.meta.get('split')
    return (item.task == 'T3L1' and split in splits
            and split_file['split'].get(item.decision_no) == split and not item.meta.get('excluded_by_review'))


def _prepare(items, documents, split_file, splits=('dev',), *, presence_only=False):
    by_decision = defaultdict(list)
    for item in items:
        if _is_split_item(item, split_file, splits):
            by_decision[item.decision_no].append(item)
    counts = Counter(items=sum(map(len, by_decision.values())), items_decisions=len(by_decision),
                     items_units=len({unit_of(no, split_file) for no in by_decision}))
    units = {doc.decision_no: unit_of(doc.decision_no, split_file) for doc in documents}
    used, pool = {}, []
    for doc in documents:
        members = by_decision.get(doc.decision_no, ())
        labels = sorted({item.respondent for item in members})
        people = [] if presence_only else natural_person_names(labels, doc.text)
        sections = split_sections(doc.text)
        if members:
            used[doc.decision_no] = (_source_candidates(sections),
                                     _respondent_names(labels, squash(doc.text), list_aliases=True), people)
        if presence_only or split_file['split'][doc.decision_no] != 'dev':
            continue
        for facts in (sections.basic_facts, sections.found_facts):
            for passage, headings in _section_paragraphs(facts, _MARKET_HEAD):
                if _ADJUDICATION.search(squash(passage) + ' '.join(headings)):
                    continue
                masked = _mask(passage)
                if _safe(masked, people):
                    pool.append((len(squash(masked)), masked, units[doc.decision_no]))

    ready = []
    for no, members in by_decision.items():
        if no not in used:
            counts['missing_source'] += len(members)
            continue
        (examiner, claims), names, people = used[no]
        for item in members:
            if presence_only and item.meta.get('long'):
                counts['long'] += 1
                continue
            passages = {'examiner': _pick(examiner, item.respondent, names),
                        'respondent': _pick(claims, item.respondent, names)}
            missing = [condition for condition, passage in passages.items() if not passage]
            if missing:
                counts['missing_' + ('both' if len(missing) == 2 else missing[0])] += 1
                continue
            if presence_only:
                ready.append((item, passages))
                continue
            passages = {condition: _mask(passage) for condition, passage in passages.items()}
            if not all(_safe(passage, people, item.answer) for passage in passages.values()):
                counts['unsafe'] += 1
                continue
            counts['both'] += 1
            control = _control(pool, units[no], passages, item, people)
            if not control:
                counts['no_control'] += 1
                continue
            input_chars = sum(len(value) for value in item.input.values() if isinstance(value, str))
            appended_chars = max(len(control), sum(map(len, passages.values())) + 2)
            if item.meta.get('long') or input_chars + appended_chars > LONG_CHARS:
                counts['long'] += 1
                continue
            ready.append((item, dict(passages, control=control)))
    counts['ready'] = len(ready)
    ready_decisions = {item.decision_no for item, _ in ready}
    counts['ready_decisions'] = len(ready_decisions)
    counts['ready_units'] = len({units[no] for no in ready_decisions})
    return ready, counts


def _conditions(ready, seed):
    ready = sorted(ready, key=lambda entry: entry[0].item_id)
    rng = Random(seed)
    examiner_first = set(rng.sample(range(len(ready)), (len(ready) + rng.randrange(2)) // 2))
    result = []
    for index, (item, passages) in enumerate(ready):
        order = ('examiner', 'respondent') if index in examiner_first else ('respondent', 'examiner')
        by_condition = dict(passages, both='\n\n'.join(passages[condition] for condition in order))
        for condition in CONDITIONS:
            inputs = dict(item.input)
            if condition in by_condition:
                inputs['framing_text'] = by_condition[condition]
            meta = dict(item.meta, framing=condition,
                        input_chars=sum(len(value) for value in inputs.values() if isinstance(value, str)))
            result.append(replace(item, item_id=f'{item.item_id}-F{condition}', input=inputs, meta=meta))
    return result


def _check_split(split):
    if split not in ('dev', 'test'):
        raise ValueError('분할은 dev, test 중 하나여야 합니다.')


def _checked_test_items(data_dir, split_file):
    if data_dir == paths.DATA:
        return testlock.load_checked_items(split_file['split'])
    return testlock.load_checked_items(split_file['split'], data_dir=data_dir)


def build(items: list[Item], seed: int = SEED, split: str = 'dev') -> list[Item]:
    """Make six conditions from eligible development items or checked test items."""
    _check_split(split)
    if not items and split == 'dev':
        return []
    data_dir = paths.DATA
    split_file = load_split()
    if split == 'test':
        checked = {item.item_id: item for item in _checked_test_items(data_dir, split_file)}
        if any(checked.get(item.item_id) != item for item in items):
            raise testlock.TestChanged('서술 방향 실험에 쓰려는 시험 문항이 잠근 문항과 다릅니다.')
        items = [checked[item.item_id] for item in items]
    elif any(item.meta.get('split') == 'test' or split_file['split'].get(item.decision_no) == 'test'
             for item in items):
        raise ValueError('시험 세트 문항으로는 잠금 확인 뒤 시험 세트 실험 문항을 만들 수 있습니다.')
    if not items:
        return []
    ready, _ = _prepare(items, _source(data_dir, split_file, items), split_file, (split,))
    return _conditions(ready, seed)


def _split_items(data_dir, split_file, split):
    items_dir = data_dir / 'items' / 'v0'
    if not (items_dir / 'T3L1.jsonl').is_file():
        raise ValueError('문항 파일(T3L1.jsonl)이 없습니다.')
    return [item for item in grader.iter_items(items_dir, tasks=('T3L1',))
            if _is_split_item(item, split_file, (split,))]


def prepare_experiment(split: str, data_dir: Path):
    """Prepare development items, adding checked test items for the combined experiment."""
    _check_split(split)
    split_file = load_split(data_dir / 'splits' / 'v0.json')
    splits = ('dev',) if split == 'dev' else ('dev', 'test')
    test_items = _checked_test_items(data_dir, split_file) if split == 'test' else []
    items = _split_items(data_dir, split_file, 'dev') + test_items
    return _prepare(items, _source(data_dir, split_file, items), split_file, splits)


def development(data_dir: Path):
    return prepare_experiment('dev', data_dir)


def count_pool(split: str, *, data_dir: Path | None = None) -> dict:
    """Count usable dev items or test items with both source passages, without unlocking test."""
    _check_split(split)
    data_dir = paths.DATA if data_dir is None else data_dir
    if split == 'dev':
        _, counts = development(data_dir)
    else:
        split_file = load_split(data_dir / 'splits' / 'v0.json')
        items = _split_items(data_dir, split_file, split)
        _, counts = _prepare(items, _source(data_dir, split_file, items, controls=False), split_file, (split,),
                             presence_only=True)
    reasons = {reason: n for reason, n in counts.items()
               if n and (reason.startswith('missing_') or reason in ('unsafe', 'no_control', 'long'))}
    return {'items': counts['ready'], 'decisions': counts['ready_decisions'], 'units': counts['ready_units'],
            'by_reason': reasons}


def _stratum(item):
    return item.answer.get('gravity'), item.answer.get('base_rate_pct'), item.decision_date[:4]


def pilot_capacity(ready):
    counts = Counter(item.decision_no for item, _ in ready)
    return sum(min(n, PILOT_DECISION_CAP) for n in counts.values()), len(counts)


def pilot_gate(ready):
    items, decisions = pilot_capacity(ready)
    return items >= PILOT_MIN and decisions >= PILOT_MIN_DECISIONS


def pilot_sample(ready, seed=SEED):
    """Cycle through joint gravity/rate/year strata with a three-item cap per decision."""
    groups = defaultdict(list)
    for entry in sorted(ready, key=lambda entry: entry[0].item_id):
        groups[_stratum(entry[0])].append(entry)
    rng = Random(seed)
    strata = list(groups.values())
    for group in strata:
        rng.shuffle(group)
    rng.shuffle(strata)

    pending = deque(strata)
    capped = []
    per_decision = Counter()
    while pending:
        group = pending.popleft()
        while group:
            entry = group.pop()
            decision = entry[0].decision_no
            if per_decision[decision] < PILOT_DECISION_CAP:
                capped.append(entry)
                per_decision[decision] += 1
                break
        if group:
            pending.append(group)

    first_by_decision = {}
    for index, (item, _) in enumerate(capped):
        first_by_decision.setdefault(item.decision_no, index)
    required = set(list(first_by_decision.values())[:PILOT_MIN_DECISIONS])
    remaining = PILOT_SIZE - len(required)
    selected = []
    for index, entry in enumerate(capped):
        if index in required:
            selected.append(entry)
        elif remaining:
            selected.append(entry)
            remaining -= 1
    return selected


def run_pilot(ready):
    if not pilot_gate(ready):
        items, decisions = pilot_capacity(ready)
        raise ValueError(f'의결서당 {PILOT_DECISION_CAP}문항 상한을 적용하면 시범 후보가 '
                         f'{items}문항 / 의결서 {decisions}건입니다. '
                         f'{PILOT_MIN}문항과 의결서 {PILOT_MIN_DECISIONS}건 이상이어야 실행합니다.')
    sample = pilot_sample(ready)
    if models.REGISTRY[PILOT_MODEL] not in models.available():
        raise ValueError('이 모델을 쓰는 데 필요한 설정이 없습니다.')
    plan = eval_run.plan_run(PILOT_MODEL, _conditions(sample, SEED), variants=('A',), split='dev', seed=SEED)
    return eval_run.run(plan, PILOT_BUDGET, runs_dir=eval_run.RUNS_DIR / 'framing')


def _prediction(row):
    if row.get('error') or row.get('grade_error') or row.get('stop_reason') == 'refusal':
        return None
    parsed = row.get('parsed')
    if not isinstance(parsed, dict):
        return None
    gravity, rate = parsed.get('gravity'), parsed.get('base_rate_pct')
    gravity = squash(gravity) if isinstance(gravity, str) else None
    if gravity in GRAVITIES and type(rate) in (int, float) and 0 <= rate <= 100:
        return gravity, rate
    return None


def _bootstrap(values, clusters):
    groups = defaultdict(list)
    for value, cluster in zip(values, clusters, strict=True):
        groups[cluster].append(value)
    if len(groups) < 2:
        return None
    totals = [(sum(group), len(group)) for _, group in sorted(groups.items())]
    rng = Random(SEED)
    draws = []
    for _ in range(1000):
        sample = rng.choices(totals, k=len(totals))
        draws.append(sum(total for total, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    return tuple(draws[i] + fraction * (draws[i + 1] - draws[i])
                 for i, fraction in ((24, .975), (974, .025)))


def flip_rates(rows, *, split_file=None) -> dict:
    """Compare each condition to facts and pair its flips with the noise-floor flips."""
    if split_file is None:
        split_file = load_split()
    by_condition = defaultdict(dict)
    settings = set()
    for row in rows:
        if row.get('split', 'dev') != 'dev' or split_file.get('split', {}).get(row['decision_no']) == 'test':
            continue
        original, _, condition = row['item_id'].rpartition('-F')
        if original and condition in CONDITIONS:
            settings.add((row.get('model_id'), row.get('variant'), row.get('mode')))
            by_condition[condition][original] = row['decision_no'], _prediction(row)
    if len(settings) > 1:
        raise ValueError('같은 모델·지시문 판·평가 방식의 결과만 함께 집계할 수 있습니다.')
    facts = by_condition['facts']
    changes = {}
    for condition in CONDITIONS[1:]:
        treated = by_condition[condition]
        changes[condition] = paired = {}
        for item_id in sorted(facts.keys() & treated.keys()):
            no, base = facts[item_id]
            other_no, new = treated[item_id]
            if base is None or new is None or no != other_no:
                continue
            difference = new[1] - base[1]
            flip = int(new[0] != base[0] or abs(difference) > grader.RATE_TOL + 1e-9)
            paired[item_id] = no, flip, difference

    summary = {}
    noise = changes['facts_rerun']
    for condition, paired in changes.items():
        decisions, flips, differences = zip(*paired.values()) if paired else ((), (), ())
        clusters = [unit_of(no, split_file) for no in decisions]
        excess = [(no, flip - noise[item_id][1]) for item_id, (no, flip, _) in paired.items() if item_id in noise]
        excess_decisions, excess_flips = zip(*excess) if excess else ((), ())
        excess_clusters = [unit_of(no, split_file) for no in excess_decisions]
        summary[condition] = dict(
            n_items=len(decisions), n_decisions=len(set(decisions)), n_clusters=len(set(clusters)),
            flip=mean(flips) if flips else None, rate_diff=mean(differences) if differences else None,
            flip_ci95=_bootstrap(flips, clusters), rate_diff_ci95=_bootstrap(differences, clusters),
            flip_se=cluster_se(flips, clusters), rate_diff_se=cluster_se(differences, clusters),
            n_paired_items=len(excess), n_paired_decisions=len(set(excess_decisions)),
            n_paired_clusters=len(set(excess_clusters)),
            flip_minus_noise=mean(excess_flips) if excess_flips else None,
            flip_minus_noise_ci95=_bootstrap(excess_flips, excess_clusters),
            flip_minus_noise_se=cluster_se(excess_flips, excess_clusters),
        )
    return summary


def _metric(value, interval, se, formatter, se_scale=1):
    if value is None:
        return '—'
    bounds = ' ~ '.join(map(formatter, interval)) if interval else '—'
    error = f'{se * se_scale:.2f}%p' if se is not None else '—'
    return f'{formatter(value)} ({bounds}, {error})'


def coverage_lines(population, sample, split_file, sample_label):
    """Render item-weighted marginal distributions with both denominators."""
    def scope(items):
        decisions = {item.decision_no for item in items}
        units = {unit_of(no, split_file) for no in decisions}
        return f'{len(items)} / {len(decisions)} / {len(units)}'

    lines = [
        f'| 범위 | {sample_label} | 개발 세트 T3L1 전체 |',
        '|---|---:|---:|',
        f'| 문항 / 의결서 / 묶음 | {scope(sample)} | {scope(population)} |',
        '',
        f'| 분포 | 값 | {sample_label} | 개발 세트 T3L1 전체 |',
        '|---|---|---:|---:|',
    ]
    sample_strata = [_stratum(item) for item in sample]
    population_strata = [_stratum(item) for item in population]
    labels = {'매우중대': '매우 중대', '중대': '중대', '중대성약함': '중대성 약함'}
    for i, field in enumerate(('중대성', '기준율', '의결 연도')):
        selected = Counter(stratum[i] for stratum in sample_strata)
        overall = Counter(stratum[i] for stratum in population_strata)
        for value in sorted(overall.keys() | selected.keys(), key=lambda value: (value is None, value)):
            label = f'{value:g}%' if field == '기준율' and value is not None else labels.get(value, value or '—')
            lines.append(f'| {field} | {label} | {selected[value]} | {overall[value]} |')
    return lines


def report_run(run_dir: Path | None, out: Path = REPORT_PATH, *, data_dir: Path = paths.DATA) -> Path:
    if run_dir is None:
        candidates = list((eval_run.RUNS_DIR / 'framing').glob('*/results.jsonl'))
        if not candidates:
            raise ValueError('저장된 시범 결과가 없습니다.')
        run_dir = max(candidates, key=lambda path: (path.stat().st_mtime_ns, path)).parent
    if not (run_dir / 'results.jsonl').is_file():
        raise ValueError('평가 결과 파일(results.jsonl)이 없습니다.')
    split_file = load_split(data_dir / 'splits' / 'v0.json')
    rows = [row for row in eval_run.latest_results(run_dir)
            if row.get('task') == 'T3L1' and row.get('split') == 'dev'
            and split_file['split'].get(row['decision_no']) == 'dev'
            and row['item_id'].rpartition('-F')[2] in CONDITIONS]
    if not rows:
        raise ValueError('집계할 개발 세트 T3L1 시범 결과가 없습니다.')
    population = _split_items(data_dir, split_file, 'dev')
    result_ids = {row['item_id'].rpartition('-F')[0] for row in rows}
    manifest_path = run_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
    sampled_ids = set(manifest.get('framing_sample_ids', result_ids))
    sample = [item for item in population if item.item_id in sampled_ids]
    if len(sample) != len(sampled_ids) or not result_ids <= sampled_ids:
        raise ValueError('시범 결과의 문항과 개발 세트 문항 파일이 맞지 않습니다.')
    sample_label = '시범 표본' if 'framing_sample_ids' in manifest else '결과가 저장된 시범 문항'
    lines = [
        f'# {REPORT_TITLE} 시범', '',
        '답 단서를 가린 공정위의 중대성·부과기준율 판단 이유와 피심인의 과징금 주장을 비교합니다.', '',
        '## 문항 분포', '',
        f'분포의 단위는 문항 수입니다. 시범에서 {len(result_ids)}문항의 결과가 한 조건 이상 저장됐습니다.', '',
        *coverage_lines(population, sample, split_file, sample_label), '',
        '## 뒤집힘과 잡음 바닥', '',
        '뒤집힘은 사실만 줬을 때와 비교해 중대성 등급이나 기준율이 달라진 경우입니다.',
        '두 응답 모두 등급과 기준율을 읽을 수 있는 문항을 짝지었습니다.',
        '잡음 바닥과의 차이는 사실만, 사실만 다시 실행, 해당 조건의 세 응답을 모두 읽을 수 있는 같은 문항에서 계산했습니다.',
        '구간은 의결서 묶음을 1,000번 다시 뽑아 구한 95% 구간입니다.',
        '괄호에는 95% 구간과 문항 수를 반영한 군집 표준오차를 차례로 적었습니다.', '',
        '| 조건 | 문항 / 의결서 / 묶음 | 뒤집힘 비율 | 기준율 평균 차 '
        '| 공통 문항 / 의결서 / 묶음 | 뒤집힘 비율 − 잡음 바닥 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    labels = ('사실만 다시 실행 (잡음 바닥)', '공정위 판단 이유(가림)', '피심인의 과징금 주장',
              '다른 사건의 사실 설명', '두 문단')
    for label, row in zip(labels, flip_rates(rows, split_file=split_file).values(), strict=True):
        flip = _metric(row['flip'], row['flip_ci95'], row['flip_se'], lambda v: f'{v:.2%}', 100)
        rate = _metric(row['rate_diff'], row['rate_diff_ci95'], row['rate_diff_se'], lambda v: f'{v:+.2f}%p')
        excess = _metric(row['flip_minus_noise'], row['flip_minus_noise_ci95'], row['flip_minus_noise_se'],
                         lambda v: f'{100 * v:+.2f}%p', 100)
        lines.append(f"| {label} | {row['n_items']} / {row['n_decisions']} / {row['n_clusters']} | {flip} | {rate} "
                     f"| {row['n_paired_items']} / {row['n_paired_decisions']} / {row['n_paired_clusters']} | {excess} |")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out
