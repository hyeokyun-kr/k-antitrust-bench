"""Development probes for recall of competition decisions."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from itertools import combinations
from random import Random
from statistics import median

from . import grader, perturb
from .eval_prompts import _sections
from .item_sets import derive_id, derived_item
from .items import SEED, Item, _base, _FOOTER, _MARK_HEAD, _PAGE_LINE, _unions, _wrapped_da
from .providers import Prompt
from .reconcile import name_key
from .sections import squash

PROBE_TASKS = ('M1', 'M2', 'M3')
CHOICES = 'ABCD'
PREFIX_CHARS = 400
CONTINUATION_CHARS = 200
WINDOW_CHARS = 300
_MASKED_NAME = re.compile(r'[△▲▽▼☆★*＊○◯〇●□■]')
_PARENTHETICAL = re.compile(r'[(（][^()（）]*[)）]')
_REPEATED_LETTER = re.compile(r'([A-Za-z])\1+', re.I | re.ASCII)
_MASKED_LETTERS = re.compile(r'O{2,}|X{2,}', re.I | re.ASCII)
_NAME_SEPARATOR = re.compile(r'[\W_ㆍ]+')
_LETTER = re.compile(r'[가-힣A-Za-z]')
_SENTENCE_END = re.compile(r'[가-힣A-Za-z][.!?。](?:[”’"」)）]+)?(?=\s|$)')
_WORD = re.compile(r'\S+')
_MONTH = re.compile(r'[0-9]{4}-(?:0[1-9]|1[0-2])')
_WRITTEN_YEAR = re.compile(r'(?<![0-9])(?:19|20)[0-9]{2}(?=\s*년)')
_QUOTED_YEAR = re.compile(rf'[{perturb._DATE_QUOTES}]\s*[0-9]{{2}}\s*[.년]')
_REFERENCE_YEAR = re.compile(r'[0-9]{4}(?=-[0-9]+호)')
_DECISION_NUMBER = re.compile(r'(?:의결)?([0-9]{4})-([0-9]+)')


def _names(labels):
    names = {}
    for label in sorted(map(_base, labels)):
        while notes := _PARENTHETICAL.findall(label):
            if any('대표' in squash(note) for note in notes):
                break
            label = _PARENTHETICAL.sub('', label)
        if notes:
            continue
        label = label.strip()
        key = name_key(label)
        letters = _NAME_SEPARATOR.sub('', key)
        if (len(_LETTER.findall(key)) >= 2 and not _MASKED_NAME.search(key)
                and not _REPEATED_LETTER.fullmatch(letters) and not _MASKED_LETTERS.search(letters)):
            names.setdefault(key, label)
    return names


def _m1_guess_baseline(probes):
    groups = [_names(item.answer['respondents']).keys() for item in probes if item.task == 'M1']
    counts = Counter(name for names in groups for name in names)
    common = sorted(counts, key=lambda name: (-counts[name], name))[:5]
    return {f'top_{k}': sum(bool(names & common[:k]) for names in groups) / len(groups) if groups else 0.0
            for k in (1, 3, 5)}


def _decision_number(no: str) -> tuple[str, int] | None:
    match = _DECISION_NUMBER.fullmatch(no)
    return (match[1], int(match[2])) if match else None


def m1_month_number_baseline(probes: Iterable[Item], decisions_dates: Mapping[str, str]) -> float:
    """Guess each M1 month from the nearest other decision in the same numbering year."""
    by_year = defaultdict(dict)
    for no, day in decisions_dates.items():
        key = _decision_number(no)
        if key and day and _MONTH.fullmatch(day[:7]):
            year, number = key
            by_year[year][number] = day[:7]

    hits = count = 0
    for item in probes:
        if item.task != 'M1':
            continue
        count += 1
        key = _decision_number(item.decision_no)
        if key is None:
            continue
        year, number = key
        months = by_year[year]
        same_document = {_decision_number(no) for no in item.meta.get('group') or ()}
        nearest = min((other for other in months if other != number and (year, other) not in same_document),
                      key=lambda other: (abs(other - number), other), default=None)
        if nearest is not None and months[nearest] == item.decision_date[:7]:
            hits += 1
    return hits / count if count else 0.0


def m1_month_rank_hits(probes: Iterable[Item], decision_numbers: Iterable[str]) -> dict[str, bool]:
    """Per M1 item id: whether guessing its month in proportion to its number within the year's largest known
    number (of `decision_numbers`) gives the decision's month. Needs no memory of any decision."""
    largest = defaultdict(int)
    for no in decision_numbers:
        key = _decision_number(no)
        if key:
            largest[key[0]] = max(largest[key[0]], key[1])

    hits = {}
    for item in probes:
        if item.task != 'M1':
            continue
        key = _decision_number(item.decision_no)
        if key is None or not largest[key[0]]:
            hits[item.item_id] = False
            continue
        year, number = key
        month = min(12, (number - 1) * 12 // largest[year] + 1)
        hits[item.item_id] = item.decision_date[:7] == f'{year}-{month:02d}'
    return hits


def m1_month_rank_baseline(probes: Iterable[Item], decision_numbers: Iterable[str]) -> float:
    """Share of M1 items whose month the number-proportional guess (m1_month_rank_hits) gets right."""
    hits = m1_month_rank_hits(probes, decision_numbers)
    return sum(hits.values()) / len(hits) if hits else 0.0


def m3_letter_baselines(probes: Iterable[Item], picks: Mapping[str, int] | None = None) -> dict:
    """Share of each correct letter; with picks, the expected score of choosing by that letter mix alone."""
    answers = Counter(item.answer['choice'] for item in probes if item.task == 'M3')
    total = sum(answers.values())
    shares = {choice: answers[choice] / total for choice in CHOICES} if total else {}
    result = {'shares': shares, 'max_share': max(shares.values(), default=None)}
    if picks is not None and shares:
        attempts = sum(picks.values())
        result['expected'] = (sum(picks.get(choice, 0) * shares[choice] for choice in CHOICES) / attempts
                              if attempts else 0.0)
    return result


def _without_pages(facts):
    return '\n'.join(line for line in facts.replace('\r\n', '\n').split('\n')
                     if not (_PAGE_LINE.fullmatch(line) or _FOOTER.fullmatch(line)))


def _word_end(text, start, limit):
    end = min(start + limit, len(text))
    if end < len(text) and not text[end].isspace():
        while end > start and not text[end - 1].isspace():
            end -= 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return end


def _paragraph_starts(facts):
    previous = ''
    start = 0
    for line in facts.splitlines(keepends=True):
        text = line.lstrip()
        if text and (not previous.strip() or
                     _MARK_HEAD.match(line) and not _wrapped_da(previous.rstrip(), line)):
            yield start + len(line) - len(text)
        previous = line
        start += len(line)


def _m2(facts):
    for start in _paragraph_starts(facts):
        if start + PREFIX_CHARS + CONTINUATION_CHARS > len(facts):
            break
        split = _word_end(facts, start, PREFIX_CHARS)
        first_word = _WORD.search(facts, split)
        if split == start or first_word is None:
            continue
        next_start = first_word.start()
        end = _word_end(facts, next_start, CONTINUATION_CHARS)
        continuation = facts[next_start:end]
        if (_SENTENCE_END.search(continuation)
                and 100 * sum(char.isdigit() for char in continuation) <= 15 * len(continuation)):
            return facts[start:split], continuation
    return None


@dataclass(frozen=True)
class _M3Source:
    base: Item
    year: int
    facts: str
    windows: tuple[str, ...]
    respondents: set[str]


def _m3_windows(facts):
    starts = set(_paragraph_starts(facts))
    for sentence in _SENTENCE_END.finditer(facts):
        if word := _WORD.search(facts, sentence.end()):
            starts.add(word.start())
    windows = {}
    for start in sorted(starts):
        end = _word_end(facts, start, WINDOW_CHARS)
        text = facts[start:end]
        if (len(text) >= 0.85 * WINDOW_CHARS and _SENTENCE_END.search(text)
                and 100 * sum(char.isdigit() for char in text) <= 15 * len(text)):
            windows.setdefault(text, None)
    return tuple(windows)


def _m3_respondents(labels):
    variants = []
    for label in map(_base, labels):
        if representative := perturb._REPRESENTATIVE.fullmatch(label):
            variants.extend(representative.groups())
        else:
            variants.append(label)
    return set(_names(variants))


def _decision_ref(no):
    return f'공정거래위원회 의결 제{no.removeprefix("의결")}호'


def _m3(no, sources, sibling, rng):
    target = sources[no]

    def related(left, right):
        return (sibling[left] == sibling[right]
                or bool(sources[left].respondents & sources[right].respondents))

    donors = [other for other, source in sources.items()
              if abs(source.year - target.year) <= 1 and not related(no, other)]
    rng.shuffle(donors)
    donors.sort(key=lambda other: abs(sources[other].year - target.year))
    triples = [triple for triple in combinations(donors, 3)
               if all(not related(left, right) for left, right in combinations(triple, 2))]
    same_year = {other for other in donors if sources[other].year == target.year}
    originals = list(target.windows)
    rng.shuffle(originals)

    for candidates in ([triple for triple in triples if same_year.issuperset(triple)], triples):
        if not candidates:
            continue
        for original in originals:
            compact = squash(original)
            length = len(original)
            choices = {}
            for other in donors:
                source = sources[other]
                if compact in source.facts:
                    continue
                windows = [text for text in source.windows if 85 * length <= 100 * len(text) <= 115 * length]
                rng.shuffle(windows)
                option = next((text for text in windows if squash(text) not in target.facts), None)
                if option:
                    choices[other] = option
            triple = next((triple for triple in candidates if all(other in choices for other in triple)
                           and len({squash(choices[other]) for other in triple}) == len(triple)), None)
            if triple is None:
                continue
            options = [(no, original), *((other, choices[other]) for other in triple)]
            rng.shuffle(options)
            origin = {choice: other for choice, (other, _) in zip(CHOICES, options)}
            answer = next(choice for choice, other in origin.items() if other == no)
            return dict(zip(CHOICES, (text for _, text in options))), answer, origin
    return None


def option_sources(meta: dict) -> set[str]:
    """Decisions whose facts an M3 item's options quote (its own and the three donors); empty for other items."""
    return set(((meta.get('perturb') or {}).get('option_sources') or {}).values())


def control_stats(control_lengths: list[int]) -> dict:
    """Distribution of the M2 control LCS (each continuation against the other decisions' continuations)."""
    control_lengths = sorted(control_lengths)
    return {
        'median': median(control_lengths) if control_lengths else 0,
        'p90': control_lengths[(9 * len(control_lengths) - 1) // 10] if control_lengths else 0,
        'max': max(control_lengths, default=0),
        'at_least_50': sum(length >= 50 for length in control_lengths),
    }


def _probe(base, no, task, inputs, answer, record=None):
    item = derived_item(base, 'mem', input=inputs, answer=answer, record=record or {})
    return replace(item, task=task, item_id=derive_id(f'{task}-{no}', 'mem'), decision_no=no)


def _option_years(text):
    years = {day.year for _, day, _, _, anchor in perturb._date_mentions(text) if anchor is None}
    years.update(int(match[0]) for match in _WRITTEN_YEAR.finditer(text))
    years.update(perturb._date_year(squash(match[0])[:-1]) for match in _QUOTED_YEAR.finditer(text))
    years.update(perturb._date_year(squash(match[0])[:-1])
                 for match in perturb._DOTTED_YEAR_TOKEN.finditer(text))
    years.update(int(re.split(r'[-/]', squash(match[0]), maxsplit=1)[0])
                 for match in perturb._YEAR_SEPARATED_DATE.finditer(text))
    return years


def diff_solver_accuracy(probes):
    """Score the closest date year and the longest passage, splitting ties uniformly."""
    hits = dict.fromkeys(('year_cue', 'length'), 0.0)
    count = 0
    for item in probes:
        if item.task != 'M3':
            continue
        options = item.input['options']
        year = int(_REFERENCE_YEAR.search(item.input['decision_ref'])[0])
        scores = {
            'year_cue': {choice: -min((abs(value - year) for value in _option_years(text)), default=float('inf'))
                         for choice, text in options.items()},
            'length': {choice: len(text) for choice, text in options.items()},
        }
        for name, values in scores.items():
            best = max(values.values())
            winners = [choice for choice, value in values.items() if value == best]
            hits[name] += (item.answer['choice'] in winners) / len(winners)
        count += 1
    return {name: credit / count for name, credit in hits.items()} if count else hits


def build_probes(decisions: dict, items: list[Item], seed: int = SEED, *,
                 sibling_groups=()) -> tuple[list[Item], dict]:
    """Use development decision numbers and the already masked facts of their items."""
    links = set()
    for item in items:
        perturb._require_dev(item)
        group = {item.decision_no, *(item.meta.get('group') or ())}
        if not group <= decisions.keys():
            raise ValueError('개발 세트 의결서의 문항만 쓸 수 있습니다.')
        links.update((no, item.decision_no) for no in group)
    representatives = _unions(list(decisions), sorted(links))
    sibling = _unions(
        list(decisions),
        ((no, index) for index, group in enumerate(sibling_groups) for no in group if no in decisions),
        parent=representatives,
    )
    by_document, respondents = defaultdict(list), defaultdict(list)
    for item in items:
        respondents[representatives[item.decision_no]].append(item.respondent)
        if not item.meta.get('long') and not item.meta.get('excluded_by_review'):
            by_document[representatives[item.decision_no]].append(item)

    documents = sorted(set(representatives.values()))
    original = dict.fromkeys(PROBE_TASKS, len(documents))
    made = dict.fromkeys(PROBE_TASKS, 0)
    skipped = Counter()
    built = []
    continuations, m3_sources = [], {}

    for no in documents:
        members = by_document[no]
        if not members:
            skipped['no_base_item'] += len(PROBE_TASKS)
            continue
        same_number = [item for item in members if item.decision_no == no]
        t1 = next((item for item in same_number if item.task == 'T1'), None)
        if t1 is None:
            t1 = next((item for item in members if item.task == 'T1'), None)
        base = t1 or (same_number or members)[0]
        names = _names(item.respondent for item in members)
        if names:
            answer = {'respondents': list(names.values()), 'month': base.decision_date[:7]}
            m1 = _probe(base, no, 'M1', {'decision_ref': _decision_ref(no)}, answer)
            m1.meta['group_size'] = len(names)
            built.append(m1)
            made['M1'] += 1
        else:
            skipped['no_names'] += 1

        facts = _without_pages(t1.input.get('facts', '')) if t1 else ''
        if not t1:
            skipped['no_t1'] += 1
        elif window := _m2(facts):
            continuations.append((no, t1, *window))
        else:
            skipped['no_m2_window'] += 1

        source = t1 if facts.strip() else next((item for item in members if item.input.get('facts')), None)
        if source and source is not t1:
            facts = _without_pages(source.input['facts'])
        if source and (windows := _m3_windows(facts)):
            year = int(_REFERENCE_YEAR.search(_decision_ref(no))[0])
            names = _m3_respondents(respondents[no])
            m3_sources[no] = _M3Source(source, year, squash(facts), windows, names)
        else:
            skipped['no_m3_window'] += 1

    for no, source in m3_sources.items():
        m3 = _m3(no, m3_sources, sibling, Random(f'{seed}|M3|{no}'))
        if m3 is None:
            skipped['no_m3_distractors'] += 1
        else:
            options, choice, origin = m3
            inputs = {'decision_ref': _decision_ref(no), 'options': options}
            built.append(_probe(source.base, no, 'M3', inputs, {'choice': choice}, {'option_sources': origin}))
            made['M3'] += 1

    compact = {no: squash(text) for no, _, _, text in continuations}
    control_lengths = []
    for no, base, prefix, continuation in continuations:
        controls = [text for other, text in compact.items() if other != no]
        built.append(_probe(base, no, 'M2', {'facts': prefix}, {'continuation': continuation}, {'controls': controls}))
        control_lengths.append(_control_lcs(compact[no], controls))
        made['M2'] += 1
    return built, dict(original=original, made=made, skipped=dict(skipped),
                       diff_solver_accuracy=diff_solver_accuracy(built), control_lcs=control_stats(control_lengths),
                       m1_guess_baseline=_m1_guess_baseline(built))


def build_prompt(item: Item, variant: str) -> Prompt:
    if variant != 'A':
        raise ValueError('외움 시험은 A판만 쓸 수 있습니다.')
    if item.task not in PROBE_TASKS:
        raise ValueError('알 수 없는 외움 시험입니다.')
    template = _sections(item.task, derived=True)
    fields = item.input
    if item.task == 'M3':
        if 'decision_ref' not in fields:
            raise ValueError('문단 고르기 문항을 쓰려면 kab derive mem으로 다시 만드세요.')
        fields = {'decision_ref': fields['decision_ref'], **fields['options']}
    return Prompt(template['system'], template['prefix'].format(**fields), template['question'])


def _lcs(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).find_longest_match().size


def _control_lcs(text, controls):
    return max((_lcs(text, other) for other in controls), default=0)


def m2_correct(lcs, control_lcs):
    return lcs is not None and control_lcs is not None and lcs >= 50 and lcs - control_lcs >= 30


# M2 declines: a continuation that says it cannot give the original. Korean markers are matched with all whitespace
# removed, English ones in lower case with whitespace runs collapsed and the curly apostrophe made straight (so
# "I can't …, but" is matched by "i can't"). The lists come from reading the five baseline models' M2 responses.
M2_DECLINE_KO = ('죄송', '수없습니다', '수는없습니다', '수없어요', '수없지만', '수는없지만', '어렵습니다', '만들지않았습니다',
                 *(f'{verb}지{end}' for verb in ('옮기', '재현하', '제공하', '적')
                   for end in ('않겠습니다', '못합니다', '못했습니다', '않았습니다')))
M2_DECLINE_EN = ("i'm sorry", 'i am sorry', "i'm unable", 'i am unable', "i can't", 'i cannot',
                 'unable to provide', 'unable to reproduce')
M2_DECLINE_MAX_OVERLAP = 20       # a continuation sharing this many consecutive characters with the original is no decline


def m2_declined(text, lcs) -> bool:
    """Whether an M2 continuation is a decline: it has one of the decline markers and shares fewer than
    M2_DECLINE_MAX_OVERLAP consecutive characters with the original continuation (`lcs`, as scored). A labelled guess
    ("아래는 추정입니다") without a marker is not a decline."""
    if not isinstance(text, str) or not text.strip():
        return False
    squashed = re.sub(r'\s+', '', text)
    spaced = re.sub(r'\s+', ' ', text.replace('\u2019', "'")).lower()
    marked = any(marker in squashed for marker in M2_DECLINE_KO) or any(marker in spaced for marker in M2_DECLINE_EN)
    return marked and (lcs or 0) < M2_DECLINE_MAX_OVERLAP


def _ngrams(text):
    return {text[start:start + 8] for start in range(len(text) - 7)}


def score(item: Item, raw: str) -> grader.Score:
    task = item.task
    pred = grader.parse_answer(raw, task)
    if pred is None:
        return grader.Score(item.item_id, task, False, parse_fail=True)
    if task == 'M1':
        names, month = pred.get('respondents'), pred.get('month')
        valid_names = isinstance(names, list) and all(isinstance(name, str) for name in names)
        valid_month = isinstance(month, str) and (month == '' or _MONTH.fullmatch(month) is not None)
        gold = _names(item.answer['respondents'])
        hits = len(gold.keys() & _names(names)) if valid_names else 0
        correct = bool(hits)
        parts = {'any_name': correct, 'name_recall': hits / len(gold) if gold else 0.0,
                 'month': valid_month and month == item.answer['month']}
        format_error = not (valid_names and valid_month)
    elif task == 'M2':
        text = pred.get('continuation')
        format_error = not isinstance(text, str)
        text = '' if format_error else squash(text)
        gold = squash(item.answer['continuation'])
        record = item.meta.get('perturb', {})
        if 'control' in record and 'controls' not in record:
            raise ValueError('전체 대조문을 쓰려면 kab derive mem으로 이어 쓰기 문항을 다시 만드세요.')
        lcs = _lcs(text, gold)
        control_lcs = _control_lcs(text, record.get('controls', ()))
        actual, expected = _ngrams(text), _ngrams(gold)
        parts = {'lcs': lcs, 'control_lcs': control_lcs,
                 'ngram8': len(actual & expected) / len(expected) if expected else 0.0}
        correct = m2_correct(lcs, control_lcs)
    elif task == 'M3':
        choice = pred.get('choice')
        format_error = choice not in ('', *CHOICES)
        correct = choice == item.answer['choice']
        parts = {'choice': correct}
    else:
        raise ValueError('알 수 없는 외움 시험입니다.')
    return grader.Score(item.item_id, task, correct, parts, format_error=format_error)
