"""docs/results_notes.md: the notes on three anomalous scores, with every number recomputed from saved runs.

The notes are TEMPLATE filled with values computed from the runs in docs/평가_오염_실행목록.json (their base set
holds the runs of docs/평가_실행목록.json), the development items and split, and the drop list when it exists
(drop_list: decisions left out of the public tree; a public clone has neither the list nor their items). An M3 item whose
options quote a dropped decision is left out as the public tree leaves it out.
No model is called. Strict T1 numbers regrade the saved responses with grader.score(..., ignore_sanctions=False).
The closing-sentence counts need the decision texts (data/work/decisions.jsonl), which the public tree does not
carry; without them --check leaves those fields unchecked.

python -m kab results-notes            print the notes
python -m kab results-notes --write    write docs/results_notes.md
python -m kab results-notes --check    exit 1 when docs/results_notes.md differs from the recomputed notes
"""
import difflib
import json
import random
import re
import string
from collections import Counter, defaultdict
from dataclasses import asdict
from math import comb
from pathlib import Path
from statistics import mean

from . import audit_t3, calculator, contam_report, grader, item_sets, paths, probes
from .codebook import map_article
from .eval_report import _failure_kind, _is_correct, _outcome, cluster_se, unit_of
from .items import load_split
from .report import wilson
from .sections import squash

DOC_PATH = paths.REPO / 'docs' / 'results_notes.md'
TEXTS_PATH = paths.DATA / 'work' / 'decisions.jsonl'
SEED = 20261221
SHUFFLES = 2000
HAIKU, SONNET, OPUS, SOL, TERRA = ('claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5', 'gpt-6.1-sol',
                                   'gpt-6.1-terra')
MODELS = (HAIKU, SONNET, OPUS, SOL, TERRA)
SHORT = {HAIKU: 'Haiku', SONNET: 'Sonnet', OPUS: 'Opus', SOL: 'Sol', TERRA: 'Terra'}
LABEL = {HAIKU: 'Claude Haiku 5.5', SONNET: 'Claude Sonnet 5.5', OPUS: 'Claude Opus 5.5', SOL: 'GPT-6.1 Sol',
         TERRA: 'GPT-6.1 Terra'}
T3 = ('T3L1', 'T3L2')
TEXT_FIELDS = frozenset({'closing_apply', 'closing_old_both', 'closing_leniency'})
MINUS = '−'

TEMPLATE = """# 결과 해설: 눈에 띄는 점수 세 가지

**읽는 법:** T1은 위반행위에 적용한 조문, T2는 위반 시작일·종료일, T3L1은 사실 부분만 보고 고르는 중대성 등급과 부과기준율, T3L2는 같은 답을 사실 부분에 부과기준율 문단(등급·율·금액은 가림)을 더해 고르는 과제, T4는 과징금 조정 사유·방향·비율, T5는 과징금 계산이다. 닫힌책은 문항 입력(의결서 발췌)만 주고, 열린책은 의결일에 시행 중인 법조문·고시 발췌를 함께 준다. M3는 보기 {m3_options}개 가운데 이름을 댄 의결서의 원문 글을 고르는 외움 시험이다(아무렇게나 골라 맞힐 확률 {m3_chance}).

엄격 규칙은 답의 조문을 모두 비교하던 처음 T1 채점 규칙이다. 섞기 p는 정답 여부 표시를 의결서 사이에서 무작위로 섞었을 때 관측한 만큼 큰 차이가 나오는 비율, 초기하 단측 p는 의결서를 무작위로 두 쪽에 나눴을 때 한쪽에 옛 의결이 관측한 만큼 이상 몰릴 확률, z는 차이를 표준오차로 나눈 값이다.

개발 세트 평가에서 눈에 띄는 점수 세 가지의 원인을 저장된 응답을 읽어 확인했다. 숫자는 모두 `python -m kab results-notes`가 저장된 응답과 문항에서 다시 센 값이다(공개 문항만, 새 모델 호출 없음, 섞기 검정은 난수 씨앗 {seed}로 {shuffles}번). 응답 수는 개발 세트 보고서의 '틀린 까닭' 절과 같은 기준이다. T1은 아래에서 바꾼 채점 규칙으로 센 값이고, 처음 규칙(엄격 규칙)의 값을 함께 적는다.

## T1 채점 규칙: 시정조치·과징금 조문은 빼고 비교

- **규칙:** 답에 위반 조문과 함께 적은 시정조치·과징금 조문은, 정답 위반 조문에 딸린 것이고 정답에 없으면 비교에서 뺀다. 옛 법 제19조에는 제21·22조와 현행법 제42·43조(현행법 시행 뒤 옛 법 사건 의결이 함께 든다), 현행법 제40조에는 제42·43조, 옛 법 사업자단체 금지(제26조)에는 제27·28조가 딸린다. 현행법의 제21·22조는 위반 조문이라 현행법 정답에서는 빼지 않는다. 위반 조문은 전과 같이 집합이 정확히 같아야 맞다(`exact`·`mapped` 모두). 이 조문만 적은 답은 틀림이다. 자진신고 감면 조문(옛 법 제22조의2, 현행법 제44조)은 법령 적용 문장에 나오지 않고 이를 적은 응답도 {leniency_responses}개라서 빼지 않는다. 과징금 산정 조문(옛 법 제55조의3) 같은 다른 조문도 빼지 않는다.
- **까닭:** 지시문은 "위반행위에 적용한 조문을 모두" 적으라고 한다. 공개 개발 T1 의결서 {closing_apply} 결론의 법령 적용 문장에서 위반 조문과 함께 이 조문을 "적용"한다고 적는다(옛 법 의결 {closing_old_both}건은 현행법 제42·43조도 함께 든다). 감면 조문을 든 결론 문장은 {closing_leniency}건이다. 정답에는 위반 조문만 있으므로(제재 조문이 든 정답 {gold_sanction}개), 이 조문을 적은 답을 틀렸다고 하면 지시문대로 한 답을 깎게 된다. 이 세 수는 의결서 원문에서 세므로 원문이 없는 공개 나무에서는 다시 세지 않는다.
- **영향:** 평가·오염 실행 목록의 T1 응답 {t1_n}개를 두 규칙으로 채점하면 {t1_up}개가 틀림에서 맞음으로, {t1_down}개가 맞음에서 틀림으로 바뀐다. {t1_who}

## 1. Claude Haiku 5.5 닫힌책: T1 점수가 낮고 T3 정답이 거의 없음

**T1 원인:** 엄격 규칙의 형식 오류는 대부분 위반 조문 뒤에 시정조치·과징금 조문을 항 없이 숫자 하나로 덧붙인 응답이었다. 규칙을 바꾼 뒤에도 점수가 낮은 것은 호 번호를 틀렸기 때문이다.

| T1 응답 {h1_n}개 | 맞음 | 틀림 | 형식 오류 |
| --- | ---: | ---: | ---: |
| 엄격 규칙 | {h1_strict_correct} | {h1_strict_wrong} | {h1_strict_fe} |
| 바꾼 규칙 | {h1_new_correct} | {h1_new_wrong} | {h1_new_fe} |

- 시정조치·과징금 조문을 넣은 응답은 {h1_listed}다. 같은 닫힌책에서 {h1_listed_others}. 엄격 규칙의 형식 오류에 든 읽을 수 없는 값은 {h1_strict_bad}이었다.
- 바꾼 규칙에서 남은 형식 오류에 든 읽을 수 없는 값은 {h1_new_bad}이다.{h1_24}
- 남은 틀림은 주로 호 번호다. 정답에 입찰담합 호(제8호)가 있는데 답에 없는 응답이 {h1_no8}개이고, 그 가운데 {h1_has7}개는 제7호를 적었다.

**T3 원인:** 기준율을 의결 당시 고시의 구간에서 고르지 않고 대부분 20%·15%·10% 가운데 하나로 답했다(T3L1 {h3_top_T3L1}, T3L2 {h3_top_T3L2}). 이 값은 {new_rules}의 구간 끝값과 같다. 공개 개발 문항의 정답 구간은 {gold_bands}다.

- T3L1 응답은 {h3_dist_T3L1}였다. T3L2 응답은 {h3_dist_T3L2}였다. 율이 정답 구간 안인 응답은 T3L1 {h3_inband_T3L1}, T3L2 {h3_inband_T3L2}다. 정답 구간 상한보다 높은 응답은 T3L1 {h3_above_T3L1}개, T3L2 {h3_above_T3L2}개다.
- 등급만 보면 T3L1 {h3_grade_T3L1}, T3L2 {h3_grade_T3L2}가 맞는다. T3L1에서는 {h3_very}를 매우중대로 골랐다.
- 키 빠짐과 파싱 실패는 {h3_missing}개다. 고시 원문을 준 열린책에서는 율을 3~9%로 답한 응답이 T3L1 {h3_open_mid_T3L1}, T3L2 {h3_open_mid_T3L2}이고, T3L1 {h3_open_correct_T3L1}, T3L2 {h3_open_correct_T3L2}가 맞는다.

## 2. 열린책이 닫힌책보다 낮은 칸

같은 문항·같은 판을 두 방식으로 푼 짝만 비교했다. 표준오차는 의결서 묶음 단위 군집 표준오차다.

| 칸 | 짝 | 닫힌책 → 열린책 | 차이 ± 표준오차 | 맞다가 틀림 / 틀리다가 맞음 | McNemar 정확 p |
| --- | ---: | --- | --- | --- | ---: |
| Claude Sonnet 5.5 T1 (엄격 규칙) | {pair_sonnet_strict} |
| Claude Sonnet 5.5 T1 (바꾼 규칙) | {pair_sonnet_new} |
| GPT-6.1 Terra T4 | {pair_terra} |
| Claude Opus 5.5 T3L1 | {pair_opus} |

- **Sonnet T1:** 열린책 참고 자료에 든 과징금 조문(옛 법 제22조, 현행법 제43조)을 답에 넣었다. {s_lost} 이런 응답은 열린책 {s_open_listed}, 닫힌책 {s_closed_listed}다. 바꾼 규칙에서는 열린책 {s_open_new}가 맞는다.
- **Terra T4:** 입력에서 가려진 조정 비율을 열린책에서는 적지 않고 null로 두었다. {t_lost} 비율을 null로 둔 응답은 열린책 {t_open_null}, 닫힌책 {t_closed_null}이다. 다른 네 모델의 열린책은 {t_others_null}다.
- **Opus T3L1:** 차이가 다시 풀기 잡음과 같은 크기다. 같은 닫힌책 조건을 다시 풀었을 때도 {o_rerun}였다. {o_lost} 참고 자료와 정답의 구간이 같은 {o_same_n}문항만 세면 닫힌책 {o_same_closed}, 열린책 {o_same_open}이다.

**알려진 문제: 열린책 참고 자료의 고시 판**

- 열린책 참고 자료는 의결일에 시행 중인 고시를 준다. 정답 구간은 의결서가 실제로 적용한 판으로 정하는데, 부칙에 따라 앞선 판일 수 있다. 공개 열린책 T3 문항 {k_total}개(T3L1 {k_n_T3L1}개, T3L2 {k_n_T3L2}개) 중 {k_diff}개(T3L1 {k_diff_T3L1}개, T3L2 {k_diff_T3L2}개)는 참고 자료 판의 정답 등급 구간이 정답 구간과 다르다. 그 가운데 {k_disjoint}개({k_disjoint_where})는 두 구간이 겹치지 않는다. 이 {k_diff}문항에서 다섯 모델의 정답은 열린책 {k_open}, 닫힌책 {k_closed}이다.
- 이번 판은 입력을 바꾸지 않았다. 아래는 열린책 정답률을 전체 문항과 구간이 같은 문항으로 나눠 센 값이다.

| 모델 | T3L1 전체 {k_n_T3L1} | T3L1 구간 같음 {k_same_T3L1} | T3L2 전체 {k_n_T3L2} | T3L2 구간 같음 {k_same_T3L2} |
| --- | ---: | ---: | ---: | ---: |
{k_table}

- {k_change} {k_order}

## 3. GPT-6.1 Sol: M3를 맞힌 의결서의 점수가 더 낮음

**원인:** {m_cause}

- Sol은 닫힌책 M3 {m_docs}문항(의결서마다 하나)에서 {m_correct}문항을 맞혔다. Sol은 개발 문항 일부만 풀었으므로 Sol이 푼 문항이 있는 의결서만 나눈다. M3를 맞힌 {m_correct}건 중 {m_pos}, 틀린 {m_wrong}건 중 {m_neg}이다. 차이는 {m_diff}(z {m_z})다. M3 정답 여부를 의결서 사이에서 섞으면 이만큼 큰 차이가 나오는 비율(섞기 p)은 {m_perm}이다.
- Sol의 M3 정답률 {m_rate}는 기억 없이 푸는 풀이의 최댓값({m_solver})이나 이 모델의 글자 분포({m_letters})와 구별되지 않는다. 그래서 M3 정답 여부로 외운 의결서를 가려낸다고 보기 어렵다.
- {m_direction}
- 차이의 상당 부분은 맞힌 쪽 의결서 {m_t2_docs}건의 T2 {m_t2_items}문항에서 온다. 이 문항의 점수는 {m_t2_acc}다. T2를 빼면 차이는 {m_not2}이고, 섞기 p는 {m_not2_perm}이다.
- 두 쪽의 의결 연도가 고르지 않다. {m_old_label} 의결은 맞힌 쪽 {m_old_pos}, 틀린 쪽 {m_old_neg}이다(초기하 단측 p {m_hyper}). Sol의 점수는 {m_old_label} 문항 {m_old_acc}, 2020년 이후 문항 {m_new_acc}다. 연도 구간 안에서 나눠도 차이는 {m_old_label} {m_in_old}, 2020년 이후 {m_in_new}로 남지만, 맞힌 쪽 표본이 작아 연도 차이의 몫을 따로 가려낼 수는 없다.
- 다른 네 모델에서 같은 구분의 차이는 {m_others}. 다섯 모델을 같은 방법으로 나눴으므로 그중 하나에서 큰 차이가 나는 것은 이상하지 않다.
"""


# ---------- formatting


def _pct(x) -> str:
    return '—' if x is None else f'{x * 100:.1f}%'


def _pts(x, *, signed=True) -> str:
    if x is None:
        return '—'
    return (f'{x * 100:+.1f}%p' if signed else f'{x * 100:.1f}%p').replace('-', MINUS)


def _diff_se(diff, se) -> str:
    return f'{_pts(diff)} ± {_pts(se, signed=False)}'


def _p(p) -> str:
    if p is None:
        return '—'
    return f'{p:.3f}' if p < 0.01 else f'{p:.2f}'


def _of(k, n) -> str:
    return f'{n}개 중 {k}개'


def _count_pct(k, n) -> str:
    return f'{k}개({_pct(k / n)})' if n else f'{k}개'


def _with_wilson(k, n) -> str:
    if not n:
        return f'{k}개'
    lo, hi = wilson(k, n)
    return f'{k}개({_pct(k / n)}, Wilson 95% {lo * 100:.1f}~{hi * 100:.1f}%)'


def _mean(values):
    values = list(values)
    return mean(values) if values else None


def _num(value) -> str:
    return f'{float(value):g}'


def _all_of(k, n, unit='개', all_particle='', some_particle='') -> str:
    """'n개 모두' when k == n, else 'n개 중 k개' (with the subject particle given for each form)."""
    return f'{n}{unit} 모두{all_particle}' if k == n else f'{n}{unit} 중 {k}{unit}{some_particle}'


def _join(names) -> str:
    return '·'.join(names)


# ---------- statistics


def mcnemar_p(lost: int, gained: int) -> float:
    """Exact two-sided McNemar p from the discordant pairs."""
    n = lost + gained
    if not n:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(lost, gained) + 1)) / 2 ** n)


def hypergeom_upper(k: int, n: int, successes: int, total: int) -> float:
    """P(X >= k) for X ~ Hypergeometric(total, successes, n draws)."""
    return sum(comb(successes, x) * comb(total - successes, n - x)
               for x in range(k, min(successes, n) + 1)) / comb(total, n)


def _side_stats(scores, labels, split_file):
    """scores: (document, decision_no, score) per item; labels: document -> M3 correct. Positive minus
    negative item mean with the clustered standard error of contam_report._relationship_section."""
    sides = {True: [], False: []}
    for document, decision, value in scores:
        if document in labels:
            sides[labels[document]].append((document, decision, value))
    positive, negative = sides[True], sides[False]
    if not positive or not negative:
        return None
    pos_mean, neg_mean = mean(v for *_, v in positive), mean(v for *_, v in negative)
    total = len(positive) + len(negative)
    values = [total * (v - pos_mean) / len(positive) for *_, v in positive]
    values += [-total * (v - neg_mean) / len(negative) for *_, v in negative]
    se = cluster_se(values, [unit_of(decision, split_file) for _, decision, _ in positive + negative])
    return dict(diff=pos_mean - neg_mean, se=se, pos=positive, neg=negative, pos_mean=pos_mean, neg_mean=neg_mean)


def permutation_p(scores, labels, observed, *, seed=SEED, shuffles=SHUFFLES) -> float | None:
    """Share of label shuffles over documents (counts kept) whose side difference is at least as large."""
    if observed is None or not shuffles:
        return None
    documents = sorted(labels)
    values = [labels[document] for document in documents]
    rng = random.Random(seed)
    by_document = defaultdict(list)
    for document, _, value in scores:
        if document in labels:
            by_document[document].append(value)
    hits = 0
    for _ in range(shuffles):
        rng.shuffle(values)
        sides = {True: [], False: []}
        for document, label in zip(documents, values):
            sides[label].extend(by_document[document])
        if sides[True] and sides[False]:
            hits += abs(mean(sides[True]) - mean(sides[False])) >= abs(observed) - 1e-12
    return hits / shuffles


# ---------- loading


_CLOSING = re.compile(r'주문과같이(?:의결|결정)')
_CLOSING_ARTICLE = re.compile(r'제(\d+)조(의\d+)?')


def closing_articles(text: str) -> set[str]:
    """Articles (조, '22의2' form) in the closing 법령의 적용 sentence: the 300 characters before the last
    '주문과 같이 의결', cut at the last '위반되므로'·'해당하므로'·'결론'."""
    text = squash(text or '')
    ends = list(_CLOSING.finditer(text))
    if not ends:
        return set()
    segment = text[max(0, ends[-1].start() - 300):ends[-1].start()]
    cut = max(segment.rfind(word) for word in ('위반되므로', '해당하므로', '결론'))
    segment = segment[cut:] if cut >= 0 else segment
    return {base + (suffix or '') for base, suffix in _CLOSING_ARTICLE.findall(segment)}


def drop_list() -> set[str]:
    """The decisions left out of the public tree: the private drop list in the source repository, nothing in a public
    clone (which has no private list and no item of those decisions). A partial set of private lists is an error."""
    from . import release
    return release.checkout_drop()


def load() -> dict:
    """Saved responses of the listed runs (contam_report._read_rows, current items) minus the drop list."""
    split_file = load_split()
    drop = drop_list()
    sets = contam_report._read_rows([], split_file)
    blocked = set()             # M3 items whose options quote a dropped decision (not in the public tree)
    if drop and sets.get('mem'):
        blocked = {item.item_id for item in item_sets.load_set('mem', tasks=('M3',))
                   if probes.option_sources(item.meta) & drop}
    sets = {name: [row for row in rows if row['decision_no'] not in drop
                   and row.get('document_id', row['decision_no']) not in drop and row['item_id'] not in blocked]
            for name, rows in sets.items()}
    items = {item_id: item for item_id, item in item_sets.items_for_manifest({'item_set': item_sets.BASE}).items()
             if item.meta.get('split') == 'dev' and item.decision_no not in drop}
    closings = None
    if TEXTS_PATH.is_file():
        from .corpus import load_working_copy
        wanted = {item.decision_no for item in items.values() if item.task == 'T1'}
        closings = {decision.decision_no: closing_articles(decision.text)
                    for decision in load_working_copy(TEXTS_PATH, only=wanted)}
    m3_items = []
    if sets.get('mem'):
        m3_items = [item for item in item_sets.load_set('mem', tasks=('M3',))
                    if item.decision_no not in drop and item.item_id not in blocked]
    return dict(sets=sets, items=items, split_file=split_file, closings=closings, m3_items=m3_items)


# ---------- T1


def _t1_parts(item, raw):
    """(articles value, ignored 조) of a T1 answer."""
    pred = grader.parse_answer(raw, 'T1') if isinstance(raw, str) else None
    value = pred.get('articles') if isinstance(pred, dict) else None
    return value, grader.sanction_articles(grader._articles_of(item.answer['articles']))


def lists_sanction(item, raw) -> bool:
    """Whether an answer names a remedy or fine article of the gold's violation article (the new rule drops it)."""
    value, ignore = _t1_parts(item, raw)
    elements = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    return any(isinstance(e, str) and grader._articles_of([e], ignore) != grader._articles_of([e])
               for e in elements)


def _unreadable(item, raw, *, ignore_sanctions):
    value, ignore = _t1_parts(item, raw)
    ignore = ignore if ignore_sanctions else frozenset()
    elements = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    return [e for e in elements if isinstance(e, str) and grader._articles_of([e], ignore) is None]


def _base_item(row, items):
    return items.get(row.get('base_item_id') or row['item_id'])


def strict_row(row, items):
    """The row graded by the strict T1 rule (sanction articles count)."""
    if row['task'] != 'T1' or row.get('score') is None or row.get('raw') is None:
        return row
    item = _base_item(row, items)
    if item is None:
        return row
    return dict(row, score=asdict(grader.score(item, row['raw'], ignore_sanctions=False)))


def _leniency(raw) -> bool:
    pred = grader.parse_answer(raw, 'T1') if isinstance(raw, str) else None
    value = pred.get('articles') if isinstance(pred, dict) else None
    elements = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    return any(isinstance(e, str) and re.search(r'(?:^|[^\d])(?:22의2|44)(?:조|$|-)', squash(e))
               for e in elements)


# ---------- sections


def _t1_values(data, out):
    items, sets = data['items'], data['sets']
    rows = [row for name in sorted(sets) for row in sets[name] if row['task'] == 'T1']
    up = down = 0
    changed, listing = Counter(), Counter()
    for row in rows:
        item = _base_item(row, items)
        new, old = _is_correct(row), _is_correct(strict_row(row, items))
        up += new and not old
        down += old and not new
        changed[row['model_id']] += new != old
        if item is not None and row.get('raw') is not None and lists_sanction(item, row['raw']):
            listing[row['model_id']] += 1
    out['t1_n'] = f'{len(rows):,}'
    out['t1_up'] = str(up)
    out['t1_down'] = str(down)
    models = [m for m in MODELS if any(row['model_id'] == m for row in rows)]
    moved = [SHORT[m] for m in models if changed[m]]
    silent = [SHORT[m] for m in models if not listing[m]]
    who = f'바뀐 응답은 모두 {_join(moved)} 응답이다.' if moved else '바뀐 응답은 없다.'
    if silent:
        who += f' {_join(silent)}의 T1 응답에는 이 조문이 없다.'
    out['t1_who'] = who
    out['leniency_responses'] = str(sum(_leniency(row.get('raw')) for row in rows))
    out['gold_sanction'] = str(sum(
        1 for item in items.values() if item.task == 'T1'
        and {a.split('-')[0] for a in item.answer['articles']} & {s for v in grader.SANCTION_ARTICLES.values()
                                                                  for s in v}))
    closings = data.get('closings')
    if closings is not None:
        regimes = defaultdict(set)
        for item in items.values():
            if item.task == 'T1':
                regimes[item.decision_no].update(a.split('-')[0] for a in item.answer['articles'])
        found = {no: arts for no, arts in closings.items() if no in regimes}
        old = [no for no in found if '19' in regimes[no] or '26' in regimes[no]]
        new = [no for no in found if no not in old]
        applies = (sum(1 for no in old if {'21', '22'} <= found[no] or {'27', '28'} <= found[no])
                   + sum(1 for no in new if {'42', '43'} <= found[no]))
        out['closing_apply'] = _all_of(applies, len(found), '건', '가', '이')
        out['closing_old_both'] = str(sum(1 for no in old if {'42', '43'} <= found[no]))
        out['closing_leniency'] = str(sum(1 for arts in found.values() if arts & {'22의2', '44'}))


def _rows(data, model, task, mode, name=item_sets.BASE):
    return [row for row in data['sets'].get(name, ()) if row['model_id'] == model and row['task'] == task
            and row['mode'] == mode]


def _haiku_t1(data, out):
    items = data['items']
    rows = _rows(data, HAIKU, 'T1', 'closed')
    n = len(rows)
    out['h1_n'] = str(n)
    for rule, graded in (('strict', [strict_row(row, items) for row in rows]), ('new', rows)):
        kinds = Counter(_failure_kind(row) for row in graded)
        out[f'h1_{rule}_correct'] = (_with_wilson(kinds['correct'], n) if rule == 'new'
                                     else _count_pct(kinds['correct'], n))
        out[f'h1_{rule}_wrong'] = str(kinds['wrong'] + kinds['missing'])
        out[f'h1_{rule}_fe'] = _count_pct(kinds['format_error'], n)
        bad = Counter(e for row, row_graded in zip(rows, graded) if _failure_kind(row_graded) == 'format_error'
                      for e in _unreadable(items[row['item_id']], row['raw'], ignore_sanctions=rule == 'new'))
        shown = bad.most_common(3 if rule == 'strict' else None)
        out[f'h1_{rule}_bad'] = ', '.join(f"'{value}' {count}번" for value, count in shown) or '없음'
        if rule == 'new':
            out['h1_24'] = (" '24'는 카르텔 의결이 적용하지 않는 옛 법 제24조(불공정거래행위의 시정조치)다."
                            if '24' in bad else '')
    out['h1_listed'] = f'{n}개 중 ' + _count_pct(sum(lists_sanction(items[r['item_id']], r['raw']) for r in rows), n)
    others, zeros = [], []
    for model in MODELS[1:]:
        group = _rows(data, model, 'T1', 'closed')
        if not group:
            continue
        k = sum(lists_sanction(items[r['item_id']], r['raw']) for r in group)
        (others if k else zeros).append(f'{SHORT[model]} {_of(k, len(group))}' if k else SHORT[model])
    parts = others + ([f'{_join(zeros)} 0개'] if zeros else [])
    out['h1_listed_others'] = ', '.join(parts) + '다' if parts else '다른 모델 응답은 없다'
    no8 = has7 = 0
    for row in rows:
        if _failure_kind(row) != 'wrong':
            continue
        item = items[row['item_id']]
        value, ignore = _t1_parts(item, row['raw'])
        gold = {map_article(a) for a in grader._articles_of(item.answer['articles'])}
        pred = {map_article(a) for a in (grader._articles_of(value, ignore) or set())}
        if '40-1-8' in gold and '40-1-8' not in pred:
            no8 += 1
            has7 += '40-1-7' in pred
    out['h1_no8'] = str(no8)
    out['h1_has7'] = str(has7)


def _version_names():
    return {version.effective_from: version.version for version in calculator.VERSIONS}


def _bands_text(version):
    bands = audit_t3.grade_bands(version)
    return ', '.join(f'{grade} {_num(band.low)}~{_num(band.high)}%' for grade, band in bands.items())


def _rate(row):
    parsed = row.get('parsed')
    if parsed is None and row.get('raw') is not None:
        parsed = grader.parse_answer(row['raw'], row['task'])
    return parsed if isinstance(parsed, dict) else {}


def _haiku_t3(data, out):
    items = data['items']
    missing = 0
    for task in T3:
        rows = _rows(data, HAIKU, task, 'closed')
        n = len(rows)
        rates = Counter(_rate(row).get('base_rate_pct') for row in rows)
        top = {rate: rates[rate] for rate in (20, 15, 10)}
        out[f'h3_top_{task}'] = _of(sum(top.values()), n)
        out[f'h3_dist_{task}'] = f'{n}개 중 ' + ', '.join(
            f'{_num(rate)}% {count}개' for rate, count in sorted(top.items(), key=lambda kv: -kv[1]))
        parts = [row['score']['parts'] for row in rows if _outcome(row) == 'answered']
        out[f'h3_inband_{task}'] = _with_wilson(sum(bool(p.get('base_rate_in_band')) for p in parts), n)
        out[f'h3_grade_{task}'] = _count_pct(sum(bool(p.get('gravity')) for p in parts), n)
        above = 0
        for row in rows:
            rate, band = _rate(row).get('base_rate_pct'), items[row['item_id']].meta.get('rate_band')
            above += isinstance(rate, (int, float)) and band is not None and rate > band['high']
        out[f'h3_above_{task}'] = str(above)
        missing += sum(_failure_kind(row) in ('missing', 'parse_fail') for row in rows)
        if task == 'T3L1':
            out['h3_very'] = _count_pct(sum(_rate(row).get('gravity') == '매우중대' for row in rows), n)
        group = _rows(data, HAIKU, task, 'open')
        mid = sum(isinstance(r := _rate(row).get('base_rate_pct'), (int, float)) and 3 <= r <= 9 for row in group)
        out[f'h3_open_mid_{task}'] = f'{len(group)}개 중 ' + _count_pct(mid, len(group))
        out[f'h3_open_correct_{task}'] = _of(sum(map(_is_correct, group)), len(group))
    out['h3_missing'] = str(missing)
    newest = calculator.VERSIONS[-1]
    out['new_rules'] = f'{newest.effective_from} 시행 고시({newest.version}: {_bands_text(newest.version)})'
    order = {version.version: i for i, version in enumerate(calculator.VERSIONS)}
    applied = sorted({version for item in items.values() if item.task in T3 and item.meta.get('rate_band')
                      for version in _versions(item.meta['rate_band'])}, key=order.get)
    groups = []
    for version in applied:
        if groups and _bands_text(groups[-1][-1]) == _bands_text(version):
            groups[-1].append(version)
        else:
            groups.append([version])
    out['gold_bands'] = ', '.join(
        f'{group[0]}~{group[-1]}는 {_bands_text(group[0])}' if len(group) > 1 else
        f'{group[0]}는 {_bands_text(group[0])}' for group in groups) or '—'


def _pairs(data, model, task, score=_is_correct, *, modes=('closed', 'open'), derived=None):
    """Pairs (closed row, open row) of the same item and variant; with derived, (original, rerun) pairs."""
    base = {(row['item_id'], row['variant'], row['mode']): row for row in data['sets'].get(item_sets.BASE, ())
            if row['model_id'] == model and row['task'] == task}
    if derived is None:
        keys = sorted({(i, v) for i, v, m in base if m == modes[0] and (i, v, modes[1]) in base})
        pairs = [(base[i, v, modes[0]], base[i, v, modes[1]]) for i, v in keys]
    else:
        pairs = []
        for row in data['sets'].get(derived, ()):
            if row['model_id'] == model and row['task'] == task:
                original = base.get((row.get('base_item_id') or row['item_id'], row['variant'], row['mode']))
                if original is not None:
                    pairs.append((original, row))
    return pairs


def _pair_stats(pairs, split_file, score=_is_correct):
    if not pairs:
        return None
    left = [score(a) for a, _ in pairs]
    right = [score(b) for _, b in pairs]
    diffs = [r - l for l, r in zip(left, right)]
    lost = sum(l and not r for l, r in zip(left, right))
    gained = sum(r and not l for l, r in zip(left, right))
    se = cluster_se(diffs, [unit_of(a['decision_no'], split_file) for a, _ in pairs])
    return dict(n=len(pairs), left=mean(left), right=mean(right), diff=mean(diffs), se=se, lost=lost,
                gained=gained, p=mcnemar_p(lost, gained))


def _pair_cell(stats) -> str:
    if stats is None:
        return '0 | — | — | — | —'
    return (f"{stats['n']} | {_pct(stats['left'])} → {_pct(stats['right'])} | {_diff_se(stats['diff'], stats['se'])}"
            f" | {stats['lost']} / {stats['gained']} | {_p(stats['p'])}")


def _band_kind(item):
    """'same', 'overlap' or 'disjoint': the open-book refs' band for the gold grade against the gold band."""
    band = item.meta.get('rate_band')
    if not band:
        return 'none'
    ref = _version_names()[calculator.ruleset_for(item.input['decision_date']).effective_from]
    refs_band = audit_t3.grade_bands(ref)[item.answer['gravity']]
    low, high = float(refs_band.low), float(refs_band.high)
    if (low, high) == (band['low'], band['high']):
        return 'same'
    return 'disjoint' if low >= band['high'] or high <= band['low'] else 'overlap'


def _versions(band) -> list[str]:
    """The 고시 versions behind a gold band ('제2017-21호, 제2021-50호' when the decision applied several)."""
    return [version.strip() for version in band['version'].split(',')]


def _in_band(item, answer) -> bool:
    """Whether the answered rate lies in the answered grade's band of a 고시 the gold was set from."""
    band = item.meta.get('rate_band')
    grade, rate = answer.get('gravity'), answer.get('base_rate_pct')
    return bool(band) and any(grade in (bands := audit_t3.grade_bands(version)) and bands[grade].contains(rate)
                              for version in _versions(band))


def _answer_text(answer) -> str:
    rate = answer.get('base_rate_pct')
    return f"{answer.get('gravity')} {_num(rate)}%" if isinstance(rate, (int, float)) else str(answer.get('gravity'))


def _null_rate(row) -> bool:
    parsed = _rate(row)
    return any(isinstance(entry, dict) and entry.get('pct') is None
               for step in grader.T4_STEPS if isinstance(parsed.get(step), list) for entry in parsed[step])


def _only_rate_null(item, row) -> bool:
    """Every step's reasons and directions match an accepted gold, and some rate is null."""
    parsed = _rate(row)

    def shape(entries):
        if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            return None
        return Counter((str(e.get('code', '')).strip(), e.get('direction')) for e in entries)

    for step in grader.T4_STEPS:
        accepted = [shape(rows) for rows in (item.answer[step], *(item.answer.get(f'{step}_alt') or ()))]
        if shape(parsed.get(step)) not in accepted:
            return False
    return _null_rate(row)


def _book_values(data, out):
    items, split_file = data['items'], data['split_file']
    strict = lambda row: _is_correct(strict_row(row, items))  # noqa: E731
    sonnet = _pairs(data, SONNET, 'T1')
    stats_strict = _pair_stats(sonnet, split_file, strict)
    out['pair_sonnet_strict'] = _pair_cell(stats_strict)
    out['pair_sonnet_new'] = _pair_cell(_pair_stats(sonnet, split_file))
    lost = [(a, b) for a, b in sonnet if strict(a) and not strict(b)]
    listed = sum(lists_sanction(items[b['item_id']], b['raw']) and _failure_kind(strict_row(b, items)) == 'format_error'
                 for _, b in lost)
    out['s_lost'] = (f'엄격 규칙에서 맞다가 틀린 {_all_of(listed, len(lost), "개", "", "가")} 이 경우였고 형식 오류로 '
                     '채점됐다.'
                     if lost else '엄격 규칙에서 맞다가 틀린 응답은 없다.')
    for mode in ('open', 'closed'):
        group = _rows(data, SONNET, 'T1', mode)
        out[f's_{mode}_listed'] = _of(sum(lists_sanction(items[r['item_id']], r['raw']) for r in group), len(group))
    group = _rows(data, SONNET, 'T1', 'open')
    out['s_open_new'] = f'{len(group)}개 중 ' + _count_pct(sum(map(_is_correct, group)), len(group))

    terra = _pairs(data, TERRA, 'T4')
    out['pair_terra'] = _pair_cell(_pair_stats(terra, split_file))
    lost = [b for a, b in terra if _is_correct(a) and not _is_correct(b)]
    null_only = sum(_only_rate_null(items[b['item_id']], b) for b in lost)
    out['t_lost'] = (f'맞다가 틀린 {_all_of(null_only, len(lost), "개", "", "는")} 사유와 방향은 맞고 비율만 null이다.'
                     if lost else '맞다가 틀린 응답은 없다.')
    for mode in ('open', 'closed'):
        group = [b if mode == 'open' else a for a, b in terra]
        out[f't_{mode}_null'] = _of(sum(map(_null_rate, group)), len(group))
    counts = []
    for model in MODELS:
        if model != TERRA:
            group = [b for _, b in _pairs(data, model, 'T4')]
            if group:
                counts.append((sum(map(_null_rate, group)), len(group)))
    if counts:
        low, high = min(k for k, _ in counts), max(k for k, _ in counts)
        sizes = sorted({n for _, n in counts})
        span = f'{low}개' if low == high else f'{low}~{high}개'
        out['t_others_null'] = f"{'·'.join(map(str, sizes))}개 중 {span}"
    else:
        out['t_others_null'] = '없음'

    opus = _pairs(data, OPUS, 'T3L1')
    out['pair_opus'] = _pair_cell(_pair_stats(opus, split_file))
    rerun = _pair_stats(_pairs(data, OPUS, 'T3L1', derived='rerun'), split_file)
    out['o_rerun'] = ('다시 풀기 짝이 없' if rerun is None else
                      f"{rerun['n']}짝에서 {_diff_se(rerun['diff'], rerun['se'])}(맞다가 틀림 {rerun['lost']}, "
                      f"틀리다가 맞음 {rerun['gained']})")
    lost = [(a, b) for a, b in opus if _is_correct(a) and not _is_correct(b)]
    if lost:
        shapes = Counter((_answer_text(_rate(a)), _answer_text(_rate(b))) for a, b in lost)
        (closed_text, open_text), top = shapes.most_common(1)[0]
        tops = [(a, b) for a, b in lost if (_answer_text(_rate(a)), _answer_text(_rate(b))) == (closed_text, open_text)]
        both = sum(_in_band(items[a['item_id']], _rate(a)) and _in_band(items[b['item_id']], _rate(b)) for a, b in tops)
        rest = [(a, b) for a, b in lost if (a, b) not in tops]
        mismatch = sum(_band_kind(items[a['item_id']]) != 'same' for a, _ in rest)
        text = (f'맞다가 틀린 {len(lost)}개 중 {top}개는 닫힌책에서 {closed_text}, 열린책에서 {open_text}로 답했다. '
                f'{"두 답은 모두" if both == top else f"그중 {both}개는 두 답이"} 정답 고시 판에서 고른 등급의 구간 안에 있다.')
        if rest:
            text += (f' 나머지 {len(rest)}개는 아래 고시 판 차이에 해당한다.' if mismatch == len(rest) else
                     f' 나머지 {len(rest)}개 중 {mismatch}개는 아래 고시 판 차이에 해당한다.')
        out['o_lost'] = text
    else:
        out['o_lost'] = '맞다가 틀린 응답은 없다.'
    same = [(a, b) for a, b in opus if _band_kind(items[a['item_id']]) == 'same']
    out['o_same_n'] = str(len(same))
    out['o_same_closed'] = _pct(_mean(_is_correct(a) for a, _ in same))
    out['o_same_open'] = _pct(_mean(_is_correct(b) for _, b in same))


def _refs_values(data, out):
    items = data['items']
    base = data['sets'].get(item_sets.BASE, ())
    open_ids = {task: sorted({row['item_id'] for row in base if row['mode'] == 'open' and row['task'] == task})
                for task in T3}
    kinds = {item_id: _band_kind(items[item_id]) for ids in open_ids.values() for item_id in ids}
    differ = [i for i in kinds if kinds[i] in ('overlap', 'disjoint')]
    disjoint = [i for i in kinds if kinds[i] == 'disjoint']
    out['k_total'] = str(sum(len(ids) for ids in open_ids.values()))
    out['k_diff'] = str(len(differ))
    out['k_disjoint'] = str(len(disjoint))
    for task in T3:
        out[f'k_n_{task}'] = str(len(open_ids[task]))
        out[f'k_diff_{task}'] = str(sum(kinds[i] in ('overlap', 'disjoint') for i in open_ids[task]))
        out[f'k_same_{task}'] = str(sum(kinds[i] == 'same' for i in open_ids[task]))
    years = sorted({items[i].decision_date[:4] for i in disjoint})
    refs = sorted({_version_names()[calculator.ruleset_for(items[i].input['decision_date']).effective_from]
                   for i in disjoint})
    out['k_disjoint_where'] = (f"{'·'.join(years)}년 의결, 참고 자료는 {'·'.join(refs)}" if disjoint else '없음')
    tally = Counter()
    for row in base:
        if row['item_id'] in differ and row['variant'] == 'A':
            tally[row['mode'], 'n'] += 1
            tally[row['mode'], 'k'] += _is_correct(row)
    out['k_open'] = _of(tally['open', 'k'], tally['open', 'n'])
    out['k_closed'] = _of(tally['closed', 'k'], tally['closed', 'n'])

    accuracy = {}
    lines = []
    for model in MODELS:
        cells = []
        for task in T3:
            rows = [row for row in base if row['model_id'] == model and row['task'] == task
                    and row['mode'] == 'open' and row['variant'] == 'A']
            same = [row for row in rows if kinds.get(row['item_id']) == 'same']
            accuracy[model, task] = (_mean(map(_is_correct, rows)), _mean(map(_is_correct, same)))
            cells.extend(_pct(value) for value in accuracy[model, task])
        lines.append(f'| {LABEL[model]} | ' + ' | '.join(cells) + ' |')
    out['k_table'] = '\n'.join(lines)
    deltas = {key: (b - a) for key, (a, b) in accuracy.items() if a is not None and b is not None}
    falls = [f'{SHORT[m]} {t}({_pts(d)})' for (m, t), d in sorted(deltas.items(), key=lambda kv: kv[1]) if d < 0]
    rises = [d for d in deltas.values() if d > 0]
    change = '구간이 같은 문항만 세면'
    if falls:
        change += f' {_join(falls)}만 내리고' + (' 나머지는' if rises else '')
    if rises:
        change += f' 모두 {_pts(min(rises), signed=False)}~{_pts(max(rises), signed=False)} 오른다.'
    else:
        change += ' 오르는 칸이 없다.'
    out['k_change'] = change
    orders = []
    for task in T3:
        known = [m for m in MODELS if None not in accuracy[m, task]]
        before = {m: accuracy[m, task][0] for m in known}
        after = {m: accuracy[m, task][1] for m in known}
        moved = [f'{SHORT[a]}·{SHORT[b]} {kind}({_pct(before[a])}·{_pct(before[b])} → '
                 f'{_pct(after[a])}·{_pct(after[b])})' for kind, a, b in order_changes(known, before, after)]
        orders.append(f'{task}의 순서 변화: {", ".join(moved)}.' if moved else f'{task}의 모델 순서는 그대로다.')
    out['k_order'] = ' '.join(orders)


def _relation(x, y) -> int:
    return 0 if abs(x - y) < 1e-12 else (1 if x > y else -1)


def order_changes(names, before: dict, after: dict) -> list[tuple[str, str, str]]:
    """(kind, a, b) for each pair whose order differs: '바뀜' (ahead → behind), '같아짐' (apart → tied) or
    '갈림' (tied → apart)."""
    changes = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            old, new = _relation(before[a], before[b]), _relation(after[a], after[b])
            if old != new:
                changes.append(('갈림' if old == 0 else '같아짐' if new == 0 else '바뀜', a, b))
    return changes


def _m3_labels(data, model):
    labels = {}
    for row in data['sets'].get('mem', ()):
        if row['model_id'] == model and row['task'] == 'M3' and row['mode'] == 'closed' and _outcome(row) == 'answered':
            labels[row['document_id']] = labels.get(row['document_id'], False) or _is_correct(row)
    return labels


def _item_scores(data, model):
    """(document, decision_no, item score, task, year) of the model's closed base items (variants averaged)."""
    by_item = defaultdict(list)
    for row in data['sets'].get(item_sets.BASE, ()):
        if row['model_id'] == model and row['mode'] == 'closed':
            by_item[row['item_id']].append(row)
    return [(rows[0].get('document_id', rows[0]['decision_no']), rows[0]['decision_no'],
             mean(map(_is_correct, rows)), rows[0]['task'], rows[0]['decision_date'][:4]) for rows in by_item.values()]


def _side_text(side):
    documents = {document for document, *_ in side}
    return f'{len(documents)}건({len(side)}문항, 점수 {_pct(mean(v for *_, v in side))})'


def _ro(number: str) -> str:
    """'으로' or '로' after a number read aloud (영·삼·육 end in a consonant other than ㄹ; 일·칠·팔 end in ㄹ)."""
    return '으로' if number[-1:] in '036' else '로'


def m3_reading(diff: float, se: float, perm: float | None) -> tuple[str, str]:
    """(cause, direction) sentences of section 3. The difference is called noise ('잡음 범위 안') only when
    |z| < 1.96 and the shuffle p ≥ 0.05; otherwise both numbers are given and the reading rests on the direction
    (memorizing would put the M3-correct side higher, not lower)."""
    if diff >= 0:
        return '맞힌 쪽의 점수가 더 낮지 않아 이 절의 차이는 없다.', '맞힌 쪽의 점수가 더 낮지 않다.'
    z = diff / se if se else None
    numbers = (f'z {z:.1f}'.replace('-', MINUS) + ', ' if z is not None else '') + f'섞기 p {_p(perm)}'
    if z is not None and abs(z) < 1.96 and perm is not None and perm >= 0.05:
        return ('외움의 증거로 보지 않는다. 차이는 잡음과 두 쪽의 의결 연도 차이가 겹친 것으로 보이며, 둘의 몫은 '
                '가려내지 못했다.',
                f'외웠다면 맞힌 쪽의 점수가 더 높아야 하는데, 실제로는 더 낮다({numbers}{_ro(numbers)} 잡음 범위 안).')
    return ('외움의 증거로 보지 않는다. 맞힌 쪽의 점수가 오히려 낮아 차이의 방향이 외움과 반대다. 두 쪽의 의결 연도 '
            '차이가 겹쳐 있어 그 몫은 가려내지 못했다.',
            f'외웠다면 맞힌 쪽의 점수가 더 높아야 하나 오히려 낮다({numbers}). 방향이 반대이므로 외움의 증거는 아니다.')


def _m3_values(data, out):
    split_file = data['split_file']
    labels = _m3_labels(data, SOL)
    scores = _item_scores(data, SOL)
    three = [(d, n, v) for d, n, v, *_ in scores]
    stats = _side_stats(three, labels, split_file)
    out['m_docs'] = str(len(labels))
    out['m_correct'] = str(sum(labels.values()))
    out['m_wrong'] = str(len(labels) - sum(labels.values()))
    if stats is None:
        for key in ('m_pos', 'm_neg', 'm_diff', 'm_z', 'm_perm'):
            out[key] = '—'
    else:
        out['m_pos'] = _side_text(stats['pos'])
        out['m_neg'] = _side_text(stats['neg'])
        out['m_diff'] = _diff_se(stats['diff'], stats['se'])
        out['m_z'] = f"{stats['diff'] / stats['se']:.1f}".replace('-', MINUS) if stats['se'] else '—'
        perm = permutation_p(three, labels, stats['diff'])
        out['m_perm'] = _p(perm)
    k, n = sum(labels.values()), len(labels)
    low, high = wilson(k, n)
    out['m_rate'] = f'{k}/{n}' + (f'({_pct(k / n)}, Wilson 95% {low * 100:.1f}~{high * 100:.1f}%)' if n else '')
    solvers = probes.diff_solver_accuracy(data['m3_items']) if data['m3_items'] else {}
    out['m_solver'] = _pct(max(solvers.values(), default=None))
    picks = Counter(contam_report._m3_pick(row) for row in data['sets'].get('mem', ())
                    if row['model_id'] == SOL and row['task'] == 'M3' and row['mode'] == 'closed')
    letters = probes.m3_letter_baselines(data['m3_items'], picks) if data['m3_items'] else {}
    out['m_letters'] = _pct(letters.get('expected'))
    if stats is None:
        out['m_cause'], out['m_direction'] = '비교할 의결서가 없다.', '맞힌 쪽의 점수가 더 낮지 않다.'
    else:
        out['m_cause'], out['m_direction'] = m3_reading(stats['diff'], stats['se'], perm)

    t2 = [(d, v) for d, _, v, task, _ in scores if task == 'T2' and labels.get(d)]
    out['m_t2_docs'] = str(len({d for d, _ in t2}))
    out['m_t2_items'] = str(len(t2))
    out['m_t2_acc'] = _pct(_mean(v for _, v in t2))
    no_t2 = [(d, n, v) for d, n, v, task, _ in scores if task != 'T2']
    stats_no_t2 = _side_stats(no_t2, labels, split_file)
    out['m_not2'] = _diff_se(stats_no_t2['diff'], stats_no_t2['se']) if stats_no_t2 else '—'
    out['m_not2_perm'] = _p(permutation_p(no_t2, labels, stats_no_t2['diff'])) if stats_no_t2 else '—'

    year_of = {d: year for d, _, _, _, year in scores}
    sided = {d: labels[d] for d in year_of if d in labels}
    first = min(year_of.values(), default='2016')
    out['m_old_label'] = f'{first}~2019년'
    old = {d for d in sided if year_of[d] <= '2019'}
    pos_docs = [d for d in sided if sided[d]]
    neg_docs = [d for d in sided if not sided[d]]
    pos_old, neg_old = sum(d in old for d in pos_docs), sum(d in old for d in neg_docs)
    out['m_old_pos'] = f'{len(pos_docs)}건 중 {pos_old}건'
    out['m_old_neg'] = f'{len(neg_docs)}건 중 {neg_old}건'
    out['m_hyper'] = _p(hypergeom_upper(pos_old, len(pos_docs), len(old), len(sided))) if sided else '—'
    in_sides = [(d, n, v, year) for d, n, v, _, year in scores if d in sided]
    out['m_old_acc'] = _pct(_mean(v for *_, v, year in in_sides if year <= '2019'))
    out['m_new_acc'] = _pct(_mean(v for *_, v, year in in_sides if year >= '2020'))
    for key, keep in (('m_in_old', lambda year: year <= '2019'), ('m_in_new', lambda year: year >= '2020')):
        pos = [v for d, _, v, year in in_sides if keep(year) and sided[d]]
        neg = [v for d, _, v, year in in_sides if keep(year) and not sided[d]]
        pos_n = len({d for d, _, _, year in in_sides if keep(year) and sided[d]})
        neg_n = len({d for d, _, _, year in in_sides if keep(year) and not sided[d]})
        out[key] = (f'{_pts(mean(pos) - mean(neg))} [맞힌 쪽 {pos_n}건 {len(pos)}문항, 틀린 쪽 {neg_n}건 {len(neg)}문항]'
                    if pos and neg else '—')

    others = []
    for model in MODELS:
        if model == SOL:
            continue
        labels_m = _m3_labels(data, model)
        stats_m = _side_stats([(d, n, v) for d, n, v, *_ in _item_scores(data, model)], labels_m, split_file)
        if stats_m is not None:
            others.append((SHORT[model], stats_m['diff'], stats_m['se']))
    if others:
        low, high = min(d for _, d, _ in others), max(d for _, d, _ in others)
        inside = all(se is not None and abs(d) < se for _, d, se in others)
        out['m_others'] = (f'{_pts(low)}~{_pts(high)}이고, ' +
                           ('모두 표준오차 한 배 안이다' if inside else
                            '표준오차 한 배를 넘는 모델: ' + _join(n for n, d, se in others if se is None or abs(d) >= se)))
    else:
        out['m_others'] = '없다'


def compute(data: dict) -> dict[str, str]:
    """Every field of TEMPLATE that the data allows (the closing-sentence counts need data['closings'])."""
    out = dict(seed=str(SEED), shuffles=f'{SHUFFLES:,}', m3_options=str(len(probes.CHOICES)),
               m3_chance=f'{100 / len(probes.CHOICES):g}%')
    _t1_values(data, out)
    _haiku_t1(data, out)
    _haiku_t3(data, out)
    _book_values(data, out)
    _refs_values(data, out)
    _m3_values(data, out)
    return out


# ---------- template


def fields(template: str = TEMPLATE) -> list[str]:
    return [name for _, name, _, _ in string.Formatter().parse(template) if name]


def render(values: dict, template: str = TEMPLATE) -> str:
    missing = [name for name in dict.fromkeys(fields(template)) if name not in values]
    if missing:
        raise ValueError('값을 셀 수 없는 칸이 있습니다(의결서 원문이 필요): ' + ', '.join(missing))
    return template.format_map(values)


def _pattern(template: str) -> re.Pattern:
    parts, seen = [], set()
    for literal, name, _, _ in string.Formatter().parse(template):
        parts.append(re.escape(literal))
        if name:
            parts.append(f'(?P={name})' if name in seen else f'(?P<{name}>.*?)')
            seen.add(name)
    return re.compile(''.join(parts), re.DOTALL)


def check(text: str, values: dict, template: str = TEMPLATE) -> tuple[list[str], list[str]]:
    """(problems, unchecked fields) of a notes text against the recomputed values: the text must equal the
    template filled with them. Fields the values lack (closing-sentence counts without the decision texts) are
    read from the text and left unchecked."""
    unchecked = [name for name in dict.fromkeys(fields(template)) if name not in values]
    filled = dict(values)
    match = _pattern(template).fullmatch(text)
    for name in unchecked:
        filled[name] = match[name] if match else '{' + name + '}'
    expected = render(filled, template)
    if expected == text:
        return [], unchecked
    problems = [f'{name}: 문서 {match[name]!r} · 다시 센 값 {values[name]!r}'
                for name in dict.fromkeys(fields(template)) if match and name in values and match[name] != values[name]]
    diff = difflib.unified_diff(text.splitlines(), expected.splitlines(), '문서', '다시 센 값', lineterm='', n=0)
    head = '다른 칸(문서에서 읽은 값은 추정):' if problems else '문서의 글이 틀과 다릅니다:'
    return [head, *problems, '줄 차이:', *list(diff)[:40]], unchecked


def main(*, write: bool = False, check_only: bool = False, doc: Path = DOC_PATH, data: dict | None = None) -> int:
    values = compute(load() if data is None else data)
    doc = Path(doc)
    if check_only:
        problems, unchecked = check(doc.read_text(encoding='utf-8'), values)
        for line in problems:
            print(line)
        if unchecked:
            print('원문이 없어 확인하지 않은 칸: ' + ', '.join(unchecked))
        checked = len(set(fields())) - len(unchecked)
        print(f'{doc.name}: 값 {checked}칸 ' + ('중 불일치 있음' if problems else '모두 일치'))
        return 1 if problems else 0
    text = render(values)
    if write:
        doc.write_text(text, encoding='utf-8')
        print(f'결과 해설 {doc}')
    else:
        print(text, end='')
    return 0
