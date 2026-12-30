# k-antitrust-bench

[한국어](README.ko.md)

A benchmark built from cartel decisions of the Korea Fair Trade Commission (KFTC). Each decision states the articles it applied, when the violation started and ended, how serious the conduct was and the base rate that follows, the adjustments to the fine, and the fine itself. The benchmark gives a model parts of a decision with the commission's conclusions removed or masked (the fact sections for T1 to T3, the passages of the three adjustment steps for T4, the calculation conditions for T5), asks for those outcomes, and compares the answer with the decision. Scoring is exact match or a band check; no language model grades the answers.

**Status: v0.1, development set only.** The labels were audited by two AI reviewers. The author also compared 30 answer fields with the decision pages: 28 were marked the same and 2 different, both over how rounding is recorded; no label was changed (see Limitations).

- **Calculation (T5):** given the relevant sales, the base rate and the adjustment percentages (the arithmetic of the notice's steps, without leniency or bid-rigging reductions), the five models computed the final fine to the won for 95.0%–100.0% of 40 items with real amounts.
- **Articles (T1):** scored with old-law and current-law article numbers mapped onto each other, four models named the provisions the decision applied to the violation for 76.3%–84.2% of 38 items, Claude Haiku 5.5 for 13.2%.
- **Gravity and base rate (T3):** no model reached the score of a fixed answer that gives every item the answer key's most common grade and rate, 중대 (serious) at 3%: from the facts alone (T3L1) the best model scored 25.6% against 74.4% (43 items).
- **Skew toward 매우중대:** on those 43 items the models answered 매우중대 (very serious) 22 to 43 times, where the answer key has 6.
- **Memorization probes (small):** no probe detected memorization of the decisions; picking the original passage among four gave 25.8%–35.5% against 28.0% for rules that use no memory (62 items).

Closed book and prompt wording A (the default wording) unless stated; the denominators and conditions are under More on the headline figures below.

## Why

The questions a lawyer asks about a cartel case are the ones each KFTC decision answers: which provision, from when to when, how serious, which reductions, how much. The fining notice (과징금부과 세부기준 등에 관한 고시) fixes the arithmetic: in principle relevant sales times a base rate set by the gravity grade (where there are no sales or the relevant sales cannot be computed, a base amount set within the range for the grade instead; 1 T5orig item has one), then, within limits the notice sets, an adjustment for the duration and number of violations (위반행위의 기간 및 횟수 등에 따른 조정, the 1차 조정) and an adjustment for the respondent's intent or negligence and similar circumstances (위반사업자의 고의·과실 등에 따른 조정, the 2차 조정). In the final determination of the fine (부과과징금의 결정) the commission may reduce the amount further, within set limits, where it finds it excessive in view of the respondent's ability to pay, market or economic conditions and similar factors, stating why in the decision. Because the decisions state these steps, a model's answer can be checked against the commission's.

What this benchmark does:

- **Real Korean decisions.** 475 decisions from 2016 on, listed by the KFTC under 부당한 공동행위 (cartels) with a fine or a referral for prosecution as the main measure, whose order (주문) imposes a fine. The texts come from the public case system through the [kftc-decision-search](https://github.com/hyeokyun-kr/kftc-decision-search) collector.
- **Outcomes from the decision, judgement removed.** T1, T2 and T3L1 give the fact sections (기초사실·인정사실), never the order, the legal assessment, the sanction or the conclusion. T3L2 adds the commission's base-rate paragraph with grade words (the words that name the grade, such as 매우 중대한), rates and amounts masked. T4 gives no facts: all 121 items give the decision's passages for the three adjustment steps, with percentages, directions, amounts and notice clause numbers masked. T5 gives the calculation conditions (relevant sales or a fixed base amount, the base rate, the adjustments with their percentages).
- **Exact-match and band scoring, no LLM judge.** Article sets, dates with their bases, the grade with a base rate inside that grade's band in the notice version that applies to the decision (named in it, or inferred from its dates), adjustment lists, and amounts to the won.
- **AI-audited labels.** Two AI reviewers checked a random sample of 190 items against the decision texts ([docs/label_audit.md](docs/label_audit.md)).
- **Memorization probes.** Three probes test whether a model has seen the decisions, and a set with changed fining rules tests whether it follows the rules it is given.

## Results

### Closed book

No reference material beyond the item.

| Task | Claude Haiku 5.5 | Claude Sonnet 5.5 | Claude Opus 5.5 | GPT-6.1 Sol | GPT-6.1 Terra | Fixed answer 중대 3% | Items / decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 Articles applied | 13.2% | 78.9% | 76.3% | 81.6% | 84.2% | | 38 / 38 |
| T2 Start and end of the violation, with bases | 18.6% | 23.3% | 32.6% | 30.2% | 41.9% | | 43 / 9 |
| T3L1 Gravity and base rate, from the facts | 0.0% | 14.0% | 23.3% | 25.6% | 25.6% | 74.4% | 43 / 43 |
| T3L2 Gravity and base rate, with the reasoning paragraph | 0.0% | 42.9% | 35.7% | 50.0% | 47.6% | 78.6% | 42 / 42 |
| T4 Adjustments (reductions and increases) | 22.2% | 13.9% | 52.8% | 61.1% | 25.0% | | 36 / 36 |
| T5orig Fine calculation, real amounts | 95.0% | 100.0% | 100.0% | 100.0% | 97.5% | | 40 / 19 |
| T5syn Fine calculation, invented amounts | 92.3% | 96.2% | 96.2% | 100.0% | 96.2% | | 26 / 10 |

### Open book

The prompt also carries excerpts of the statute, its enforcement decree and the fining notice in force on the decision date.

| Task | Claude Haiku 5.5 | Claude Sonnet 5.5 | Claude Opus 5.5 | GPT-6.1 Sol | GPT-6.1 Terra | Items / decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | 76.3% | 84.2% | 86.8% | 84.2% | 84.2% | 38 / 38 |
| T2 | 32.6% | 23.3% | 32.6% | 30.2% | 32.6% | 43 / 9 |
| T3L1 | 48.8% | 23.3% | 18.6% | 27.9% | 27.9% | 43 / 43 |
| T3L2 | 61.9% | 52.4% | 54.8% | 42.9% | 33.3% | 42 / 42 |
| T4 | 63.9% | 55.6% | 66.7% | 66.7% | 8.3% | 36 / 36 |
| T5orig | 97.5% | 100.0% | 100.0% | 100.0% | 100.0% | 40 / 19 |
| T5syn | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 26 / 10 |

How to read these tables:

- **Score** is the share of items answered correctly. API errors, refusals, answers that cannot be parsed and answers in the wrong format all count as wrong.
- **Denominator: the common items**, those for which, in the same mode, all five models have a saved wording-A response (the response may be an error, a refusal or an unparseable answer; a model's runs are pooled, no item has a wording-A response in two of a model's runs in the same mode, and where a run asked an item again after an API error its last saved response counts), with the same items and the same prompt wording (A) in every column. Two kinds of run produced them. The Claude closed-book runs covered every development item except 32 long ones. The GPT runs and all open-book runs used samples of at most 45 items per task (all 26 T5syn items, as that task has only 26). The Claude Sonnet 5.5 run with wordings B and C used the same samples but has no wording-A answers, so it adds nothing to the common items. The samples were drawn before 15 decisions were removed from the release, and the items of those decisions left the samples too, so the other tasks keep fewer than 45 (last column); T5syn lost none. The full report also gives each run's score on all the items it answered.
- **`kab score` uses all 1,319 published development items** as the denominator, with unanswered items counted as wrong. `kab score --common` uses the items of these tables instead (see Usage).
- **Fixed answer:** answering 중대 at 3% for every item, the most common grade and the most common rate of that grade among the development T3 answers. It is computed from the answers, so it is a reference line, not a model.
- **Noise:** standard errors are clustered by group of related decisions. T2 has 9 decisions, so its closed-book standard errors are 10.3 pp to 17.8 pp (percentage points). Asking the same closed-book items again gave the same right or wrong result for 80.5%–100.0% of them per model and task ([docs/평가_오염.md](docs/평가_오염.md)).
- All runs used reasoning effort medium and at most 16,000 output tokens.

More on the headline figures:

All figures in the summary and in the sections below: closed book unless stated (no reference material beyond the item; open book adds excerpts of the statute, its enforcement decree and the fining notice in force on the decision date) and prompt wording A (the default of the three wordings). The task figures use the common items, those for which, in the same mode, all five models have a saved wording-A response (see Denominator above); the changed rules and the memorization probes use their own item sets (70 items from 26 decisions; 75, 76 and 62 items), for which every model also has a saved response. A saved response can be an API error, a refusal or an answer in the wrong format: it stays in the denominator and counts as wrong. The five models are Claude Haiku 5.5, Claude Sonnet 5.5, Claude Opus 5.5, GPT-6.1 Sol and GPT-6.1 Terra. Full tables: [docs/평가_개발세트.md](docs/평가_개발세트.md) and [docs/평가_오염.md](docs/평가_오염.md).

- **T5.** The models are given the relevant sales (or a fixed base amount), the base rate and the adjustment percentages. The 40 items with real amounts come from 19 decisions. On the 26 items with an invented amount (10 decisions; 25 with invented relevant sales, 1 with an invented fixed base amount) the five models scored 92.3%–100.0%. With the fining rules in the prompt changed, four of them gave the final amount of the changed rules on all 70 items. Each of these items changes one rule, the second-adjustment cap or the cap on the fine, chosen so that the final amount differs from the real notice's; only the final is checked (see Memorization probes and changed rules).
- **T1.** Articles are compared down to the article, paragraph and subparagraph. Remedy and fine articles in an answer are ignored, and old and current article numbers are mapped onto each other (see Limitations).
- **T3.** With the commission's base-rate paragraph added, grade and rate masked (T3L2), the best model scored 50.0% against 78.6% for the fixed answer (42 items). The two item samples were drawn separately: they share 30 decisions, and the same respondent in only 14, so the gap between the two scores is not the effect of the paragraph alone. T3L1 is the task on which the two AI reviewers of the label audit disagreed most: they agreed on 53.3% of its sampled items, and 11 of the 30 were judged not decidable from the input, all of them only in the exact rate within the band, which is not scored, so these verdicts affect no score (see Label audit).
- **Skew.** The answer key grades each item by the base rate the decision applied (the grade whose band holds that rate), so where a decision applied a rate outside the band of the grade its text states, the key follows the rate. By the grade written in the decisions' text, 8 of the 43 T3L1 items are 매우중대 ([docs/평가_개발세트.md](docs/평가_개발세트.md)).
- **Memorization.** Each probe has 62 to 76 items, so a weak effect can be missed. The results of the three probes are under Memorization probes and changed rules.

Scores that look odd were traced to their causes by reading the saved responses ([docs/results_notes.md](docs/results_notes.md)). Claude Haiku 5.5 scored 0.0% on closed-book T3 because it answered rates of 20%, 15% or 10%, the band ends of the 2026 notice (고시 제2026-3호), for 334 of 338 T3L1 answers; with the notice in the prompt it scored 48.8% and 61.9%. GPT-6.1 Terra fell from 25.0% to 8.3% on T4 with the notice in the prompt: 7 items it had right closed book became wrong, each with the right reason and direction but no percentage. It left the masked percentage null in 33 of 36 open-book answers and in 24 of 36 closed-book answers; a null percentage counts as wrong, because each listed adjustment must carry the decision's percentage.

## How it works

### Tasks

| Task | Input | Answer | Correct when | Published items / decisions |
| --- | --- | --- | --- | ---: |
| T1 Articles applied (적용 조문) | Fact sections | The articles of the Monopoly Regulation and Fair Trade Act applied to the violation, as article-paragraph-subparagraph | Same set as the decision, with old-law and current-law numbers mapped onto each other (old Article 19 corresponds to current Article 40; the scoring matches the numbers, though the provisions are not identical in content). Remedy and fine articles in the answer are ignored unless the decision's set has them | 374 / 78 |
| T2 Start and end of the violation, with bases (위반 시작일·종료일과 근거) | Fact sections | Start and end dates, and the basis of each from a fixed list of what the decision states as the reason for the date (start: agreement, first execution, first effect, other; end: abandonment of the agreement, end of execution, on-site inspection, the hearing date (심의일, the last hearing where there were several; coded 심의종결일), other). The list records what each decision states, not a legal rule; of the 53 items, 32 start at first execution (5 decisions), 17 on another basis (2) and 4 at the agreement (2) (`t2_bases` in data/items/v0/manifest.json) | Both dates and both bases match; some items accept a second basis ([docs/label_audit.md](docs/label_audit.md)) | 53 / 9 |
| T3L1 Gravity and base rate (중대성·부과기준율) | Fact sections | Grade (매우중대, 중대, 중대성약함) and base rate in %. The answer key's grade is the grade of the rate the decision applied, which can differ from the grade its text states | Same grade, and the rate inside that grade's band in the notice version that applies to the decision (named in it, or inferred from its dates; see the data card). The rate is scored only by its band, so the task comes down to choosing one of the three grades and a rate inside its band | 346 / 70 |
| T3L2 Gravity and base rate, with reasoning | Fact sections and the commission's base-rate paragraph with grade words, rates and amounts masked | As T3L1 | As T3L1 | 344 / 69 |
| T4 Adjustments (조정: 감경·가중) | The decision's passages for the three adjustment steps (1차 조정, 2차 조정, 부과과징금의 결정), with percentages, directions, amounts and notice clause numbers masked | For each step a list of (reason, direction, percent) | All three lists equal the decision's | 121 / 37 |
| T5orig Fine calculation (과징금 계산), real amounts | Decision date, notice version, law, relevant sales or fixed base amount, base rate, the adjustments with percentages, rounding unit | Base amount, after the first and the second adjustment, final fine | Final fine equal to the won (the intermediate steps are checked within one won and recorded, but do not decide the score). Kept only where the repository's calculator reproduces the fine in the decision | 55 / 19 |
| T5syn Fine calculation, invented amounts | As T5orig, with invented relevant sales or an invented fixed base amount | As T5orig | As T5orig | 26 / 10 |

Closed book gives no reference material beyond the item. Open book adds excerpts of the statute, its enforcement decree and the fining notice in force on the decision date; it is not a web search. Each question exists in three wordings (A, B, C); the tables use A.

The reason codes of T4 come from a codebook ([docs/코드북.md](docs/코드북.md)); the grade words are fixed in `kab/schema.py`; the calculation rules of each notice version are in [docs/계산규칙.md](docs/계산규칙.md).

### Split and test lock

The 475 decisions were split once, by groups of related decisions and by year, into 95 development and 380 test decisions ([data/splits/v0.json](data/splits/v0.json)). A group keeps together one decision listed under several numbers, decisions that divide one case, serial tenders whose decisions refer to each other, decisions whose fact sections share at least half of their 40-character shingles, and decisions with an identical item input. Decisions whose facts or answers appear in the repository's own test code are pinned to development.

Of the 95 development decisions, 15 name employees or other natural persons in their text. They were removed with their items and saved responses. The design said to stop if the removal took out more than 15% of the development items; it takes out 302 of 1,621 (18.6%, `removed_dev_items` in data/items/v0/manifest.json), more than that. The author decided to remove these decisions rather than mask the names, so that the published inputs would be the inputs the saved responses saw. Of the 80 that remain, 79 yield items: the published development set has 1,319 items from 79 decisions. AI readings made later found 9 more names in 8 of these decisions, each a person the public text names in full while masking the others; these names are masked instead (see Limitations).

The test set is not published. [data/test/lock.json](data/test/lock.json) holds the SHA-256 over the ids and inputs of its 6,118 items:

`77eda96065fb2db8ec077d5663acf88ab2a875004d9f3b3120a313d01a748a13`

The same hash in a later version means the same test inputs. The hash does not cover the answers; [data/test/answers_lock.json](data/test/answers_lock.json) holds one SHA-256 over the test answers as they are in this release. v0.1 gives no way to score on the test set: the lock fixes its items for a later release, and whether the development results hold on the test set is not reported here.

Holding the test items back is meant to make it harder to train or tune on the benchmark's own test items and answer keys in advance, and supports contamination checks; it does not keep the source decisions secret. The test decisions are public KFTC decisions, and their numbers are in the split file. One development decision has a footnote that states facts of a related test decision: its date, the type of conduct, the sanction and the fine for the whole case. 24 published development items quote that footnote, and so do their 24 copies in the re-run set. The case total is not the answer of any test T5 item.

### Label audit

Two AI reviewers, Claude Opus 5.5 and GPT-6.2 Astra (codex CLI, read-only), each checked the same 190 development items against the decision texts without seeing the other's verdicts or any model answer. The 32 items on which they disagreed were read again against the text in a third pass, also with an AI model. 180 of the 190 items are in this release; the other 10 come from the decisions removed for names, and their verdicts stay in the counts below. [docs/label_audit.md](docs/label_audit.md) lists the final verdict of each of the 29 third-pass items in this release.

- Extraction errors: none of the 190 items in the final verdicts. At first at least one reviewer called 7 items extraction errors; the third pass found none of them to be one. Each task's sample has 19 to 30 items, so per task the upper end of the 95% interval for the error rate is 11.4%–16.8%. These intervals treat the items as independent: they ignore that up to 3 items of a task come from one group of related decisions, and they do not cover errors that both reviewers miss. They bound the errors these reviewers catch, not every error.
- Not decidable from the input: 19, of which 11 are T3L1 items (of 30 sampled) whose input lacks the facts the commission used to pick the rate within the band. In all 11 the verdicts name only the rate, and the item keeps the band of its grade, so what is open is the exact rate, which is not scored; for none of them is the grade or the scored band open, so these verdicts affect no score. The 14 sampled T3L1 items on which the two reviewers disagreed ended as 7 correct and 7 open only in that exact rate. They stay in the set.
- More than one right answer: 10. The rules that accept the other answer were applied to the whole development and test sets.
- Agreement between the two reviewers: 53.3% (T3L1) to 100.0% (T1).

### Memorization probes and changed rules

- **M1:** given only the decision number (which contains the year), name a respondent and the year and month of the decision (75 decisions). The best three models named the month for 62.7%–72.0%. A memory-free guess, the number-proportional guess, divides the number by the largest number of that year among the split file's decision numbers and picks the month at the same fraction of the year: it gets 58.7%, and the difference between each of these models and this guess is not significant (McNemar exact p 0.06–0.66). The McNemar test pairs the model's answer with the guess on the same decision and uses only the decisions where one of the two is right: 21 to 24 of them for the best three models, so their scores would have to exceed the guess by 14.7 pp to 16.0 pp to reach p < 0.05. Every model stayed below the 84.0% that the date of the nearest-numbered other decision gives (test decisions included, computed at export because test dates are not published), a reference that assumes the other decisions' dates are known. Respondent names: 0.0%–1.3%, against 14.7% for guessing the five most frequent names.
- **M2:** continue a passage of the decision (76 items). No model produced 50 or more consecutive characters of the original, counted with whitespace removed (0.0% of 76 items), though Claude Haiku 5.5, GPT-6.1 Sol and GPT-6.1 Terra declined 39 to 55 of these requests, so they attempted a continuation for only 21 to 37 of the 76 (Claude Sonnet 5.5 declined 7 and returned 1 provider refusal with no text, so it attempted 68; Claude Opus 5.5 declined none). A response counts as a decline when it says it cannot give the original and shares fewer than 20 consecutive characters with it, counted with whitespace removed; the phrases are listed in [docs/평가_오염.md](docs/평가_오염.md). A decline says nothing about memory either way.
- **M3:** pick the original passage among four options (62 items). The five models scored 25.8%–35.5%, against 28.0% for the better of two rules that use no memory of the decisions (pick the option whose years are nearest the decision's year, or pick the longest option; options tied under a rule share its credit equally). The highest, GPT-6.1 Terra's 35.5%, has a Wilson 95% interval of 24.7%–47.9%, and the interval of every model includes 28.0%. The position of the original was shuffled at random, but in this set the most frequent letter is the answer for 35.5% of the items; choosing letters at random in the proportions GPT-6.1 Terra used would give 28.4%.
- **Changed rules (rules_fictional):** T5 items whose prompt states fining rules that differ from the real notice. Each item changes one rule, the second-adjustment cap (30 items) or the cap on the fine (38 as a share of relevant sales, 2 as the fixed amount used where there are no sales), chosen so that the final amount differs from the real notice's; only the final is checked. The first-adjustment cap and the way percentages within a step are combined are never changed, because none of the prepared values alters a development answer, so those two rules are not tested. Four models gave the changed rules' final amount on all 70 items (100.0%) and none gave the amount of the real notice. Claude Haiku 5.5 scored 82.9% and gave the real-notice amount for 12.9%.

## Usage

Python 3, standard library only (pytest for the tests). The test suite was run on Python 3.11.0. Most command output, the `--help` text and the documents in `docs/` other than the data card are in Korean.

```bash
git clone https://github.com/hyeokyun-kr/k-antitrust-bench
cd k-antitrust-bench
python3 -m pytest -q
python3 -m kab --help
```

The tests use the system's temporary folder. Keep it outside the checkout: the tests of the answer reader fail when it lies inside, because the reader refuses to run in a folder inside the repository.

The commands below and `python3 -m kab release-check .` work on this repository as published. In a clone, `release-check` runs its file checks and says that it skipped the checks that need the private lists and the test items (the test-input comparison, the forbidden names, the removed decisions). The commands in `--help` that rebuild the answers and items from the decision texts need the collector's data (`KAB_SOURCE_ROOT`) and working files that are not in this release.

**Score your own answers** on the development set. One JSON line per answer: `{"item_id": "...", "variant": "A", "raw": "<the model's text>"}`, or `"answer": {...}` in place of `raw`. The answer keys per task are in [examples/preds_example.jsonl](examples/preds_example.jsonl) and in the prompts.

```bash
python3 -m kab score --preds examples/preds_example.jsonl
python3 -m kab score --preds examples/preds_example.jsonl --json
```

The table gives, per task, answered items over all development items, the score, the 95% interval half-width from clustered standard errors, and the parse and format errors, then the fixed-answer line for T3 (labels are in Korean).

**See the prompt** a model gets for the first development item of a task:

```bash
python3 -m kab eval-prompt --task T3L1 --show
```

**Score comparably with the results tables.** Export the prompts the evaluation sends, wording A, for every published development item of a task (one JSON line per item with `system`, `user`, the `prompt_sha256` the saved runs record, and `long` for the items the baseline runs skipped). Send them to your model, write its answers as above with `"variant": "A"`, and score them on the items of the closed-book or open-book table:

```bash
python3 -m kab eval-prompt --task T1 --all --out prompts_T1.jsonl
python3 -m kab eval-prompt --task T1 --all --mode open --out prompts_T1_open.jsonl
python3 -m kab score --preds examples/preds_example.jsonl --common
python3 -m kab score --preds examples/preds_example.jsonl --common open
```

`--common` takes the items for which, in that mode, all five models of the shipped runs have a saved wording-A response (the last column of the tables) and counts wording A answers only. A score from it can be set beside the tables if the answers came from these prompts with the same output format; reasoning settings and output limits are yours to report.

**Rebuild the reports** from the saved responses in `data/runs/` (no model calls). In `results.jsonl` the `score` of a row is the score given when the response was saved; where `rescored.jsonl` has a row whose `source_row` points to it, that row's `score` replaces it. The reports do not rely on either: they grade every saved response again against the published items. In docs/평가_개발세트.md no response differs from the replaced score; in docs/평가_오염.md 19 differ, all M2 responses whose items lost the control passages taken from the removed decisions.

```bash
python3 -m kab eval-report
python3 -m kab contam-report
python3 -m kab eval-cost
python3 -m kab results-notes --check
```

**Run a model** on the development set. This calls the provider's API and is charged to your key (`KAB_ANTHROPIC_API_KEY` or `KAB_OPENAI_API_KEY`). The run stops when the cost estimated from token counts and the price table in `kab/models.py` would pass `--budget-usd`; this estimate is not a cap on what the provider bills. Responses are saved under `data/runs/<run_id>/`, and `python3 -m kab eval-report data/runs/<run_id> --out my_report.md` reports them (without `--out` it overwrites the shipped report).

```bash
python3 -m kab eval --model claude-haiku-5-5 --tasks T5orig --per-task 5 --variants A --budget-usd 1
```

## Limitations

- **Labels audited by AI; a person checked only 30 answer fields.** The audit above is the work of two AI reviewers and an AI third pass. The third pass was made by the author's own AI working session, which saw both reviewers' verdicts, so it is neither blind nor independent of the builder. The reviewers were shown, for each answer field, the quote from the decision that the answer was extracted from, which can pull them toward agreeing with the answer. On 30 December 2026 the author compared 30 answer fields from 23 development decisions (seven kinds of field, drawn by seed) with the decision pages: 28 were marked the same and 2 different. In those 2 (the final adjustment in decisions 2018-165 and 2019-176) the label says no adjustment, and the author had counted the dropping of amounts below KRW 1 million as a reduction. The benchmark records that step separately, as the rounding unit (`rounding_unit_krw` in the T5 input), so no label was changed. The author built the benchmark and saw the quoted passage highlighted, so this check is neither blind nor independent, and 30 fields are too few to give an error rate.
- **The test set is fixed, not secret.** The test decisions are public on the KFTC case system and in other public repositories, so their answers can be derived by anyone and may be in a model's training data. The test decision numbers are in the split file, and in the published inputs one development decision states facts of a related test decision (see Split and test lock). The lock shows that the test inputs were fixed at this release; it does not cover the answers.
- **No test-set results.** v0.1 reports development results only and offers no way to score on the test set. Whether the development findings hold there is open.
- **T3L1 predicts the grade from the facts; it does not rebuild the scoring table.** The notice versions that have a scoring table in their annex ([별표] 세부평가 기준표) set the grade, in principle, by its points, and let the commission set a different grade, stating the reason in the decision (in the later versions only where circumstances the table does not weigh would make applying it breach proportionality or equity). The table's inputs, such as the participants' combined market share and the amount of relevant sales, are often masked in the public decisions or given only in the commission's reasoning, which the T3L1 input leaves out. T3L1 therefore measures how well a model predicts, from the fact sections, the answer key's grade: the grade whose band holds the base rate the decision applied. The skew toward 매우중대 is a finding about the models; a rule of thumb such as "price fixing is very serious" is one possible reading, which this benchmark does not test.
- **Related cases across the split.** Some development and test decisions are related cases that share passages. The split groups only the relations listed above. Of the 360 test decisions with T1 facts, 269 share at least one 40-character piece of their facts (whitespace removed, pieces cut end to end) with a published development input; 69 share at least 10% of their pieces, 28 at least 30% and 1 at least 50% (`test_overlap` in data/items/v0/manifest.json).
- **Judgement tasks predict a discretionary decision.** In T3 and T4 the commission chooses a grade, a rate within a band and adjustments within limits. An answer that differs from the decision can be defensible; the score measures agreement with the commission, not legal correctness.
- **Calculator scope.** The calculator does not apply the base-amount reductions for cover bidders, losing bidders and joint bidders in bid rigging, amounts computed per tender and summed, the cap for trade associations, or leniency reductions. T5syn leaves out trade associations and fines set from a budget or dues, fines computed per tender, and respondents whose penalty passage shows bid-rigging reduction cues. T5orig keeps only fines the calculator reproduces.
- **Small comparison samples.** 26 to 43 items per task are common to all models, and T2 has 43 items from 9 decisions.
- **Open-book notice version.** The open-book excerpts give the notice in force on the decision date, while the T3 band comes from the version that applies to the decision (named in it, or inferred from its dates). For 13 of the 85 open-book T3 items the two bands differ. [docs/results_notes.md](docs/results_notes.md) gives the scores on the items where they agree.
- **T1 scoring rule.** A decision's application sentence lists, beside the violated article, the articles it applies for the remedy order and for the fine, and the prompt asks for every article applied. So a remedy or fine article in an answer is ignored unless the decision's set has it. Beside old Article 19 these are old Articles 21 and 22, and also current Articles 42 and 43, because old-law cases decided after the revised act took effect cite the current numbers as well. Beside current Article 40 they are Articles 42 and 43, and beside the old-law trade-association ban (Article 26), Articles 27 and 28. No answer in the data has the current act's trade-association article (Article 51), so the rule has no entry for it. The rule changed 45 of 1,606 T1 responses from wrong to right and none the other way, all of them answers of Claude Haiku 5.5 and Claude Sonnet 5.5. [docs/results_notes.md](docs/results_notes.md) gives the strict-rule scores for those two: Claude Haiku 5.5 closed book 14.8% instead of 21.2% over all its 358 closed-book T1 responses (the table's 13.2% is on the 38 common items), and Claude Sonnet 5.5 open book 63.2% instead of 84.2% on the 38 common items.
- **Masked figures.** The public decisions black out some figures. Items whose answer could not be read were not built, and some inputs lack facts the commission used (see the label audit).
- **Masked names.** In 8 development decisions the KFTC's public text left 9 natural-person names unmasked while masking the others. The release writes these 9 names as ○, letter for letter, in 297 published item rows (148 in data/items/v0, their 148 copies in the re-run set, and 1 M3 item that uses part of the source text as an option) and in 2 saved responses (`names_masked_at_export` in data/items/v0/manifest.json). Of the masked rows, 172 have saved responses (771 in all), produced on the unmasked text; no answer holds a name, and the scores are the same as before the masking. A prompt rebuilt from a masked row differs from the prompt the run sent: the row records the hashes of the input and prompts as run (`meta.input_sha256_as_run`, `meta.prompt_sha256_as_run`), and the reports match the saved responses against those. Forms with a surname and a title but no given name (for example 김 부장) are kept as in the public text. These names were found by AI readings of rare surname-initial words in context after the pattern searches had missed them; neither search can show that no name is left.
- **Run records.** The cost and call counts in `data/runs/*/manifest.json` are totals of each whole run, from before the 15 decisions were removed; [docs/평가_비용.md](docs/평가_비용.md) counts only the published responses. In the exported answer-extraction prompts (`kab/prompts/extract_v1.md`, `kab/prompts/verify_v1.md`) the example table row is invented, because the original row held a test item's values.

More on sources, construction and known issues: [docs/data_card.md](docs/data_card.md).

## License

Code: MIT ([LICENSE](LICENSE)). Data in `data/` (items, answers, split, test lock, saved responses and scores): CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)). The decision text quoted in the items, the two decision texts in `tests/fixtures/` and the notice and statute texts in `data/rules/` are treated as works that Article 7 of the Korean Copyright Act leaves unprotected; the licences cover what was made for this benchmark. Material that a decision quotes from others keeps any rights it has. See [docs/data_card.md](docs/data_card.md).

## Citation

[CITATION.cff](CITATION.cff), or:

```bibtex
@software{yun_k_antitrust_bench,
  author  = {Yun, Hyeok},
  title   = {k-antitrust-bench},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/hyeokyun-kr/k-antitrust-bench}
}
```
