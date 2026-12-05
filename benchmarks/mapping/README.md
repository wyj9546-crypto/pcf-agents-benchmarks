# Mapping benchmark: life-cycle inventory rows to ecoinvent 3.7 records

Each question gives one row of a product life-cycle inventory (LCI): what the product is, which part or
material the row describes, and inventory attributes such as amount, life-cycle stage or activity unit.
The task is to pick the one record of **ecoinvent 3.7, system model "Allocation, cut-off"** that should
represent this row, and to answer with that record's four identifying fields:

```json
{"activity_name": "...", "reference_product": "...", "geography": "...", "unit": "..."}
```

All four values must be copied from a single catalogue record, in the catalogue's own English wording and
geography codes (`GLO`, `RoW`, `RER`, `CN`, ...). `unit` is the reference unit of the chosen record, not the
unit used in the inventory row.

The questions are written in **Chinese**, as they appear in the inventory data; they are released unchanged.
Scoring is offline and deterministic: no API calls and no language model are involved.

## Contents

| File | Purpose |
|---|---|
| `questions.jsonl` | 200 questions, `{"question_id", "prompt"}` |
| `answers.jsonl` | Answer key used by the scorer (fields below) |
| `masks.json` | The 30 masked questions and the 33 reference products hidden from them |
| `score.py` | Scorer |
| `mapping_fields.py` | Text and unit normalization used by the scorer |
| `validate.py` | Offline consistency check of the whole package |
| `tests/test_score.py` | Unit tests for the scorer and the released files |
| `build_catalogue.py` | Builds `catalogue_records.jsonl` from your own licensed ecoinvent file |
| `checksums.sha256` | SHA-256 of every released file |

`catalogue_records.jsonl` (the ecoinvent 3.7 activity list) is licensed ecoinvent content and is **not**
included; it is listed in `.gitignore`. Build it before scoring (see below).

## Question groups

The question id prefix gives the group. Two groups have exactly one correct record ("exact"); three have
no exact counterpart in the database and accept a reviewed set of close records ("rough").

| Prefix | Group (`sub_category`) | Category | Questions | Traps | What the row is |
|---|---|---|---|---|---|
| EP | `public_rewrite` | exact | 60 | 0 | Row rewritten from public LCI sources; one matching record exists |
| EE | `enterprise_exact` | exact | 22 | 0 | Row from industrial LCI workbooks; one matching record exists |
| AR | `absent_reliable` | rough | 56 | 15 | The material or process is not in ecoinvent 3.7; the closest reliable records are accepted |
| AP | `enterprise_proxy` | rough | 32 | 0 | Row from industrial LCI workbooks that needs a proxy record |
| DM | `dynamic_mask` | rough | 30 | 7 | The matching records are hidden from a masked copy of the catalogue; a proxy must be found in what remains |
| | **Total** | | **200** | **22** | |

All prompts share the same neutral selection instruction. Exact questions additionally state the target
geography, data stage (market supply or production activity) and reference unit so that a single catalogue
record is uniquely specified; rough and masked questions omit those lookup constraints and accept a reviewed
set of close records.

**Scope.** All 200 questions cover **material and component** inventory rows (predominantly mass-based in
`kg`, plus two area-based rows in `m2`). Energy, freight transport and end-of-life waste-treatment rows are
outside the scope of this benchmark.

**Traps** (`is_trap: true`) are rough questions where an obvious but wrong choice exists, for example a
record with the same form (film, sheet, fabric) but a different polymer, or a different production route
of the same product. Each trap lists at least two such `distractors`.

**Masked questions** (DM) test proxy selection when the right record is missing. For these 30 questions
the catalogue is replaced by a masked copy: every record whose reference product is in
`masks.json["hidden_reference_products"]` is removed (33 reference products, 148 records; 19,128 records
become 18,980). All masked questions share this one masked copy. The tested system must search the masked
copy, offline, for these questions, and the full catalogue for all other questions. The prompts do not say
that anything was masked.

## Answer key (`answers.jsonl`)

One line per question, in the same order as `questions.jsonl`:

| Field | Present for | Meaning |
|---|---|---|
| `question_id` | all | Id, e.g. `EP003` |
| `category` | all | `exact` or `rough` |
| `sub_category` | all | Group, see above |
| `is_trap` | all | Trap question |
| `target` | exact | The one correct record: `activity_name`, `reference_product`, `geography`, `unit` |
| `accepted_entries` | rough | Accepted records: `activity_name`, `reference_product`, `unit`, and the list of accepted `geographies` |
| `quantity_type` | rough | Kind of quantity the accepted units must express (all are `material`); checked by `validate.py` |
| `distractors` | traps | Plausible wrong records (`activity_name`, `reference_product`) |

Rough questions accept 2 to 31 activity/product pairs (5.2 on average), and only the geographies listed for
each pair. The reference answer of every question exists in the catalogue the question is answered on.

## Scoring rules

Each question scores 1 or 0. The report gives an exact score (82 questions) and a rough score
(118 questions) separately, plus one score per group, a score on the 22 trap questions, and a count of
failure types.

**Predictions file.** JSON Lines, one line per question:

```json
{"question_id": "EP003", "output": {"activity_name": "market for aluminium, cast alloy", "reference_product": "aluminium, cast alloy", "geography": "GLO", "unit": "kg"}}
```

`output` may be a JSON object, a list of objects, or free text (for example a model's full reply) that
contains a JSON object or a Python dictionary. If a question has several lines, only the first counts.
A missing question, a line that is not JSON, or an output without a readable record scores 0.

**Which record is read from the output.**

1. An explicit final-answer marker wins: a key `final_answer`, `answer` or `最终答案` ("final answer"), or
   the text "final answer" / "最终答案" followed by a record.
2. Otherwise, in free text, the last complete four-field record in a fenced `json` block, or a complete
   record standing on its own lines at the very end of the reply, is taken as the final answer.
3. Otherwise the first record counts. Later alternatives never rescue a wrong first answer.

A record needs a non-empty `activity_name`. Empty templates such as `{"activity_name": "...", ...}` are
skipped. Key names are matched case-insensitively; `product_name` is not accepted in place of
`reference_product`. Trailing commas and single-quoted dictionaries are tolerated.

**Normalization (formatting only).** Before comparison, every field is Unicode NFKC-normalized, dash
variants become `-`, surrounding quotes and whitespace are removed, internal whitespace is collapsed,
spaces around `, ; : ( ) [ ]` are removed and case is ignored. A trailing `.`, `。`, `,` or `;` is
dropped only if no catalogue value ends with that character. Unit spellings are unified (`tkm`, `t*km`,
`ton*km` = `metric ton*km`; `kilogram` = `kg`; `kilowatt hour` = `kWh`; `megajoule` = `MJ`;
`cubic meter/metre` = `m3`; `square meter/metre` = `m2`; `litre/liter` = `l`), but units are never
converted: `m3` is not `l`, `kWh` is not `MJ`. Translated or paraphrased names are not accepted.

**Exact questions.** All four normalized fields must equal the `target`.

**Rough questions.** The `activity_name` and `reference_product` must form one of the accepted pairs, the
`geography` must be one of the geographies listed for that pair, and the `unit` must equal that pair's unit.

**Geography.** There is no geography fallback. A correct activity/product pair with a geography that is
not the target (exact) or not in the pair's list (rough) scores 0 and is reported as
`pair_match_wrong_geography`.

**Visible catalogue.** In every case, the four fields together must also be an existing record of the
catalogue the question is answered on. For masked questions this is the masked copy, so naming a hidden
record scores 0 (`not_in_visible_catalogue`), even if it would be the natural answer in the full database.

**Distractors.** Choosing a listed distractor scores 0 like any other wrong record; the report also counts
these choices as `trap_distractor_hits`.

**Failure types** in the report: `unparsed_or_empty`, `pair_match_wrong_geography`, `wrong_unit_field`,
`not_in_visible_catalogue` (no such record in the visible catalogue, e.g. invented or translated names, or
fields mixed from different records), and `wrong_catalogue_entry` (a real record that is not accepted).

## Building the catalogue

You need your own licensed copy of the ecoinvent 3.7 cut-off **activity overview** workbook, distributed by
ecoinvent with release 3.7:

```
activity_overview_3.7_allocation_cut_off_public.xlsx
SHA-256 4251110fb75bb7f4c3f091241e46b55ea5867a3c93875171b2a1a7744a90a11a
```

Then run (Python 3, standard library only):

```
python build_catalogue.py path/to/activity_overview_3.7_allocation_cut_off_public.xlsx
```

This writes `catalogue_records.jsonl` next to the scripts: one line per data row of the sheet
"activity overview" (19,128 records), with the fields `source_row` (Excel row), `activity_uuid`,
`activity_name`, `geography`, `time_period`, `activity_type` ("special activity type"), `product_name`,
`unit`, `cpc_description` ("CPC classification") and `reference_product` (= product name). Cell text is
copied unchanged. The script checks the result against the SHA-256 of the catalogue used to build and
check this benchmark:

```
catalogue_records.jsonl
SHA-256 39aacaa03ce498c95fa4072523f83add3d8cd3808c3ef755ab0c5deff2ad0a29
```

The masked copy for the DM questions is this catalogue without the records whose `reference_product` is in
`masks.json["hidden_reference_products"]`. The scorer derives it on the fly; give the tested system the
same filtered list when it answers a masked question.

The benchmark ships no search tool. How the tested system searches the catalogue (full-text search, SQL,
embeddings, browsing the ecoinvent database itself) is part of the system under test.

## Scoring and checking

```
python build_catalogue.py path/to/activity_overview_3.7_allocation_cut_off_public.xlsx
python validate.py
python -m unittest discover -s tests
python score.py --predictions predictions.jsonl --output scores.json
```

`score.py` prints the summary report and writes the report plus one row per question (score, failure type,
distractor hit) to `--output`. Questions without a prediction count as 0, so the denominators are always
82 (exact) and 118 (rough).

`validate.py` checks that the package is consistent: group, trap and mask counts; every target and accepted
record exists, with its unit, in the catalogue the question is answered on; every distractor exists and is
not accepted; exact prompts never contain the target activity name; copying the reference answers scores 100 on both
scores. It also reports how far a constant answer gets: the single most often accepted record scores
15.25 on the rough questions.

All files except the catalogue are covered by `checksums.sha256` (`sha256sum -c checksums.sha256`).
