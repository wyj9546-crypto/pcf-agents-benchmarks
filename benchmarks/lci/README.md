# LCI benchmark: building a life-cycle inventory from a one-sentence question

85 questions of the form "build the life-cycle inventory of product X" with reference inventories and an automatic
scorer. A system under test sees only the question sentence (product, its mass or functional unit, and the life-cycle
scope). It is not told what the inventory is for, how fine it must be or which scenario to assume: deciding that is
part of the task.

```
benchmarks/lci/
  README.md
  cases.json                         metadata of the 85 questions
  questions/<id>/question.json       what the system under test sees
  references/<id>/reference.json     reference inventories (for scoring only)
  score.py                           scorer command line
  scoring/                           scorer modules (judge client, part-tree items, process-and-flow check)
  tools/reference_as_answer.py       writes references in the answer format (format example, scorer self-check)
  checksums.sha256                   SHA-256 of cases.json and every question and reference file
```

Check the data with `sha256sum -c checksums.sha256` (run in this folder).

## Questions

`questions/<id>/question.json`:

```json
{"case_id": "P-SUL01",
 "question": "请为硫酸（98%）建立生命周期清单，功能单位：1 吨 98% 硫酸，出厂（合计 1 t），范围从原材料获取到产品出厂。",
 "boundary": "cradle-to-gate"}
```

The question sentences are in Chinese; most name the product in English as well. Assembled products state the
product mass without packaging; process products state a functional unit (for example 1 t of product at the factory
gate). `cases.json` holds per question: product name, product type, sector (`sector`, with `sector_en`), boundary,
geography, the life-cycle stages in scope (`stages` names one of the two stage lists at the top of the file), the
stated mass in kg (`total_mass_kg`, used by the scorer), the source of the reference (`source_type`, `family`),
whether the product is complex, and the question text.

Two product types:

| Type | Reference, part 1 | Reference, part 2 |
|---|---|---|
| Assembled (65) | Part tree: product, first-layer parts, sub-parts, down to materials and purchased components; every row has a mass, material rows have a forming process; the material make-up of the whole product | Processes per part (forming, assembly), packaging, transport, use and end of life, each with its flows and amounts |
| Process (20) | Product composition with masses | Unit operations along the process route, each with inputs and outputs and amounts; 3–6 marked key flows whose amounts are scored |

End rows of the part tree are a single material, or a purchased component for which background databases hold a
record of its own (IC packages, bare boards, cells, capacitors, resistors, inductors, diodes, transistors, LEDs,
connectors, cables, display panels, power modules). Devices without such a record (relays, contactors, thermostats,
sensors, breakers, fuses, surge protectors, small pumps, compressors, valves, tyres, lamps) and whole circuit boards
are split one layer further. Every row is named specifically enough to look up an emission factor.

### Counts

85 questions: 65 assembled, 20 process; 53 complex (all assembled). 64 cradle-to-grave, 21 cradle-to-gate.
In total the references hold 2,871 end rows, 1,974 processes, 4,262 flows and 85 key flows.

| Type | Sector | Questions | Complex | Products |
|---|---|---|---|---|
| Assembled | Vehicles and vehicle parts | 11 | 10 | battery electric compact SUV, heavy-duty tractor unit, metro motor car, 125 cc motorcycle, pedelec, e-kick scooter, city bicycle, 60 kWh traction battery pack, 150 kW traction motor, 150 kW traction inverter, front wheel corner module |
| Assembled | Consumer electronics | 12 | 9 | smartphone; 11 measured products (see Data sources): all-in-one desktop, digital camera, camcorder, desktop PC, two game consoles, two laptops, LCD TV, inkjet printer, tablet |
| Assembled | Household appliances | 10 | 9 | refrigerator-freezer, washing machine, dishwasher, split air conditioner, vacuum cleaner, microwave oven, built-in oven, espresso machine, storage water heater, kettle |
| Assembled | Machinery and industrial equipment | 10 | 9 | 22 t excavator, vertical machining centre, 100 kW tractor, industrial robot, screw compressor, electric forklift, in-line pump with drive, helical gear reducer, cordless drill, petrol lawn mower |
| Assembled | Electrical and energy equipment | 10 | 8 | 3.4 MW wind turbine, 400 W PV module, 10 kW PV inverter, 630 kVA transformer, 10 kWh home battery, 11 kW wall charger, 11 kW induction motor, LED street light, smart meter, miniature circuit breaker |
| Assembled | ICT and office equipment | 8 | 6 | rack server, 48-port switch, Wi-Fi router, laser printer, DLP projector, UPS, external hard drive, LCD monitor (measured) |
| Assembled | Furniture and household goods | 4 | 2 | office chair, baby stroller, pocket spring mattress, oak dining table |
| Process | Building materials | 4 | 0 | fired clay bricks, Portland cement CEM I, float glass, EAF reinforcing bar |
| Process | Chemicals and plastics | 4 | 0 | detergent powder, ammonium nitrate fertiliser, PET bottles, water-based wall paint |
| Process | Packaging | 3 | 0 | corrugated boxes, aluminium cans, LDPE carrier bags |
| Process | Textiles and leather | 3 | 0 | denim jeans, chrome-tanned leather, cotton T-shirt |
| Process | Food and beverages | 2 | 0 | lager beer in glass bottles, pasteurised milk in cartons |
| Process | Basic chemicals | 1 | 0 | sulfuric acid |
| Process | Cement and concrete | 1 | 0 | ready-mixed concrete C30/37 |
| Process | Paper and paper packaging | 1 | 0 | testliner from recovered paper |
| Process | Plastic products | 1 | 0 | injection-moulded PP crate |

## Data sources

- **Measured consumer electronics (12 questions, ids `B-*`)**: the 11 consumer-electronics products and the LCD monitor
  take their part masses and per-part material subtotals from the laboratory disassembly data of Babbitt, C. W.,
  Madaka, H., Althaf, S., Kasulaitis, B. & Ryen, E. G. Disassembly-based bill of materials data for consumer electronic
  products. *Scientific Data* 7, 251 (2020); data on figshare, doi:10.6084/m9.figshare.11306792. Rows taken from the
  data carry a `source` field (file, sheet, row, column). The split one layer below those subtotals was written by the
  benchmark authors. In 11 parts the materials add up to slightly less than the measured part mass; the gap is the
  unidentified share in the source data and has no row of its own. These products date from 1998 to 2011.
- **All other references (73 questions)** were written by the benchmark authors at the level of typical industry
  practice for the product class: the orders of magnitude are sound, but they are not measurements of one product or
  one plant. Shares inside split composite parts follow the usual make-up of such parts.
- The references have **not** been checked item by item by independent experts (`expert_confirmed: false`). Another
  knowledgeable author would differ in details.

## Answer format

The system under test writes one file per question: `<answers_dir>/<id>/final_document.json`.

```json
{
  "bom": {"nodes": [
    {"node_id": "product", "parent_id": null, "name": "Electric kettle, 1.7 L", "quantity_value": 1, "quantity_unit": "item"},
    {"node_id": "body", "parent_id": "product", "name": "Kettle body", "quantity_value": 0.62, "quantity_unit": "kg"},
    {"node_id": "body.shell", "parent_id": "body", "name": "Stainless steel shell", "quantity_value": 0.41, "quantity_unit": "kg"},
    {"node_id": "body.handle", "parent_id": "body", "name": "Polypropylene handle",
     "quantity_range": {"lower": 0.15, "upper": 0.25, "unit": "kg"}}
  ]},
  "lci": {
    "foreground_processes": [
      {"node_id": "P1", "name": "Deep drawing of the stainless steel shell", "stage": "manufacturing"}
    ],
    "exchanges": [
      {"exchange_id": "P1.F1", "name": "Electricity", "quantity": {"value": 0.3, "unit": "kWh"}},
      {"exchange_id": "P1.F2", "name": "Stainless steel scrap", "quantity": {"minimum": 0.03, "maximum": 0.05, "unit": "kg"}}
    ],
    "relations": [
      {"relation_type": "input_to", "subject_id": "P1.F1", "object_id": "P1"},
      {"relation_type": "output_of", "subject_id": "P1.F2", "object_id": "P1"}
    ]
  }
}
```

- `bom.nodes`: the part tree (for process products: the product composition). Exactly one node has no `parent_id`;
  it is the product. A node's mass is `quantity_value` + `quantity_unit`, or the middle of `quantity_range`; mass units
  are `kg`, `g`, `mg`, `t`. Nodes without a mass unit count only through parts inside them that have one. Optional:
  `explanatory_node_ids` (top level) lists nodes that are notes rather than inventory rows; they never earn credit,
  nor do nodes whose id ends in `.remainder`.
- `lci.foreground_processes`: processes with `node_id`, `name` and a free-text `stage`.
- `lci.exchanges`: flows with `exchange_id`, `name` and `quantity` (`value`, or `minimum` and `maximum`; numbers or
  numeric strings). Units read for amounts: `kg`, `g`, `mg`, `t`, `tonne`, `ton`, `l`/`litre`/`liter` (as kg), `m3`
  (as 1000 kg), `MJ`, `GJ`, `kJ`, `kWh`, `MWh`, `Wh`, `tkm`, `t*km`, `kgkm`.
- `lci.relations`: attach each flow to its process, `input_to` (input) or `output_of` (output).
  Without `relations`, the scorer looks for a raw single-call reply stored next to the answer
  (`raw_single_call_*.json`: a chat-completion response whose message content is a JSON object with `processes`
  `[{"id", "name", "stage"}]` and `exchanges` `[{"name", "process", "category", "direction"}]`; an explicit
  `direction` is used when present, otherwise output categories such as `waste`, `emission`, `co_product`, `loss`
  or `output` count as outputs and the rest as inputs). With neither, flows count as named but never as placed
  under the right process.

`python tools/reference_as_answer.py <dir> [ids]` writes references in this format.

## Scoring

Names are matched by an LLM judge; everything else is computed by code. Masses, class totals and flow amounts count
when they are within a factor of 1.5 of the reference.

| Assembled products | Weight | What is measured |
|---|---|---|
| End rows | 30 | Share of the reference end rows the answer covers, weighted by mass (boards, chips, cells and other high-impact rows count as at least 2% each). Rows are matched inside the matching first-layer part; one answer row covers at most one reference row; a match must be within a factor of 10 in mass |
| Processes and flows | 35 | F1 of strict recall and precision of the structured process-and-flow check (below) |
| Material make-up | 15 | The answer's end rows are sorted into material classes (judge, with a pattern fallback); share of the reference product mass whose class total is within 1.5× (classes under 1% not scored; packaging, chargers and spare parts left out) |
| First-layer parts | 10 | Share of the reference first-layer parts the answer names |
| Mass balance | 10 | Mean of (a) the share of reference mass, over all layers, whose matched answer mass is within 1.5× and (b) whether the masses add up within 10% (first layer against the stated product mass; every split part against its parts) |

| Process products | Weight | What is measured |
|---|---|---|
| Processes and flows | 55 | As above |
| Key-flow amounts | 20 | Share of the 3–6 key flows whose total amount in the answer is within 1.5× (fuels may be given by mass or energy) |
| Product composition | 10 | As end rows above |
| Mass balance | 10 | As above |
| Main components | 5 | As first-layer parts above |

**Processes and flows.** The reference and the answer are both shown to the judge as processes with their flows
indented under them. The judge matches processes with processes and flows with flows. Strict recall is the share of
reference processes and flows that the answer has, where a flow counts only if it sits under a process matched to its
own reference process and, where the reference gives a direction, has that direction; each answer item can stand for
only one reference item. Precision is the share of the answer's processes and strictly matched flows (correct process attribution and
direction where specified) that match the reference. The item score is their harmonic mean. Because references are not exhaustive, precision is strict:
unmatched answer rows are not necessarily wrong.

**Serious errors.** A part whose sub-parts weigh more than 110% of it, a part heavier than 110% of the stated product
mass, and duplicate siblings void the matched first-layer part (no first-layer, end-row or mass credit). If the first
layer together is heavier than 110% of the stated product mass, no first-layer part earns matched-mass credit (deeper
layers still can). `no_serious_error` in the output reports whether any occurred.

**Total.** `100 × Σ weight × item / Σ weight` over the items that apply. Items are rounded (3 decimals; the
process-and-flow F1 to 4 decimals) before weighting. An item with no basis in the reference drops out and the other
weights are renormalised; for a reference that is a flat list of rows the first-layer item is dropped.

**Judge.** The first-layer matching, the process-and-flow check and (process products) the matching that pairs key
flows are each run three times and the item values averaged; end rows are matched once per first-layer pass, and
material sorting runs once. The default judge is Claude Haiku 5.5
(`claude-haiku-5-5`) at temperature 0 behind an OpenAI-compatible endpoint. The part-matching prompt is the
bill-of-materials judge prompt of PCFBench (Watershed Climate; arXiv:2608.27716;
https://github.com/watershed-climate/pcfbench; Apache License 2.0) with one sentence added asking for a JSON object.
The prompt texts in `scoring/` are part of the method; changing them changes the scores. Even at temperature 0 the
judge is not fully deterministic: re-judging the same answer moved its total by 0 to 1.8 points in repeated checks.

## Running the scorer

Python 3.10 or newer and `httpx` (`pip install httpx`).

```bash
export JUDGE_API_KEY=...                       # key for the OpenAI-compatible endpoint
export JUDGE_BASE_URL=https://aihubmix.com/v1   # default
export JUDGE_MODEL=claude-haiku-5-5             # default
export JUDGE_EXTRA_BODY='{"reasoning_effort": "none"}'   # default; JSON added to every request body

python score.py <answers_dir>                  # every answer folder named after a question id
python score.py <answers_dir> A-APP01 P-SUL01  # selected questions
python score.py <answers_dir> --offline        # re-score from stored judge responses only, no calls
```

Options: `--benchmark-dir` (folder with `cases.json` and `references/`, default this folder), `--out`,
`--no-cache`, `--concurrency`, and `--judge-base-url`, `--judge-model`, `--judge-extra-body` in place of the
environment variables.

Output, in `<answers_dir>`:

- `scores.json`: one row per answer with `total` (0–100), `items` and `weights`, the process-and-flow details
  (`recall_name`, `recall_strict`, `precision`, `f1`, `attribution`, `direction`, `stage`), mass and material details,
  serious errors, counts, and judge usage. `judge.failed` is true when a judge call failed three times; the affected
  matching then counts as no match, so re-run the answer.
- `judge_pairs.json`: the first pass's matches by name, for reading.
- `judge_cache/<id>.jsonl`: every judge response. A re-run with the same answers and judge settings replays them,
  so scores can be reproduced without new calls (`--offline` guarantees that none are made). Delete a file to judge
  that answer afresh.

An answer takes roughly 10–40 judge calls and 15,000–60,000 prompt tokens. As a sanity check, references converted
with `tools/reference_as_answer.py` and scored against themselves gave 100 (a measured `B-*` product gave 99.8,
because its measured part masses do not add up exactly).

## Rules for use

- The system under test may see the question sentence and the answer format, nothing else. References must not
  reach it, neither as input nor through a retrieval index.
- Report the judge model and endpoint with the scores.

## Known limitations

- Most references are author-written typical values; details are debatable.
- The measured electronics are old (1998–2011).
- Precision in the process-and-flow item penalises correct rows the reference does not list.
- Process-to-process links are not scored: the references do not record them.
