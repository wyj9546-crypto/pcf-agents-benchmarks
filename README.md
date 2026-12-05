# PCF agents and benchmarks

A multi-agent system that turns a one-sentence request ("build the life-cycle inventory of product X") into a
product carbon footprint, and two benchmarks for the steps it automates.

```
request ──> LCI agent ──> review agent ──> mapping agent ──> calculation agent ──> total kg CO2e
            inventory      checks and        each inventory     factors x amounts,
            (parts,        completes the     row -> one         unit conversion,
            processes,     inventory         ecoinvent 3.7      summing
            flows)                           record
```

```
system/                 the end-to-end system
  run_system.py         entry point
  lci_stage.py          starts the LCI and review agents in their own process
  lci_agent/            LCI agent and review agent
  mapping_agent/        mapping agent (searches ecoinvent 3.7 cut-off)
  calculation_agent/    factor look-up and calculation
  checks.py, reconcile.py, rows.py, units.py, report.py
benchmarks/
  lci/                  85 inventory-building questions, reference inventories, scorer
  mapping/              200 inventory-row -> ecoinvent record questions, answer key, scorer
setup/build_data.py     builds the local data folder from your own ecoinvent files
```

## Requirements

- Python 3.11 or newer.
- A licensed copy of **ecoinvent 3.7, system model "Allocation, cut-off"**. No ecoinvent content is included in
  this repository. You need these three files as distributed by ecoinvent:
  `ecoinvent 3.7_cutoff_ecoSpold02.7z`, `ecoinvent 3.7_cutoff_lcia_ecoSpold02.7z`,
  `activity_overview_3.7_allocation_cut_off_public.xlsx`.
- An API key for an OpenAI-compatible endpoint that serves the model you want to use.

## Setup

```bash
python -m venv .venv
. .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # then put your key in LLM_API_KEY

python setup/build_data.py "<folder with the three ecoinvent files>"
```

`build_data.py` unpacks the ecoSpold archives, builds a search index with the IPCC 2013 GWP 100a results, writes
the activity catalogue, downloads the sentence-embedding model `sentence-transformers/all-MiniLM-L6-v2` from
Hugging Face and builds the search features. Everything goes into `data/` (or `$PCF_DATA_DIR`), which is ignored
by git. It takes a while (unpacking and indexing about 19,000 activities) and needs several GB of disk space.

## Running the system

```bash
# a request in one sentence (mass in kg)
python system/run_system.py --out runs/kettle --model qwen3.8-flash \
    --request "请为 1 台家用电水壶（1.7 L，不锈钢壶身，1.2 kg）建立从摇篮到坟墓的生命周期清单。" --mass 1.2

# a question of the LCI benchmark
python system/run_system.py --out runs/A-APP01 --model qwen3.8-flash --case A-APP01
```

Models known to the system: `qwen3.8-flash`, `deepseek-v4-flash`, `glm-5.3-flash`, `gemini-3.1-flash-lite`
(see `MODELS` in `system/run_system.py`). All four agents use the same model and the endpoint in `LLM_BASE_URL`.

Each product gets one folder. `case.json` is the shared case file, with one row per inventory item that every step
fills in; `result.md` is the readable report with the total, the contribution of each stage and every row with its
ecoinvent record and factor. Running the same command again continues with the unfinished steps.

Useful options (`python system/run_system.py --help` for all):

| Option | Effect |
|---|---|
| `--boundary cradle-to-gate` | stop at the factory gate (default cradle-to-grave) |
| `--type process --mass 1000` | a process-type product; the mass is that of the functional unit |
| `--from-lci <folder>` | start from an existing inventory and skip the LCI and review agents |
| `--dry-run` | stop after the mapping questions are written, without calling a model |
| `--parallel N` | answer N mapping questions at the same time |
| `--offline-calc` | run calculation directly in code without calling the calculation agent |

All emission factors follow the **ecoinvent 3.7 Allocation, cut-off** system model (IPCC 2013 GWP 100a).
The prompts the agents send to the model are in Chinese, and the system was tested with requests written in Chinese.

## Benchmarks

- [`benchmarks/lci`](benchmarks/lci/README.md): 85 questions asking for a life-cycle inventory from one sentence,
  with reference inventories and a scorer (part structure, processes and flows; uses a language model as judge).
- [`benchmarks/mapping`](benchmarks/mapping/README.md): 200 material/component inventory rows to be matched to
  ecoinvent 3.7 records, with an offline deterministic scorer. Needs the catalogue built from your own ecoinvent files.

Each folder has its own README with formats, scoring rules and commands.

## Data sources and credits

- ecoinvent 3.7 is licensed by the ecoinvent Association and is not redistributed here.
- Part masses of several electronic products in the LCI benchmark come from Babbitt, C. W. et al., *Scientific
  Data* 7, 251 (2020), data on figshare (doi:10.6084/m9.figshare.11306792).
- Some LCI benchmark questions are adapted from PCFBench (https://github.com/watershed-climate/pcfbench,
  Apache License 2.0); see `benchmarks/lci/README.md`.

## Licence

Code and benchmark files are released under the Apache License 2.0 (see `LICENSE`). Third-party material keeps its own
terms: the PCFBench-derived questions (Apache License 2.0) and the Babbitt et al. disassembly data (see its figshare
record). ecoinvent data is not part of this repository and is used under your own ecoinvent licence.
