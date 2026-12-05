"""Steps 1 and 2: the LCI agent and the review agent (system/lci_agent).

run_system.py starts this file in a separate process, with system/lci_agent as the working directory. It hands the
request to the LCI agent and changes nothing there.

The only argument is a JSON object:
  {"workspace": "...", "out": "...", "model": "qwen/qwen3.8-flash", "variant": "system",
   "case": "A-APP01"}                                                  a question of the LCI benchmark
  {..., "request": "<the request in one sentence>", "mass_kg": 1.2,
   "boundary": "cradle-to-grave", "type": "assembled", "name": "my_product"}   a request in one sentence
Add "dry": true to print the assembled input without calling a model.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

FULL = ["materials", "manufacturing", "upstream_transport", "distribution_transport", "packaging", "use", "end_of_life"]
GATE = ["materials", "manufacturing", "upstream_transport", "packaging"]


def main():
    args = json.loads(sys.argv[1])
    workspace = Path(args["workspace"]).resolve()
    sys.path.insert(0, str(workspace))
    os.chdir(workspace)
    from scripts import run_lci_agent as runner
    from agents.pipeline_core.config import PipelineInput

    if args.get("case"):
        name = args["case"]
    else:
        name = args.get("name") or "request"
        sentence, mass = args["request"], args.get("mass_kg")
        process = args.get("type") == "process"
        if process and not mass:
            raise SystemExit("a process-type product needs --mass: the mass of the functional unit in kg")
        gate = args.get("boundary") == "cradle-to-gate"
        unit = ({"product": sentence, "amount": mass, "unit": "kg"}
                if process else {"product": sentence, "amount": 1, "unit": "item"})
        given = PipelineInput(
            public_task={"case_id": name, "prompt": sentence, "functional_unit": unit,
                         "boundary_stages": GATE if gate else FULL, "source_excerpts": {}},
            system_boundary="cradle-to-gate" if gate else "cradle-to-grave", geography=None, total_mass_kg=mass,
            question_id=name)
        runner.public_input = lambda pid: given
    if args.get("dry"):
        print(json.dumps(runner.public_input(name).model_dump(mode="json"), ensure_ascii=False, indent=2))
        return
    out = Path(args["out"]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "ledger_usd.jsonl.lock").write_bytes(b"0")
    asyncio.run(runner.run_one(name, out, args["model"], out.parent / "ledger_usd.jsonl", args.get("variant") or "system"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
