"""Public synthetic engineering fixtures and a zero-network FakeExecutor.

No scoring references or benchmark answers are imported here. Numbers are toy
values for integration tests, not industrial measurements or performance claims.
"""
from __future__ import annotations

import json
from copy import deepcopy

from agents.pipeline_core.config import PipelineInput


def synthetic_input(family="tshirt"):
    if family not in {"tshirt", "phone"}:
        raise ValueError("unknown synthetic fixture")
    modules = ({"cloth": ("Cotton fabric", .19, []), "thread": ("Sewing thread", .01, [])}
               if family == "tshirt" else {
                   "housing": ("Housing module", .06, ["aluminium", "polymer"]),
                   "battery": ("Battery module", .05, ["cathode", "electrolyte"]),
                   "display": ("Display module", .05, ["glass", "display_film"]),
                   "board": ("Circuit module", .04, ["copper", "board_resin"])})
    spec = {"family": family, "modules": modules, "mass_kg": .2,
            "notice": "Synthetic public specification; invented test values, no industrial claims."}
    quantities = [{"object_id": "product", "quantity_name": "mass", "value": .2, "unit": "kg"}]
    for nid, (_, mass, children) in modules.items():
        quantities.append({"object_id": nid, "quantity_name": "mass", "value": mass, "unit": "kg"})
        for child in children:
            quantities.append({"object_id": nid+"_"+child, "quantity_name": "mass", "value": mass/len(children), "unit": "kg"})
    return PipelineInput(public_task={"case_id": "synthetic_"+family,
        "prompt": "Construct an LCI from the attached synthetic public specification; quantities are per one item.",
        "functional_unit": {"product": "Synthetic "+family, "amount": 1, "unit": "item"},
        "boundary_stages": ["materials", "manufacturing", "upstream_transport", "packaging"],
        "source_excerpts": {"fixture:public": json.dumps({"spec": spec, "quantities": quantities})}},
        system_boundary="cradle-to-gate", question_id="synthetic_"+family, total_mass_kg=.2)


class FakeCatalog:
    def __init__(self): self.reads = []
    def list_catalogs(self):
        return [{"catalog_id": "synthetic", "version": "1", "system_model": "toy", "license_type": "CC0-1.0"}]
    def search(self, query, geography=None, unit=None, limit=10):
        return [{"record_id": "synthetic:" + query}][:limit]
    def get_record(self, record_id):
        self.reads.append(record_id)
        return {"record_id": record_id, "reference_product": record_id.removeprefix("synthetic:"),
                "unit": "kg", "geography": "GLO", "technology": "synthetic engineering fixture",
                "system_description": "synthetic only", "classification": "synthetic",
                "source_database": "synthetic", "record_kind": "process_inventory", "calculation_ready": False}


class FakeExecutor:
    is_fake = True

    def __init__(self, inputs):
        self.inputs = inputs
        self.spec = json.loads(inputs.public_task.source_excerpts["fixture:public"])["spec"]
        self.calls = []

    @staticmethod
    def estimate(value, unit, object_id):
        return {"value": value, "unit": unit, "range": None, "basis_tier": "T3",
                "method": "synthetic_arithmetic", "derivation_or_source": "Explicit toy arithmetic for offline integration only",
                "confidence": "medium", "assumption_id": "assumption:synthetic:"+object_id, "source_ids": []}

    def node(self, nid, name, mass, parent, kind="component"):
        return {"node_id": nid, "name": name, "parent_id": parent, "kind": kind,
                "status": "evidence_supported", "quantity_value": mass, "quantity_unit": "kg",
                "evidence_ids": ["fixture:public"]}

    def observation(self, node, children=0):
        return {"confidence": .9, "estimated_children": children,
                "material_count": children or 1, "process_count": None,
                "multi_material": children > 0, "category": node["kind"],
                "irreducible": children == 0, "irreducible_reason": "Public synthetic material endpoint" if not children else None,
                "basis_tier": "T1", "method": "direct_evidence", "source_ids": ["fixture:public"],
                "derivation": "Explicit mass in public synthetic specification", "assumption_id": "assumption:"+node["node_id"]}

    def initial(self, task, full=False):
        root = self.node("product", self.inputs.public_task.functional_unit.product, .2, None, "product")
        nodes, observations = [root], {"product": self.observation(root, len(self.spec["modules"]))}
        for nid, (name, mass, children) in self.spec["modules"].items():
            node = self.node(nid, name, mass, "product", "assembly" if children else "material")
            nodes.append(node)
            observations[nid] = self.observation(node, len(children))
            if full:
                for child in children:
                    n = self.node(nid+"_"+child, child, mass/len(children), nid, "material")
                    nodes.append(n); observations[n["node_id"]] = self.observation(n)
        return {"result": {"schema_version": "2.0", "task_type": "decomposition",
            "case_id": task["case_id"], "answer_id": task["answer_id"], "root_node_id": "product", "nodes": nodes},
            "observations": observations}

    def life(self, stages, purchased):
        processes, estimates = [], {}
        categories = {"manufacturing": [("energy", "kWh", 2., "other"),
                            ("auxiliary_material", "kg", .01, "other"), ("manufacturing_loss", "kg", .01, "other")],
            "upstream_transport": [("transport", "tkm", .1, "other")],
            "distribution_transport": [("transport", "tkm", .2, "other")],
            "packaging": [("packaging", "kg", .02, "packaging")],
            "use": [("use", "kWh", 1., "other")],
            "end_of_life": [("waste", "kg", .2, "product"), ("waste", "kg", .02, "packaging")]}
        for stage in stages:
            if stage not in categories: continue
            pid, exchanges = "process_"+stage, []
            for i, (category, unit, value, scope) in enumerate(categories[stage]):
                targets = purchased if stage == "upstream_transport" else [None]
                for target in targets:
                    eid = "exchange_"+stage+"_"+str(i)+(('_'+target) if target else '')
                    exchanges.append({"exchange_id": eid, "process_id": pid,
                        "name": category+" "+stage+(" "+target if target else "")+(" "+scope if stage == "end_of_life" else ""),
                        "category": category, "unit": unit, "node_id": target, "mass_scope": scope})
                    estimates[eid] = self.estimate(value, unit, eid)
            processes.append({"process_id": pid, "name": stage, "stage": stage, "exchanges": exchanges})
        return {"processes": processes, "estimates": estimates}

    def respond(self, operation, payload):
        if operation == "bom_initial": return self.initial(payload["task"])
        if operation == "bare":
            initial = self.initial(payload["task"], full=True)
            parents = {n["parent_id"] for n in initial["result"]["nodes"]}
            initial["lifecycle"] = self.life(payload["stages"], [n["node_id"] for n in initial["result"]["nodes"] if n["node_id"] not in parents])
            return initial
        if operation == "bom_expand":
            patches, observations = [], {}
            for parent in payload["assignment"]["parents"]:
                nid = parent["node_id"]
                module = self.spec["modules"].get(nid)
                children = module[2] if module else []
                nodes = [self.node(nid+"_"+c, c, module[1]/len(children), nid, "material") for c in children]
                observations.update({n["node_id"]: self.observation(n) for n in nodes})
                patches.append({"parent_id": nid, "nodes": nodes})
            return {"patches": patches, "observations": observations}
        if operation == "database":
            if "contexts" in payload:
                return {"decisions": {nid: self.respond("database", {"context": ctx})
                                      for nid, ctx in payload["contexts"].items()}}
            ctx = payload["context"]
            node = ctx["node"]
            module = self.spec["modules"].get(node["node_id"])
            stop = not (module and module[2]) and bool(ctx["records"])
            return {"action": "stop" if stop else "continue", "reason": "Read synthetic metadata; material endpoint" if stop else "Module requires constituent explanation",
                "candidate_ids": [ctx["records"][0]["record_id"]] if stop else [], "granularity_met": stop,
                "compatibility": {k: stop for k in ("identity", "unit", "geography", "technology", "boundary")}}
        if operation == "lifecycle": return self.life(payload["stages"], payload["request"]["purchased_node_ids"])
        if operation == "estimate_tiers":
            ctx = payload["context"]
            return {"proposals": {"T5": {"value": None, "unit": ctx["unit"],
                "range": {"lower": .01, "upper": .03, "unit": ctx["unit"]}, "basis_tier": "T5",
                "method": "synthetic_prior_interval", "derivation_or_source": "Toy interval only; not scientific evidence",
                "confidence": "low", "assumption_id": "assumption:prior:"+ctx["object_id"], "source_ids": []}}}
        if operation == "obligations":
            return {"modules": [{"module_id": nid, "name": m[0], "applicability": "required",
                                  "condition": "Public synthetic product definition"} for nid, m in self.spec["modules"].items()]}
        if operation == "review": return {"findings": []}
        if operation == "repair": return {"base_version": payload["base_version"], "issue_ids": [payload["issue"]["issue_id"]]}
        if operation == "global_rewrite": return payload["document"]
        if operation == "bom_complete": return {"nodes": [], "wrong": []}  # the fixture drafts are complete
        if operation == "first_layer_mass": return {"masses": []}  # no vote: the drafted masses stand
        if operation == "config_card":  # the planning call: one fixed configuration and scenario
            return {"card": {"product_kind": "assembled", "configuration": {"size class": "typical"},
                             "use": {"service life": "3 years"}}}
        if operation == "review_rename":  # the review agent returned rows: each gets a specific name
            return {"names": [{"id": r["id"], "name": "ABS injection-moulded part " + r["id"]} for r in payload["rows"]]}
        if operation == "review_amounts":  # the review agent returned amounts: transport restated in tonnes x km
            return {"amounts": [{"id": r["id"], "amount": r["amount"] / 1000} for r in payload["rows"] if r["unit"] == "tkm"]}
        raise ValueError(operation)

    def generate(self, request, payload, schema):
        self.calls.append(deepcopy({"request": request, "payload": payload}))
        return {"payload": self.respond(request["operation"], payload),
                "input_tokens": len((request["system"]+request["user"]).encode())+1024,
                "output_tokens": min(256, request["max_output_tokens"]), "model_id": "fake-offline",
                "cache_status": "not_used",
                "retry_count": 0, "finish_reason": "stop", "synthetic_usage": True}
