"""One single-attempt, metered JSON interface for every LCI role."""
from __future__ import annotations

import json
import math
import os
import re
import threading
from copy import deepcopy
from http.client import IncompleteRead, RemoteDisconnected
from time import monotonic, sleep
from uuid import uuid4
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import Field

from agents.decomposition.contracts import ModelCallAudit
from agents.estimation_protocol import Contract
from agents.estimation_policy import ESTIMATION_PROTOCOL
from agents.lci_compact import INSTRUCTIONS as COMPACT, draft_for, draft_rows, from_compact
from agents.lci_batch import Meter, channel_slot
from agents.llm_endpoints import cached_tokens, cost, endpoint_for, loads_reply, permanent_channel_error, request_body, retry_delay
from agents.lci_contract_repair import (cache_friendly, evidence_ids, known_nodes, normalize, read_record_ids,
    repair_instruction, validate_dropping_extras, validation_messages)
from agents.pipeline_core.budget import BudgetRefused
from agents.pipeline_core.execution import INSTRUCTIONS, clean_memory
from agents.lci_memory import PipelineMemory
from agents.lci_material_budget import EXPAND_HINT as MATERIAL_HINT, INSTRUCTION as MATERIAL_BUDGET, contradictions, stated


# Use English item names so inventory entries align with ecoinvent 3.7 activity and reference product terminology.
SYSTEM = "Produce strict JSON for a public-input PCF LCI task. Write every name in English. " + ESTIMATION_PROTOCOL


class DraftCompletion(Contract):
    """Reply of the completeness check on the first draft (agents/lci_draft_refine.py)."""
    nodes: list[dict] = Field(default_factory=list)
    wrong: list[dict] = Field(default_factory=list)


class MassVotes(Contract):
    masses: list[dict] = Field(default_factory=list)


class ProductCard(Contract):
    """Reply of the planning call that fixes the product's configuration and scenario (agents/lci_config_card.py)."""
    card: dict = Field(default_factory=dict)


class RowNames(Contract):
    """Reply of the structure agent to rows the review agent returned (agents/lci_review_agent.py)."""
    names: list[dict] = Field(default_factory=list)


class RowAmounts(Contract):
    """Reply of the process-and-flow agent to amounts the review agent returned (agents/lci_review_agent.py)."""
    amounts: list[dict] = Field(default_factory=list)


# Task rules: what every benchmark question's public rules ask for, said explicitly.
# Prompt text added only when PipelineConfig.task_rules is on.
TASK_RULES = {
    "bom_initial": (" First layer: one row for EACH distinct physical module or major part of the product, each with its own "
                    "mass; never a catch-all row such as 'Miscellaneous', 'Other parts', 'Various' or 'Remaining parts': name "
                    "the modules inside it instead. If scenario_checklist or the scenario fixes replacement parts or consumables "
                    "over the service life, list each as its own first-layer row with its total amount over that life; these "
                    "are outside the stated product mass. Every module is later split down to its basic materials, even when "
                    "it can be bought whole."),
    "bom_expand": (" Split each parent into its distinct sub-parts and its basic materials (material class and form, e.g. "
                   "aluminium alloy, ABS, copper wire), even when the parent can be bought whole; a basic material is not "
                   "split further into elements."),
    "lifecycle": (" Manufacturing: for EACH first-layer part of the BOM list its own unit operations (each step that forms, "
                  "joins, treats, coats or finishes material, with its own energy, auxiliaries and losses), then the final "
                  "assembly; do not merge different parts into one generic manufacturing process. End of life: one process for "
                  "each treatment step the scenario names. scenario_checklist lists fixed scenario parameters: each must appear "
                  "as a process or exchange that uses its value, unless it is a BOM part."),
    "lifecycle_checklist": (" ONLY add processes and exchanges for the items in only_checklist_items that existing_processes "
                            "does not already cover; each must use its value. Return no other process. If an item is already "
                            "covered or is not a flow, leave it out. An item whose value describes a kind of flow rather than "
                            "a number is listed with your own estimate when it applies to this product and left out when it "
                            "does not; never repeat a flow that existing_processes or the BOM already holds."),
}
OTHER_MODULES = (" other_modules names the other first-layer modules of the product: a part that belongs to one of them "
                 "is listed there, never under your parent.")
TASK_RULES["bom_expand"] += OTHER_MODULES
# Granularity: split down to materials and purchased components. A purchased
# component is bought whole and its footprint follows its specification rather than its material make-up (a chip is
# modelled by type and die area, a board by layers and area), so it is one row with type, specification and mass and
# its production stays in the background data. These texts replace TASK_RULES while PipelineConfig.granularity is
# "purchased_components"; "materials" keeps the TASK_RULES wording.
PURCHASED_RULES = {
    "bom_initial": TASK_RULES["bom_initial"].replace(
        "Every module is later split down to its basic materials, even when it can be bought whole.",
        "Every module is later split down to its basic materials and purchased components, even when the module "
        "itself can be bought whole."),
    "bom_expand": (" Split each parent into its distinct sub-parts down to basic materials (material class and form, e.g. "
                   "aluminium alloy, ABS, copper wire) and standard database-covered purchased components (such as "
                   "semiconductor/IC packages, bare printed circuit boards, battery cells, passive electronic components, "
                   "LEDs, display panels, power modules, connectors and cables). Multi-material assemblies or electromechanical "
                   "devices without a dedicated single-component database record should be decomposed into their constituent "
                   "materials (housing, windings, cores, contacts, seals, etc.). Give each purchased component as ONE row "
                   "of kind component with its type, specification and mass (never split into internal semiconductor materials). "
                   "A basic material is not split into chemical elements. A part made of ONE material (plate, casting, housing, "
                   "glass pane) is a leaf of kind material with the material named explicitly. Identical repeated parts are "
                   "reported as ONE row with their total mass." + OTHER_MODULES),
    "lifecycle": TASK_RULES["lifecycle"] + (" A module built from purchased components still has its own manufacturing steps and "
                                            "each is listed: mounting and soldering components on a board and testing it, "
                                            "assembling cells into a battery pack, assembling a display or other module. Only what "
                                            "happens INSIDE a purchased component (wafer, chip packaging, bare-board fabrication, "
                                            "cell making) is left out: that is in the background data."),
}
# The benchmark questions state only the purpose of the inventory, not how fine it must be. What a
# usable inventory looks like is the method's own knowledge: stated here for assembled products (above) and for
# products made by a process route. The model decides which kind the product is.
PROCESS_TYPE = {
    "bom_initial": (" FIRST decide the kind of product. An ASSEMBLED product (device, machine, vehicle, furniture) is split into "
                    "parts as described. A PROCESS-ROUTE product (food, drink, chemical, plastic or paper article, building "
                    "material, metal, textile, leather) is not a tree of parts: its rows are what the delivered product consists "
                    "of per functional unit (the product's ingredients as they remain in it, and the packaging delivered with "
                    "it), each with its mass; they add up to the mass of the functional unit. Raw materials that are consumed, "
                    "burnt off or leave as co-products are NOT rows here; they are inputs of the processes."),
    "bom_expand": (" For a process-route product split a row only into the ingredients it still contains (e.g. paint into "
                   "water, pigment, binder, filler); a raw material or bought intermediate (malt, gypsum, paper reel, "
                   "granulate) is one row and its upstream production is background data."),
    "lifecycle": (" For a process-route product list the UNIT OPERATIONS in the order of the route (e.g. quarrying, grinding, "
                  "kiln, cooling, finish grinding; or milling, mashing, boiling, fermentation, filtration, filling), not one "
                  "generic 'production' process. Each unit operation carries its inputs (every raw material with its amount "
                  "per functional unit, fuels, electricity, steam, water, auxiliaries, packaging) and its outputs (direct "
                  "emissions such as CO2 from fuel and from the reaction, co-products, losses, wastewater, solid waste). "
                  "The raw materials taken in may weigh more than the product: state the loss or co-product that explains it. "
                  "A material passed on from one unit operation to the next (crushed stone, raw meal, clinker, wort, yarn) is "
                  "an intermediate and is NOT listed again as an input: each raw material, fuel and auxiliary is one exchange, "
                  "at the operation where it enters the route. "
                  "For an assembled product every material part has a forming step (casting, stamping, moulding, extrusion, "
                  "machining, coating, board assembly): list it under the first-layer part it belongs to."),
}
for _operation, _text in PROCESS_TYPE.items():
    TASK_RULES[_operation] += _text
    PURCHASED_RULES[_operation] += _text
# A benchmark question is one sentence (product, mass or functional unit, range of the life cycle). The method itself
# says what the inventory is for, and that the missing scenario has to be set by the agent.
ONE_SENTENCE = {
    "bom_initial": (" The inventory is for a product carbon footprint: every end row must be something an emission factor "
                    "exists for in a background database (a material, a purchased component), with an amount that can be "
                    "multiplied by that factor. The task gives one sentence only. Work out the configuration yourself from "
                    "what such a product typically is (its size class, main materials, what is built in), keep it consistent "
                    "across all rows, and make the first layer add up to the stated mass. Packaging, chargers and other "
                    "separately supplied accessories are outside the stated mass unless the task says otherwise."),
    "lifecycle": (" The task states only the range of the life cycle. Set the missing scenario yourself and use it "
                  "consistently: where the product is made and where it is sold and used, how it travels between them "
                  "(mode and distance), its packaging, its service life and what it consumes in use over that life "
                  "(electricity, fuel, water, consumables, replacement parts), and how it is collected and treated at the "
                  "end of life by material group. Every stage inside the stated range has at least one process with "
                  "exchanges; nothing outside the range is listed."),
}
for _operation, _text in ONE_SENTENCE.items():
    TASK_RULES[_operation] += _text
    PURCHASED_RULES[_operation] += _text
# Names that mark a purchased component, unless the row is itself an assembly of several of them.
PURCHASED = (r"integrated circuit|\bics?\b|\bchips?\b|\bcpu\b|\bgpu\b|\bsoc\b|\bfpga\b|processor|microcontroller|\bdram\b|\bnand\b|memory package|"
             r"\bmosfets?\b|\bigbts?\b|"
             r"flash package|semiconductor|bare (printed|pcb|board)|printed (circuit|wiring) board|\bpcb\b|\bpwb\b|battery cell|"
             r"\bcells?\b|capacitor|resistor|inductor|\bdiodes?\b|transistor|\bleds?\b|connector|\bcables?\b|"
             r"芯片|处理器封装|存储器封装|裸板|印制板|印刷电路板|电芯|电容|电阻|电感|二极管|三极管|连接器|线缆")
NOT_PURCHASED = r"assembl|pcba|mounted|populated|with components|module|pack\b|unit\b|system|harness|组件|模块|总成|模组|电池包"
# Purchased whatever else the name says: the database holds a record for the panel and for the power module.
ALWAYS_PURCHASED = r"display panel|\b(lcd|oled) panel|power semiconductor module|\bigbt (power )?module|显示面板|液晶面板|功率模块"
BOARD_NAME = r"printed (circuit|wiring) board|\bpcb\b|\bpwb\b|印制板|印刷电路板"
BARE_BOARD = r"\bbare\b|substrate|laminate|\bfr-?4\b|unpopulated|blank|裸板|基板"
CATCH_ALL = r"\b(misc|miscellaneous|others?|various|remaining|rest of)\b|其他|其它|杂项|其余"
# A first-layer row that names a material class or a discipline instead of a module ("Electronics Module", "Mechanical
# Components", "Plastic Parts", "金属件"). A draft grouped this way (plastic casing / metal chassis / electronics /
# mechanical components) tends to lose functional modules such as a drive or a power supply.
GENERIC_GROUP = (r"^(all |the )?(plastics?|polymers?|metals?|metallic|ferrous|non-?ferrous|electronics?|electronic|electrical|"
                 r"electro-?mechanical|mechanical|structural|rubber|glass)( and | ?& ?| ?/ ?)?"
                 r"(plastics?|metals?|electronics?|electronic|electrical|mechanical|structural)? ?"
                 r"(parts?|components?|modules?|assembl(y|ies)|sub-?assembl(y|ies)|items?|materials?|hardware|elements?|group)$"
                 r"|^electronics$|^(塑料|金属|电子|电气|机械|结构|橡胶|玻璃)(类)?(件|部件|零件|组件|模块|部分|元件|元器件|材料)$")


def grouped_by_material(name):
    """True for a first-layer row that is a material class or discipline, not a functional module."""
    text = re.sub(r"[\(（\[].*?[\)）\]]", " ", str(name).casefold())
    return bool(re.search(GENERIC_GROUP, re.sub(r"\s+", " ", text).strip()))


def is_purchased_component(name):
    """True for a row that names one purchased component (chip, bare board, cell, passive, connector, cable)."""
    text = str(name).casefold()
    if re.search(ALWAYS_PURCHASED, text):
        return True
    return bool(re.search(PURCHASED, text)) and not re.search(NOT_PURCHASED, text)


def is_closed_component(name):
    """A purchased component that is certainly not an assembly: a chip, cell, passive, connector, cable, or a board named
    as bare. A board named without that ("controller PCB") may be a populated one and stays under the normal rule.
    Without this rule, chips were split into die and heat spreader and bare boards into resin and glass fibre when no
    catalogue record matched or the first draft looked inside; such a part is a leaf whatever the catalogue says."""
    text = str(name).casefold()
    return is_purchased_component(name) and not (re.search(BOARD_NAME, text) and not re.search(BARE_BOARD, text))


class ChatExecutor:
    """No SDK, cache, implicit retry, model substitution, or key in archived data."""
    is_fake = False

    def __init__(self, *, approved, model_id, budget, model_parameters=None,
                 provider_routing=None, disable_reasoning=False, transport_retries=0):
        if approved is not True:
            raise BudgetRefused("explicit paid approval marker required")
        self.model_id, self.budget = model_id, budget
        self.model_parameters = model_parameters or {"temperature": 0}
        self.provider_routing, self.disable_reasoning = provider_routing, disable_reasoning
        self.transport_retries = transport_retries
        self.meter = Meter(None, None, "system")

    def generate(self, request, payload, schema):
        if request["model_id"] != self.model_id:
            raise BudgetRefused("configured model differs from request")
        endpoint = endpoint_for(self.model_id)  # the OpenAI-compatible endpoint configured for this model
        key = os.environ.get(endpoint.key_env)
        if not key:
            raise BudgetRefused(endpoint.key_env + " is missing")
        body = {"model": self.model_id, "messages": [
            {"role": "system", "content": request["system"]},
            {"role": "user", "content": request["user"]}],
            "max_tokens": request["max_output_tokens"], "stream": False,
            "response_format": {"type": "json_object"},
            "provider": {"allow_fallbacks": False, "require_parameters": True,
                "max_price": {"prompt": self.budget.input_usd_per_million,
                              "completion": self.budget.output_usd_per_million}},
            **self.model_parameters}
        if self.provider_routing is not None:
            body["provider"] = dict(self.provider_routing)
        if self.disable_reasoning:
            body["reasoning"] = {"enabled": False}
        def build():
            return Request(endpoint.base_url + "/chat/completions",
                data=json.dumps(request_body(endpoint, body), ensure_ascii=False).encode("utf-8"),
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}, method="POST")
        # One HTTP attempt by default; unknown outcomes retain the ledger reservation.
        # transport_retries > 0 re-sends only on dropped connections / 429 / 5xx (no parsed reply).
        transport_retries = 0

        def send():
            # Nothing arrives until a non-streamed reply is complete, and a long reply can take several minutes, so
            # the timeout is generous when retries are on.
            try:
                with urlopen(build(), timeout=600 if self.transport_retries else 90) as response:
                    return json.load(response)
            finally:
                channel_slot(endpoint).release()

        while True:
            try:
                channel_slot(endpoint).acquire()
                try:
                    request_id = self.meter.begin(self.model_id, request.get("operation"), call_id=request.get("call_id"),
                                                  transport_attempt=transport_retries + 1)
                except BaseException:
                    channel_slot(endpoint).release()
                    raise
                try:
                    raw = within_deadline(send, 900 if self.transport_retries else 120)
                except Exception as error:
                    self.meter.record(self.model_id, request.get("operation"), error=error, request_id=request_id, call_id=request.get("call_id"),
                                      transport_attempt=transport_retries + 1)
                    raise
                self.meter.record(self.model_id, request.get("operation"), raw, request_id=request_id, call_id=request.get("call_id"),
                                  transport_attempt=transport_retries + 1)
                finish = ((raw.get("choices") or [{}])[0]).get("finish_reason")
                if finish == "error" and transport_retries < self.transport_retries:
                    # The provider dropped a long reply mid-way; try the next provider in the list.
                    transport_retries += 1
                    order = body.get("provider", {}).get("order")
                    if order:
                        body["provider"] = dict(body["provider"], order=order[1:] + order[:1])
                    continue
                break
            except (HTTPError, URLError, IncompleteRead, RemoteDisconnected, ConnectionError, TimeoutError) as exc:
                if isinstance(exc, HTTPError) and not hasattr(exc, "detail"):
                    try:  # the body can be read once; keep it for the failure record
                        text = exc.read()
                    except Exception:  # noqa: BLE001
                        text = b""
                    exc.body_bytes = text
                    exc.detail = f"HTTP {exc.code}: " + text.decode("utf-8", "replace")[:280]
                if isinstance(exc, HTTPError) and exc.code == 400 and endpoint.openrouter and body.get("reasoning") == {"enabled": False} \
                        and b"mandatory" in exc.body_bytes:
                    # Some models cannot switch thinking off; the lowest effort is the nearest setting. Not a retry.
                    body["reasoning"] = {"effort": "minimal"}
                    continue
                retryable = not isinstance(exc, HTTPError) or (exc.code in {408, 429} or 500 <= exc.code < 600)
                if permanent_channel_error(exc) or not retryable or transport_retries >= self.transport_retries:
                    exc.transport_exhausted = retryable and bool(self.transport_retries)
                    raise
                transport_retries += 1
                sleep(retry_delay(exc, 5 * transport_retries))
        usage = raw.get("usage") or {}
        choices = raw.get("choices") or [{}]
        content = (choices[0].get("message") or {}).get("content")
        try:
            parsed = loads_reply(endpoint, content)
            if isinstance(parsed, list) and parsed and all(isinstance(r, dict) and "parent" in r for r in parsed):
                # The rows of a parts table sent without the {"nodes": ...} around them; some models repeat the bare
                # list in every repair round.
                parsed = {"nodes": parsed}
            parse_error = not isinstance(parsed, dict)  # a bare "null" or list is not an answer
        except (TypeError, ValueError):
            parsed, parse_error = None, True
        native, currency, usd = cost(endpoint, usage)
        hit = cached_tokens(usage)
        return {"payload": parsed, "parse_error": parse_error,
            **({"unparsed_reply": content[:40000]} if parse_error and isinstance(content, str) else {}),  # kept to find out why
            "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
            "cost_usd": usd, "cost_native": native, "currency": currency, "cached_input_tokens": hit,
            "raw_usage": usage, "model_id": raw.get("model"), "endpoint": endpoint.name,
            "provider": raw.get("provider") if endpoint.openrouter else endpoint.name, "generation_id": raw.get("id"),
            "finish_reason": choices[0].get("finish_reason"), "retry_count": 0,
            "cache_status": "unknown" if endpoint.openrouter else ("hit" if hit else "miss"),
            "transport_retries": transport_retries}


def within_deadline(send, seconds):
    """Run send() with a hard limit. Socket timeouts only cover silence, so a stalled reply could otherwise hang a question forever."""
    box = {}

    def work():
        try:
            box["reply"] = send()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the calling thread
            box["error"] = exc

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise TimeoutError(f"no complete reply within {seconds} seconds")
    if "error" in box:
        raise box["error"]
    return box["reply"]


class ModelGateway:
    def __init__(self, config, gate, executor, archive, public_task, layers):
        self.config, self.gate, self.transport, self.archive = config, gate, executor, archive
        self.memory = PipelineMemory(public_task.case_id, layers)
        self.memory.register_agent("main_agent")
        card = public_task.model_dump(mode="json")
        if card.get("source_excerpts"):
            # Evidence text already travels in each call's payload; the card keeps IDs only.
            card["source_excerpts"] = {"source_ids": sorted(card["source_excerpts"]),
                                       "note": "full text is delivered in the call evidence"}
        self.memory.shared.set_fact("task_card", "task", card, by="controller")
        self.delivered, self.observed_features = [], {}
        # Validation-feedback repair calls per request; 0 keeps the original single-attempt behaviour.
        self.channel_failure = None
        self.on_channel_failure = None
        self.format_repair_calls = 0
        self.received_replies = 0
        self.accepted_replies = 0
        self.repair_rounds = 0
        self.first_layer = set()  # ids and names of first-layer parts, owned by one branch each
        self.draft = []  # rows of the first answer below the first layer
        self.lock = threading.RLock()  # memory, budget and archives are shared by parallel subagents
        self.single = False  # one agent plays every role, so every call shares one identity and history
        self.enforce_rules = True  # False stops code rescaling masses inside replies
        self.no_memory_ops = frozenset()  # operations that receive no task memory (their input already lists what they need)
        self.lifecycle_list_only = False  # outside-product stages: one listing reply, quantities estimated in batches
        self.task_rules = False  # module-wise first layer, materials, per-part unit operations, checklist
        self.checklist = []  # fixed scenario parameters from the public task (agents/scenario_checklist.py)
        self.purchased_components = False  # stop at purchased components as well as materials
        self.material_budget_on = False  # the make-up of the whole product is stated first and the tree checked against it
        self.material_budget = {}  # {material class: kg} as the main agent stated it
        self.complete_draft = False  # one call names the parts the first draft forgot
        self.first_layer_votes = 1  # estimates per first-layer module mass; the median is used
        self.config_card = False  # one call fixes the configuration and scenario; every later call follows it
        self.card = None  # None: not asked yet; {}: asked and none usable

    def product_card(self, task):
        """The card for this question, written once before the first draft. A failed call leaves the agent without one."""
        from agents import lci_config_card as planner
        if self.card is None:
            self.card = {}  # set first: the planning call below goes through call() as well
            try:
                reply, _ = self.call("config_card", "main_agent", {"task": task}, ProductCard, prompts=planner.prompts(SYSTEM))
                self.card = planner.usable(reply.model_dump())
                self.archive("stages/product_card.json", {"card": self.card})
            except BudgetRefused:
                raise
            except Exception as exc:  # noqa: BLE001 - the steps then decide for themselves, as before
                self.archive("stages/product_card.json", {"card": {}, "failed": type(exc).__name__ + ": " + str(exc)[:200]})
        return self.card

    def refine_draft(self, reply, body):
        """The first draft with forgotten parts added and first-layer masses settled by several estimates
        (agents/lci_draft_refine.py). A step that fails leaves the draft as it was."""
        from agents import lci_draft_refine as refine
        from agents.lci_compact import table_rows
        rows = table_rows(reply)
        task = body.get("task") if isinstance(body.get("task"), dict) else {}
        total, log = task.get("total_mass_kg"), {}
        if self.complete_draft and rows:
            try:
                found, _ = self.call("bom_complete", "main_agent", {"task": task, "draft": refine.draft_view(rows)}, DraftCompletion)
                rows, log["completion"] = refine.add_missing(rows, found.model_dump(), total)
            except BudgetRefused:
                raise
            except Exception as exc:  # noqa: BLE001 - the draft stands
                log["completion_failed"] = type(exc).__name__ + ": " + str(exc)[:200]
        if self.first_layer_votes > 1 and total and rows:
            _, first = refine.first_layer(rows)
            modules = [{"id": r["id"], "name": r.get("name")} for r in first if refine.mass(r) is not None]
            votes = []
            for k in range(self.first_layer_votes - 1 if len(modules) > 1 else 0):
                try:
                    vote, _ = self.call("first_layer_mass", "main_agent", {"task": task, "product_mass_kg": total,
                                        "modules": modules[::-1] if k % 2 else modules}, MassVotes)
                    votes.append(refine.masses_from(vote.model_dump()))
                except BudgetRefused:
                    raise
                except Exception as exc:  # noqa: BLE001 - fewer votes
                    log.setdefault("vote_failed", []).append(type(exc).__name__)
            rows, log["mass_votes"] = refine.vote_masses(rows, votes, total)
        self.archive("stages/draft_refinement.json", log)
        kept = {k: v for k, v in reply.items() if k != "nodes"} if isinstance(reply, dict) and "nodes" in reply else {}
        return {**kept, "nodes": rows} if rows else reply

    def rule_text(self, operation):
        """The task-rule sentence for one operation, in the wording of the granularity in force."""
        if not self.task_rules:
            return ""
        rules = PURCHASED_RULES if self.purchased_components else {}
        text = rules.get(operation) or TASK_RULES.get(operation, "")
        if getattr(self, "material_budget_on", False) and operation == "bom_initial":
            text += MATERIAL_BUDGET
        if getattr(self, "material_budget", None) and operation == "bom_expand":
            text += MATERIAL_HINT
        return text

    def call(self, operation, actor, payload, schema, cap=None, prompts=None):
        if self.memory is None:
            raise RuntimeError("task memory has been archived and cleared")
        if self.single:
            actor = "main_agent"
        with self.lock:
            if actor not in self.memory.tree:
                self.memory.register_agent(actor, parent_id="main_agent")
        tags = list(payload.get("assignment", {}).get("parent_ids", []))
        context = payload.get("context", {})
        if context.get("node"):
            tags.append(context["node"]["node_id"])
        if context.get("object_id"):
            tags.append(context["object_id"])
        tags += payload.get("route", {}).get("allowed_node_ids", [])
        tags += payload.get("request", {}).get("purchased_node_ids", [])
        body = dict(payload)
        if operation == "obligations":
            # Enforce isolation before prompt construction, regardless of all switches.
            body = {"task": payload["task"]}
        elif operation not in {"review", "database_pick"} | self.no_memory_ops:  # judging a candidate list needs no history
            with self.lock:
                body["task_memory"] = self.memory.build_context(actor, current_tags=tags)
        compact = bool(self.repair_rounds) and operation in COMPACT
        follow_card = ""
        if self.config_card and operation != "config_card":
            from agents import lci_config_card as planner
            if operation == "bom_initial" and self.card is None:
                self.product_card(payload.get("task"))
            if self.card and operation in planner.OPERATIONS:
                body["product_card"], follow_card = self.card, planner.FOLLOW
        if compact and operation == "bom_expand" and self.draft:
            body["draft_parts"] = draft_for(self.draft, payload["assignment"].get("parents", []))
        if self.task_rules and self.checklist and operation in {"bom_initial", "lifecycle"}:
            body["scenario_checklist"] = [{"item": i["id"], "value": i["value"]} for i in self.checklist]
        if prompts:
            system, user = prompts(operation, actor, body)
            if operation == "review" and self.repair_rounds:
                user += ("\nAlso report, as an issue, any statement in the answer that contradicts the public task "
                         "(wrong model or generation, wrong part type, wrong connector, wrong material or region).")
        elif compact:
            system = SYSTEM
            user = COMPACT[operation] + self.rule_text(operation) + follow_card + "\n" + cache_friendly(body)
        else:
            system = SYSTEM
            instruction = INSTRUCTIONS.get(operation, "Return a T5 model-prior quantity: ONLY a nondegenerate range, null value, no source IDs, explicit experience-based rationale and confidence. This is an estimate, not measured evidence.")
            if operation in {"bom_initial", "bom_expand", "repair"} and self.repair_rounds:
                # Structure is the deliverable; explanation text was about 60% of the output.
                instruction += (" Be concise: uncertainty_note and derivation are at most one short sentence "
                                "(under 20 words) and notes stays empty; do not repeat the same text across fields. "
                                "Children of a node must add up to at most that node's mass. Never add a child that "
                                "just repeats its parent, and do not expand a node into a single child.")
            if operation == "bom_expand" and self.repair_rounds:
                instruction += (" Expand ONLY these parents: " + ", ".join(payload["assignment"].get("parent_ids", []))
                                + ". Patches for any other node are discarded.")
            if operation == "lifecycle" and self.repair_rounds and self.lifecycle_list_only:
                # One reply lists every stage; quantities come from batched estimate calls, which keeps this reply short.
                instruction = ("Supplement ONLY the enabled stages, without changing BOM. List the processes and their exchanges only: "
                    "quantities are estimated in a separate step, so return no quantities or estimates. Include manufacturing "
                    "energy/auxiliaries/loss where applicable; upstream transport for every purchased leaf; distribution, packaging, "
                    "use and waste according to boundary. Distinguish product mass from packaging mass. Declare reference/input/output "
                    "accounting via the exchange category. Energy exchanges use kWh or MJ. Transport exchanges use tkm. "
                    "Do not list emissions or CO2e: this is an inventory, not an impact result. "
                    "Be complete: one process for each real production step of each BOM part and material, and one exchange "
                    "for each distinct flow named in the evidence or used by that step (each fuel, electricity, water, each "
                    "chemical or auxiliary, each by-product and waste); never lump different flows into one row. "
                    "Cover EVERY stage listed in stages in this one reply. Keep names short; no explanations.")
                if self.task_rules:
                    instruction += self.rule_text("lifecycle")
                    if payload.get("only_checklist_items"):
                        instruction += TASK_RULES["lifecycle_checklist"]
            elif operation == "lifecycle" and self.repair_rounds:
                # One proposal per exchange here avoids one separate estimation call per quantity.
                instruction += (" Fill estimates with exactly one QuantityEstimate for EVERY exchange, keyed by its "
                                "exchange_id (not by BOM node id). Keep each derivation to one short sentence. "
                                "Energy exchanges use kWh or MJ. Transport exchanges use tkm (tonnes moved times km). "
                                "Do not list emissions or CO2e: this is an inventory, not an impact result. "
                                "Be complete: one process for each real production step of each BOM part and material, and one exchange "
                                "for each distinct flow named in the evidence or used by that step (each fuel, electricity, water, each "
                                "chemical or auxiliary, each by-product and waste); never lump different flows into one row. "
                                "Return ONLY processes of the stages listed in stages; other stages have their own call.")
            user = instruction + follow_card + "\n" + cache_friendly(body)
            user += "\nResponse schema:\n" + json.dumps(schema.model_json_schema(), ensure_ascii=False)
        prompt = user
        rounds = min(self.repair_rounds, 1) if operation == "repair" else self.repair_rounds
        if operation == "bom_initial" and self.repair_rounds:
            rounds += 3  # everything else stands on this one reply
        format_round = 0
        kept = None  # the last structurally valid reply: a bad repair round must not cost the question
        refined = False
        for attempt in range(rounds + 1):
            last = attempt == rounds
            try:
                response, receipt = self._send(operation, actor, system, prompt, schema, body, cap, format_round)
            except HTTPError as exc:
                # HTTPError is a URLError, but a request the provider rejected (too long, malformed) would be
                # rejected again: only throttling, timeouts and server faults are worth another send.
                if getattr(exc, "transport_exhausted", False) or last or not self.repair_rounds or (exc.code < 500 and exc.code not in {408, 429}):
                    raise
                continue
            except (URLError, ConnectionError, TimeoutError) as exc:
                if getattr(exc, "transport_exhausted", False) or last or not self.repair_rounds:
                    raise
                continue  # a call lost in transit is a lost attempt, not a lost question
            payload, problems = response.get("payload"), []
            reply = payload
            if response.get("parse_error") or response.get("finish_reason") in {"length", "max_tokens"}:
                problems = ["output was not complete valid JSON; return compact JSON only"]
                error = ValueError("invalid/truncated JSON; the paid request is recorded and is not retried"
                                   if not self.repair_rounds else "invalid/truncated JSON after repair rounds")
            else:
                issues = []
                try:  # a reply odd enough to trip the cleaning code is a bad reply, not a crash
                    if self.repair_rounds:
                        task = body.get("task") if isinstance(body.get("task"), dict) else {}
                        if compact:
                            if operation == "bom_initial":
                                if not refined and (self.complete_draft or self.first_layer_votes > 1):
                                    refined = True  # once per question, on the first readable draft
                                    payload = reply = self.refine_draft(payload, body)
                                self.draft = draft_rows(payload)
                                if self.material_budget_on:
                                    self.material_budget = stated(payload)
                            payload = from_compact(operation, payload, body, evidence_ids(body), frozenset(self.first_layer))
                            if operation == "bom_initial" and isinstance(payload, dict) and isinstance(payload.get("result"), dict):
                                root = payload["result"].get("root_node_id")
                                self.first_layer = {x.casefold() for n in payload["result"].get("nodes", [])
                                                    if n.get("parent_id") == root for x in (n["node_id"], n["name"].strip())}

                        def clean(raw, final):
                            return normalize(operation, raw,
                                allowed_evidence=evidence_ids(body) or None,
                                total_mass_kg=task.get("total_mass_kg") if self.enforce_rules else None,
                                known=known_nodes(body) if operation in {"repair", "bom_expand"} else None,
                                read_ids=read_record_ids(body) if operation == "database" else None,
                                context=({"units": {i["exchange_id"]: i["unit"] for i in body["items"]}} if operation == "estimate_batch"
                                         else {"parent_ids": body["assignment"].get("parent_ids")} if operation == "bom_expand"
                                         else body.get("context") if isinstance(body.get("context"), dict) else None),
                                final=final)
                        raw = deepcopy(payload)
                        payload, moves, issues = clean(payload, attempt > 0)
                        if self.task_rules and operation == "bom_initial" and attempt == 0 and isinstance(payload, dict):
                            result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
                            lumped = [n.get("name") for n in result.get("nodes") or [] if isinstance(n, dict)
                                      and n.get("parent_id") == result.get("root_node_id") and re.search(CATCH_ALL, str(n.get("name")).casefold())]
                            if lumped:  # one more round: a catch-all group hides modules the task asks to explain
                                issues = [*issues, "catch-all first-layer rows " + ", ".join(map(str, lumped)) +
                                          ": replace each with the distinct modules it contains, each with its own mass."]
                            generic = [n.get("name") for n in result.get("nodes") or [] if isinstance(n, dict)
                                       and n.get("parent_id") == result.get("root_node_id") and grouped_by_material(n.get("name"))]
                            if generic:  # one more round, as for a catch-all group
                                issues = [*issues, "first-layer rows named after a material class or discipline, not a module: "
                                          + ", ".join(map(str, generic)) + ". Replace each with the functional modules it "
                                          "contains (for example power supply, drive, main board, display, motor, fan, housing), "
                                          "each as its own first-layer row with its own mass; the first layer follows how the "
                                          "product is built, not what it is made of."]
                            if compact and self.material_budget:  # one more round when tree and stated make-up cannot both be right
                                from agents.lci_compact import table_rows
                                clash = contradictions(self.material_budget, table_rows(reply), task.get("total_mass_kg"))
                                if clash:
                                    issues = [*issues, *clash]
                        if moves or issues:
                            self.archive("repairs/" + receipt.call_id + ".json",
                                         {"operation": operation, "attempt": attempt, "moves": moves, "issues": issues})
                    parsed, payload, dropped = validate_dropping_extras(schema, payload)
                except Exception as exc:  # noqa: BLE001 - fed back to the model, re-raised on the last round
                    problems, error = validation_messages(exc), exc
                else:
                    if dropped:
                        self.archive("repairs/" + receipt.call_id + "_dropped.json", {"operation": operation, "dropped": dropped})
                    # Semantic issues get one repair chance; afterwards the valid reply is kept.
                    if not (issues and attempt == 0 and not last):
                        self._remember(operation, actor, parsed, tags)
                        return parsed, receipt
                    problems = issues
                    try:  # the same reply with code's fixes applied (for example mass rescaled)
                        kept = validate_dropping_extras(schema, clean(raw, True)[0])[0]
                    except Exception:  # noqa: BLE001 - nothing to fall back on; the repair round decides
                        kept = None
            if last:
                if kept is not None:
                    self.archive("repairs/" + receipt.call_id + "_kept_earlier.json", {"operation": operation, "problems": problems[:25]})
                    self._remember(operation, actor, kept, tags)
                    return kept, receipt
                self.gate.journal.append(event="call_failed", call_id=receipt.call_id, error_type=type(error).__name__)
                error.model_call = error.receipt = receipt
                error.call_attempted = error.attempted = True
                raise error
            format_round += 1
            prompt = user + "\n" + repair_instruction(problems, reply if compact else payload, compact)

    def draft_splits(self, name):
        """True when the first draft lists parts inside the node of this name."""
        key = str(name).strip().casefold()
        ids = {r["id"] for r in self.draft if str(r.get("name")).strip().casefold() == key}
        return any(r.get("parent") in ids or str(r.get("parent")).casefold() == key for r in self.draft)

    def _remember(self, operation, actor, parsed, tags):
        with self.lock:
            self.accepted_replies += 1
        if operation not in {"obligations", "review"}:
            with self.lock:
                self.memory.record(actor, "assistant", json.dumps(clean_memory(parsed.model_dump(mode="json")), ensure_ascii=False), tags=tags)

    def _send(self, operation, actor, system, user, schema, body, cap, repair_attempt=0):
        call_id = "lci-v2-" + uuid4().hex
        with self.lock:
            if self.channel_failure:
                raise RuntimeError(self.channel_failure)
            output_cap = self.gate.reserve(call_id, system + user, cap or self.config.budget.max_output_tokens_per_call)
            request = {"call_id": call_id, "operation": operation, "actor": actor,
                "system": system, "user": user, "max_output_tokens": output_cap, "model_id": self.config.model_id}
            self.format_repair_calls += int(repair_attempt > 0)
            self.delivered.append({"call_id": call_id, "operation": operation, "actor": actor, "repair_round": repair_attempt})
        settled, receipt = False, None
        started = monotonic()
        try:
            with self.lock:
                self.archive("calls/" + call_id + "_request.json", request)
            response = self.transport.generate(request, body, schema)
            with self.lock:
                if response.get("payload") is not None or response.get("unparsed_reply"):
                    self.received_replies += 1
                self.archive("calls/" + call_id + "_response.json", response)
            inp, out = response.get("input_tokens"), response.get("output_tokens")
            cost = 0. if self.config.execution == "fake" else response.get("cost_usd")
            if (type(inp) is not int or type(out) is not int or inp <= 0 or out < 0
                    or type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0
                    or response.get("retry_count", 0)):
                raise RuntimeError("missing/invalid actual usage or unexpected retry; further calls stopped")
            receipt = ModelCallAudit(call_id=call_id, role="root" if actor == "main_agent" else "worker",
                model_name=response.get("model_id") or self.config.model_id,
                requested_model=self.config.model_id, provider_response_model=response.get("model_id"),
                input_tokens=inp, output_tokens=out, latency_seconds=monotonic()-started,
                cost_usd=cost, cache_status=response.get("cache_status", "unknown"), finish_reason=response.get("finish_reason"))
            with self.lock:
                settled = True
                self.gate.settle(call_id, receipt)
            return response, receipt
        except BaseException as exc:
            detail = (getattr(exc, "detail", None) or str(exc))[:300]
            with self.lock:
                if permanent_channel_error(exc) and not self.channel_failure:
                    self.channel_failure = detail
                    if self.on_channel_failure:
                        self.on_channel_failure(detail)
                if not settled:
                    self.gate.settle(call_id)
                self.gate.journal.append(event="call_failed", call_id=call_id, error_type=type(exc).__name__, detail=detail)
                # The reason travels with the request record, so a failed call never looks like a silent gap.
                self.archive("calls/" + call_id + "_error.json", {"call_id": call_id, "operation": operation,
                    "error_type": type(exc).__name__, "detail": detail, "seconds": round(monotonic() - started, 1)})
            exc.model_call = exc.receipt = receipt
            exc.call_attempted = exc.attempted = True
            raise
