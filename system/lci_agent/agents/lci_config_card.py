"""The product card: what a one-sentence task leaves open, fixed once before any part is listed.

A question is one sentence (product, mass or functional unit, range of the life cycle). Telling each step to
"work out the configuration yourself and keep it consistent" is not enough: the steps are separate calls with no shared
record, so the structure agent and the process-and-flow agent could each assume a different product (size class,
where it is made and sold, service life, what it consumes in use). One call therefore writes those assumptions down as a
short card, and every later call of the LCI agent receives it and has to follow it.

The card states assumptions only: no parts list and no part masses, which stay the structure agent's work.
"""
from __future__ import annotations

import json

CARD = (
    "You plan a life cycle inventory for a product carbon footprint. The task is one sentence: a product, its mass or "
    "functional unit, and the range of the life cycle. Before any part or flow is listed, fix what the sentence leaves "
    "open, as ONE typical real product of this kind on today's market, so that every later step works on the same "
    "product. Decide: product_kind (assembled: a device, machine, vehicle, furniture; process_route: food, drink, "
    "chemical, plastic or paper article, building material, metal, textile); configuration (size class, the key "
    "specifications that drive mass and energy, the main materials, what is built in, and what is outside the stated "
    "mass such as packaging, charger or accessories); production (the region where it is made and its main "
    "manufacturing steps); distribution (where it is sold and used, and each transport leg with its mode and "
    "distance in km); packaging (what it is shipped in); use (service life, and what it consumes over that life: "
    "electricity, fuel, water, consumables, replacement parts, each with a typical figure); end_of_life (how it is "
    "collected and how each material group is treated). Leave out every block that lies outside the stated range of "
    "the life cycle. Figures and facts stated in the task are fixed: copy them. Do NOT list parts or part masses. "
    "Keep every value to a short phrase with its number and unit; the whole card stays under 250 words. Write in English. "
    'Reply {"card":{"product_kind":"assembled|process_route","configuration":{...},"production":{...},'
    '"distribution":{...},"packaging":"...","use":{...},"end_of_life":{...}}}. Return JSON only.')
# Calls of the LCI agent that receive the card.
OPERATIONS = frozenset({"bom_initial", "bom_expand", "bom_complete", "lifecycle", "estimate_batch", "estimate_prior"})
FOLLOW = (" product_card in the input is the configuration and scenario fixed for this product before the work began: "
          "follow it in every row and never contradict it; anything it leaves open you decide in line with it.")
MAX_CHARACTERS = 4000


def prompts(system):
    """Prompt builder for the gateway: the instruction and the task, nothing else."""
    def build(operation, actor, body):
        return system, CARD + "\n" + json.dumps({"task": body.get("task")}, ensure_ascii=False, default=str)
    return build


def usable(reply):
    """The card as a dict, or {} when the reply holds none or it is too long to be a card."""
    card = reply.get("card") if isinstance(reply, dict) else None
    if not isinstance(card, dict) or not card:
        return {}
    return card if len(json.dumps(card, ensure_ascii=False, default=str)) <= MAX_CHARACTERS else {}
