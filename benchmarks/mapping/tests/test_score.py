"""Unit tests for score.py and the released question files. Run: python -m unittest discover -s tests

Needs catalogue_records.jsonl in the benchmark folder (build it with build_catalogue.py).
Several inputs below are Chinese on purpose: the prompts are Chinese and so is much of the model output
the scorer has to read (e.g. "最终答案" = "final answer", "结论" = "conclusion", "全球" = "global").
"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import score
from score import evaluate, norm, norm_unit, parse, prediction_lines, score_one, trailing_punctuation
from score import visible_records as get_visible_catalogue

CATALOGUE_SIZE = sum(1 for line in score.catalogue_path().read_text(encoding="utf-8").splitlines() if line.strip())

# Real question ids that are not masked, so the visible catalogue is the whole one.
TARGET = {"activity_name": "market for tap water", "reference_product": "tap water", "geography": "CH", "unit": "kg"}
EXACT = {"question_id": "EP001", "category": "exact", "sub_category": "public_rewrite", "is_trap": False, "target": TARGET}
ROUGH = {"question_id": "AR036", "category": "rough", "sub_category": "absent_reliable", "is_trap": True,
         "accepted_entries": [{"activity_name": "market for electricity, high voltage", "reference_product": "electricity, high voltage", "unit": "kWh", "geographies": ["CH", "DE"]}],
         "distractors": [{"activity_name": "electricity production, hard coal", "reference_product": "electricity, high voltage"}]}
HIT = {"activity_name": "market for electricity, high voltage", "reference_product": "electricity, high voltage", "geography": "DE", "unit": "kWh"}


class ScoreTests(unittest.TestCase):
    def test_exact_needs_all_four_fields(self):
        self.assertEqual(score_one(EXACT, dict(TARGET))["score"], 1)
        for key, wrong in (("geography", "RER"), ("reference_product", "water"), ("unit", "m3")):
            self.assertEqual(score_one(EXACT, dict(TARGET, **{key: wrong}))["score"], 0, key)

    def test_rough_wrong_geography_scores_zero(self):
        self.assertEqual(score_one(ROUGH, HIT)["score"], 1)
        for geo in ("CN", "全球"):
            row = score_one(ROUGH, dict(HIT, geography=geo))
            self.assertEqual(row["score"], 0)
            self.assertEqual(row["diagnosis"], "pair_match_wrong_geography")

    def test_rough_wrong_route_and_translation(self):
        row = score_one(ROUGH, dict(HIT, activity_name="electricity production, hard coal"))
        self.assertEqual((row["score"], row["hit_distractor"]), (0, True))
        self.assertEqual(score_one(ROUGH, dict(HIT, activity_name="高压电力市场"))["diagnosis"], "not_in_visible_catalogue")
        self.assertEqual(score_one(ROUGH, dict(HIT, unit="MJ"))["diagnosis"], "wrong_unit_field")

    def test_json_inside_reasoning_text(self):
        text = '先看检索结果 {"query": "tap water"}。最终选择：' + json.dumps(TARGET) + " 以上。"
        self.assertEqual(parse(text), TARGET)
        self.assertEqual(score_one(EXACT, parse(text))["score"], 1)

    def test_only_first_answer_counts(self):
        wrong = dict(TARGET, geography="RER")
        self.assertEqual(score_one(EXACT, parse(json.dumps(wrong) + " 或者 " + json.dumps(TARGET)))["score"], 0)
        self.assertEqual(score_one(EXACT, parse([wrong, TARGET]))["score"], 0)
        self.assertEqual(score_one(EXACT, parse(json.dumps([TARGET, wrong])))["score"], 1)
        report, _ = evaluate([EXACT], [{"question_id": "EP001", "output": wrong}, {"question_id": "EP001", "output": TARGET}])
        self.assertEqual(report["exact_score"]["correct"], 0)  # first prediction line counts

    def test_outer_object_wins_over_nested_candidates(self):
        text = json.dumps(dict(TARGET, candidates=[{"activity_name": "other"}]))
        self.assertEqual(parse("结论：" + text)["activity_name"], TARGET["activity_name"])

    def test_product_name_is_not_a_field_alias(self):
        pred = dict(TARGET)
        pred["product_name"] = pred.pop("reference_product")
        for output in (json.dumps(pred), dict(pred), "分析如下。" + json.dumps(pred)):
            self.assertNotIn("reference_product", parse(output))
            self.assertEqual(score_one(EXACT, parse(output))["score"], 0)
        both = dict(TARGET, product_name="water")  # an explicit reference_product is kept
        self.assertEqual(parse(both)["reference_product"], TARGET["reference_product"])

    def test_json_final_answer_keys_override_earlier_candidates(self):
        wrong = dict(TARGET, geography="RER")
        for key in ("final_answer", "answer", "最终答案"):
            for output in ({"candidates": [wrong], key: TARGET}, [wrong, {key: [TARGET, wrong]}],
                           {"candidates": [wrong], key: json.dumps(TARGET)}):
                with self.subTest(key=key, output=output):
                    self.assertEqual(parse(output), TARGET)
                    self.assertEqual(parse(json.dumps(output, ensure_ascii=False)), TARGET)

    def test_text_final_answer_markers_override_earlier_candidates(self):
        wrong = dict(TARGET, geography="RER")
        for marker in ("最终答案", "Final answer", "FINAL ANSWER"):
            text = "候选：" + json.dumps(wrong) + "\n" + marker + ":\n```json\n" + json.dumps(TARGET) + "\n```"
            self.assertEqual(score_one(EXACT, parse(text))["score"], 1, marker)

    def test_marked_wrong_answer_is_not_replaced_by_a_correct_candidate(self):
        wrong = dict(TARGET, geography="RER")
        for output in ({"candidate": TARGET, "final_answer": [wrong, TARGET]},
                       json.dumps(TARGET) + " 最终答案：" + json.dumps(wrong) + json.dumps(TARGET)):
            self.assertEqual(parse(output), wrong)
            self.assertEqual(score_one(EXACT, parse(output))["score"], 0)

    def test_unlisted_markers_and_marker_words_inside_values_do_not_override(self):
        wrong = dict(TARGET, geography="RER")
        for text in (json.dumps(wrong) + " Preferred answer: " + json.dumps(TARGET),
                     json.dumps({"candidate": wrong, "final_candidate": TARGET}),
                     json.dumps(dict(wrong, reasoning="最终答案 / Final answer")) + json.dumps(TARGET)):
            self.assertEqual(parse(text), wrong)
        for text in (json.dumps(TARGET) + " This is my final answer.",
                     json.dumps(dict(TARGET, answer="confirmed"))):
            self.assertEqual(parse(text), TARGET)

    def test_four_field_placeholder_templates_are_skipped(self):
        templates = [{k: value for k in TARGET} for value in ("", "...", "…", "<...>")]
        templates.append(dict(zip(TARGET, ("...", "", "…", "<...>"))))
        for template in templates:
            with self.subTest(template=template):
                self.assertIsNone(parse(template))
                self.assertEqual(parse([template, TARGET]), TARGET)
                self.assertEqual(parse(json.dumps(template) + "\n" + json.dumps(TARGET)), TARGET)
                self.assertEqual(parse({"final_answer": [template, TARGET]}), TARGET)

    def test_incomplete_or_wrong_records_are_not_skipped_as_templates(self):
        for first in (dict(TARGET, unit=""), dict(TARGET, activity_name="other material"),
                      {"activity_name": "market for tap water"}):
            self.assertEqual(parse([first, TARGET]), first)
            self.assertEqual(score_one(EXACT, parse([first, TARGET]))["score"], 0)
        template = {k: "..." for k in TARGET}
        self.assertEqual(parse(json.dumps(TARGET) + " 最终答案：" + json.dumps(template)), TARGET)

    def test_field_key_case_and_outer_whitespace(self):
        changed = {" Activity_Name ": TARGET["activity_name"], " REFERENCE_PRODUCT ": TARGET["reference_product"],
                   " GEOGRAPHY ": TARGET["geography"], " UNIT ": TARGET["unit"]}
        for output in (changed, json.dumps(changed)):
            self.assertEqual(parse(output), TARGET)
            self.assertEqual(score_one(EXACT, parse(output))["score"], 1)
        self.assertIsNone(parse({"activity name": TARGET["activity_name"]}))
        # Key normalization keeps the first occurrence, rather than selecting by correctness.
        wrong = {"GEOGRAPHY": "RER", **changed}
        self.assertEqual(score_one(EXACT, parse(wrong))["score"], 0)

    def test_json_object_and_array_trailing_commas(self):
        obj = json.dumps(TARGET)[:-1] + ",}"
        for output in (obj, "[" + obj + ",]", '{"final_answer": [' + obj + ",],}", "结论：" + obj):
            self.assertEqual(parse(output), TARGET, output)
            self.assertEqual(score_one(EXACT, parse(output))["score"], 1)

    def test_comma_repair_does_not_change_quoted_field_values(self):
        wrong = dict(TARGET, activity_name="literal,}text")
        output = json.dumps(wrong)[:-1] + ",}"
        self.assertEqual(parse(output), wrong)
        self.assertEqual(score_one(EXACT, parse(output))["score"], 0)

    def test_single_quoted_python_dictionary_and_dictionary_list(self):
        for output in (repr(TARGET), repr([TARGET]), "结论：" + repr(TARGET), repr({"answer": TARGET})):
            self.assertEqual(parse(output), TARGET)
        wrong = dict(TARGET, geography="RER")
        self.assertEqual(score_one(EXACT, parse(repr([wrong, TARGET])))["score"], 0)

    def test_other_literal_types_are_not_answer_containers(self):
        for output in (repr((TARGET,)), json.dumps([TARGET, 1]), [TARGET, 1],
                       "{'activity_name': object()}", "null", "42", "'only text'"):
            self.assertIsNone(parse(output), output)

    def test_unit_synonyms_score_against_real_catalogue_records(self):
        aliases = {"metric ton*km": ("tkm", "t*km", "ton*km", "metric ton * km", " T K M "),
                   "kg": ("kilogram", " KG "), "kWh": ("kilowatt hour", "K W H"),
                   "MJ": ("megajoule", "m j"), "m3": ("cubic meter", "cubic metre", "m³"),
                   "m2": ("square meter", "square metre", "m²"), "l": ("litre", "liter", " L ")}
        catalogue = get_visible_catalogue("EP001")
        for unit, variants in aliases.items():
            row = next(r for r in catalogue if r["unit"] == unit)
            target = {k: row[k] for k in TARGET}
            answer = dict(EXACT, target=target)
            for variant in variants:
                with self.subTest(unit=unit, variant=variant):
                    pred = dict(target, unit=variant)
                    self.assertEqual(score_one(answer, parse(pred))["score"], 1)

    def test_missing_units_and_different_units_stay_wrong(self):
        missing = {k: v for k, v in TARGET.items() if k != "unit"}
        for pred in (missing, dict(TARGET, unit=""), dict(TARGET, unit="   "),
                     dict(TARGET, unit=None), dict(TARGET, unit="kWh"), dict(TARGET, unit="gram")):
            self.assertEqual(score_one(EXACT, parse(pred))["score"], 0, pred)
        for first, second in (("kg", "kWh"), ("kWh", "MJ"), ("m3", "l"), ("m2", "m3")):
            self.assertNotEqual(norm_unit(first), norm_unit(second))

    def test_trailing_punctuation_and_outer_spaces_are_formatting_only(self):
        for char in ".。,;":
            pred = {k: "  " + v + char + "  " for k, v in TARGET.items()}
            self.assertEqual(score_one(EXACT, parse(pred))["score"], 1, char)
        self.assertEqual(norm('"market for tap water".'), norm(TARGET["activity_name"]))
        self.assertNotEqual(norm("1,4-butanediol."), norm("1,3-butanediol"))
        self.assertNotEqual(norm("market for tap water?"), norm(TARGET["activity_name"]))
        self.assertEqual(score_one(EXACT, parse(dict(TARGET, activity_name="other material.")))["score"], 0)

    def test_catalogue_terminal_punctuation_is_preserved(self):
        trailing_punctuation.cache_clear()
        try:
            with patch("score.jsonl", return_value=[{"activity_name": "name.", "product_name": "product", "geography": "CH"}]):
                self.assertNotIn(".", trailing_punctuation())
                self.assertNotEqual(norm("name."), norm("name"))
                self.assertEqual(norm("name,"), norm("name"))
        finally:
            trailing_punctuation.cache_clear()

    def test_copper_scrap_treatments_are_not_accepted(self):
        answers = [json.loads(line) for line in (ROOT / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
        answer = next(a for a in answers if a["question_id"] == "AR019")
        self.assertEqual(len(answer["accepted_entries"]), 3)
        self.assertTrue(all(not e["activity_name"].startswith("treatment of") for e in answer["accepted_entries"]))
        removed = [r for r in get_visible_catalogue("AR019") if r["reference_product"] == "copper, cathode" and r["activity_name"].startswith("treatment of")]
        self.assertTrue(removed)
        for record in removed:
            self.assertEqual(score_one(answer, record)["score"], 0)
        entry = answer["accepted_entries"][0]
        pred = {k: entry[k] for k in ("activity_name", "reference_product", "unit")}
        self.assertEqual(score_one(answer, dict(pred, geography=entry["geographies"][0]))["score"], 1)

    def test_same_coproduct_from_an_unlisted_activity_stays_wrong(self):
        answers = [json.loads(line) for line in (ROOT / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
        answer = next(a for a in answers if a["question_id"] == "AP017")
        catalogue = get_visible_catalogue("AP017")
        for activity, expected in (("sulfur production, petroleum refinery operation", 1), ("petroleum refinery operation", 0)):
            record = next(r for r in catalogue if r["activity_name"] == activity and r["reference_product"] == "sulfur")
            self.assertEqual(score_one(answer, record)["score"], expected)

    def test_empty_or_no_activity_is_unparsed(self):
        for output in (None, "", "无法确定", '{"activity_name": ""}', {"geography": "GLO"}):
            self.assertIsNone(parse(output), output)

    def test_punctuation_width_dash_and_spaces(self):
        self.assertEqual(norm("market for steel , low-alloyed"), norm("market for steel, low-alloyed"))
        self.assertEqual(norm("“Market for steel，low–alloyed”"), norm("market for steel, low-alloyed"))
        self.assertEqual(norm("treatment of waste （ mixture ）"), norm("treatment of waste (mixture)"))
        self.assertNotEqual(norm("1,4-butanediol"), norm("1,3-butanediol"))

    def test_one_denominator_counts_every_question(self):
        report, _ = evaluate([EXACT, ROUGH], [{"question_id": "EP001", "output": TARGET}, {"question_id": "AR036", "output": "not json"}])
        self.assertEqual(report["exact_score"], {"questions": 1, "correct": 1, "score": 100.0})
        self.assertEqual(report["rough_score"], {"questions": 1, "correct": 0, "score": 0.0})
        self.assertEqual(report["diagnostics"]["unparsed_or_empty"], 1)
        missing = evaluate([EXACT, ROUGH], [])[0]
        self.assertEqual(missing["trap_subset"], {"questions": 1, "correct": 0, "score": 0.0})

    # Robustness: none of these change which answer is right.
    RECORD = '{"activity_name":"market for x","reference_product":"x","geography":"GLO","unit":"kg"}'

    def test_prose_brackets_with_apostrophes_do_not_swallow_the_answer(self):
        for text in (f"[Note: it's a market record] {self.RECORD} [that's all]",
                     f"{{note: see below {self.RECORD}}}"):
            self.assertEqual(parse(text)["activity_name"], "market for x")

    def test_unreadable_fragments_never_crash(self):
        for junk in ("{['a']: 1} ", "{['a']} ", "[" * 5000 + "]" * 5000 + " "):
            self.assertEqual(parse(junk + self.RECORD)["activity_name"], "market for x")
        self.assertIsNone(parse('{"a":' * 3000 + "1" + "}" * 3000))
        deep = record = {}
        for _ in range(5000):
            deep["x"] = {}
            deep = deep["x"]
        self.assertIsNone(parse(record))

    def test_malformed_prediction_lines_are_ignored(self):
        answers = [json.loads(line) for line in (ROOT / "answers.jsonl").read_text(encoding="utf-8").splitlines()][:2]
        good = {"question_id": answers[0]["question_id"], "output": answers[0]["target"]}
        report, rows = evaluate(answers, [None, ["x"], {"question_id": ["a"], "output": 1}, {"output": 1}, good])
        self.assertEqual([r["score"] for r in rows], [1, 0])

    def test_predictions_file_with_byte_order_mark_and_bad_line(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "p.jsonl"
            path.write_text('{"question_id": "EP001", "output": null}\nnot json\n\n{"question_id": "EP002", "output": null}\n',
                            encoding="utf-8-sig")
            with patch("sys.stderr"):
                self.assertEqual([p["question_id"] for p in prediction_lines(path)], ["EP001", "EP002"])


# Plain-language descriptions that particular prompts must contain (e.g. AR003 "TPU膜" = "TPU film").
APPROVED_WORDING = {'AR003': 'TPU膜', 'AR005': 'TPU转印标', 'AR006': 'PVC人造皮', 'AR011': '再生聚酯纤维和尼龙做的复合布', 'AR012': '尼龙和PVC做的复合布', 'AR025': '尼龙布', 'AR028': '电池模组里垫在接触面上的硅橡胶导热垫', 'AR038': '聚酯纤维和氨纶做的复合布', 'AR040': '整车用的球铁', 'AR044': '焊接车间用的包边胶', 'AP009': '掺了丁苯胶的天然胶', 'DM004': '包装用的纸箱', 'DM020': '显示组件里的亚克力导光板', 'DM022': '光伏板层压组件里用的钢化玻璃'}


class LibraryTests(unittest.TestCase):
    """The package has no search tool: masked questions are answered on one masked copy of the library."""

    @classmethod
    def setUpClass(cls):
        cls.answers = {a["question_id"]: a for a in map(json.loads, (ROOT / "answers.jsonl").read_text(encoding="utf-8").splitlines())}
        cls.masks = json.loads((ROOT / "masks.json").read_text(encoding="utf-8"))

    def test_package_ships_no_search_tool(self):
        self.assertFalse((ROOT / "search.py").exists())
        for name in ("score.py", "validate.py"):
            self.assertNotIn("import search", (ROOT / name).read_text(encoding="utf-8"))
            self.assertNotIn("from search", (ROOT / name).read_text(encoding="utf-8"))

    def test_unmasked_question_sees_whole_library(self):
        self.assertEqual(len(get_visible_catalogue("EP001")), CATALOGUE_SIZE)

    def test_masked_library_is_the_same_for_every_masked_question(self):
        hidden = set(self.masks["hidden_reference_products"])
        self.assertEqual((len(self.masks["masked_questions"]), len(hidden)), (sum(a["sub_category"] == "dynamic_mask" for a in self.answers.values()), 33))
        sizes = set()
        for qid in self.masks["masked_questions"]:
            products = {r["reference_product"] for r in get_visible_catalogue(qid)}
            self.assertFalse(products & hidden, qid)
            sizes.add(len(get_visible_catalogue(qid)))
        self.assertEqual(sizes, {18980})

    def test_masked_answers_and_distractors_exist_in_the_masked_library(self):
        hidden = set(self.masks["hidden_reference_products"])
        for qid in self.masks["masked_questions"]:
            answer = self.answers[qid]
            self.assertEqual(answer["sub_category"], "dynamic_mask")
            for row in answer["accepted_entries"] + answer.get("distractors", []):
                self.assertNotIn(row["reference_product"], hidden, qid)
        for qid, answer in self.answers.items():
            self.assertEqual(answer["sub_category"] == "dynamic_mask", qid in self.masks["masked_questions"], qid)

    def test_hidden_record_scores_zero_on_a_masked_question(self):
        answer = self.answers[self.masks["masked_questions"][0]]
        self.assertIn("fibre, polyester", self.masks["hidden_reference_products"])
        pred = {"activity_name": "market for fibre, polyester", "reference_product": "fibre, polyester", "geography": "GLO", "unit": "kg"}
        row = score_one(answer, pred)
        self.assertEqual((row["score"], row["diagnosis"]), (0, "not_in_visible_catalogue"))

    def test_mask_keeps_same_material_relatives(self):
        visible = {r["reference_product"] for r in get_visible_catalogue(self.masks["masked_questions"][0])}
        self.assertIn("polyethylene terephthalate, granulate, amorphous", visible)
        self.assertIn("polyethylene, low density, granulate", visible)

    def test_industrial_ethanol_accepts_fermentation_but_not_vehicle_fuel(self):
        answer = self.answers["DM025"]
        library = get_visible_catalogue("DM025")
        valid = next(r for r in library if r["reference_product"] == "ethanol, without water, in 99.7% solution state, from fermentation" and r["activity_name"].startswith("market for "))
        invalid = [r for r in library if r["reference_product"] == "ethanol, without water, in 99.7% solution state, vehicle grade"]
        self.assertTrue(invalid)
        self.assertEqual(score_one(answer, valid)["score"], 1)
        for record in invalid:
            self.assertEqual(score_one(answer, record)["score"], 0)

    def test_scrap_treatment_activities_are_not_accepted(self):
        for qid in ("AR017", "AR019"):
            self.assertTrue(all(not e["activity_name"].startswith("treatment of") for e in self.answers[qid]["accepted_entries"]), qid)
        self.assertEqual(len(self.answers["AR017"]["accepted_entries"]), 9)

    def test_explicit_recycled_liner_does_not_accept_virgin_pulp_route(self):
        # Uses a one-entry accepted list, so the test checks only that a recycled route excludes the virgin route.
        qid = self.masks["masked_questions"][0]
        catalogue = get_visible_catalogue(qid)
        allowed = next(r for r in catalogue if r["activity_name"] == "containerboard production, fluting medium, recycled")
        answer = {**self.answers[qid], "accepted_entries":[{"activity_name":allowed["activity_name"],
                  "reference_product":allowed["reference_product"], "unit":allowed["unit"], "geographies":[allowed["geography"]]}]}
        for route, expected in (("recycled", 1), ("semichemical", 0)):
            record = next(r for r in catalogue if r["activity_name"] == "containerboard production, fluting medium, " + route)
            self.assertEqual(score_one(answer, record)["score"], expected)

    def test_thread_material_accepts_polypropylene_not_polyester(self):
        answer = self.answers["AR027"]
        catalogue = get_visible_catalogue(answer["question_id"])
        for product, result in (("polypropylene, granulate", 1), ("fibre, polyester", 0)):
            record = next(r for r in catalogue if r["activity_name"] == "market for " + product)
            self.assertEqual(score_one(answer, record)["score"], result)

    def test_all_record_geographies_score_as_registered(self):
        for answer in self.answers.values():
            for e in answer.get("accepted_entries", []):
                for g in e["geographies"]:
                    pred = {k:e[k] for k in ("activity_name","reference_product","unit")}
                    self.assertEqual(score_one(answer, dict(pred, geography=g))["score"], 1, answer["question_id"])

    def test_prompt_shape(self):
        # Every prompt describes the inventory row in one of two layouts: an item with its component
        # ("清单项及所属部件："), or a material/process name with inventory attributes ("材料/过程名称：").
        # Prompts never say that a record was masked ("屏蔽"); exact questions state the geography ("查询地域：").
        questions = [json.loads(x) for x in (ROOT / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
        for q in questions:
            a = self.answers[q["question_id"]]
            self.assertEqual(set(q), {"question_id","prompt"})
            self.assertNotIn("屏蔽", q["prompt"])
            self.assertEqual(("清单项及所属部件：" in q["prompt"]) + ("材料/过程名称：" in q["prompt"]), 1, q["question_id"])
            if q["question_id"].startswith("EP"):
                self.assertIn("清单项及所属部件：", q["prompt"])
            if q["question_id"].startswith(("EE", "AP")):
                self.assertIn("材料/过程名称：", q["prompt"])
            if a["category"] == "exact":
                self.assertIn("查询地域：" + a["target"]["geography"], q["prompt"])
            if q["question_id"] in APPROVED_WORDING:
                self.assertIn(APPROVED_WORDING[q["question_id"]], q["prompt"])


class SubmissionTests(unittest.TestCase):
    def test_final_before_first_and_explicit_before_final(self):
        a=dict(activity_name='alpha',reference_product='first',geography='RER',unit='kg')
        b=dict(a,activity_name='beta')
        x,y=map(json.dumps,(a,b))
        fence=chr(96)*3
        self.assertEqual(score.parse('Candidate '+x+'\n'+fence+'json\n'+y+'\n'+fence+'\nDone.'), b)
        self.assertEqual(score.parse('Candidate '+x+'\n'+y), b)
        self.assertEqual(score.parse('Final answer: '+x+'\n'+fence+'json\n'+y+'\n'+fence), a)
        self.assertEqual(score.parse(x+' or '+y+' are alternatives.'), a)
        self.assertEqual(score.parse([a,b]), a)

    def test_visible_four_tuple_and_multiple_whitelist_entries(self):
        a=dict(activity_name='alpha',reference_product='material',geography='RER',unit='kg')
        gold=dict(question_id='fixture',category='rough',sub_category='fixture',is_trap=False,
                  accepted_entries=[dict(activity_name='alpha',reference_product='material',geographies=['RER'],unit='kg'),
                                    dict(activity_name='alpha',reference_product='material',geographies=['CH'],unit='m')])
        with patch.object(score,'visible_index',return_value={('alpha','material','rer','kg'),('alpha','material','ch','m')}):
            self.assertEqual(score.score_one(gold,a)['score'],1)
            self.assertEqual(score.score_one(gold,dict(a,geography='CH',unit='m'))['score'],1)
            self.assertEqual(score.score_one(gold,dict(a,geography='CH'))['score'],0)
        with patch.object(score,'visible_index',return_value={('alpha','material','rer','m')}):
            self.assertEqual(score.score_one(gold,a)['score'],0)


if __name__ == "__main__":
    unittest.main()
