"""Offline unit tests: no network, no API key. Run with:

    python -m unittest discover -s tests -v
"""
import io
import json
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import mcq_core as core  # noqa: E402


# ----------------------------- fakes ------------------------------------- #
class FakeClient:
    """Mimics groq.Groq().chat.completions.create(...) and returns queued replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        text = item if isinstance(item, str) else json.dumps(item)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class AuthenticationError(Exception):  # class name is what mcq_core inspects
    pass


def good_mcq(**over):
    base = {
        "question": "Which key uniquely identifies each row and cannot be NULL?",
        "options": {"A": "Primary key", "B": "Foreign key", "C": "Super key", "D": "Composite index"},
        "correct_answer": "A",
        "explanation": "A primary key uniquely identifies rows and cannot hold NULL.",
    }
    base.update(over)
    return base


ROW = {"fact_id": "F001", "subject": "DBMS", "topic": "Keys",
       "fact": "A primary key uniquely identifies each row in a table and cannot contain NULL values.",
       "difficulty": "Easy"}
VERIFY_OK = {"claimed_answer_supported": True, "other_options_supported": [], "reason": "ok"}


# ----------------------------- CSV tests --------------------------------- #
class TestCsv(unittest.TestCase):
    def test_sample_csv_is_valid_and_large_enough(self):
        df, warnings = core.load_and_validate_csv(ROOT / "data" / "topic_facts.csv")
        self.assertGreaterEqual(len(df), 80)
        self.assertEqual(warnings, [])
        self.assertTrue(df["fact_id"].is_unique)

    def test_empty_file(self):
        with self.assertRaises(core.DataError) as ctx:
            core.load_and_validate_csv(io.StringIO(""))
        self.assertIn("empty", str(ctx.exception).lower())

    def test_missing_columns(self):
        with self.assertRaises(core.DataError) as ctx:
            core.load_and_validate_csv(io.StringIO("fact_id,subject\nF1,DBMS\n"))
        self.assertIn("missing required column", str(ctx.exception))

    def test_headers_only(self):
        with self.assertRaises(core.DataError):
            core.load_and_validate_csv(io.StringIO("fact_id,subject,topic,fact,difficulty\n"))

    def test_bad_rows_are_dropped_with_warnings(self):
        csv = (
            "fact_id,subject,topic,fact,difficulty\n"
            "F1,DBMS,Keys,A primary key identifies a row uniquely,easy\n"
            "F1,DBMS,Keys,Duplicate id row with enough words here,Easy\n"
            "F2,DBMS,Keys,,Easy\n"
            "F3,DBMS,Keys,Fact with an invalid difficulty value,Extreme\n"
        )
        df, warnings = core.load_and_validate_csv(io.StringIO(csv))
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "difficulty"], "Easy")  # normalised from 'easy'
        self.assertEqual(len(warnings), 3)

    def test_filter_and_short_fact_split(self):
        df, _ = core.load_and_validate_csv(ROOT / "data" / "topic_facts.csv")
        sub = core.filter_facts(df, subjects=["DBMS"], difficulties=["Hard"])
        self.assertTrue((sub["subject"] == "DBMS").all() and (sub["difficulty"] == "Hard").all())
        self.assertGreater(len(sub), 0)
        none = core.filter_facts(df, subjects=["DBMS"], topics=["Routing"])
        self.assertTrue(none.empty)
        short = pd.DataFrame([{**ROW, "fact_id": "S1", "fact": "ACID."}])
        usable, too_short = core.split_short_facts(pd.concat([pd.DataFrame([ROW]), short]))
        self.assertEqual(len(usable), 1)
        self.assertEqual(too_short["fact_id"].tolist(), ["S1"])


# ----------------------------- validation -------------------------------- #
class TestValidateMcq(unittest.TestCase):
    def ok(self, raw):
        mcq, reason = core.validate_mcq(raw)
        self.assertIsNotNone(mcq, reason)
        return mcq

    def bad(self, raw, fragment):
        mcq, reason = core.validate_mcq(raw)
        self.assertIsNone(mcq)
        self.assertIn(fragment.lower(), reason.lower())

    def test_valid(self):
        mcq = self.ok(good_mcq())
        self.assertEqual(mcq["correct_answer"], "A")

    def test_valid_list_options_and_lowercase_letter(self):
        mcq = self.ok(good_mcq(options=["Primary key", "Foreign key", "Super key", "Index"], correct_answer="a"))
        self.assertEqual(mcq["options"]["A"], "Primary key")

    def test_answer_given_as_text(self):
        mcq = self.ok(good_mcq(correct_answer="Primary key"))
        self.assertEqual(mcq["correct_answer"], "A")

    def test_duplicate_options_rejected(self):
        self.bad(good_mcq(options={"A": "Primary key", "B": "primary key.", "C": "Super key", "D": "Index"}),
                 "duplicate")

    def test_missing_answer_rejected(self):
        raw = good_mcq()
        del raw["correct_answer"]
        self.bad(raw, "missing correct answer")

    def test_answer_not_in_options_rejected(self):
        self.bad(good_mcq(correct_answer="E"), "not one of the options")

    def test_wrong_option_count_rejected(self):
        self.bad(good_mcq(options=["a1", "b2", "c3"]), "exactly 4")
        self.bad(good_mcq(options={"A": "x1", "B": "y2", "C": "z3"}), "labelled exactly")
        self.bad(good_mcq(options={"A": "x1", "B": "y2", "C": "z3", "D": "w4", "E": "v5"}), "labelled exactly")

    def test_empty_option_rejected(self):
        self.bad(good_mcq(options={"A": "Primary key", "B": " ", "C": "Super key", "D": "Index"}), "empty")

    def test_all_of_the_above_rejected(self):
        self.bad(good_mcq(options={"A": "Primary key", "B": "Foreign key", "C": "Super key",
                                   "D": "All of the above"}), "all/none")

    def test_multiline_or_missing_explanation_rejected(self):
        self.bad(good_mcq(explanation="Line one.\nLine two."), "single line")
        self.bad(good_mcq(explanation=""), "missing explanation")

    def test_not_a_dict(self):
        self.bad(["nope"], "not a json object")

    def test_shuffle_keeps_correct_answer(self):
        mcq = self.ok(good_mcq())
        for seed in range(30):
            shuffled = core.shuffle_options(mcq, random.Random(seed))
            self.assertEqual(shuffled["options"][shuffled["correct_answer"]], "Primary key")
            self.assertEqual(len(set(shuffled["options"].values())), 4)


# ----------------------------- parsing / rendering ----------------------- #
class TestParsingAndPrompts(unittest.TestCase):
    def test_parse_json_variants(self):
        self.assertEqual(core.parse_json('{"a": 1}'), {"a": 1})
        self.assertEqual(core.parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(core.parse_json('Sure! {"a": 1} hope it helps'), {"a": 1})
        for bad in ["", "not json", "[1, 2]"]:
            with self.assertRaises(core.InvalidAIOutput):
                core.parse_json(bad)

    def test_render_is_safe_for_braces_and_placeholders_in_data(self):
        out = core.render("Fact: <<fact>> | <<subject>>", fact="Use {} and <<subject>>", subject="OOP")
        self.assertEqual(out, "Fact: Use {} and <<subject>> | OOP")

    def test_all_prompt_files_load_and_split(self):
        for name in ["mcq_generation_v1", "mcq_generation_v2", "verifier", "contradiction_check"]:
            system, user = core.split_prompt(core.load_prompt(name))
            self.assertTrue(system and user, name)
        self.assertEqual(core.list_prompt_versions(), ["v1", "v2"])


# ----------------------------- pipeline with fake LLM -------------------- #
class TestPipeline(unittest.TestCase):
    def test_accepted_flow_and_only_needed_columns_sent(self):
        client = FakeClient([good_mcq(), VERIFY_OK])
        res = core.generate_mcq(client, "m", ROW, "v1", verify=True, rng=random.Random(1))
        self.assertEqual(res["status"], "accepted")
        rec = res["record"]
        self.assertTrue(rec["verified"])
        letter_col = "option_" + rec["correct_option"].lower()
        self.assertEqual(rec[letter_col], "Primary key")
        self.assertEqual(len(client.calls), 2)
        sent = client.calls[0]["messages"][-1]["content"]
        self.assertIn(ROW["fact"], sent)
        self.assertNotIn("F001", sent)  # fact_id is not needed in the prompt
        self.assertEqual(client.calls[0]["response_format"], {"type": "json_object"})

    def test_structure_rejection_skips_verifier(self):
        client = FakeClient([good_mcq(options={"A": "x", "B": "x", "C": "y", "D": "z"})])
        res = core.generate_mcq(client, "m", ROW, "v1", verify=True)
        self.assertEqual(res["status"], "rejected")
        self.assertIn("Duplicate", res["reason"])
        self.assertEqual(len(client.calls), 1)

    def test_verifier_rejects_unsupported_answer(self):
        bad = {"claimed_answer_supported": False, "other_options_supported": [], "reason": "no"}
        res = core.generate_mcq(FakeClient([good_mcq(), bad]), "m", ROW, "v1", verify=True)
        self.assertEqual(res["status"], "rejected")
        self.assertIn("not supported", res["reason"])

    def test_verifier_rejects_ambiguous_distractor(self):
        # options are shuffled with a seeded rng, so we know which letter is correct and pick another one
        seed = 5
        shuffled = core.shuffle_options(core.validate_mcq(good_mcq())[0], random.Random(seed))
        other = next(l for l in core.OPTION_LETTERS if l != shuffled["correct_answer"])
        amb = {"claimed_answer_supported": True, "other_options_supported": [other], "reason": "also fits"}
        res = core.generate_mcq(FakeClient([good_mcq(), amb]), "m", ROW, "v1", verify=True,
                                rng=random.Random(seed))
        self.assertEqual(res["status"], "rejected")
        self.assertIn("also fit", res["reason"])

    def test_verifier_ignores_correct_letter_in_other_options(self):
        # the verifier listing the correct option itself as "other" must not cause a rejection
        seed = 5
        shuffled = core.shuffle_options(core.validate_mcq(good_mcq())[0], random.Random(seed))
        ok = {"claimed_answer_supported": True, "other_options_supported": [shuffled["correct_answer"]],
              "reason": "ok"}
        res = core.generate_mcq(FakeClient([good_mcq(), ok]), "m", ROW, "v1", verify=True,
                                rng=random.Random(seed))
        self.assertEqual(res["status"], "accepted")

    def test_invalid_json_is_retried_then_rejected(self):
        client = FakeClient(["garbage", "still garbage", "nope"])
        res = core.generate_mcq(client, "m", ROW, "v1", verify=False)
        self.assertEqual(res["status"], "rejected")
        self.assertIn("Invalid JSON", res["reason"])
        self.assertEqual(len(client.calls), 3)  # 1 try + 2 retries

    def test_invalid_json_then_recovery(self):
        client = FakeClient(["garbage", good_mcq()])
        res = core.generate_mcq(client, "m", ROW, "v1", verify=False)
        self.assertEqual(res["status"], "accepted")

    def test_auth_error_is_fatal_with_clear_message(self):
        client = FakeClient([AuthenticationError("401")])
        with self.assertRaises(core.LLMError) as ctx:
            core.generate_mcq(client, "m", ROW, "v1", verify=False)
        self.assertIn("API key", str(ctx.exception))

    def test_missing_key(self):
        with self.assertRaises(core.LLMError):
            core.get_client("")

    def test_contradiction_check_flags_only_known_ids(self):
        df = pd.DataFrame([
            {**ROW, "fact_id": "F9", "topic": "TCP", "fact": "TCP is connection-oriented and uses a handshake."},
            {**ROW, "fact_id": "F10", "topic": "TCP", "fact": "TCP is connectionless and uses no handshake."},
            {**ROW, "fact_id": "F11", "topic": "Solo", "fact": "A topic with one fact only for the test."},
        ])
        reply = {"contradictions": [{"fact_ids": ["F9", "F10", "F404"], "reason": "conn vs connectionless"}]}
        client = FakeClient([reply])
        flagged, failed = core.find_contradictions(client, "m", df)
        self.assertEqual(len(client.calls), 1)  # single-fact topic is not sent
        self.assertEqual(flagged[0]["fact_ids"], ["F10", "F9"])
        self.assertEqual(failed, [])

    def test_rejection_stats_and_lms_output(self):
        stats = core.rejection_stats(8, [{"reason": "Duplicate options"}, {"reason": "Duplicate options"}])
        self.assertEqual(stats["attempted"], 10)
        self.assertEqual(stats["rejection_rate_pct"], 20.0)
        self.assertEqual(stats["reasons"].iloc[0]["count"], 2)
        self.assertEqual(core.rejection_stats(0, [])["rejection_rate_pct"], 0.0)
        res = core.generate_mcq(FakeClient([good_mcq()]), "m", ROW, "v1", verify=False)
        lms = core.to_lms_dataframe([res["record"]])
        self.assertEqual(list(lms.columns), core.LMS_COLUMNS)
        self.assertEqual(len(core.to_lms_dataframe([])), 0)


if __name__ == "__main__":
    unittest.main()
