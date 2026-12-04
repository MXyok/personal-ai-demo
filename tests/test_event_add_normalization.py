import unittest
from tools.event_engine import EventEngine

class AddNormalizationTest(unittest.TestCase):
    def test_add_discards_only_the_spurious_target(self):
        change = dict(op="add", scope="current", target_fact_id="old", evidence_frame_ids=["f"], fact=dict(subject="s", action="a", object="o"))
        answer = dict(action="defer", basis="visible evidence", uncertainty_reason="uncertain", fact_changes=[change])
        kwargs = dict(run_id="r", action_required=True, allowed_starts=set(), allowed_evidence={"f"}, current_event=None, pending=None, current=None, history_ids=set(), history=[])
        EventEngine._validate_answer(None, answer=answer, **kwargs)
        self.assertEqual(change["target_fact_id"], "")
        self.assertEqual(change["op"], "add")
        self.assertEqual(change["evidence_frame_ids"], ["f"])
        change["op"] = "correct"
        with self.assertRaisesRegex(ValueError, "correct"):
            EventEngine._validate_answer(None, answer=answer, **kwargs)
