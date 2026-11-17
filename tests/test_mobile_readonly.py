"""Behavior checks for native-client read-only projections, isolated from live data."""
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from fastapi import FastAPI
from fastapi.testclient import TestClient
from web_app.mobile import register_mobile_routes


class FakeSnapshot:
    run_id = "r1"
    snapshot_id = "s1"

    def public(self):
        return {"run_id": self.run_id, "snapshot_id": self.snapshot_id}


class MobileReadonlyTests(unittest.TestCase):
    def setUp(self):
        now = datetime.now(ZoneInfo("Asia/Shanghai"))
        self.frames = {
            "old": {"frame_id": "old", "capture_time": (now - timedelta(hours=30)).isoformat(), "sha256": "a" * 64},
            "new": {"frame_id": "new", "capture_time": (now - timedelta(hours=2)).isoformat(), "sha256": "b" * 64},
            "later": {"frame_id": "later", "capture_time": (now - timedelta(hours=1)).isoformat(), "sha256": "c" * 64},
        }
        self.data = SimpleNamespace(
            snapshot=FakeSnapshot(), frames=self.frames,
            event_rows=[{"event_id": "e1", "summary": "越界关键词", "status": "closed"},
                        {"event_id": "e2", "summary": "手机购物", "status": "closed"},
                        {"event_id": "pending", "summary": "待定事件", "status": "open"}],
            event_members={"e1": ["old", "new"], "e2": ["later"], "pending": []},
            facts_by_event={"e1": [{"fact_id": "f1", "observed_frame_id": "old", "fact": {"action": "查看", "object": "越界关键词"}},
                                   {"fact_id": "f2", "observed_frame_id": "new", "fact": {"subject": "机主", "action": "查看", "object": "会议安排"}}], "e2": []},
            fact_frame_ids={"f1": ["old"], "f2": ["new"]},
        )
        class Reader:
            def load_current(inner):
                return self.data

            def load_event_detail(inner, run_id, event_id):
                if run_id != "r1" or event_id != "e1":
                    return None
                return {"event": {"summary": "事件"}, "facts": [
                    {"status": "active", "fact": {"subject": "机主", "action": "查看", "object": "会议"}},
                    {"status": "corrected", "fact": {"action": "错误事实"}}],
                    "frames": [{**self.frames["new"], "assignment_status": "confirmed"},
                               {**self.frames["old"], "assignment_status": "pending"}], "continues_chain": []}
        app = FastAPI()
        register_mobile_routes(app, SimpleNamespace(source=Reader(), config=SimpleNamespace(timezone="Asia/Shanghai")))
        self.client = TestClient(app)

    def test_pagination_and_pending_exclusion(self):
        result = self.client.get('/api/mobile/events?limit=1').json()
        self.assertEqual(result['total'], 2)
        self.assertEqual(result['events'][0]['event_id'], 'e2')
        self.assertEqual(result['next_cursor'], 1)
        self.assertEqual(sum(result['hourly']), 2)
        page2 = self.client.get('/api/mobile/events?cursor=1&limit=1').json()
        self.assertEqual(page2['events'][0]['event_id'], 'e1')
        self.assertEqual(page2['next_cursor'], -1)

    def test_range_scopes_facts_and_members(self):
        event = self.client.get('/api/mobile/events?preset=24h&cursor=1').json()['events'][0]
        self.assertEqual(event['frame_count'], 1)
        self.assertEqual(event['fact_count'], 1)
        self.assertIn('会议安排', event['facts'][0])

    def test_summary_outside_range_does_not_create_hit(self):
        self.assertEqual(self.client.get('/api/mobile/events?preset=24h&q=越界关键词').json()['total'], 0)
        self.assertEqual(self.client.get('/api/mobile/events?preset=all&q=越界关键词').json()['total'], 1)

    def test_version_guards(self):
        self.assertEqual(self.client.get('/api/mobile/events?run_id=other').status_code, 409)
        self.assertEqual(self.client.get('/api/mobile/events?snapshot_id=other').status_code, 409)

    def test_invalid_query(self):
        self.assertEqual(self.client.get('/api/mobile/events?preset=invalid').status_code, 422)
        self.assertEqual(self.client.get('/api/mobile/events?limit=1000').status_code, 422)

    def test_detail_only_confirmed_frames_active_facts(self):
        detail = self.client.get('/api/mobile/events/r1/e1').json()
        self.assertEqual(len(detail['frames']), 1)
        self.assertEqual(len(detail['facts']), 1)
        self.assertIn('机主', detail['facts'][0])
        self.assertNotIn('source_path', detail['frames'][0])
        self.assertEqual(self.client.get('/api/mobile/events/r1/missing').status_code, 404)


if __name__ == '__main__':
    unittest.main()
