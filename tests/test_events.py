"""事件试跑的回填、断点和有时间约束的一对一边界评测。"""
import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from src.config import Settings
from tools.events import run_clip
from tools.evaluate_events import match_boundaries, read_rows


class ScriptedModel:
    service=SimpleNamespace(model="test")
    prompt="fixed"
    def __init__(self, fail_at=None):
        self.fail_at=fail_at
        self.seen=[]

    def seed(self, frame):
        self.seen.append(frame.seq)
        return dict(summary="第一项",calls=1,elapsed_s=.1,ocr_used=False)

    def decide(self, previous, current, events, pending):
        self.seen.append(current.seq)
        if current.seq==self.fail_at:
            raise RuntimeError("中断")
        action="new" if current.seq==4 else "defer"
        return dict(action=action,summary="第二项" if action=="new" else "",
                    start_seq=2 if action=="new" else 0,basis="目标确认" if action=="new" else "观察导航",
                    continues_from="",calls=1,elapsed_s=.1,ocr_used=False)


class EventTests(unittest.TestCase):
    def test_resume_backfill_archive_and_pending_tail(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); clip=root/"clip";clip.mkdir()
            settings=Settings({"paths":{"ocr_result":"ocr","vlm_result":"desc"}},root=root)
            (root/"desc").mkdir()
            rows=[]
            for i,content in enumerate([b"a",b"b",b"b",b"d",b"d",b"f"],1):
                name=f"{i}.jpg";(clip/name).write_bytes(content)
                (root/"desc"/f"{i}.md").write_text("观察",encoding="utf-8")
                rows.append(dict(seq=i,captured_at=f"2026-11-10T09:01:0{i}+08:00",image=name,
                                 source_rel=name,sha256=hashlib.sha256(content).hexdigest()))
            (clip/"frames.jsonl").write_text("\n".join(map(json.dumps,rows)),encoding="utf-8")
            out=root/"out";out.mkdir()
            first=ScriptedModel(fail_at=4)
            with self.assertRaisesRegex(RuntimeError,"中断"):
                run_clip(settings,first,clip,out,True,0)
            self.assertEqual(first.seen,[1,2,3,4])
            model=ScriptedModel()
            report=run_clip(settings,model,clip,out,True,0)
            self.assertEqual(model.seen,[4,6])  # 第 5 帧是已决状态下的字节重复。
            self.assertEqual([e["start_seq"] for e in report["events"]],[1,2])
            self.assertEqual(report["events"][-1]["pending_tail_from"],6)
            pairs=read_rows(out/"clip"/"pair_decisions.jsonl")
            self.assertEqual(pairs[0]["resolved_at"],4)
            self.assertEqual([p["to_seq"] for p in pairs if p["decision"]=="new"],[2])
            self.assertIsNone(pairs[-1]["resolved_at"])
            archive=out/"clip"/"events"
            archived=[row for e in report["events"] for row in read_rows(archive/e["id"]/"frames.jsonl")]
            self.assertEqual([r["seq"] for r in archived],list(range(1,7)))
            self.assertEqual([r["sha256"] for r in archived],[r["sha256"] for r in rows])
            resumed=ScriptedModel()
            self.assertEqual(run_clip(settings,resumed,clip,out,True,0),report)
            self.assertEqual(resumed.seen,[])

    def test_tolerance_is_one_to_one_and_does_not_cross_a_gap(self):
        t=datetime(2026,11,10,tzinfo=timezone.utc)
        times={i:t+timedelta(seconds=s) for i,s in enumerate([0,0,1,2,3,40,41,42,43],0)}
        self.assertEqual(match_boundaries([2,3,5,8],[3,4,7],times)["matches"],[[2,3],[3,4],[8,7]])
        self.assertEqual(match_boundaries([5],[4],times)["matches"],[])
        self.assertEqual(match_boundaries([2,3],[3],times)["matches"],[[3,3]])


if __name__=="__main__":
    unittest.main()
