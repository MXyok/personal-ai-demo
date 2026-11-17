"""确定性 CLI 端到端验收：本地假 VLM、隔离目录、恢复与一致性核验。

运行：.venv/bin/python -m tests.acceptance_cli
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from tests._fake import FakeServer, vlm_payload
from tests.event_helpers import make_deterministic_data

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/acceptance/20261110_deterministic"


def context_of(body: bytes) -> dict:
    payload = json.loads(body)
    return json.loads(payload["messages"][-1]["content"])


def init_answer(context: dict) -> dict:
    frame = context["frame"]["frame_id"]
    return {
        "basis": "首帧可见内容", "previous_app": "", "previous_page": "unknown",
        "previous_object": "", "current_app": "应用A", "current_page": "content",
        "current_object": "页面1", "content_subject": "", "owner_action": "查看",
        "fact_changes": [{"op": "add", "scope": "current", "target_fact_id": "",
                          "fact": {"subject": "机主", "action": "查看",
                                   "object": "页面1", "result": "显示"},
                          "evidence_frame_ids": [frame]}],
        "ocr_query": "",
    }


def pair_answer(context: dict, action: str) -> dict:
    frame = context["current"]["frame_id"]
    start = frame if action == "new" else ""
    if action == "new" and context.get("pending"):
        start = context["pending"]["trajectory"][0]["frame_id"]
    return {
        "action": action,
        "basis": "同一目标继续" if action == "same" else (
            "待定导航需确认" if action == "defer" else "切换到新任务"),
        "previous_app": "应用A", "previous_page": "content", "previous_object": "页面",
        "current_app": "应用A", "current_page": "content",
        "current_object": f"页面{context['current']['seq']}",
        "content_subject": "", "owner_action": "查看",
        "new_event_start_frame_id": start, "continues_from": "",
        "fact_changes": [] if action == "defer" else [{
            "op": "add", "scope": "new" if action == "new" else "current",
            "target_fact_id": "",
            "fact": {"subject": "机主", "action": "查看",
                     "object": f"页面{context['current']['seq']}", "result": "显示"},
            "evidence_frame_ids": [frame],
        }],
        "uncertainty_reason": "导航目标未确认" if action == "defer" else "",
        "ocr_query": "",
    }


def make_routes(actions: dict[int, str], fail_pair: bool = False):
    def tags(body, headers):
        return {"models": [{"name": "fake-model", "model": "fake-model",
                            "digest": "deterministic-v1", "size": 1,
                            "modified_at": "2026-11-10T00:00:00Z",
                            "details": {}}]}, 200

    def chat(body, headers):
        context = context_of(body)
        task = context.get("task")
        if task == "initialize_event":
            return vlm_payload(json.dumps(init_answer(context), ensure_ascii=False)), 200
        if task == "decide_pair":
            if fail_pair:
                return {"error": "injected failure"}, 500
            action = actions.get(int(context["current"]["seq"]), "same")
            answer = pair_answer(context, action)
            return vlm_payload(json.dumps(answer, ensure_ascii=False)), 200
        if task == "render_summary":
            facts = context.get("active_facts") or []
            objects = [item.get("object") for item in facts if item.get("object")]
            summary = "查看" + ("、".join(dict.fromkeys(objects[-3:])) or "页面") + "。"
            return vlm_payload(json.dumps({"summary": summary}, ensure_ascii=False)), 200
        return vlm_payload('{"error":"unknown"}'), 200
    return {("GET", "/api/tags"): tags, ("POST", "/api/chat"): chat}


def config_for(endpoint: str, store: Path) -> dict:
    return {
        "vlm": {"endpoint": endpoint, "model": "fake-model", "scale": 0.5,
                "jpeg_quality": 90, "timeout": 20, "max_retries": 0,
                "retry_backoff": 0.0, "num_ctx": 8192, "temperature": 0.2},
        "events": {
            "store": str(store / "events.sqlite3"),
            "evidence_root": str(store / "evidence"),
            "derived_root": str(store / "derived"),
            "export_root": str(store / "exports"),
            "aggregation_prompt": str(ROOT / "prompts/event_aggregation_v2.md"),
            "summary_prompt": str(ROOT / "prompts/event_summary_v2.md"),
            "default_timezone": "Asia/Shanghai",
            "pending_changed_threshold": 10,
            "context": {"max_chars": 9000},
            "inference": {"transport_retries": 0, "format_repair_retries": 2,
                          "total_calls_per_step": 6, "temperature": 0.0,
                          "timeout_seconds": 20, "max_output_tokens": 1200},
        },
    }


def run_cli(config: Path, *args: str) -> tuple[int, dict]:
    command = [sys.executable, str(ROOT / "run.py"), "--config", str(config),
               "--stage", "events", *args]
    proc = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True)
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        payload = {"stdout": proc.stdout, "stderr": proc.stderr}
    return proc.returncode, payload


def main() -> int:
    BASE.mkdir(parents=True, exist_ok=True)
    for name in ("run", "recover"):
        shutil.rmtree(BASE / name, ignore_errors=True)
    result: dict = {"base": str(BASE), "scenarios": {}}
    # 场景 1：same/defer/new 回填、最终关闭、导出和核验。
    frames = [{"name": f"a{i}.jpg", "capture_time": f"2026-11-10T09:00:{i:02d}+08:00",
               "description": f"页面{i}"} for i in range(1, 7)]
    manifest = make_deterministic_data(BASE / "run", frames)
    (BASE / "run").mkdir(exist_ok=True)
    manifest = BASE / "run/manifest.jsonl"
    store = BASE / "run/store"
    with FakeServer(make_routes({2: "same", 3: "defer", 4: "new", 5: "same", 6: "same"})) as server:
        config = BASE / "run/config.yaml"
        config.write_text(yaml.safe_dump(config_for(server.base_url, store), allow_unicode=True,
                                         sort_keys=False), encoding="utf-8")
        code, payload = run_cli(config, "--event-op", "run", "--stream-id", "det-01",
                                "--device-id", "det-01", "--input-manifest", str(manifest))
        result["scenarios"]["run"] = {"exit": code, "payload": payload}
        run_id = payload.get("outcome", {}).get("run_id")
        code_fin, payload_fin = run_cli(config, "--event-op", "finalize", "--stream-id", "det-01",
                                        "--run-id", str(run_id))
        result["scenarios"]["finalize"] = {"exit": code_fin, "payload": payload_fin}
        code_ver, payload_ver = run_cli(config, "--event-op", "verify", "--stream-id", "det-01",
                                        "--run-id", str(run_id), "--expect-final")
        result["scenarios"]["verify"] = {"exit": code_ver, "payload": payload_ver}
    # 场景 2：模型 500 暂停，恢复后从同一位置续跑。
    fail_frames = [{"name": f"b{i}.jpg", "capture_time": f"2026-11-10T10:00:0{i}+08:00",
                    "description": f"失败页面{i}"} for i in range(1, 3)]
    make_deterministic_data(BASE / "recover", fail_frames)
    fail_manifest = BASE / "recover/manifest.jsonl"
    fail_store = BASE / "recover/store"
    routes = make_routes({2: "same"}, fail_pair=True)
    with FakeServer(routes) as server:
        config = BASE / "recover/config.yaml"
        config.write_text(yaml.safe_dump(config_for(server.base_url, fail_store),
                                         allow_unicode=True, sort_keys=False), encoding="utf-8")
        code_fail, payload_fail = run_cli(
            config, "--event-op", "run", "--stream-id", "det-fail",
            "--device-id", "det-fail", "--input-manifest", str(fail_manifest))
        result["scenarios"]["failure"] = {"exit": code_fail, "payload": payload_fail}
        routes[("POST", "/api/chat")] = make_routes({2: "same"})[("POST", "/api/chat")]
        code_resume, payload_resume = run_cli(
            config, "--event-op", "resume", "--stream-id", "det-fail")
        result["scenarios"]["resume"] = {"exit": code_resume, "payload": payload_resume}
    (BASE / "acceptance.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "run": result["scenarios"]["run"]["exit"],
        "finalize": result["scenarios"]["finalize"]["exit"],
        "verify": result["scenarios"]["verify"]["exit"],
        "failure": result["scenarios"]["failure"]["exit"],
        "resume": result["scenarios"]["resume"]["exit"],
        "output": str(BASE / "acceptance.json"),
    }, ensure_ascii=False, indent=2))
    expected = [0, 0, 0, 4, 0]
    actual = [result["scenarios"][key]["exit"] for key in
              ("run", "finalize", "verify", "failure", "resume")]
    return 0 if actual == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
