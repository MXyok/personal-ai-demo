"""事件阶段正式 CLI：ingest/run/resume/rebuild/review/finalize/export/verify。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from src.config import Settings
from tools.event_engine import (
    ConflictError,
    EngineError,
    EventEngine,
    ExportPending,
    ModelChangeRequired,
    ModelFailure,
    ReviewRequired,
)
from tools.event_export import EventExporter, ExportError
from tools.event_ingest import PreflightError, load_directory, load_manifest
from tools.event_store import EventStore, LeaseBusy, StaleState
from tools.event_verify import verify_run

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_PREFLIGHT = 2
EXIT_REVIEW = 3
EXIT_MODEL = 4
EXIT_CONFLICT = 5
EXIT_EXPORT = 6
EXIT_VERIFY = 7


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _error_payload(op: str, exc: Exception, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": "error",
        "operation": op,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }
    payload.update(extra)
    for name in ("review_id", "pending_id", "failure_id", "stage"):
        if hasattr(exc, name):
            payload[name] = getattr(exc, name)
    if isinstance(exc, ExportPending) and exc.result:
        payload["outcome"] = exc.result
    if isinstance(exc, PreflightError):
        payload["problems"] = exc.problems
    return payload


def _load_batch(settings: Settings, args: Any):
    if getattr(args, "input_manifest", None):
        manifest = Path(args.input_manifest)
        root = Path(args.input_root) if getattr(args, "input_root", None) else None
        return load_manifest(settings, manifest, input_root=root,
                             batch_id=getattr(args, "batch_id", None))
    if getattr(args, "input_dir", None):
        return load_directory(
            settings, Path(args.input_dir),
            ocr_root=settings.path("paths.ocr_result", "data/ocr_result"),
            description_root=settings.path("paths.vlm_result", "data/vlm_result"),
            batch_id=getattr(args, "batch_id", None),
        )
    return None


def _require_stream(args: Any) -> str:
    stream_id = str(getattr(args, "stream_id", "") or "").strip()
    if not stream_id:
        raise PreflightError(["--stage events 的正式模式需要 --stream-id"])
    return stream_id


def run_event_cli(settings: Settings, args: Any) -> int:
    op = str(getattr(args, "event_op", None) or "run")
    if op not in ("ingest", "run", "resume", "rebuild", "review", "finalize", "export", "verify"):
        _print_json({"status": "error", "operation": op,
                     "error": f"未知 --event-op：{op}"})
        return EXIT_PREFLIGHT
    if op in ("ingest", "run", "resume", "rebuild", "review", "finalize") and not getattr(
        args, "stream_id", None
    ):
        _print_json({"status": "error", "operation": op,
                     "error": "该操作需要 --stream-id"})
        return EXIT_PREFLIGHT
    try:
        store = EventStore(settings)
        store.initialize()
        engine = EventEngine(settings)
        preflight = None
        if op in ("run", "resume", "rebuild") and not getattr(args, "skip_preflight", False):
            preflight = engine.ensure_preflight()
        elif op == "ingest" and not getattr(args, "skip_preflight", False):
            preflight = engine.ensure_preflight()
        # 复核/导出/核验只读数据库，但正式启动仍保存模型身份供追溯。
        if preflight is None and op in ("review", "finalize") and not getattr(
            args, "skip_preflight", False
        ):
            preflight = engine.ensure_preflight()

        if op == "verify":
            report = verify_run(
                settings, _require_stream(args), getattr(args, "run_id", None),
                expect_final=bool(getattr(args, "expect_final", False)),
            )
            _print_json(report)
            return EXIT_OK if report.ok else EXIT_VERIFY

        if op == "export":
            run_id = getattr(args, "run_id", None)
            run = store.get_run(run_id) if run_id else store.active_run(_require_stream(args))
            if run is None:
                raise EngineError("没有可导出的运行版本")
            result = EventExporter(store).export(run["stream_id"], run["run_id"])
            _print_json({"status": "ok", "operation": op, "export": result})
            return EXIT_OK

        if op == "review":
            review_file = getattr(args, "review_file", None)
            if not review_file:
                raise PreflightError(["review 操作需要 --review-file"])
            result = engine.resolve_review(
                _require_stream(args), Path(review_file),
                continue_processing=not bool(getattr(args, "no_continue", False)),
                allow_model_change=bool(getattr(args, "allow_model_change", False)),
            )
            _print_json({"status": "ok", "operation": op, "review": result})
            return EXIT_OK

        stream_id = _require_stream(args)
        device_id = str(getattr(args, "device_id", "") or stream_id)
        batch = _load_batch(settings, args)
        ingest_result = None
        if batch is not None:
            ingest_result = engine.ingest(
                batch, stream_id=stream_id, device_id=device_id,
                allow_model_change=bool(getattr(args, "allow_model_change", False)),
                rebuild=bool(op == "rebuild" or getattr(args, "force", False)
                             or getattr(args, "no_resume", False)),
            )
        if op == "ingest":
            if ingest_result is None:
                raise PreflightError(["ingest 需要 --input-manifest 或 --input-dir"])
            _print_json({
                "status": "ok", "operation": op,
                "preflight": preflight, "ingest": ingest_result.as_dict(),
            })
            return EXIT_OK
        if op == "finalize":
            outcome = engine.finalize(
                stream_id, getattr(args, "run_id", None),
                allow_model_change=bool(getattr(args, "allow_model_change", False)),
            )
            _print_json({
                "status": "ok", "operation": op, "preflight": preflight,
                "ingest": ingest_result.as_dict() if ingest_result else None,
                "outcome": outcome.as_dict(),
            })
            return EXIT_OK
        # run / resume / rebuild
        if ingest_result is None and (op == "rebuild" or getattr(args, "force", False) or
                                      getattr(args, "no_resume", False)):
            new_run = engine.rebuild(
                stream_id,
                allow_model_change=bool(getattr(args, "allow_model_change", False)),
                reason="explicit_rebuild",
            )
            ingest_result = {"stream_id": stream_id, "run_id": new_run,
                             "created_run": True}
        run_id = getattr(args, "run_id", None)
        if ingest_result is not None:
            candidate = (ingest_result.run_id if hasattr(ingest_result, "run_id")
                         else ingest_result.get("run_id"))
            if candidate:
                run_id = candidate
        outcome = engine.run(
            stream_id, run_id=run_id, limit=int(getattr(args, "limit", 0) or 0),
            allow_model_change=bool(getattr(args, "allow_model_change", False)),
            operation=op,
        )
        _print_json({
            "status": "ok", "operation": op, "preflight": preflight,
            "ingest": (ingest_result.as_dict() if hasattr(ingest_result, "as_dict")
                       else ingest_result),
            "outcome": outcome.as_dict(),
        })
        return EXIT_OK
    except ReviewRequired as exc:
        _print_json(_error_payload(op, exc, status="review_required"))
        return EXIT_REVIEW
    except ModelFailure as exc:
        _print_json(_error_payload(op, exc, status="model_failure"))
        return EXIT_MODEL
    except (ConflictError, LeaseBusy, StaleState) as exc:
        _print_json(_error_payload(op, exc, status="conflict"))
        return EXIT_CONFLICT
    except ExportPending as exc:
        _print_json(_error_payload(op, exc, status="export_pending"))
        return EXIT_EXPORT
    except ExportError as exc:
        _print_json(_error_payload(op, exc, status="export_failed"))
        return EXIT_EXPORT
    except (PreflightError, ModelChangeRequired, EngineError, ValueError, OSError) as exc:
        _print_json(_error_payload(op, exc))
        return EXIT_PREFLIGHT
    except KeyboardInterrupt:
        _print_json({"status": "interrupted", "operation": op})
        return 130
    except Exception as exc:  # noqa: BLE001
        _print_json(_error_payload(op, exc, status="unexpected"))
        return EXIT_ERROR
