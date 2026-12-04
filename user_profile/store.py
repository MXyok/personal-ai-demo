"""画像派生表的读写：概念、结论版本、证据链、用户修正、任务与水位。

所有写入都在短事务中完成；模型/网络调用不在事务内。历史版本不可原地覆盖：
新结论、用户修正、源失效都会产生/保留可追溯状态。移除条目后旧证据不会在
重建时自动复活，新证据最多生成待复核候选。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator
from zoneinfo import ZoneInfo

from user_profile.config import ProfileConfig
from user_profile.inference import AssertionDraft
from user_profile.scope import AnalysisScope
from user_profile.schema import init_profile_db
from retrieval.config import RetrievalConfig
from retrieval.db import canonical_json, connect, new_id, utc_now
from retrieval.source import SourceSnapshot


def _sha(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _loads(value: Any, default: Any) -> Any:
    if value in (None, ""):
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(str(value))
    except (TypeError, ValueError):
        return default


class ProfileStoreError(RuntimeError):
    def __init__(self, message: str, *, code: str = "profile_error", status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class ProfileStore:
    def __init__(self, config: RetrievalConfig, profile_config: ProfileConfig | None = None) -> None:
        self.config = config
        self.profile = profile_config or ProfileConfig.load(config)
        self.path = config.state_db
        init_profile_db(self.path, backup=False)

    # ------------------------------------------------------------------ 连接
    def _conn(self) -> sqlite3.Connection:
        return connect(self.path)

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------ 概念
    def ensure_concept(
        self, conn: sqlite3.Connection, *, concept_key: str, concept_type: str,
        name: str, aliases: Iterable[str] = (), scene: str = "",
        rules_version: str = "profile-rules-v1",
    ) -> str:
        concept_id = "concept-" + hashlib.sha256(
            f"{concept_type}|{concept_key}".encode("utf-8")
        ).hexdigest()[:20]
        row = conn.execute(
            "SELECT * FROM profile_concepts WHERE concept_id=?", (concept_id,)
        ).fetchone()
        now = utc_now()
        if row is None:
            conn.execute(
                "INSERT INTO profile_concepts(concept_id,concept_type,canonical_name,"
                "normalized_key,aliases_json,merge_basis,status,rules_version,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,'active',?,?,?)",
                (concept_id, concept_type, name[:80], concept_key,
                 _json([name, *aliases]), _json({"scene": scene, "rule": concept_key}),
                 rules_version, now, now),
            )
        else:
            # 名称/别名变化保留历史别名，不覆盖用户已拆分过的概念。
            if row["status"] == "merged":
                return str(row["merged_into"] or concept_id)
            conn.execute(
                "UPDATE profile_concepts SET updated_at=?, aliases_json=? WHERE concept_id=?",
                (now, _json(sorted(set(
                    _loads(row["aliases_json"], []) + [name, *aliases]
                ))), concept_id),
            )
        all_aliases = list(dict.fromkeys([name, *aliases]))
        for alias in all_aliases:
            normalized = str(alias).strip().lower()
            if not normalized:
                continue
            conn.execute(
                "INSERT OR IGNORE INTO profile_concept_aliases(alias_id,concept_id,alias,"
                "normalized,source,basis,created_at) VALUES (?,?,?,?,?,?,?)",
                ("alias-" + hashlib.sha256(
                    f"{concept_id}|{normalized}".encode("utf-8")
                ).hexdigest()[:20], concept_id, str(alias)[:80], normalized,
                 "rule", "概念命名/别名", now),
            )
        return concept_id

    def get_concept(self, concept_id: str) -> dict[str, Any] | None:
        conn = self._conn()
        try:
            row = conn.execute("SELECT * FROM profile_concepts WHERE concept_id=?", (concept_id,)).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["aliases"] = [
                dict(item) for item in conn.execute(
                    "SELECT alias, normalized, source, basis FROM profile_concept_aliases "
                    "WHERE concept_id=? ORDER BY created_at", (concept_id,)
                )
            ]
            return data
        finally:
            conn.close()

    def list_concepts(self, *, concept_type: str | None = None) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            sql = "SELECT * FROM profile_concepts"
            args: list[Any] = []
            if concept_type:
                sql += " WHERE concept_type=?"
                args.append(concept_type)
            sql += " ORDER BY concept_type, canonical_name"
            return [dict(row) for row in conn.execute(sql, args)]
        finally:
            conn.close()

    def merge_concepts(self, from_id: str, into_id: str, *, basis: str,
                       source: str = "user") -> dict[str, Any]:
        if from_id == into_id:
            raise ProfileStoreError("不能把概念合并到自身", code="invalid_merge")
        with self._write() as conn:
            a = conn.execute("SELECT * FROM profile_concepts WHERE concept_id=?", (from_id,)).fetchone()
            b = conn.execute("SELECT * FROM profile_concepts WHERE concept_id=?", (into_id,)).fetchone()
            if a is None or b is None:
                raise ProfileStoreError("概念不存在", code="not_found", status=404)
            if a["status"] == "merged":
                raise ProfileStoreError("该概念已合并", code="already_merged")
            if b["status"] == "merged":
                into_id = str(b["merged_into"])
            now = utc_now()
            merge_id = new_id("merge")
            conn.execute(
                "INSERT INTO profile_concept_merges(merge_id,from_concept_id,into_concept_id,"
                "basis,source,status,created_at) VALUES (?,?,?,?,?,'active',?)",
                (merge_id, from_id, into_id, basis[:500], source, now),
            )
            conn.execute(
                "UPDATE profile_concepts SET status='merged', merged_into=?, updated_at=? "
                "WHERE concept_id=?", (into_id, now, from_id),
            )
            conn.execute(
                "UPDATE profile_concept_aliases SET concept_id=? WHERE concept_id=?",
                (into_id, from_id),
            )
            # 迁移断言：同 identity 冲突时把旧断言标 merged，不覆盖现存结论。
            rows = conn.execute(
                "SELECT assertion_id,identity_key FROM profile_assertions WHERE concept_id=?",
                (from_id,),
            ).fetchall()
            for row in rows:
                conflict = conn.execute(
                    "SELECT assertion_id FROM profile_assertions WHERE identity_key=? AND assertion_id<>?",
                    (row["identity_key"], row["assertion_id"]),
                ).fetchone()
                if conflict:
                    conn.execute(
                        "UPDATE profile_assertions SET status='merged', updated_at=? WHERE assertion_id=?",
                        (now, row["assertion_id"]),
                    )
                    conn.execute(
                        "UPDATE profile_assertion_scope_state SET status='needs_update' "
                        "WHERE assertion_id=?", (row["assertion_id"],),
                    )
                else:
                    conn.execute(
                        "UPDATE profile_assertions SET concept_id=?, updated_at=? WHERE assertion_id=?",
                        (into_id, now, row["assertion_id"]),
                    )
            conn.execute(
                "INSERT INTO profile_events(event_id,kind,scope_key,details_json,created_at) "
                "VALUES (?,?,?,?,?)",
                (new_id("pevent"), "concept_merge", "",
                 _json({"from": from_id, "into": into_id, "basis": basis, "source": source,
                        "merge_id": merge_id}), now),
            )
        return {"merge_id": merge_id, "from": from_id, "into": into_id, "status": "active"}

    def split_concept(self, concept_id: str, *, alias: str, new_name: str,
                      basis: str = "") -> dict[str, Any]:
        with self._write() as conn:
            row = conn.execute(
                "SELECT * FROM profile_concepts WHERE concept_id=?", (concept_id,)
            ).fetchone()
            if row is None:
                raise ProfileStoreError("概念不存在", code="not_found", status=404)
            new_key = f"{row['normalized_key']}_split_{hashlib.sha256(alias.encode('utf-8')).hexdigest()[:8]}"
            new_id_value = "concept-" + hashlib.sha256(
                f"{row['concept_type']}|{new_key}".encode("utf-8")
            ).hexdigest()[:20]
            now = utc_now()
            conn.execute(
                "INSERT INTO profile_concepts(concept_id,concept_type,canonical_name,"
                "normalized_key,aliases_json,merge_basis,status,parent_concept_id,rules_version,"
                "created_at,updated_at) VALUES (?,?,?,?,?,?,'active',?,?,?,?)",
                (new_id_value, row["concept_type"], new_name[:80], new_key,
                 _json([new_name, alias]), _json({"split_from": concept_id, "basis": basis}),
                 concept_id, row["rules_version"], now, now),
            )
            conn.execute(
                "UPDATE profile_concept_aliases SET concept_id=? WHERE concept_id=? AND normalized=?",
                (new_id_value, concept_id, alias.strip().lower()),
            )
            conn.execute(
                "INSERT OR IGNORE INTO profile_concept_aliases(alias_id,concept_id,alias,normalized,"
                "source,basis,created_at) VALUES (?,?,?,?,?,?,?)",
                ("alias-" + hashlib.sha256(
                    f"{new_id_value}|{alias.lower()}".encode("utf-8")
                ).hexdigest()[:20], new_id_value, alias[:80], alias.strip().lower(), "user",
                 "用户拆分", now),
            )
            conn.execute(
                "UPDATE profile_concept_merges SET status='reverted', reverted_at=? "
                "WHERE from_concept_id=? AND status='active'", (now, concept_id),
            )
            conn.execute(
                "INSERT INTO profile_events(event_id,kind,scope_key,details_json,created_at) "
                "VALUES (?,?,?,?,?)",
                (new_id("pevent"), "concept_split", "",
                 _json({"from": concept_id, "new": new_id_value, "alias": alias,
                        "new_name": new_name, "basis": basis}), now),
            )
        return {"concept_id": new_id_value, "split_from": concept_id, "alias": alias}

    # ------------------------------------------------------------------ 断言/版本
    def ensure_assertion(
        self, conn: sqlite3.Connection, draft: AssertionDraft, concept_id: str,
    ) -> str:
        row = conn.execute(
            "SELECT assertion_id FROM profile_assertions WHERE identity_key=?",
            (draft.identity_key,),
        ).fetchone()
        now = utc_now()
        if row:
            conn.execute(
                "UPDATE profile_assertions SET concept_id=?, object_label=?, scene_label=?, "
                "updated_at=? WHERE assertion_id=?",
                (concept_id, draft.object_label[:200], draft.scene_label[:80], now,
                 row["assertion_id"]),
            )
            return str(row["assertion_id"])
        assertion_id = new_id("assert")
        conn.execute(
            "INSERT INTO profile_assertions(assertion_id,concept_id,assertion_type,"
            "object_label,scene_label,identity_key,status,created_at,updated_at) "
            "VALUES (?,?,?,?,?,?,'active',?,?)",
            (assertion_id, concept_id, draft.assertion_type, draft.object_label[:200],
             draft.scene_label[:80], draft.identity_key, now, now),
        )
        return assertion_id

    def _upsert_unit(self, conn: sqlite3.Connection, assertion_id: str,
                     scope_key: str, unit, *, concept_id: str) -> str:
        unit_id = "unit-" + hashlib.sha256(
            f"{assertion_id}|{scope_key}|{unit.grouping_key}".encode("utf-8")
        ).hexdigest()[:24]
        now = utc_now()
        conn.execute(
            "INSERT INTO profile_support_units(unit_id,assertion_id,scope_key,grouping_key,"
            "concept_id,event_ids_json,fact_ids_json,frame_ids_json,primary_event_id,"
            "primary_fact_id,primary_frame_id,primary_sha256,first_observed,last_observed,"
            "bucket_start,dedupe_reason,content_hash,created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(assertion_id,scope_key,grouping_key) DO UPDATE SET "
            "event_ids_json=excluded.event_ids_json,fact_ids_json=excluded.fact_ids_json,"
            "frame_ids_json=excluded.frame_ids_json,primary_frame_id=excluded.primary_frame_id,"
            "primary_sha256=excluded.primary_sha256,last_observed=excluded.last_observed,"
            "dedupe_reason=excluded.dedupe_reason,content_hash=excluded.content_hash",
            (unit_id, assertion_id, scope_key, unit.grouping_key, concept_id,
             _json(unit.event_ids), _json(unit.fact_ids), _json(unit.frame_ids),
             unit.primary.event_id, unit.primary.fact_id, unit.primary.primary_frame_id,
             unit.primary.primary_sha256, unit.first_observed, unit.last_observed,
             unit.bucket_start, unit.dedupe_reason[:300], unit.content_hash, now),
        )
        return unit_id

    def _version_fingerprint(self, draft: AssertionDraft, unit_keys: list[str]) -> str:
        return _sha({
            "type": draft.assertion_type,
            "text": draft.text,
            "maturity": draft.maturity,
            "level": draft.support_level,
            "stage": draft.intent_stage,
            "support_count": draft.support_count,
            "distinct": draft.distinct_action_types,
            "units": sorted(unit_keys),
            "alternatives": draft.alternatives,
            "counter": [item.public() for item in draft.counter_evidence],
            "steps": [
                [step.step_no, step.action, step.object_label, step.observed_time,
                 step.stage_after, step.fact_id]
                for step in draft.steps
            ],
            "rules": self.profile.rules_version,
            "prompt": {
                "feature": self.profile.feature_prompt_version,
                "intent": self.profile.intent_prompt_version,
                "verify": self.profile.verify_prompt_version,
            },
        })

    def _active_override(self, conn: sqlite3.Connection, assertion_id: str,
                         action: str | None = None) -> sqlite3.Row | None:
        sql = "SELECT * FROM profile_overrides WHERE assertion_id=? AND status='active'"
        args: list[Any] = [assertion_id]
        if action:
            sql += " AND action=?"
            args.append(action)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT 1"
        return conn.execute(sql, args).fetchone()

    def _insert_evidence(self, conn: sqlite3.Connection, version_id: str,
                         unit, unit_id: str) -> None:
        now = utc_now()
        for member in unit.members:
            fact_id = member.fact_id
            link_id = "link-" + hashlib.sha256(
                f"{version_id}|fact|{fact_id}".encode("utf-8")
            ).hexdigest()[:24]
            conn.execute(
                "INSERT OR IGNORE INTO profile_evidence_links(link_id,version_id,unit_id,role,"
                "evidence_type,run_id,event_id,fact_id,frame_id,sha256,observed_time,content_hash,"
                "locator_json,reason,created_at) VALUES (?,?,?,'support','fact',?,?,?,?,?,?,?,?,?,?)",
                (link_id, version_id, unit_id, member.run_id, member.event_id, fact_id,
                 member.primary_frame_id, member.primary_sha256, member.observed_time,
                 member.fact_hash, _json({
                     "grouping_key": unit.grouping_key,
                     "dedupe_reason": unit.dedupe_reason,
                     "frame_ids": member.frame_ids,
                     "bucket_start": unit.bucket_start,
                     "event_ids": unit.event_ids,
                 }), "支持单元 " + unit_id, now),
            )
            if member.primary_frame_id and member.primary_sha256:
                frame_link_id = "link-" + hashlib.sha256(
                    f"{version_id}|frame|{member.primary_frame_id}|{member.primary_sha256}".encode("utf-8")
                ).hexdigest()[:24]
                conn.execute(
                    "INSERT OR IGNORE INTO profile_evidence_links(link_id,version_id,unit_id,role,"
                    "evidence_type,run_id,event_id,fact_id,frame_id,sha256,observed_time,content_hash,"
                    "locator_json,reason,created_at) VALUES (?,?,?,'support','frame',?,?,?,?,?,?,?,?,?,?)",
                    (frame_link_id, version_id, unit_id, member.run_id, member.event_id, fact_id,
                     member.primary_frame_id, member.primary_sha256, member.observed_time,
                     _sha({"frame": member.primary_frame_id, "sha": member.primary_sha256}),
                     _json({"grouping_key": unit.grouping_key}), "支持单元关键截图", now),
                )

    def _insert_counter_links(self, conn: sqlite3.Connection, version_id: str,
                              draft: AssertionDraft) -> None:
        now = utc_now()
        for counter in draft.counter_evidence:
            link_id = "link-" + hashlib.sha256(
                f"{version_id}|counter|{counter.event_id}|{counter.fact_id}".encode("utf-8")
            ).hexdigest()[:24]
            conn.execute(
                "INSERT OR IGNORE INTO profile_evidence_links(link_id,version_id,role,evidence_type,"
                "event_id,fact_id,frame_id,sha256,observed_time,content_hash,locator_json,reason,"
                "created_at) VALUES (?,?,'counter','fact',?,?,?,?,?,?,?,?,?)",
                (link_id, version_id, counter.event_id, counter.fact_id, counter.frame_id,
                 counter.sha256, counter.observed_time,
                 _sha({"counter": counter.event_id, "text": counter.text}),
                 _json({"counter_text": counter.text}), counter.reason, now),
            )

    def _insert_steps(self, conn: sqlite3.Connection, version_id: str,
                      draft: AssertionDraft) -> None:
        now = utc_now()
        for step in draft.steps:
            step_id = "step-" + hashlib.sha256(
                f"{version_id}|{step.step_no}|{step.fact_id}".encode("utf-8")
            ).hexdigest()[:24]
            conn.execute(
                "INSERT OR IGNORE INTO intent_steps(step_id,version_id,step_no,action,"
                "object_label,observed_time,stage_before,stage_after,fact_id,frame_ids_json,"
                "basis,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (step_id, version_id, step.step_no, step.action, step.object_label[:200],
                 step.observed_time, step.stage_before, step.stage_after, step.fact_id,
                 _json(step.frame_ids), step.basis[:300], now),
            )

    def commit_analysis(
        self,
        *,
        drafts: list[AssertionDraft],
        scope: AnalysisScope,
        snapshot: SourceSnapshot,
        coverage: dict[str, Any] | None = None,
        model_identity: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """在一个短事务里提交本次范围的全部结论版本。

        对已移除条目：不复活，只生成待复核候选。对本次不再出现的旧结论：
        标 ``needs_update``，不删除历史。提交后更新水位。
        """
        now = utc_now()
        coverage = coverage or {}
        model_identity = model_identity or {}
        summary = {
            "drafts": len(drafts), "new_versions": 0, "unchanged": 0,
            "supported": 0, "candidates": 0, "needs_review": 0, "removed_pending": 0,
            "stale": 0, "scope_key": scope.scope_key,
        }
        seen_assertions: set[str] = set()
        with self._write() as conn:
            for draft in drafts:
                concept_type = draft.assertion_type if draft.assertion_type in {
                    "interest", "preference", "pattern", "intent"
                } else "other"
                concept_id = self.ensure_concept(
                    conn, concept_key=draft.concept_key, concept_type=concept_type,
                    name=draft.concept_name, aliases=[draft.object_label, draft.scene_label],
                    scene=draft.scene_label, rules_version=self.profile.rules_version,
                )
                assertion_id = self.ensure_assertion(conn, draft, concept_id)
                seen_assertions.add(assertion_id)
                unit_rows = []
                for unit in draft.units:
                    unit_rows.append((unit, self._upsert_unit(
                        conn, assertion_id, scope.scope_key, unit, concept_id=concept_id
                    )))
                fingerprint = self._version_fingerprint(draft, [unit.grouping_key for unit in draft.units])
                current = conn.execute(
                    "SELECT v.* FROM profile_assertion_scope_state s "
                    "JOIN profile_assertion_versions v ON v.version_id=s.current_version_id "
                    "WHERE s.assertion_id=? AND s.scope_key=?",
                    (assertion_id, scope.scope_key),
                ).fetchone()
                removal = self._active_override(conn, assertion_id, "remove")
                confirm = self._active_override(conn, assertion_id, "confirm")
                negate = self._active_override(conn, assertion_id, "negate")
                modify = self._active_override(conn, assertion_id, "modify")
                assertion_row = conn.execute(
                    "SELECT * FROM profile_assertions WHERE assertion_id=?", (assertion_id,)
                ).fetchone()
                removed = bool(removal) or (assertion_row and assertion_row["status"] == "removed")
                if current is not None and current["content_fingerprint"] == fingerprint \
                        and current["validity"] == "current" and not removed:
                    summary["unchanged"] += 1
                    conn.execute(
                        "UPDATE profile_assertion_scope_state SET status='current', updated_at=? "
                        "WHERE assertion_id=? AND scope_key=?",
                        (now, assertion_id, scope.scope_key),
                    )
                    continue
                if modify and not removed and current is not None \
                        and current["content_fingerprint"] != fingerprint:
                    # 用户修改优先：新行为不静默覆盖用户文本，只标冲突待复核。
                    conn.execute(
                        "UPDATE profile_assertion_versions SET review_state='needs_review', "
                        "review_reason='新行为与用户修改冲突，保留用户修改并待复核' "
                        "WHERE version_id=? AND validity='current'", (current["version_id"],),
                    )
                    conn.execute(
                        "UPDATE profile_assertion_scope_state SET status='current', updated_at=? "
                        "WHERE assertion_id=? AND scope_key=?",
                        (now, assertion_id, scope.scope_key),
                    )
                    summary["needs_review"] += 1
                    continue

                if removed:
                    # 已移除：只生成待复核候选，不改变 removed 状态。
                    draft = self._removed_candidate_copy(draft)
                    summary["removed_pending"] += 1
                    summary["needs_review"] += 1
                version_no = int(conn.execute(
                    "SELECT COALESCE(MAX(version_no),0)+1 FROM profile_assertion_versions "
                    "WHERE assertion_id=? AND scope_key=?",
                    (assertion_id, scope.scope_key),
                ).fetchone()[0])
                version_id = new_id("pver")
                source_binding = scope.source_binding(
                    snapshot, rules_version=self.profile.rules_version,
                    prompt_version=self.profile.feature_prompt_version,
                )
                verified = bool((draft.coverage.get("verification") or {}).get("verified"))
                user_state = (
                    "confirmed" if confirm else "negated" if negate else "unconfirmed"
                )
                if negate:
                    draft.review_state = "needs_review"
                    draft.review_reason = "用户明确否定该推断"
                conn.execute(
                    "INSERT INTO profile_assertion_versions(version_id,assertion_id,scope_key,"
                    "version_no,text,maturity,support_level,intent_stage,user_state,validity,"
                    "review_state,review_reason,scope_json,source_snapshot_json,support_count,"
                    "distinct_action_types,grouping_rule,rules_version,prompt_version,"
                    "model_identity_json,alternatives_json,counter_evidence_json,coverage_json,"
                    "verification_json,content_fingerprint,generated_at,supersedes_version_id) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        version_id, assertion_id, scope.scope_key, version_no,
                        draft.text, draft.maturity, draft.support_level, draft.intent_stage,
                        user_state, "current", draft.review_state, draft.review_reason,
                        _json(scope.public()), _json(source_binding), draft.support_count,
                        draft.distinct_action_types, draft.grouping_rule,
                        self.profile.rules_version, self.profile.feature_prompt_version,
                        _json(model_identity),
                        _json(draft.alternatives),
                        _json([item.public() for item in draft.counter_evidence]),
                        _json(draft.coverage),
                        _json(draft.coverage.get("verification") or {}),
                        fingerprint, now,
                        current["version_id"] if current else None,
                    ),
                )
                if current is not None:
                    conn.execute(
                        "UPDATE profile_assertion_versions SET validity='superseded' "
                        "WHERE version_id=? AND validity='current'", (current["version_id"],),
                    )
                    summary["new_versions"] += 1
                else:
                    summary["new_versions"] += 1
                for unit, unit_id in unit_rows:
                    self._insert_evidence(conn, version_id, unit, unit_id)
                self._insert_counter_links(conn, version_id, draft)
                self._insert_steps(conn, version_id, draft)
                scope_status = "removed" if removed else "current"
                conn.execute(
                    "INSERT INTO profile_assertion_scope_state(assertion_id,scope_key,"
                    "current_version_id,status,updated_at) VALUES (?,?,?,?,?) "
                    "ON CONFLICT(assertion_id,scope_key) DO UPDATE SET "
                    "current_version_id=excluded.current_version_id,status=excluded.status,"
                    "updated_at=excluded.updated_at",
                    (assertion_id, scope.scope_key, version_id, scope_status, now),
                )
                if not removed:
                    conn.execute(
                        "UPDATE profile_assertions SET status=?, updated_at=? WHERE assertion_id=?",
                        ("active", now, assertion_id),
                    )
                if draft.maturity == "supported" and not removed:
                    summary["supported"] += 1
                else:
                    summary["candidates"] += 1

            # 本次范围没有再次生成的旧结论：标待更新，保留历史。
            rows = conn.execute(
                "SELECT s.assertion_id, s.current_version_id, a.status "
                "FROM profile_assertion_scope_state s JOIN profile_assertions a "
                "ON a.assertion_id=s.assertion_id "
                "WHERE s.scope_key=? AND s.status IN ('current','needs_update')",
                (scope.scope_key,),
            ).fetchall()
            for row in rows:
                if row["assertion_id"] in seen_assertions:
                    continue
                conn.execute(
                    "UPDATE profile_assertion_scope_state SET status='needs_update', updated_at=? "
                    "WHERE assertion_id=? AND scope_key=?",
                    (now, row["assertion_id"], scope.scope_key),
                )
                conn.execute(
                    "UPDATE profile_assertion_versions SET review_state='needs_update', "
                    "review_reason=COALESCE(NULLIF(review_reason,''),'本次重算未再生成该结论') "
                    "WHERE version_id=? AND validity='current'", (row["current_version_id"],),
                )
                if row["status"] == "active":
                    conn.execute(
                        "UPDATE profile_assertions SET status='needs_update', updated_at=? "
                        "WHERE assertion_id=?", (now, row["assertion_id"]),
                    )
                summary["stale"] += 1

            supported = conn.execute(
                "SELECT COUNT(*) FROM profile_assertion_scope_state s "
                "JOIN profile_assertion_versions v ON v.version_id=s.current_version_id "
                "WHERE s.scope_key=? AND s.status='current' AND v.maturity='supported' "
                "AND v.user_state<>'negated'", (scope.scope_key,),
            ).fetchone()[0]
            candidates = conn.execute(
                "SELECT COUNT(*) FROM profile_assertion_scope_state s "
                "JOIN profile_assertion_versions v ON v.version_id=s.current_version_id "
                "WHERE s.scope_key=? AND s.status='current' AND v.maturity='candidate' "
                "AND v.user_state<>'negated'", (scope.scope_key,),
            ).fetchone()[0]
            summary["supported"] = int(supported)
            summary["candidates"] = int(candidates)
            watermark = {
                "run_id": snapshot.run_id,
                "state_version": snapshot.state_version,
                "observed_seq": snapshot.observed_seq,
                "stable_seq": snapshot.stable_seq,
                "data_start": snapshot.data_start,
                "data_end": snapshot.data_end,
                "rules_version": self.profile.rules_version,
                "prompt_version": self.profile.feature_prompt_version,
                "coverage": coverage,
                "supported": int(supported),
                "candidates": int(candidates),
                "needs_review": int(conn.execute(
                    "SELECT COUNT(*) FROM profile_assertion_scope_state s "
                    "JOIN profile_assertion_versions v ON v.version_id=s.current_version_id "
                    "WHERE s.scope_key=? AND v.review_state='needs_review'",
                    (scope.scope_key,),
                ).fetchone()[0]),
                "needs_update": int(conn.execute(
                    "SELECT COUNT(*) FROM profile_assertion_scope_state s "
                    "WHERE s.scope_key=? AND s.status='needs_update'", (scope.scope_key,),
                ).fetchone()[0]),
            }
            conn.execute(
                "INSERT INTO profile_watermarks(scope_key,source_run_id,source_state_version,"
                "observed_seq,stable_seq,data_start,data_end,rules_version,prompt_version,"
                "model_identity_json,assertions_supported,assertions_candidate,coverage_json,"
                "last_success_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(scope_key) DO UPDATE SET source_run_id=excluded.source_run_id,"
                "source_state_version=excluded.source_state_version,observed_seq=excluded.observed_seq,"
                "stable_seq=excluded.stable_seq,data_start=excluded.data_start,data_end=excluded.data_end,"
                "rules_version=excluded.rules_version,prompt_version=excluded.prompt_version,"
                "model_identity_json=excluded.model_identity_json,"
                "assertions_supported=excluded.assertions_supported,"
                "assertions_candidate=excluded.assertions_candidate,coverage_json=excluded.coverage_json,"
                "last_success_at=excluded.last_success_at",
                (scope.scope_key, snapshot.run_id, snapshot.state_version, snapshot.observed_seq,
                 snapshot.stable_seq, snapshot.data_start, snapshot.data_end,
                 self.profile.rules_version, self.profile.feature_prompt_version,
                 _json(model_identity), int(supported), int(candidates), _json(coverage), now),
            )
            conn.execute(
                "INSERT INTO profile_scope_state(scope_key,scope_json,current_snapshot_json,"
                "watermark_json,status,updated_at) VALUES (?,?,?,?, 'done', ?) "
                "ON CONFLICT(scope_key) DO UPDATE SET scope_json=excluded.scope_json,"
                "current_snapshot_json=excluded.current_snapshot_json,"
                "watermark_json=excluded.watermark_json,status='done',updated_at=excluded.updated_at",
                (scope.scope_key, _json(scope.public()),
                 _json(scope.source_binding(snapshot, rules_version=self.profile.rules_version,
                                            prompt_version=self.profile.feature_prompt_version)),
                 _json(watermark), now),
            )
            conn.execute(
                "INSERT INTO profile_events(event_id,kind,scope_key,details_json,created_at) "
                "VALUES (?,?,?,?,?)",
                (new_id("pevent"), "analysis_commit", scope.scope_key, _json(summary), now),
            )
        return summary

    def _removed_candidate_copy(self, draft: AssertionDraft) -> AssertionDraft:
        draft.text = (
            draft.text.rstrip("。") +
            "。该条目已被用户移除；本次新证据只生成待复核候选，需用户确认后才恢复。"
        )
        draft.maturity = "candidate"
        draft.support_level = "limited"
        draft.review_state = "needs_review"
        draft.review_reason = "用户已移除该条目，新证据仅生成待复核候选"
        return draft

    # ------------------------------------------------------------------ 查询
    def scope_rows(self, scope_key: str) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT a.assertion_id,a.assertion_type,a.object_label,a.scene_label,"
                "a.status AS assertion_status,a.removed_reason,a.created_at AS assertion_created_at,"
                "c.concept_id,c.canonical_name,c.concept_type,c.aliases_json,"
                "s.scope_key,s.status AS scope_status,s.updated_at AS scope_updated_at,"
                "v.version_id,v.version_no,v.text,v.maturity,v.support_level,v.intent_stage,"
                "v.user_state,v.validity,v.review_state,v.review_reason,v.scope_json,"
                "v.source_snapshot_json,v.support_count,v.distinct_action_types,v.grouping_rule,"
                "v.rules_version,v.prompt_version,v.model_identity_json,v.alternatives_json,"
                "v.counter_evidence_json,v.coverage_json,v.verification_json,"
                "v.content_fingerprint,v.generated_at,v.supersedes_version_id,"
                "(SELECT COUNT(*) FROM profile_evidence_links l WHERE l.version_id=v.version_id "
                " AND l.role='support' AND l.evidence_type='fact') AS fact_link_count,"
                "(SELECT COUNT(*) FROM profile_evidence_links l WHERE l.version_id=v.version_id "
                " AND l.role='counter') AS counter_count,"
                "(SELECT COUNT(*) FROM profile_assertion_versions pv WHERE pv.assertion_id=a.assertion_id "
                " AND pv.scope_key=s.scope_key) AS version_count "
                "FROM profile_assertion_scope_state s "
                "JOIN profile_assertions a ON a.assertion_id=s.assertion_id "
                "JOIN profile_concepts c ON c.concept_id=a.concept_id "
                "JOIN profile_assertion_versions v ON v.version_id=s.current_version_id "
                "WHERE s.scope_key=? "
                "ORDER BY CASE a.assertion_type WHEN 'intent' THEN 0 WHEN 'interest' THEN 1 "
                "WHEN 'pattern' THEN 2 ELSE 3 END, v.support_count DESC, v.generated_at DESC",
                (scope_key,),
            ).fetchall()
            out = []
            for row in rows:
                item = dict(row)
                item["aliases"] = _loads(item.pop("aliases_json", "[]"), [])
                item["alternatives"] = _loads(item.pop("alternatives_json", "[]"), [])
                item["counter_evidence"] = _loads(item.pop("counter_evidence_json", "[]"), [])
                item["coverage"] = _loads(item.pop("coverage_json", "{}"), {})
                item["verification"] = _loads(item.pop("verification_json", "{}"), {})
                item["scope"] = _loads(item.pop("scope_json", "{}"), {})
                item["source_binding"] = _loads(item.pop("source_snapshot_json", "{}"), {})
                item["model_identity"] = _loads(item.pop("model_identity_json", "{}"), {})
                out.append(item)
            return out
        finally:
            conn.close()

    def version(self, version_id: str) -> dict[str, Any] | None:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT v.*,a.assertion_id,a.assertion_type,a.object_label,a.scene_label,"
                "a.status AS assertion_status,a.removed_reason,a.concept_id,"
                "c.canonical_name,c.concept_type,c.aliases_json,"
                "s.status AS scope_status "
                "FROM profile_assertion_versions v "
                "JOIN profile_assertions a ON a.assertion_id=v.assertion_id "
                "JOIN profile_concepts c ON c.concept_id=a.concept_id "
                "LEFT JOIN profile_assertion_scope_state s ON s.assertion_id=v.assertion_id "
                " AND s.scope_key=v.scope_key "
                "WHERE v.version_id=?", (version_id,),
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["aliases"] = _loads(data.pop("aliases_json", "[]"), [])
            data["scope"] = _loads(data.pop("scope_json", "{}"), {})
            data["source_binding"] = _loads(data.pop("source_snapshot_json", "{}"), {})
            data["alternatives"] = _loads(data.pop("alternatives_json", "[]"), [])
            data["counter_evidence"] = _loads(data.pop("counter_evidence_json", "[]"), [])
            data["coverage"] = _loads(data.pop("coverage_json", "{}"), {})
            data["verification"] = _loads(data.pop("verification_json", "{}"), {})
            data["model_identity"] = _loads(data.pop("model_identity_json", "{}"), {})
            data["evidence"] = [
                dict(item) for item in conn.execute(
                    "SELECT * FROM profile_evidence_links WHERE version_id=? "
                    "ORDER BY role, observed_time, link_id", (version_id,)
                )
            ]
            for item in data["evidence"]:
                item["locator"] = _loads(item.pop("locator_json", "{}"), {})
            data["steps"] = [
                {**dict(item), "frame_ids": _loads(item["frame_ids_json"], [])}
                for item in conn.execute(
                    "SELECT * FROM intent_steps WHERE version_id=? ORDER BY step_no",
                    (version_id,),
                )
            ]
            data["versions"] = [
                dict(item) for item in conn.execute(
                    "SELECT version_id,version_no,maturity,support_level,intent_stage,user_state,"
                    "validity,review_state,generated_at,text FROM profile_assertion_versions "
                    "WHERE assertion_id=? AND scope_key=? ORDER BY version_no DESC",
                    (data["assertion_id"], data["scope_key"]),
                )
            ]
            data["overrides"] = [
                dict(item) for item in conn.execute(
                    "SELECT * FROM profile_overrides WHERE assertion_id=? ORDER BY created_at DESC",
                    (data["assertion_id"],),
                )
            ]
            data["query_refs"] = [
                dict(item) for item in conn.execute(
                    "SELECT * FROM profile_query_refs WHERE assertion_version_id=? "
                    "ORDER BY created_at DESC LIMIT 50", (version_id,),
                )
            ]
            data["derivations"] = [
                dict(item) for item in conn.execute(
                    "SELECT * FROM profile_derivation_links WHERE parent_version_id=? OR child_version_id=?",
                    (version_id, version_id),
                )
            ]
            return data
        finally:
            conn.close()

    def current_version_id(self, assertion_id: str, scope_key: str) -> str | None:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT current_version_id FROM profile_assertion_scope_state "
                "WHERE assertion_id=? AND scope_key=?", (assertion_id, scope_key),
            ).fetchone()
            return str(row[0]) if row else None
        finally:
            conn.close()

    def latest_version(self, assertion_id: str) -> dict[str, Any] | None:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM profile_assertion_versions WHERE assertion_id=? "
                "ORDER BY generated_at DESC, version_no DESC LIMIT 1", (assertion_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def scope_state(self, scope_key: str) -> dict[str, Any] | None:
        conn = self._conn()
        try:
            row = conn.execute("SELECT * FROM profile_scope_state WHERE scope_key=?", (scope_key,)).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["scope"] = _loads(data.pop("scope_json", "{}"), {})
            data["snapshot"] = _loads(data.pop("current_snapshot_json", "{}"), {})
            data["watermark"] = _loads(data.pop("watermark_json", "{}"), {})
            return data
        finally:
            conn.close()

    def watermark(self, scope_key: str) -> dict[str, Any] | None:
        conn = self._conn()
        try:
            row = conn.execute("SELECT * FROM profile_watermarks WHERE scope_key=?", (scope_key,)).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["coverage"] = _loads(data.pop("coverage_json", "{}"), {})
            data["model_identity"] = _loads(data.pop("model_identity_json", "{}"), {})
            return data
        finally:
            conn.close()


    def scope_states(self) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT * FROM profile_scope_state ORDER BY updated_at DESC"
            ).fetchall()
            out = []
            for row in rows:
                data = dict(row)
                data["scope"] = _loads(data.pop("scope_json", "{}"), {})
                data["watermark"] = _loads(data.pop("watermark_json", "{}"), {})
                data["snapshot"] = _loads(data.pop("current_snapshot_json", "{}"), {})
                out.append(data)
            return out
        finally:
            conn.close()

    def latest_watermark(self) -> dict[str, Any] | None:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM profile_watermarks ORDER BY last_success_at DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["coverage"] = _loads(data.pop("coverage_json", "{}"), {})
            data["model_identity"] = _loads(data.pop("model_identity_json", "{}"), {})
            return data
        finally:
            conn.close()

    # ------------------------------------------------------------------ 用户修正
    def add_override(self, assertion_id: str, action: str, *, scope_key: str,
                     new_text: str = "", note: str = "", user_source: str = "web") -> dict[str, Any]:
        if action not in {"confirm", "negate", "modify", "remove", "restore"}:
            raise ProfileStoreError("不支持的用户操作", code="invalid_action")
        now = utc_now()
        with self._write() as conn:
            assertion = conn.execute(
                "SELECT * FROM profile_assertions WHERE assertion_id=?", (assertion_id,)
            ).fetchone()
            if assertion is None:
                raise ProfileStoreError("画像条目不存在", code="not_found", status=404)
            state = conn.execute(
                "SELECT * FROM profile_assertion_scope_state WHERE assertion_id=? AND scope_key=?",
                (assertion_id, scope_key),
            ).fetchone()
            if state is None:
                raise ProfileStoreError("该范围没有该画像条目的版本", code="not_found", status=404)
            current = conn.execute(
                "SELECT * FROM profile_assertion_versions WHERE version_id=?",
                (state["current_version_id"],),
            ).fetchone()
            if current is None:
                raise ProfileStoreError("画像版本不存在", code="not_found", status=404)
            override_id = new_id("ovr")
            applied_version_id = None
            if action == "remove":
                conn.execute(
                    "UPDATE profile_overrides SET status='revoked', revoked_at=? "
                    "WHERE assertion_id=? AND action='remove' AND status='active'",
                    (now, assertion_id),
                )
                conn.execute(
                    "INSERT INTO profile_overrides(override_id,assertion_id,action,new_text,"
                    "scope_json,user_source,target_version_id,status,note,created_at) "
                    "VALUES (?,?,'remove','',?,?,?,'active',?,?)",
                    (override_id, assertion_id, _json({"scope_key": scope_key}),
                     user_source, current["version_id"], note[:500], now),
                )
                conn.execute(
                    "UPDATE profile_assertions SET status='removed', removed_reason=?, updated_at=? "
                    "WHERE assertion_id=?", (note[:300] or "用户移除", now, assertion_id),
                )
                conn.execute(
                    "UPDATE profile_assertion_versions SET validity='removed' WHERE version_id=? "
                    "AND validity='current'", (current["version_id"],),
                )
                conn.execute(
                    "UPDATE profile_assertion_scope_state SET status='removed', updated_at=? "
                    "WHERE assertion_id=?", (now, assertion_id),
                )
            elif action == "restore":
                removal = conn.execute(
                    "SELECT * FROM profile_overrides WHERE assertion_id=? AND action='remove' "
                    "AND status='active' ORDER BY created_at DESC LIMIT 1", (assertion_id,),
                ).fetchone()
                conn.execute(
                    "INSERT INTO profile_overrides(override_id,assertion_id,action,new_text,"
                    "scope_json,user_source,target_version_id,status,note,created_at) "
                    "VALUES (?,?,'restore',?,?,?,?,'active',?,?)",
                    (override_id, assertion_id, new_text[:4000],
                     _json({"scope_key": scope_key}), user_source, current["version_id"],
                     note[:500], now),
                )
                if removal:
                    conn.execute(
                        "UPDATE profile_overrides SET status='revoked', revoked_at=? "
                        "WHERE override_id=?", (now, removal["override_id"]),
                    )
                conn.execute(
                    "UPDATE profile_assertions SET status='active', removed_reason='', updated_at=? "
                    "WHERE assertion_id=?", (now, assertion_id),
                )
                # 优先恢复此前“有支持”的版本；若只有待复核候选，则恢复该候选。
                restore_source = conn.execute(
                    "SELECT * FROM profile_assertion_versions WHERE assertion_id=? "
                    "AND scope_key=? AND maturity='supported' "
                    "ORDER BY version_no DESC LIMIT 1",
                    (assertion_id, scope_key),
                ).fetchone() or current
                applied_version_id = self._clone_version(
                    conn, restore_source, action="restore", user_state="confirmed",
                    new_text=None, now=now,
                )
                conn.execute(
                    "INSERT INTO profile_assertion_scope_state(assertion_id,scope_key,"
                    "current_version_id,status,updated_at) VALUES (?,?,?,'current',?) "
                    "ON CONFLICT(assertion_id,scope_key) DO UPDATE SET "
                    "current_version_id=excluded.current_version_id,status='current',"
                    "updated_at=excluded.updated_at",
                    (assertion_id, scope_key, applied_version_id, now),
                )
            elif action in {"confirm", "negate"}:
                conn.execute(
                    "INSERT INTO profile_overrides(override_id,assertion_id,action,new_text,"
                    "scope_json,user_source,target_version_id,status,note,created_at) "
                    "VALUES (?,?,?,?,?,?,?,'active',?,?)",
                    (override_id, assertion_id, action, new_text[:4000],
                     _json({"scope_key": scope_key}), user_source, current["version_id"],
                     note[:500], now),
                )
                applied_version_id = self._clone_version(
                    conn, current, action=action,
                    user_state="confirmed" if action == "confirm" else "negated",
                    new_text=None, now=now,
                )
                conn.execute(
                    "INSERT INTO profile_assertion_scope_state(assertion_id,scope_key,"
                    "current_version_id,status,updated_at) VALUES (?,?,?,'current',?) "
                    "ON CONFLICT(assertion_id,scope_key) DO UPDATE SET "
                    "current_version_id=excluded.current_version_id,status='current',"
                    "updated_at=excluded.updated_at",
                    (assertion_id, scope_key, applied_version_id, now),
                )
                if assertion["status"] == "removed":
                    conn.execute(
                        "UPDATE profile_assertions SET status='active', removed_reason='', updated_at=? "
                        "WHERE assertion_id=?", (now, assertion_id),
                    )
            elif action == "modify":
                if not new_text.strip():
                    raise ProfileStoreError("修改内容不能为空", code="empty_text")
                conn.execute(
                    "INSERT INTO profile_overrides(override_id,assertion_id,action,new_text,"
                    "scope_json,user_source,target_version_id,status,note,created_at) "
                    "VALUES (?,?,'modify',?,?,?,?,'active',?,?)",
                    (override_id, assertion_id, new_text[:4000],
                     _json({"scope_key": scope_key}), user_source, current["version_id"],
                     note[:500], now),
                )
                applied_version_id = self._clone_version(
                    conn, current, action="modify", user_state="confirmed",
                    new_text=new_text.strip(), now=now,
                )
                conn.execute(
                    "INSERT INTO profile_assertion_scope_state(assertion_id,scope_key,"
                    "current_version_id,status,updated_at) VALUES (?,?,?,'current',?) "
                    "ON CONFLICT(assertion_id,scope_key) DO UPDATE SET "
                    "current_version_id=excluded.current_version_id,status='current',"
                    "updated_at=excluded.updated_at",
                    (assertion_id, scope_key, applied_version_id, now),
                )
                conn.execute(
                    "UPDATE profile_assertions SET status='active', updated_at=? WHERE assertion_id=?",
                    (now, assertion_id),
                )
            conn.execute(
                "UPDATE profile_overrides SET applied_version_id=? WHERE override_id=?",
                (applied_version_id, override_id),
            )
            conn.execute(
                "INSERT INTO profile_events(event_id,kind,scope_key,details_json,created_at) "
                "VALUES (?,?,?,?,?)",
                (new_id("pevent"), f"override_{action}", scope_key,
                 _json({"assertion_id": assertion_id, "override_id": override_id,
                        "new_text": new_text[:500]}), now),
            )
            return {
                "override_id": override_id,
                "assertion_id": assertion_id,
                "action": action,
                "target_version_id": current["version_id"],
                "applied_version_id": applied_version_id,
                "status": "active",
            }

    def _clone_version(self, conn: sqlite3.Connection, current: sqlite3.Row, *,
                       action: str, user_state: str, new_text: str | None,
                       now: str) -> str:
        version_no = int(conn.execute(
            "SELECT COALESCE(MAX(version_no),0)+1 FROM profile_assertion_versions "
            "WHERE assertion_id=? AND scope_key=?",
            (current["assertion_id"], current["scope_key"]),
        ).fetchone()[0])
        version_id = new_id("pver")
        text = new_text if new_text is not None else current["text"]
        review_state = "none" if action in {"confirm", "modify", "restore"} else "needs_review"
        review_reason = "" if review_state == "none" else "用户明确否定该推断"
        if action == "restore":
            review_state = "none"
            review_reason = ""
        fingerprint = (
            current["content_fingerprint"]
            if action in {"confirm", "negate", "restore"}
            else _sha({"clone": version_id, "from": current["version_id"],
                       "action": action, "text": text, "user_state": user_state})
        )
        conn.execute(
            "INSERT INTO profile_assertion_versions(version_id,assertion_id,scope_key,version_no,"
            "text,maturity,support_level,intent_stage,user_state,validity,review_state,review_reason,"
            "scope_json,source_snapshot_json,support_count,distinct_action_types,grouping_rule,"
            "rules_version,prompt_version,model_identity_json,alternatives_json,"
            "counter_evidence_json,coverage_json,verification_json,content_fingerprint,"
            "generated_at,supersedes_version_id) "
            "SELECT ?,? ,?, ?,?,?,?,?,?, 'current', ?,?, scope_json,source_snapshot_json,"
            "support_count,distinct_action_types,grouping_rule,rules_version,prompt_version,"
            "model_identity_json,alternatives_json,counter_evidence_json,coverage_json,"
            "verification_json,? ,?,? FROM profile_assertion_versions WHERE version_id=?",
            (version_id, current["assertion_id"], current["scope_key"], version_no, text,
             current["maturity"], current["support_level"], current["intent_stage"], user_state,
             review_state, review_reason, fingerprint,
             now, current["version_id"], current["version_id"]),
        )
        conn.execute(
            "UPDATE profile_assertion_versions SET validity='superseded' "
            "WHERE version_id=? AND validity='current'", (current["version_id"],),
        )
        # 复制证据链与步骤，绑定新版本 ID。
        for link in conn.execute(
            "SELECT * FROM profile_evidence_links WHERE version_id=?", (current["version_id"],)
        ).fetchall():
            conn.execute(
                "INSERT OR IGNORE INTO profile_evidence_links(link_id,version_id,unit_id,role,"
                "evidence_type,run_id,event_id,fact_id,frame_id,sha256,observed_time,content_hash,"
                "memory_id,override_id,locator_json,reason,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("link-" + hashlib.sha256(
                    f"{version_id}|{link['role']}|{link['evidence_type']}|{link['event_id']}|"
                    f"{link['fact_id']}|{link['frame_id']}".encode("utf-8")
                ).hexdigest()[:24], version_id, link["unit_id"], link["role"],
                 link["evidence_type"], link["run_id"], link["event_id"], link["fact_id"],
                 link["frame_id"], link["sha256"], link["observed_time"], link["content_hash"],
                 link["memory_id"], link["override_id"], link["locator_json"], link["reason"], now),
            )
        for step in conn.execute(
            "SELECT * FROM intent_steps WHERE version_id=?", (current["version_id"],)
        ).fetchall():
            conn.execute(
                "INSERT OR IGNORE INTO intent_steps(step_id,version_id,step_no,action,"
                "object_label,observed_time,stage_before,stage_after,fact_id,frame_ids_json,"
                "basis,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                ("step-" + hashlib.sha256(
                    f"{version_id}|{step['step_no']}|{step['fact_id']}".encode("utf-8")
                ).hexdigest()[:24], version_id, step["step_no"], step["action"],
                 step["object_label"], step["observed_time"], step["stage_before"],
                 step["stage_after"], step["fact_id"], step["frame_ids_json"],
                 step["basis"], now),
            )
        return version_id

    def overrides(self, assertion_id: str | None = None) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            sql = "SELECT * FROM profile_overrides"
            args: list[Any] = []
            if assertion_id:
                sql += " WHERE assertion_id=?"
                args.append(assertion_id)
            sql += " ORDER BY created_at DESC"
            return [dict(row) for row in conn.execute(sql, args)]
        finally:
            conn.close()

    # ------------------------------------------------------------------ 记忆
    def add_memory(self, statement: str, *, effective_from: str | None = None,
                   effective_to: str | None = None, conversation_id: str | None = None,
                   message_id: str | None = None, source_kind: str = "explicit_remember") -> dict[str, Any]:
        statement = statement.strip()
        if not statement:
            raise ProfileStoreError("记忆内容不能为空", code="empty_statement")
        now = utc_now()
        effective_from = effective_from or now
        kind = "fact"
        if any(word in statement for word in ("偏好", "喜欢", "习惯")):
            kind = "preference"
        if any(word in statement for word in ("目标", "打算", "计划", "准备", "正在")):
            kind = "goal"
        memory_id = new_id("mem")
        with self._write() as conn:
            conn.execute(
                "INSERT INTO profile_memories(memory_id,statement_text,normalized_json,"
                "effective_from,effective_to,status,source_kind,conversation_id,message_id,created_at) "
                "VALUES (?,?,?,?,?,'active',?,?,?,?)",
                (memory_id, statement[:4000],
                 _json({"text": statement[:4000], "kind": kind}),
                 effective_from, effective_to, source_kind, conversation_id, message_id, now),
            )
            conn.execute(
                "INSERT INTO profile_events(event_id,kind,scope_key,details_json,created_at) "
                "VALUES (?,?,?,?,?)",
                (new_id("pevent"), "memory_add", "",
                 _json({"memory_id": memory_id, "kind": kind}), now),
            )
        return self.get_memory(memory_id) or {}

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        conn = self._conn()
        try:
            row = conn.execute("SELECT * FROM profile_memories WHERE memory_id=?", (memory_id,)).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["normalized"] = _loads(data.pop("normalized_json", "{}"), {})
            return data
        finally:
            conn.close()

    def list_memories(self, *, at_iso: str | None = None,
                      include_revoked: bool = False) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT * FROM profile_memories ORDER BY created_at DESC"
            ).fetchall()
            out = []
            at_ts = _iso_ts(at_iso) if at_iso else None
            for row in rows:
                data = dict(row)
                data["normalized"] = _loads(data.pop("normalized_json", "{}"), {})
                if not include_revoked and data["status"] != "active":
                    continue
                if at_ts is not None:
                    start = _iso_ts(data.get("effective_from"))
                    end = _iso_ts(data.get("effective_to")) if data.get("effective_to") else None
                    if start is not None and start > at_ts:
                        continue
                    if end is not None and at_ts >= end:
                        continue
                out.append(data)
            return out
        finally:
            conn.close()

    def revoke_memory(self, memory_id: str, *, note: str = "") -> dict[str, Any]:
        now = utc_now()
        with self._write() as conn:
            row = conn.execute("SELECT * FROM profile_memories WHERE memory_id=?", (memory_id,)).fetchone()
            if row is None:
                raise ProfileStoreError("记忆不存在", code="not_found", status=404)
            conn.execute(
                "UPDATE profile_memories SET status='revoked', revoked_at=? WHERE memory_id=?",
                (now, memory_id),
            )
            conn.execute(
                "INSERT INTO profile_events(event_id,kind,scope_key,details_json,created_at) "
                "VALUES (?,?,?,?,?)",
                (new_id("pevent"), "memory_revoke", "",
                 _json({"memory_id": memory_id, "note": note[:500]}), now),
            )
        return self.get_memory(memory_id) or {}

    # ------------------------------------------------------------------ 任务
    def enqueue_job(self, *, kind: str, scope: AnalysisScope, snapshot: SourceSnapshot,
                    requested_by: str = "api", priority: str = "profile") -> dict[str, Any]:
        # 相对范围按 5 分钟窗口取整，避免每次页面刷新都生成新任务；
        # 自定义范围绑定精确起止。
        window = (
            int((scope.start_ts or 0) // 300)
            if scope.preset != "custom" else scope.start
        )
        fingerprint = _sha({
            "kind": kind, "scope": scope.scope_key,
            "window": window, "end": (
                scope.end if scope.preset == "custom" else int((scope.end_ts or 0) // 300)
            ),
            "run": snapshot.run_id,
            "state_version": snapshot.state_version, "observed_seq": snapshot.observed_seq,
            "stable_seq": snapshot.stable_seq, "rules": self.profile.rules_version,
            "prompt": self.profile.feature_prompt_version,
        })
        now = utc_now()
        with self._write() as conn:
            row = conn.execute(
                "SELECT * FROM profile_analysis_jobs WHERE fingerprint=?", (fingerprint,)
            ).fetchone()
            if row is not None:
                if row["status"] in {"error", "interrupted", "canceled"}:
                    conn.execute(
                        "UPDATE profile_analysis_jobs SET status='queued', error=NULL, "
                        "progress_json='{}', created_at=?, requested_by=? WHERE job_id=?",
                        (now, requested_by, row["job_id"]),
                    )
                return self.job(str(row["job_id"])) or {}
            job_id = new_id("pjob")
            conn.execute(
                "INSERT INTO profile_analysis_jobs(job_id,kind,scope_key,scope_json,"
                "source_snapshot_json,fingerprint,status,priority,progress_json,requested_by,"
                "created_at) VALUES (?,?,?,?,?,?,'queued',?,'{}',?,?)",
                (job_id, kind, scope.scope_key, _json(scope.public()),
                 _json(scope.source_binding(snapshot, rules_version=self.profile.rules_version,
                                            prompt_version=self.profile.feature_prompt_version)),
                 fingerprint, priority, requested_by, now),
            )
            conn.execute(
                "INSERT INTO profile_scope_state(scope_key,scope_json,current_snapshot_json,"
                "watermark_json,status,last_job_id,updated_at) VALUES (?,?,?,'{}','queued',?,?) "
                "ON CONFLICT(scope_key) DO UPDATE SET status='queued',last_job_id=excluded.last_job_id,"
                "scope_json=excluded.scope_json,current_snapshot_json=excluded.current_snapshot_json,"
                "updated_at=excluded.updated_at",
                (scope.scope_key, _json(scope.public()),
                 _json(scope.source_binding(snapshot, rules_version=self.profile.rules_version,
                                            prompt_version=self.profile.feature_prompt_version)),
                 job_id, now),
            )
            conn.execute(
                "INSERT INTO profile_events(event_id,kind,scope_key,details_json,created_at) "
                "VALUES (?,?,?,?,?)",
                (new_id("pevent"), "job_enqueue", scope.scope_key,
                 _json({"job_id": job_id, "kind": kind, "requested_by": requested_by}), now),
            )
        return self.job(job_id) or {}

    def claim_next_job(self) -> dict[str, Any] | None:
        now = utc_now()
        with self._write() as conn:
            row = conn.execute(
                "SELECT * FROM profile_analysis_jobs WHERE status='queued' "
                "ORDER BY created_at, rowid LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE profile_analysis_jobs SET status='running', started_at=?, heartbeat_at=?, "
                "progress_json=? WHERE job_id=?",
                (now, now, _json({"stage": "started"}), row["job_id"]),
            )
            conn.execute(
                "UPDATE profile_scope_state SET status='running', updated_at=? WHERE scope_key=?",
                (now, row["scope_key"]),
            )
        return self.job(str(row["job_id"]))

    def job(self, job_id: str) -> dict[str, Any] | None:
        conn = self._conn()
        try:
            row = conn.execute("SELECT * FROM profile_analysis_jobs WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["scope"] = _loads(data.pop("scope_json", "{}"), {})
            data["source_binding"] = _loads(data.pop("source_snapshot_json", "{}"), {})
            data["progress"] = _loads(data.pop("progress_json", "{}"), {})
            return data
        finally:
            conn.close()

    def update_job_progress(self, job_id: str, progress: dict[str, Any]) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE profile_analysis_jobs SET progress_json=?, heartbeat_at=? WHERE job_id=?",
                (_json(progress), utc_now(), job_id),
            )

    def finish_job(self, job_id: str, *, progress: dict[str, Any] | None = None) -> None:
        now = utc_now()
        with self._write() as conn:
            conn.execute(
                "UPDATE profile_analysis_jobs SET status='done', finished_at=?, heartbeat_at=?, "
                "progress_json=? WHERE job_id=?",
                (now, now, _json(progress or {}), job_id),
            )
            conn.execute(
                "UPDATE profile_scope_state SET status='done', updated_at=? "
                "WHERE last_job_id=?", (now, job_id),
            )

    def fail_job(self, job_id: str, error: str) -> dict[str, Any]:
        now = utc_now()
        with self._write() as conn:
            row = conn.execute(
                "SELECT * FROM profile_analysis_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if row is None:
                raise ProfileStoreError("任务不存在", code="not_found", status=404)
            retries = int(row["retries"]) + 1
            if retries <= int(self.profile.job_max_retries):
                conn.execute(
                    "UPDATE profile_analysis_jobs SET status='queued', retries=?, error=?, "
                    "started_at=NULL, progress_json=? WHERE job_id=?",
                    (retries, error[:1000], _json({"stage": "retry", "retries": retries}), job_id),
                )
                status = "queued"
            else:
                conn.execute(
                    "UPDATE profile_analysis_jobs SET status='error', retries=?, error=?, "
                    "finished_at=?, progress_json=? WHERE job_id=?",
                    (retries, error[:1000], now, _json({"stage": "error"}), job_id),
                )
                conn.execute(
                    "UPDATE profile_scope_state SET status='error', updated_at=? WHERE last_job_id=?",
                    (now, job_id),
                )
                status = "error"
        return {"job_id": job_id, "status": status, "retries": retries, "error": error[:1000]}

    def recover_interrupted_jobs(self) -> int:
        now = utc_now()
        with self._write() as conn:
            rows = conn.execute(
                "SELECT job_id FROM profile_analysis_jobs WHERE status='running'"
            ).fetchall()
            for row in rows:
                conn.execute(
                    "UPDATE profile_analysis_jobs SET status='queued', retries=retries+1, "
                    "started_at=NULL, heartbeat_at=NULL, error=COALESCE(error,'进程重启，任务重新排队'), "
                    "progress_json='{}' WHERE job_id=?", (row["job_id"],),
                )
        return len(rows)

    def jobs(self, *, limit: int = 20) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT * FROM profile_analysis_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for row in rows:
                data = dict(row)
                data["scope"] = _loads(data.pop("scope_json", "{}"), {})
                data["source_binding"] = _loads(data.pop("source_snapshot_json", "{}"), {})
                data["progress"] = _loads(data.pop("progress_json", "{}"), {})
                out.append(data)
            return out
        finally:
            conn.close()

    def queue_summary(self) -> dict[str, Any]:
        conn = self._conn()
        try:
            counts = {
                str(row["status"]): int(row["n"]) for row in conn.execute(
                    "SELECT status, COUNT(*) AS n FROM profile_analysis_jobs GROUP BY status"
                )
            }
            current = conn.execute(
                "SELECT job_id,kind,scope_key,progress_json,started_at FROM profile_analysis_jobs "
                "WHERE status='running' ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            return {
                "status_counts": counts,
                "running": dict(current) if current else None,
                "pending": int(counts.get("queued", 0)),
            }
        finally:
            conn.close()

    # ------------------------------------------------------------------ 核验缓存
    def verification_key(self, *, sha256: str, fact_hash: str, conclusion_hash: str,
                         model: str, prompt_version: str) -> str:
        return "vc-" + _sha({
            "sha": sha256, "fact": fact_hash, "conclusion": conclusion_hash,
            "model": model, "prompt": prompt_version, "rules": self.profile.rules_version,
        })[:40]

    def get_verification(self, key: str) -> dict[str, Any] | None:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM profile_verification_cache WHERE cache_key=?", (key,)
            ).fetchone()
            if row is None:
                return None
            if row["verdict"] == "error" or "核验输出无法解析" in row["result_json"]:
                return None
            conn.execute(
                "UPDATE profile_verification_cache SET last_used_at=? WHERE cache_key=?",
                (utc_now(), key),
            )
            conn.commit()
            data = dict(row)
            data["result"] = _loads(data.pop("result_json", "{}"), {})
            return data
        finally:
            conn.close()

    def put_verification(self, *, key: str, verdict: str, result: dict[str, Any],
                         sha256: str, fact_hash: str, conclusion_hash: str,
                         model: str, model_digest: str = "", prompt_version: str = "",
                         run_id: str = "", event_id: str = "", fact_id: str = "",
                         frame_id: str = "") -> None:
        if verdict == "error" or result.get("reason") == "核验输出无法解析":
            return
        now = utc_now()
        with self._write() as conn:
            conn.execute(
                "INSERT INTO profile_verification_cache(cache_key,run_id,event_id,fact_id,"
                "frame_id,sha256,fact_hash,conclusion_hash,model,model_digest,prompt_version,"
                "rules_version,verdict,result_json,created_at,last_used_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(cache_key) DO UPDATE SET verdict=excluded.verdict,"
                "result_json=excluded.result_json,last_used_at=excluded.last_used_at",
                (key, run_id, event_id, fact_id, frame_id, sha256, fact_hash,
                 conclusion_hash, model, model_digest, prompt_version,
                 self.profile.rules_version, verdict, _json(result), now, now),
            )

    def verification_stats(self) -> dict[str, Any]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT verdict, COUNT(*) AS n FROM profile_verification_cache GROUP BY verdict"
            ).fetchall()
            return {str(row["verdict"]): int(row["n"]) for row in rows}
        finally:
            conn.close()

    # ------------------------------------------------------------------ 回答引用
    def add_query_refs(self, *, request_id: str, message_id: str | None,
                       citations: list[dict[str, Any]], answer_version: str,
                       snapshot: dict[str, Any] | None = None) -> int:
        now = utc_now()
        inserted = 0
        with self._write() as conn:
            for citation in citations:
                if citation.get("type") != "profile":
                    continue
                version_id = str(citation.get("id") or citation.get("assertion_version_id") or "")
                if not version_id:
                    continue
                ref_id = "ref-" + hashlib.sha256(
                    f"{request_id}|{version_id}".encode("utf-8")
                ).hexdigest()[:24]
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO profile_query_refs(ref_id,request_id,message_id,"
                    "assertion_version_id,answer_version,snapshot_json,created_at) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (ref_id, request_id, message_id, version_id, answer_version,
                     _json(snapshot or {}), now),
                )
                inserted += int(cursor.rowcount or 0)
        return inserted

    def query_refs(self, assertion_version_id: str) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            return [
                {**dict(row), "snapshot": _loads(row["snapshot_json"], {})}
                for row in conn.execute(
                    "SELECT * FROM profile_query_refs WHERE assertion_version_id=? "
                    "ORDER BY created_at DESC", (assertion_version_id,),
                )
            ]
        finally:
            conn.close()

    # ------------------------------------------------------------------ 失效
    def invalidate_version(self, version_id: str, reason: str) -> bool:
        now = utc_now()
        with self._write() as conn:
            row = conn.execute(
                "SELECT * FROM profile_assertion_versions WHERE version_id=?", (version_id,)
            ).fetchone()
            if row is None or row["validity"] != "current":
                return False
            conn.execute(
                "UPDATE profile_assertion_versions SET validity='stale', review_state='needs_update', "
                "review_reason=? WHERE version_id=?", (reason[:500], version_id),
            )
            conn.execute(
                "UPDATE profile_assertion_scope_state SET status='needs_update', updated_at=? "
                "WHERE assertion_id=? AND scope_key=?", (now, row["assertion_id"], row["scope_key"]),
            )
            other_current = conn.execute(
                "SELECT COUNT(*) FROM profile_assertion_scope_state "
                "WHERE assertion_id=? AND status='current'",
                (row["assertion_id"],),
            ).fetchone()[0]
            conn.execute(
                "UPDATE profile_assertions SET status=?, updated_at=? WHERE assertion_id=?",
                ("active" if other_current else "needs_update", now, row["assertion_id"]),
            )
            conn.execute(
                "INSERT INTO profile_events(event_id,kind,scope_key,details_json,created_at) "
                "VALUES (?,?,?,?,?)",
                (new_id("pevent"), "version_invalidated", row["scope_key"],
                 _json({"version_id": version_id, "reason": reason}), now),
            )
        return True

    def current_versions(self) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT v.version_id,v.assertion_id,v.scope_key,v.text,v.rules_version,"
                "v.source_snapshot_json,v.validity "
                "FROM profile_assertion_versions v WHERE v.validity='current'"
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def evidence_links(self, version_id: str) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            return [dict(row) for row in conn.execute(
                "SELECT * FROM profile_evidence_links WHERE version_id=? ORDER BY role, observed_time",
                (version_id,),
            )]
        finally:
            conn.close()


    def steps_for_versions(self, version_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        if not version_ids:
            return {}
        conn = self._conn()
        try:
            marks = ",".join("?" for _ in version_ids)
            out: dict[str, list[dict[str, Any]]] = {vid: [] for vid in version_ids}
            for row in conn.execute(
                f"SELECT * FROM intent_steps WHERE version_id IN ({marks}) ORDER BY step_no",
                version_ids,
            ):
                item = dict(row)
                item["frame_ids"] = _loads(item.pop("frame_ids_json", "[]"), [])
                out.setdefault(str(item["version_id"]), []).append(item)
            return out
        finally:
            conn.close()

    def evidence_for_versions(self, version_ids: list[str], *, limit: int = 3) -> dict[str, list[dict[str, Any]]]:
        if not version_ids:
            return {}
        conn = self._conn()
        try:
            marks = ",".join("?" for _ in version_ids)
            out: dict[str, list[dict[str, Any]]] = {vid: [] for vid in version_ids}
            for row in conn.execute(
                f"SELECT * FROM profile_evidence_links WHERE version_id IN ({marks}) "
                "AND role='support' AND evidence_type='frame' "
                "ORDER BY observed_time, link_id",
                version_ids,
            ):
                item = dict(row)
                if len(out.setdefault(str(item["version_id"]), [])) >= limit:
                    continue
                out[str(item["version_id"])].append(item)
            return out
        finally:
            conn.close()

    # ------------------------------------------------------------------ 派生
    def add_derivation(self, parent_version_id: str, child_version_id: str,
                       leaf_evidence_ids: list[str], *, relation: str = "supports") -> str:
        if parent_version_id == child_version_id:
            raise ProfileStoreError("推导不能指向自身", code="cycle")
        with self._write() as conn:
            # 防循环：child 的后代不能再指向 parent。
            seen: set[str] = set()
            stack = [child_version_id]
            while stack:
                current = stack.pop()
                if current == parent_version_id:
                    raise ProfileStoreError("推导链存在循环", code="cycle")
                if current in seen:
                    continue
                seen.add(current)
                for row in conn.execute(
                    "SELECT child_version_id FROM profile_derivation_links WHERE parent_version_id=?",
                    (current,),
                ):
                    stack.append(str(row["child_version_id"]))
            derivation_id = "der-" + hashlib.sha256(
                f"{parent_version_id}|{child_version_id}".encode("utf-8")
            ).hexdigest()[:24]
            conn.execute(
                "INSERT OR IGNORE INTO profile_derivation_links(derivation_id,parent_version_id,"
                "child_version_id,relation,leaf_evidence_ids_json,created_at) "
                "VALUES (?,?,?,?,?,?)",
                (derivation_id, parent_version_id, child_version_id, relation,
                 _json(sorted(set(leaf_evidence_ids))), utc_now()),
            )
        return derivation_id

    def stats(self) -> dict[str, Any]:
        conn = self._conn()
        try:
            tables = [
                "profile_concepts", "profile_assertions", "profile_assertion_versions",
                "profile_support_units", "profile_evidence_links", "profile_memories",
                "profile_overrides", "profile_analysis_jobs", "profile_verification_cache",
                "profile_query_refs", "profile_event_features",
            ]
            counts = {}
            for table in tables:
                counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            counts["supported"] = int(conn.execute(
                "SELECT COUNT(*) FROM profile_assertion_versions WHERE validity='current' "
                "AND maturity='supported' AND user_state<>'negated'"
            ).fetchone()[0])
            counts["candidates"] = int(conn.execute(
                "SELECT COUNT(*) FROM profile_assertion_versions WHERE validity='current' "
                "AND maturity='candidate' AND user_state<>'negated'"
            ).fetchone()[0])
            counts["needs_review"] = int(conn.execute(
                "SELECT COUNT(*) FROM profile_assertion_versions WHERE validity='current' "
                "AND review_state='needs_review'"
            ).fetchone()[0])
            counts["needs_update"] = int(conn.execute(
                "SELECT COUNT(*) FROM profile_assertions WHERE status='needs_update'"
            ).fetchone()[0])
            return counts
        finally:
            conn.close()

    # ------------------------------------------------------------------ 事件缓存
    def get_event_feature(self, run_id: str, event_id: str) -> dict[str, Any] | None:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM profile_event_features WHERE run_id=? AND event_id=?",
                (run_id, event_id),
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["features"] = _loads(data.pop("features_json", "{}"), {})
            return data
        finally:
            conn.close()

    def put_event_feature(self, run_id: str, event_id: str, content_hash: str,
                          features: dict[str, Any], *, extractor: str = "rule",
                          model: str = "", prompt_version: str = "") -> None:
        with self._write() as conn:
            conn.execute(
                "INSERT INTO profile_event_features(run_id,event_id,content_hash,features_json,"
                "extractor,model,prompt_version,rules_version,created_at) VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id,event_id) DO UPDATE SET content_hash=excluded.content_hash,"
                "features_json=excluded.features_json,extractor=excluded.extractor,"
                "model=excluded.model,prompt_version=excluded.prompt_version,"
                "rules_version=excluded.rules_version,created_at=excluded.created_at",
                (run_id, event_id, content_hash, _json(features), extractor,
                 model, prompt_version, self.profile.rules_version, utc_now()),
            )


def _iso_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


__all__ = ["ProfileStore", "ProfileStoreError"]
