"""单张截图语义理解：复用归档描述、LLM 结构化或 VLM 直读。"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from episodic_memory.api import (LLMClient, SchemaError, VisionClient, load_prompt,
                                 prompt_version)
from episodic_memory.config import EpisodicConfig
from episodic_memory.ingestion import (STATUS_COMPLETED, STATUS_FAILED,
                                       STATUS_PENDING, STATUS_PROCESSING)
from episodic_memory.storage import Repository
from episodic_memory.util import normalize_entity, truncate

LOGGER = logging.getLogger("episodic.understanding")

_COMPLETE_TEXT_RE = re.compile(
    r"##\s*Complete OCR Text\s*\n+(.*?)\n+##\s*Text Blocks", re.S
)

UNDERSTANDING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["app", "activity", "entities", "topics", "content_summary",
                 "visible_text", "visual_description", "confidence"],
    "properties": {
        "app": {
            "type": "object", "nullable": True,
            "required": ["name", "page"],
            "properties": {"name": {"type": "string"}, "page": {"type": "string"}},
        },
        "activity": {
            "type": "object",
            "required": ["type", "description"],
            "properties": {"type": {"type": "string"},
                           "description": {"type": "string"}},
        },
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "type"],
                "properties": {"name": {"type": "string"},
                               "type": {"type": "string"}},
            },
        },
        "topics": {"type": "array", "items": {"type": "string"}},
        "content_summary": {"type": "string"},
        "visible_text": {"type": "string"},
        "visual_description": {"type": "string"},
        "confidence": {"type": "number"},
    },
}

_APPS: dict[str, tuple[str, ...]] = {
    "WeChat": ("微信", "朋友圈", "公众号", "微信群"),
    "QQ": ("QQ", "QQ空间"),
    "Douyin": ("抖音", "短视频", "直播间"),
    "Xiaohongshu": ("小红书",),
    "Taobao": ("淘宝",),
    "JD": ("京东",),
    "Pinduoduo": ("拼多多",),
    "Alipay": ("支付宝",),
    "Meituan": ("美团", "大众点评"),
    "Bilibili": ("哔哩哔哩", "B站", "bilibili"),
    "Weibo": ("微博",),
    "Zhihu": ("知乎",),
    "DingTalk": ("钉钉",),
    "Feishu": ("飞书",),
    "Amap": ("高德地图", "高德"),
    "Browser": ("浏览器", "Chrome", "Edge", "Safari", "网页"),
    "NetEaseMusic": ("网易云音乐", "网易云"),
    "Mail": ("邮件", "邮箱", "Outlook"),
    "Camera": ("相机", "拍照"),
    "Gallery": ("相册", "图库"),
    "Settings": ("设置",),
    "Calendar": ("日历",),
    "Notes": ("备忘录", "笔记"),
    "Weather": ("天气",),
    "Phone": ("拨号", "通话记录"),
}

_TOPICS: dict[str, tuple[str, ...]] = {
    "社交": ("朋友圈", "聊天", "消息", "群聊", "好友", "评论", "点赞"),
    "短视频": ("抖音", "视频", "直播", "弹幕"),
    "购物": ("购物", "商品", "下单", "订单", "价格", "优惠", "淘宝", "京东"),
    "新闻": ("新闻", "资讯", "头条", "报道"),
    "工作": ("工作", "会议", "项目", "汇报", "周报", "同事", "邮件"),
    "学习": ("学习", "课程", "论文", "考试", "作业", "教程"),
    "科技": ("AI", "大模型", "机器人", "芯片", "华为", "算法", "编程"),
    "出行": ("地图", "导航", "地铁", "公交", "打车", "机票", "酒店"),
    "金融": ("股票", "基金", "支付", "账单", "银行", "理财"),
    "健康": ("健身", "运动", "健康", "医院", "体检"),
    "游戏": ("游戏", "王者", "原神", "关卡"),
    "摄影": ("照片", "拍摄", "滤镜", "相册"),
    "美食": ("美食", "餐厅", "外卖", "菜谱"),
    "房产": ("租房", "买房", "房价", "装修", "物业"),
    "汽车": ("汽车", "车型", "试驾", "新能源"),
    "招聘": ("招聘", "简历", "面试", "岗位"),
}

_ACTIVITIES: dict[str, tuple[str, ...]] = {
    "browsing": ("浏览", "查看", "翻阅", "刷"),
    "messaging": ("聊天", "回复", "发送", "对话", "消息"),
    "searching": ("搜索", "查找", "检索"),
    "reading": ("阅读", "文章", "公众号", "新闻"),
    "watching": ("观看", "视频", "直播", "播放"),
    "paying": ("支付", "付款", "转账", "扫码"),
    "shopping": ("购买", "下单", "购物", "商品"),
    "editing": ("编辑", "输入", "填写", "写作"),
    "navigating": ("导航", "路线", "地图"),
    "capturing": ("拍照", "拍摄", "录屏"),
    "configuring": ("设置", "权限", "开关"),
    "working": ("工作", "会议", "文档", "表格"),
}

_QUOTED = re.compile(r"[“\"「《]([^”\"」》]{2,40})[”\"」》]")
_AT = re.compile(r"@([\w\u4e00-\u9fff\-]{2,30})")
_ORG = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9·\-]{2,24}?"
    r"(?:公司|大学|学院|团队|实验室|平台|集团|银行|医院|研究院|协会|中心|工作室|"
    r"科技|机器人|手机|汽车|应用|App|APP|网站|社区|项目|系统|模型)"
)
_EN = re.compile(r"\b([A-Za-z][A-Za-z0-9.+\-]{2,24})\b")
_EN_STOP = {"the", "and", "for", "with", "this", "that", "app", "ios", "android",
            "http", "https", "com", "jpg", "png", "https", "www"}


def _best_app(text: str) -> str:
    for app, keywords in _APPS.items():
        if any(keyword in text for keyword in keywords):
            return app
    return ""


def _best_activity(text: str) -> tuple[str, str]:
    for activity, keywords in _ACTIVITIES.items():
        for keyword in keywords:
            if keyword in text:
                return activity, f"{keyword}相关内容"
    return "using", "浏览当前页面"


def _topics(text: str, limit: int = 6) -> list[str]:
    found = [topic for topic, keywords in _TOPICS.items()
             if any(keyword in text for keyword in keywords)]
    return found[:limit]


def _entity_kind(name: str, *, mentioned: bool = False) -> str:
    if mentioned:
        return "person"
    if re.search(r"(公司|大学|学院|团队|实验室|集团|银行|医院|研究院|协会|中心|工作室)$", name):
        return "organization"
    if re.search(r"(平台|系统|模型|机器人|手机|汽车|App|APP|应用)$", name):
        return "product"
    return "entity"


def extract_entities(text: str, limit: int = 30) -> list[dict[str, str]]:
    """确定性实体抽取：机构、引号标题、@ 昵称、英文/型号。"""
    found: dict[tuple[str, str], dict[str, str]] = {}

    def add(name: str, kind: str) -> None:
        value = " ".join(str(name).split()).strip(" .,:;，。：；")
        if not (2 <= len(value) <= 40):
            return
        norm = normalize_entity(value)
        if not norm:
            return
        found.setdefault((norm, kind), {"name": value, "norm": norm, "kind": kind})

    for match in _AT.finditer(text):
        add(match.group(1), "person")
    for match in _ORG.finditer(text):
        add(match.group(0), _entity_kind(match.group(0)))
    for match in _QUOTED.finditer(text):
        add(match.group(1), "entity")
    for match in _EN.finditer(text):
        token = match.group(1)
        if token.lower() not in _EN_STOP and (any(c.isupper() for c in token) or any(c.isdigit() for c in token)):
            add(token, "entity")
    return list(found.values())[:limit]


class UnderstandingService:
    """为每张截图生成结构化语义记录。"""

    def __init__(self, repo: Repository, config: EpisodicConfig, *,
                 llm: LLMClient | None = None, vision: VisionClient | None = None) -> None:
        self.repo = repo
        self.config = config
        self.llm = llm
        self.vision = vision
        self.max_ocr = int(config.get("ingestion.max_ocr_chars") or 2000)
        self._vision_prompt = None
        self._structure_prompt = None

    def import_description(self, shot: dict[str, Any], description: str, ocr_text: str,
                           *, commit: bool = True) -> None:
        item = self._heuristic(shot, description, ocr_text[:self.max_ocr])
        item.update(screenshot_id=shot["screenshot_id"], source="formal_events")
        self.repo.save_understanding(item, commit=False)
        self.repo.set_status(shot["screenshot_id"], STATUS_COMPLETED, commit=commit)

    # ------------------------------------------------------------------ 主入口
    def ensure(self, screenshot_id: str, *, force: bool = False,
               allow_vision: bool = True, use_llm: bool | None = None,
               commit: bool = True) -> dict[str, Any] | None:
        shot = self.repo.get_screenshot(screenshot_id)
        if shot is None:
            return None
        existing = self.repo.get_understanding(screenshot_id)
        if existing is not None and not force:
            return existing

        description, ocr_text = self._existing_texts(shot)
        self.repo.set_status(screenshot_id, STATUS_PROCESSING, commit=commit)
        try:
            if description:
                item = self._heuristic(shot, description, ocr_text)
                if use_llm and self.llm is not None:
                    structured = self._llm_structure(shot, description, ocr_text)
                    if structured is not None:
                        item = structured
                        item["source"] = "existing+llm"
                item["screenshot_id"] = screenshot_id
            elif allow_vision and self.vision is not None:
                item = self._vision(shot, ocr_text)
                item["screenshot_id"] = screenshot_id
                item["source"] = "vision"
            else:
                self.repo.set_status(screenshot_id, STATUS_PENDING, commit=commit)
                return None
            self._save(screenshot_id, item, commit=commit)
            return self.repo.get_understanding(screenshot_id)
        except (SchemaError, Exception) as exc:  # noqa: BLE001
            LOGGER.exception("截图理解失败：%s", screenshot_id)
            self.repo.set_status(screenshot_id, STATUS_FAILED, str(exc), commit=commit)
            return None

    def build_pending(self, *, limit: int = 0, use_llm_structure: bool | None = None,
                      progress: Any | None = None) -> dict[str, int]:
        pending = self.repo.iter_screenshots(limit=limit, status=STATUS_PENDING,
                                             with_understanding=False)
        stats = {"total": len(pending), "completed": 0, "failed": 0, "skipped": 0}
        use_llm = (self.config.get("ingestion.structure_existing")
                   if use_llm_structure is None else use_llm_structure)
        for index, shot in enumerate(pending, 1):
            result = self.ensure(shot["screenshot_id"], allow_vision=True, use_llm=use_llm)
            if result is None:
                stats["failed"] += 1
            else:
                stats["completed"] += 1
            if progress and index % 50 == 0:
                progress(index, len(pending), stats)
        LOGGER.info("理解补全：%s", stats)
        return stats

    def structure_existing(self, *, limit: int = 0, since: str | None = None) -> dict[str, int]:
        """对已有描述做 LLM 结构化（写入缓存，可重复执行）。"""
        if self.llm is None:
            raise SystemExit("未配置 LLM，无法结构化存量描述")
        shots = self.repo.iter_screenshots(limit=limit, since=since, with_understanding=True)
        stats = {"total": len(shots), "updated": 0, "failed": 0}
        for shot in shots:
            description, ocr_text = self._existing_texts(shot)
            if not description:
                continue
            structured = self._llm_structure(shot, description, ocr_text)
            if structured is None:
                stats["failed"] += 1
                continue
            structured["screenshot_id"] = shot["screenshot_id"]
            structured["source"] = "existing+llm"
            self._save(shot["screenshot_id"], structured)
            stats["updated"] += 1
        return stats

    # ------------------------------------------------------------------ 归档读取
    def _existing_texts(self, shot: dict[str, Any]) -> tuple[str, str]:
        rel = Path(str(shot["rel_path"]))
        stem = str(rel.with_suffix(""))
        description = ""
        desc_path = self.config.description_root / f"{stem}.md"
        if desc_path.is_file():
            description = desc_path.read_text(encoding="utf-8").strip()
        ocr_text = ""
        ocr_path = self.config.ocr_root / f"{stem}.md"
        if ocr_path.is_file():
            markdown = ocr_path.read_text(encoding="utf-8")
            match = _COMPLETE_TEXT_RE.search(markdown)
            ocr_text = (match.group(1).strip() if match else markdown).strip()
            if ocr_text == "（未识别到文字）":
                ocr_text = ""
        return description, ocr_text[: self.max_ocr]

    # ------------------------------------------------------------------ 启发式
    def _heuristic(self, shot: dict[str, Any], description: str,
                   ocr_text: str) -> dict[str, Any]:
        haystack = f"{description}\n{ocr_text[:800]}"
        app = _best_app(haystack)
        activity, activity_desc = _best_activity(haystack)
        entities = extract_entities(haystack)
        return {
            "app_name": app,
            "page": "",
            "activity_type": activity,
            "activity_description": activity_desc,
            "topics": _topics(haystack),
            "entities": entities,
            "content_summary": truncate(description, 500),
            "visible_text": ocr_text,
            "visual_description": "",
            "confidence": 0.55,
            "model": "heuristic-archive",
            "prompt_version": "heuristic-v1",
            "source": "existing",
        }

    # ------------------------------------------------------------------ LLM
    def _llm_structure(self, shot: dict[str, Any], description: str,
                       ocr_text: str) -> dict[str, Any] | None:
        if self.llm is None:
            return None
        if self._structure_prompt is None:
            self._structure_prompt = load_prompt(self.config.prompts_dir, "structure_existing.md")
        prompt = (self._structure_prompt
                  .replace("{{CAPTURED_AT}}", str(shot["captured_at"]))
                  .replace("{{DESCRIPTION}}", description[:1200])
                  .replace("{{OCR_TEXT}}", ocr_text[:1500] or "（无 OCR 文本）"))
        system = ("你是截图语义结构化助手。只依据给定描述与 OCR 文本抽取字段，"
                  "不得编造未出现的信息；无法判断时用空字符串或空数组。只输出 JSON。")
        try:
            raw, _meta = self.llm.complete_json(system, prompt, schema=UNDERSTANDING_SCHEMA,
                                               stage="structure")
        except SchemaError as exc:
            LOGGER.warning("结构化失败 %s：%s", shot["screenshot_id"], exc)
            return None
        item = self._normalize(raw, shot)
        item["model"] = self.llm.model
        item["prompt_version"] = prompt_version(self._structure_prompt)
        return item

    # ------------------------------------------------------------------ VLM
    def _vision(self, shot: dict[str, Any], ocr_text: str) -> dict[str, Any]:
        if self.vision is None:
            raise SchemaError("未配置 Vision API")
        if self._vision_prompt is None:
            self._vision_prompt = load_prompt(self.config.prompts_dir,
                                              "screenshot_understanding.md")
        prompt = (self._vision_prompt
                  .replace("{{CAPTURED_AT}}", str(shot["captured_at"]))
                  .replace("{{OCR_TEXT}}", ocr_text[:1500] or "（无 OCR 文本）"))
        result = self.vision.analyze_image(shot["image_path"], prompt,
                                           system="你是严谨的截图语义理解助手，只输出 JSON。")
        from episodic_memory.api import extract_json, validate_json

        raw = extract_json(result["content"])
        errors = validate_json(raw, UNDERSTANDING_SCHEMA)
        if errors:
            raise SchemaError("；".join(errors[:6]))
        item = self._normalize(raw, shot)
        item["model"] = result.get("model") or ""
        item["prompt_version"] = prompt_version(self._vision_prompt)
        return item

    # ------------------------------------------------------------------ 归一化
    def _normalize(self, raw: dict[str, Any], shot: dict[str, Any]) -> dict[str, Any]:
        app = raw.get("app") or {}
        if isinstance(app, str):
            app = {"name": app, "page": ""}
        activity = raw.get("activity") or {}
        if isinstance(activity, str):
            activity = {"type": activity, "description": activity}
        entities: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for item in raw.get("entities") or []:
            if isinstance(item, str):
                name, kind = item, "entity"
            else:
                name = str(item.get("name") or "").strip()
                kind = str(item.get("type") or item.get("kind") or "entity").strip()
            norm = normalize_entity(name)
            if not norm or (norm, kind) in seen:
                continue
            seen.add((norm, kind))
            entities.append({"name": name[:60], "norm": norm, "kind": kind[:20]})
        try:
            confidence = max(0.0, min(1.0, float(raw.get("confidence") or 0.0)))
        except (TypeError, ValueError):
            confidence = 0.0
        return {
            "app_name": str((app or {}).get("name") or "")[:60],
            "page": str((app or {}).get("page") or "")[:80],
            "activity_type": str((activity or {}).get("type") or "")[:60],
            "activity_description": str((activity or {}).get("description") or "")[:300],
            "topics": [str(topic)[:40] for topic in (raw.get("topics") or []) if str(topic).strip()][:10],
            "entities": entities[:30],
            "content_summary": str(raw.get("content_summary") or "")[:800],
            "visible_text": str(raw.get("visible_text") or "")[: self.max_ocr],
            "visual_description": str(raw.get("visual_description") or "")[:500],
            "confidence": confidence,
            "model": "",
            "prompt_version": "",
            "source": "llm",
        }

    # ------------------------------------------------------------------ 保存
    def _save(self, screenshot_id: str, item: dict[str, Any], *, commit: bool = True) -> None:
        if not item.get("content_summary"):
            item["content_summary"] = item.get("activity_description") or "（无摘要）"
        self.repo.save_understanding({**item, "screenshot_id": screenshot_id}, commit=commit)
        self.repo.set_status(screenshot_id, STATUS_COMPLETED, commit=commit)


__all__ = ["UNDERSTANDING_SCHEMA", "UnderstandingService", "extract_entities"]
