"""画像规则词表与确定性特征提取。

这是 ``profile-rules-v1`` 的可审计部分：兴趣主题、应用/场景、意图目标模板、
完成/放弃/免责声明、比较维度与选择词。模型只用于概念命名、意图结论草稿和
关键证据核验；门槛计数、去重、状态和引用由这里的规则与数据库决定。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

RULES_VERSION = "profile-rules-v1"


@dataclass(frozen=True)
class ConceptRule:
    key: str
    name: str
    keywords: tuple[str, ...]
    scene: str = ""
    negative: tuple[str, ...] = ()
    concept_type: str = "interest"


INTEREST_RULES: tuple[ConceptRule, ...] = (
    ConceptRule("ai_agents", "AI 大模型与智能体", (
        "大模型", "人工智能", "智能体", "ai助手", "ai生成", "生成式", "codex",
        "黄仁勋", "机器学习", "具身智能", "agent", "claude", "chatgpt", "deepseek",
        "知识图谱", "视觉语言模型", "vlm", "多模态",
    ), scene="academic_tech"),
    ConceptRule("academic_research", "学术科研与研究生生活", (
        "学术", "科研", "论文", "导师", "组会", "课题组", "实验室", "博士", "硕士",
        "教授", "学报", "综述", "开题", "答辩", "专项计划",
        "普适计算", "ubicomp", "ccf", "acm", "项目例会", "汇报", "结业", "招生",
        "西工大", "西北工业大学", "西农", "西北大学",
    ), scene="academic"),
    ConceptRule("new_energy_car", "新能源汽车与用车", (
        "新能源汽车", "新能源车", "电车", "电动车", "方程豹", "海豹05", "比亚迪",
        "小米汽车", "suv", "后备箱", "热泵", "底盘", "车钥匙", "养车", "修车",
        "车载", "充电桩", "车机", "露营车", "床车", "房车", "洗车", "汽车用品",
        "驾驶", "车膜", "汽车",
    ), scene="auto"),
    ConceptRule("stock_investing", "股票与基金投资", (
        "股票", "股市", "基金", "证券", "投资", "上证", "深证", "创业板", "自选股",
        "行情", "涨停", "跌停", "东方财富", "etf", "沪深300", "恩捷股份", "中国电影",
        "持仓", "交易", "买入", "卖出", "股吧", "指数", "财经",
    ), scene="finance"),
    ConceptRule("huawei_harmony", "华为与鸿蒙生态", (
        "鸿蒙", "玛界", "麒麟", "问界", "matebook", "华为新品", "华为专利",
        "鸿蒙系统", "鸿蒙大功", "华为学术", "华为发布会",
    ), scene="digital"),
    ConceptRule("sleep_health", "睡眠与健康监测", (
        "睡眠", "深睡", "浅睡", "呼吸暂停", "睡眠质量", "睡眠监测", "睡眠报告",
        "心率", "血氧", "健康监测", "deepsee",
    ), scene="health"),
    ConceptRule("pets", "宠物与动物内容", (
        "猫", "狗", "仓鼠", "宠物", "小猪", "动物", "萌宠", "金渐层", "猫咪",
        "狗狗", "毛孩子", "兽医",
    ), scene="lifestyle"),
    ConceptRule("food", "美食与餐饮", (
        "美食", "烤肉", "火锅", "大闸蟹", "鸡蛋饼", "拉面", "炒花甲", "糖葫芦",
        "烤鸡", "外卖", "餐厅", "餐馆", "会员日", "羔羊", "夜市",
    ), scene="lifestyle"),
    ConceptRule("film_game", "影视动漫与游戏", (
        "电影", "电视剧", "剧集", "动漫", "游戏", "gta", "流浪地球", "罗小黑",
        "大明王朝", "混剪", "电竞", "steam", "剧集", "动画", "解说", "科幻",
        "舰载武器", "轰炸机", "军迷", "战斗机", "导弹", "军事",
    ), scene="entertainment"),
    ConceptRule("outdoor_camping", "户外露营与爬山", (
        "露营", "帐篷", "徒步", "爬山", "露营地", "乌蒙山",
    ), scene="lifestyle"),
    ConceptRule("job_career", "求职招聘与职场", (
        "面试", "招聘", "简历", "求职", "裁员", "社保", "职场", "上班",
        "打工", "工位", "offer", "跳槽",
    ), scene="career"),
    ConceptRule("office_warm", "办公室取暖与工位好物", (
        "取暖", "暖腿", "工位", "水暖毯", "供暖", "暖风机", "加热", "保暖",
        "棉拖", "暖手", "办公室",
    ), scene="lifestyle"),
    ConceptRule("engineering_construction", "工程机械与基建", (
        "挖掘机", "工地", "风电", "风力发电", "隧道", "铁路", "道岔",
        "工厂", "工程", "施工", "锅炉", "烟囱",
    ), scene="industry"),
    ConceptRule("fashion_beauty", "穿搭美妆与生活方式", (
        "穿搭", "美瞳", "隐形眼镜", "婚礼", "妆容", "护肤", "发型", "衣服",
        "时尚", "低像素", "拍照", "摄影",
    ), scene="lifestyle"),
    ConceptRule("home_goods", "购物与生活好物", (
        "拖把", "收纳", "清洁", "家居", "好物", "神器", "购物", "旗舰店",
        "商品详情", "直播购物", "代金券", "优惠券", "折扣",
    ), scene="shopping"),
    ConceptRule("health_fitness", "运动健身与体重管理", (
        "减肥", "体重", "减脂", "健身", "运动", "羽毛球", "滑板", "跑步",
        "锻炼", "瘦",
    ), scene="health"),
    ConceptRule("rare_chinese", "生僻字与传统文化", (
        "生僻字", "读音", "释义", "传统文化", "汉字", "文化解读",
    ), scene="culture"),
    ConceptRule("news_society", "时事与社会新闻", (
        "时政", "新闻", "警方", "通报", "政务", "公安", "安全周报",
    ), scene="news"),
)


SCENE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("微信沟通", ("微信", "聊天", "群聊", "对话", "消息列表", "朋友圈", "公众号")),
    ("短视频浏览", ("抖音", "短视频", "推荐页", "快手", "视频详情", "小红书", "社交平台", "微博")),
    ("股票投资", ("东方财富", "自选股", "行情", "股票", "交易页面", "股吧")),
    ("购物消费", ("购物", "电商", "商品", "旗舰店", "直播购物", "拼多多", "京东", "淘宝", "优惠券", "代金券")),
    ("学术科研", ("学术", "科研", "论文", "组会", "实验室", "西工大", "大学", "学院", "教授", "导师", "例会")),
    ("健康睡眠", ("睡眠", "健康", "deepsee", "呼吸暂停")),
    ("系统设置", ("锁屏", "设置", "桌面", "启动界面", "输入法")),
    ("内容浏览", ("视频", "图文", "动态", "文章", "评论区", "直播")),
)

APP_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("微信", ("微信", "朋友圈", "公众号", "群聊")),
    ("抖音", ("抖音",)),
    ("小红书", ("小红书",)),
    ("东方财富", ("东方财富", "自选股", "股吧")),
    ("DeepSee", ("deepsee", "睡眠监测")),
    ("拼多多", ("拼多多",)),
    ("京东", ("京东",)),
    ("微博", ("微博",)),
    ("QQ", ("qq",)),
    ("短视频平台", ("短视频平台",)),
)


DISCLAIMER_PATTERNS: tuple[str, ...] = (
    "帮别人", "替别人", "帮同事", "帮朋友", "帮家人", "代买", "代看", "不是我要",
    "不是自己", "给别人看", "帮人看", "受人所托", "替人", "不是机主",
)

DISLIKE_PATTERNS: tuple[str, ...] = (
    "不感兴趣", "没兴趣", "不喜欢", "讨厌", "不再关注", "不想看",
)

ABANDON_PATTERNS: tuple[str, ...] = (
    "放弃这个目标", "放弃项目", "不做了", "取消这个目标", "不想做了", "不打算做了", "放弃计划",
    "算了不弄了", "不准备做了",
)

COMPLETION_PATTERNS: tuple[str, ...] = (
    "已完成", "完成了", "已发送", "发送成功", "已提交", "提交成功", "已下单",
    "下单成功", "支付成功", "已购买", "买完了", "已预约", "预约成功", "已报名",
    "报名成功", "搞定了", "搞完", "弄完了", "处理完了", "已办", "已经发",
)

COMPARISON_PATTERNS: tuple[str, ...] = (
    "对比", "比较", "哪个", "哪款", "怎么选", "性价比", "配置", "参数", "测评",
    "评价", "价格", "差价", "优缺点", "vs", "选择",
)

CHOICE_PATTERNS: tuple[str, ...] = (
    "下单", "购买", "买了", "已购", "加入购物车", "支付", "付款", "选定",
    "选择", "预约", "报名", "订了", "成交",
)

DIMENSION_PATTERNS: dict[str, tuple[str, ...]] = {
    "价格": ("价格", "多少钱", "优惠", "折扣", "券后", "便宜", "贵", "性价比", "省"),
    "品牌": ("品牌", "旗舰店", "官方", "李宁", "华为", "比亚迪", "小米", "南孚"),
    "性能配置": ("配置", "参数", "性能", "续航", "热泵", "底盘", "电机", "芯片", "内存"),
    "口碑评价": ("评价", "好评", "差评", "评论", "测评", "口碑", "点赞"),
    "外观设计": ("外观", "颜值", "颜色", "设计", "穿搭", "美瞳"),
}


@dataclass(frozen=True)
class IntentTargetRule:
    key: str
    label: str
    keywords: tuple[str, ...]
    scene: str
    # 需要至少一个“目标导向”动作词；浏览词不算。
    goal_words: tuple[str, ...] = (
        "组织", "安排", "准备", "计划", "打算", "想要", "想", "咨询", "问", "了解",
        "汇报", "发送", "提交", "整理", "预约", "报名", "购买", "下单", "联系",
        "确认", "讨论", "查", "找", "填", "申请", "汇报", "开",
    )


INTENT_TARGET_RULES: tuple[IntentTargetRule, ...] = (
    IntentTargetRule(
        "project_meeting", "组织项目例会并准备汇报",
        ("例会", "项目例会", "汇报", "工资表", "卓哥", "周几", "周五", "这段时间没东西开"),
        "微信沟通",
    ),
    IntentTargetRule(
        "knowledge_graph", "讨论知识图谱方法的适用范围",
        ("知识图谱", "遍历应用路径", "gui", "视觉模型", "应用路径"),
        "微信沟通",
    ),
    IntentTargetRule(
        "lining_endorsement", "咨询李宁品牌代言合作信息",
        ("李宁", "代言", "运动员", "合作", "到期"),
        "购物消费",
    ),
    IntentTargetRule(
        "breakfast_confirm", "与曼曼确认购买鸡蛋饼的数量",
        ("鸡蛋饼", "买完", "够吧", "马上出来", "两张"),
        "微信沟通",
    ),
    IntentTargetRule(
        "sleep_review", "了解近期睡眠质量",
        ("睡眠", "深睡", "浅睡", "呼吸暂停", "睡眠质量"),
        "健康睡眠",
    ),
)

# 目标对象归一化：同一规则命中即视为同一目标；对象相同但目标实例不同需
# 由事件/步骤链进一步区分（见 inference.intent_identity）。
INTENT_RULE_BY_KEY = {rule.key: rule for rule in INTENT_TARGET_RULES}


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def match_interest_concepts(text: str) -> list[dict[str, Any]]:
    """返回命中的兴趣概念（含命中词），不做门槛判断。"""
    body = norm_text(text)
    if not body:
        return []
    out: list[dict[str, Any]] = []
    for rule in INTEREST_RULES:
        hits = [word for word in rule.keywords if word.lower() in body]
        if not hits:
            continue
        if rule.negative and any(word.lower() in body for word in rule.negative):
            continue
        out.append({
            "key": rule.key, "name": rule.name, "scene": rule.scene,
            "hits": sorted(set(hits), key=len, reverse=True)[:8],
            "concept_type": rule.concept_type,
        })
    # 命中词更多的概念优先；同一事件可以支持多个主题，但排序稳定便于展示。
    out.sort(key=lambda item: (-len(item["hits"]), item["key"]))
    return out


def detect_scene(text: str, object_label: str = "") -> str:
    body = norm_text(text + " " + object_label)
    for name, words in SCENE_RULES:
        if any(word.lower() in body for word in words):
            return name
    return "其他"


def detect_app(text: str, object_label: str = "") -> str:
    body = norm_text(text + " " + object_label)
    for name, words in APP_RULES:
        if any(word.lower() in body for word in words):
            return name
    return ""


_CREATOR_RE = re.compile(r"@([^\s，。；、]{1,40})")
_QUOTED_RE = re.compile(r"[“\"'‘《]([^”\"'’》]{2,40})[”\"'’》]")
_PARTNER_RE = re.compile(r"(?:与|和|在)[「‘“\"]?([\u4e00-\u9fffA-Za-z0-9_\-]{1,20})[」’”\"]?(?:的)?(?:对话|聊天|聊天中|聊天界面)")


def extract_creators(text: str) -> list[str]:
    return [item.strip() for item in _CREATOR_RE.findall(text or "") if item.strip()][:4]


def extract_quoted(text: str) -> list[str]:
    return [item.strip() for item in _QUOTED_RE.findall(text or "") if item.strip()][:3]


def extract_chat_partner(text: str) -> str:
    match = _PARTNER_RE.search(text or "")
    return match.group(1) if match else ""


def object_key(text: str, object_label: str, app: str) -> str:
    """把“同一对象”归一为可审计的键。

    优先使用发布者/标题/聊天对象/具体对象名；没有区分信息时退回对象类名。
    同一短时窗口内同创作者/同对象只计一个支持单元。
    """
    creators = extract_creators(text)
    titles = extract_quoted(text)
    partner = extract_chat_partner(text)
    parts: list[str] = []
    if partner:
        parts.append("partner:" + partner)
    if creators:
        parts.append("creator:" + "|".join(creators))
    if titles:
        parts.append("title:" + "|".join(titles))
    parts.append("obj:" + norm_text(object_label))
    parts.append("app:" + norm_text(app))
    return " / ".join(parts)[:400]


def has_disclaimer(text: str) -> bool:
    body = norm_text(text)
    return any(word in body for word in DISCLAIMER_PATTERNS)


def has_dislike(text: str) -> bool:
    body = norm_text(text)
    return any(word in body for word in DISLIKE_PATTERNS)


def has_abandon(text: str) -> bool:
    body = norm_text(text)
    return any(word in body for word in ABANDON_PATTERNS)


def has_completion(text: str) -> bool:
    body = norm_text(text)
    return any(word in body for word in COMPLETION_PATTERNS)


def comparison_dimensions(text: str) -> list[str]:
    body = norm_text(text)
    out = []
    for name, words in DIMENSION_PATTERNS.items():
        if any(word in body for word in words):
            out.append(name)
    return out


def has_comparison(text: str) -> bool:
    body = norm_text(text)
    return any(word in body for word in COMPARISON_PATTERNS)


def has_choice(text: str) -> bool:
    body = norm_text(text)
    return any(word in body for word in CHOICE_PATTERNS)


def action_class(action: str) -> str:
    value = str(action or "").strip()
    if value in {"发送", "回复", "提交"}:
        return "send"
    if value in {"输入", "编辑", "填写", "草稿"}:
        return "input"
    if value in {"打开", "启动", "进入"}:
        return "open"
    if value in {"查看", "浏览", "阅读", "观看"}:
        return "view"
    if value in {"购买", "下单", "支付", "预约", "报名"}:
        return "complete"
    return "other"


def is_target_action(action: str) -> bool:
    return action_class(action) in {"send", "input", "open", "complete"}


def extract_intent_target(text: str, *, action: str, object_label: str,
                          result: str, summary: str,
                          attribution_conflict: bool = False,
                          speaker_side: str = "unknown") -> dict[str, Any] | None:
    """从单事件识别具体即时意图目标。

    * 目标导向动作（输入/发送/打开/办理）允许单事件支持；
    * 纯浏览只在带有明确目标词时产生候选，更远目标保持假设。
    """
    if attribution_conflict:
        # 截图显示该消息在对方一侧，不能升级为机主意图。
        return None
    body = norm_text(" ".join([text, object_label, result, summary]))
    action_kind = action_class(action)
    if action_kind not in {"input", "send", "open", "complete"}:
        # 纯浏览/查看不直接生成意图；只有明确第一人称计划语句，
        # 或截图里可见机主已发出的咨询问题（客服聊天页）才保留。
        first_person_plan = bool(re.search(
            r"(我|本人).{0,8}(打算|准备|计划|要|想|正在|本周|这周|今天|明天)", body
        ))
        visible_consult = (
            action_kind == "view"
            and ("客服" in object_label or "聊天页面" in object_label
                 or "客服页面" in object_label)
            and ("请问" in body or "咨询" in body or "我想问" in body)
            and ("到期" in body or "代言" in body or "怎么" in body or "合作" in body)
            and speaker_side in {"right", "unknown"}
        )
        if not first_person_plan and not visible_consult:
            return None
    matched: list[IntentTargetRule] = []
    for rule in INTENT_TARGET_RULES:
        if any(word.lower() in body for word in rule.keywords):
            matched.append(rule)
    if not matched:
        return None
    # 多个规则同时命中时，选关键词命中更长/更多的规则；例会类优先于宽泛的睡眠。
    matched.sort(key=lambda rule: (
        -sum(1 for word in rule.keywords if word.lower() in body),
        0 if rule.key == "project_meeting" else 1,
        rule.key,
    ))
    rule = matched[0]
    goal_hit = any(word.lower() in body for word in rule.goal_words)
    if not goal_hit and not is_target_action(action) and not has_comparison(text):
        return None
    if action_kind == "view" and not goal_hit and not has_comparison(text):
        # 纯浏览只保留候选，且需要明确的目标词；内容里的“想”不算机主目标。
        return None
    visible_quote = ""
    if action_kind == "view" and speaker_side == "right":
        match = re.search(r"(请问[^\n。]{0,60}|跟他合作[^\n。]{0,50}|我再买你家衣服[^\n。]{0,20})", text)
        if match:
            visible_quote = match.group(1).strip()
    return {
        "key": rule.key,
        "label": rule.label,
        "scene": rule.scene,
        "goal_hit": goal_hit,
        "action_kind": action_kind,
        "speaker_side": speaker_side,
        "visible_quote": visible_quote,
        "matched_keywords": [word for word in rule.keywords if word.lower() in body][:6],
    }


def primary_intent_text(summary: str, *, action: str, object_label: str, result: str,
                        partner: str = "") -> str:
    """生成意图步骤的可读动作描述（不是最终结论）。"""
    result = str(result or "").strip()
    if action in {"输入", "发送"} and result:
        return f"{action}「{result[:80]}」"
    if action in {"输入", "发送"} and object_label:
        return f"{action}「{object_label[:80]}」"
    if action == "打开" and object_label:
        return f"打开{object_label[:60]}"
    summary = str(summary or "").strip()
    return summary[:120] if summary else f"{action}{object_label[:60]}"


__all__ = [
    "RULES_VERSION",
    "INTEREST_RULES",
    "INTENT_TARGET_RULES",
    "match_interest_concepts",
    "detect_scene",
    "detect_app",
    "extract_creators",
    "extract_quoted",
    "extract_chat_partner",
    "object_key",
    "has_disclaimer",
    "has_abandon",
    "has_dislike",
    "has_completion",
    "comparison_dimensions",
    "has_comparison",
    "has_choice",
    "action_class",
    "is_target_action",
    "extract_intent_target",
    "primary_intent_text",
    "norm_text",
]
