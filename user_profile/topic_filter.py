"""Filter interface artifacts before they enter preference evidence."""
import re
import unicodedata

_CONTROLS = frozenset("""
abc def ghi jkl mno pqrs tuv wxyz gallery back next right left kind home search ok cancel done close
share enter return space shift delete send menu skip allow deny settings yes no app
同意 不同意 确认 取消 返回 跳过 下一步 关闭 分享 确定 搜索 输入 打开 查看 详情 首页 未知 加载中
""".split())
_TEMPLATE = re.compile(
    r"^(?:这是一张|这是一个截图|当前页面|当前界面|截图显示|画面显示|屏幕显示)"
    r"|(?:页面|界面|详情页|列表页|首页|主界面|应用详情页)[。！.! ]*$"
)
_TASK_PREFIX = re.compile(r"^(?:搜索|查询|查找|查看|了解|对比|比较|研究|学习|浏览|整理|寻找)\s*[：:「『“]?")


def clean_topic(value):
    if not isinstance(value, str):
        return ""
    text = " ".join(unicodedata.normalize("NFKC", value).split()).strip(" \"'「」『』“”。，:：")
    compact = re.sub(r"[\s._\-]+", "", text.casefold())
    if (not 2 <= len(text) <= 40 or not compact or re.fullmatch(r"[\d]+", compact)
            or text.casefold() in _CONTROLS or compact in _CONTROLS or _TEMPLATE.search(text)
            or "�" in text or any(unicodedata.category(c).startswith("C") for c in text)):
        return ""
    if re.fullmatch(r"[A-Za-z]+", text):
        if len(text) < 3 or (not re.search(r"[aeiouy]", text, re.I) and len(text) >= 4):
            return ""
        if re.search(r"(.)\1{2,}|[bcdfghjklmnpqrstvwxz]{5}", text, re.I):
            return ""
    return text if any(c.isalpha() for c in text) else ""


def contains_topic_noise(text):
    if not isinstance(text, str):
        return True
    words = re.findall(r"[A-Za-z]+", text)
    quoted = re.findall(r'[「『“"]([^」』”"]+)[」』”"]', text)
    return (any(word.casefold() in _CONTROLS for word in words)
            or any(not clean_topic(fragment) for fragment in quoted)
            or bool(re.search(r"这是一张|当前页面|当前界面|截图显示|详情页|搜索界面|结果页面", text)))


def clean_topics(values, *, limit=8):
    if isinstance(values, str):
        values = (values,)
    if not isinstance(values, (list, tuple)):
        return []
    return list(dict.fromkeys(topic for item in values if (topic := clean_topic(item))))[:limit]


def session_topic(value):
    if not isinstance(value, str) or _TEMPLATE.search(value):
        return ""
    match = _TASK_PREFIX.match(value.strip())
    if match is None:
        return ""
    text = value.strip()[match.end():]
    text = re.split(r"[。；！？\n]", text, maxsplit=1)[0]
    text = re.sub(r"(?:的)?(?:相关内容|相关信息|相关记录|主要参数)$", "", text).strip()
    return clean_topic(text)
