"""从同一事件的连续帧追溯内容入口。"""
import re
from datetime import datetime

_MARKERS = {
    "search": ("搜索结果", "搜索结果页"),
    "recommendation": ("推荐流", "推荐页", "推荐信息流"),
    "subscription": ("关注流", "关注页", "订阅列表"),
    "shared": ("聊天页面", "聊天界面", "私聊界面", "群聊界面"),
}


def trace_entry(data, members, index, title, scope):
    """回看最多四帧；中间缺帧、标题消失或超出时间范围时停止。"""
    title = title.strip(" 《》“”")
    if not 4 <= len(title) <= 80:
        return None
    if title in {"文章详情", "视频详情", "商品详情", "聊天页面", "搜索结果", "详情页面", "内容页面"}:
        return None
    current_id = members[index]
    current = data.evidence_text.get(current_id, {})
    if title not in current.get("ocr", "") or not re.search("详情|正文|全屏", current.get("description", "")):
        return None
    latest = data.frames[current_id]
    for i in range(index - 1, max(-1, index - 5), -1):
        fid = members[i]
        meta = data.frames[fid]
        if meta["seq"] + 1 != data.frames[members[i + 1]]["seq"]:
            break
        try:
            end = datetime.fromisoformat(latest["capture_utc"])
            start = datetime.fromisoformat(meta["capture_utc"])
        except (KeyError, TypeError, ValueError):
            break
        if not 0 < (end - start).total_seconds() <= 60 or not scope.contains_ts(start.timestamp()):
            break
        evidence = data.evidence_text.get(fid, {})
        ocr = evidence.get("ocr", "")
        desc = evidence.get("description", "")
        if title not in ocr:
            break
        sources = [kind for kind, words in _MARKERS.items()
                   if any(word in desc or word in ocr.splitlines() for word in words)]
        if sources:
            if len(sources) == 1 and meta.get("sha256") and meta["sha256"] != latest.get("sha256"):
                return {"source": sources[0], "frame_id": fid, "title": title}
            break
        if not re.search("详情|正文|全屏", desc):
            break
    return None
