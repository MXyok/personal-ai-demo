"""在 VLM 容易混淆的页面上核对可见的标题、导航项、编辑区和气泡。"""
from functools import lru_cache
import re

from PIL import Image
from src.ocr_engine import OCREngine


@lru_cache(maxsize=6)
def screen_evidence(ocr, image):
    if not ocr.is_file():
        return {}
    md = ocr.read_text(encoding="utf-8")
    lines = [s.strip() for s in OCREngine.extract_complete_text(md).splitlines() if s.strip()]
    head = " ".join(lines[:22])
    tail = " ".join(lines[-12:])
    text = "\n".join(lines)
    # 助手欢迎语和输入工具同时可见才认作空对话；键盘候选行在工具栏下方。
    assistant_tools = {"深度思考", "智能搜索", "联网搜索"}
    if any(x in lines for x in assistant_tools):
        greeting = next((i for i,s in enumerate(lines) if re.search(r"我能帮|有什么可以帮|有什么.*帮助",s)),None)
        if greeting is not None:
            toolbar = next(i for i,s in enumerate(lines) if s in assistant_tools)
            content = [s for s in lines[greeting+1:toolbar] if re.search(r'[\w\u4e00-\u9fff]',s)
                       and not re.search(r'发消息|按住说话|输入消息',s)]
            return {"app":"助手","view":"conversation","empty_chat":True,"draft":"".join(content)}
    if "通讯录" in tail and "发现" in tail and "微信" in tail:
        if re.search(r'微信\s*[（(]?\s*\d+[）)]?',head):
            return {"app":"微信","view":"conversation_list"}
        if "朋友圈" in head and "扫一扫" in text:
            return {"app":"微信","view":"section"}
    if {"首页","社区","自选","行情","交易"} <= set(lines):
        market_entry = "买入" in text and "卖出" in text and "撤单" in text
        return {"app":"证券","view":"market_entry" if market_entry else "market_view",
                "market_page":"交易入口" if market_entry else "自选行情"}
    if ("股吧" in text or "分时" in text) and re.search(r'(?<!\d)\d{6}(?!\d)',head):
        blocks = list(re.finditer(r'\[x=(\d+),y=(\d+),(\d+)×(\d+)\] \| score=([\d.]+) (.+)',md))
        instrument = ""
        for b in blocks:
            label=b[6].strip()
            if int(b[2])<450 and re.fullmatch(r'[\u4e00-\u9fff]{2,12}',label) and label not in ("东方","财富","交易"):
                instrument=label
                break
        forum = "股吧" in lines[:26] and ("分享" in text or "评论" in text)
        return {"app":"证券","view":"market_view","market_page":"股吧讨论" if forum else "个股行情",
                "instrument":instrument}
    return {}


@lru_cache(maxsize=4)
def photo_preview(path):
    with Image.open(path) as picture:
        im=picture.convert("L").resize((32,48))
    bands=[im.crop((0,a,32,b)) for a,b in ((1,11),(36,44))]
    return all(sum(band.histogram()[:24])/(band.width*band.height)>.85 for band in bands)


@lru_cache(maxsize=4)
def outgoing_bubbles(ocr, image):
    if not ocr.is_file():
        return ()
    md=ocr.read_text(encoding="utf-8")
    phrases=[]
    with Image.open(image) as pic:
        rgb=pic.convert("RGB")
    for match in re.finditer(r'\[x=(\d+),y=(\d+),(\d+)×(\d+)\] \| score=([\d.]+) (.+)',md):
        x,y,w,h=map(int,match.groups()[:4])
        phrase=match[6].strip()
        if (float(match[5]) < .83 or len(phrase)<2 or phrase in {"发送","转账"}
                or x+w < rgb.width*.60 or y<rgb.height*.12 or y>rgb.height*.87):
            continue
        r,g,b=rgb.getpixel((min(rgb.width-1,max(0,x-3)),min(rgb.height-1,y+h//2)))
        if g>170 and g-r>34 and g-b>48:
            phrases.append(phrase)
    return tuple(phrases)


def confirm_sent(previous, current):
    if not previous.ocr.is_file() or not current.ocr.is_file():
        return ""
    before=outgoing_bubbles(previous.ocr,previous.image)
    old_text=OCREngine.extract_complete_text(previous.ocr.read_text(encoding="utf-8"))
    return next((text for text in outgoing_bubbles(current.ocr,current.image)
                 if text in old_text and text not in before), "")
