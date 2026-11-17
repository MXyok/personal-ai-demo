"""中文预分词、FTS5 查询构造和精确实体抽取。

SQLite 内置 unicode61 分词器把连续中文当成一个 token，不能直接用于中文检索。
本模块在写入与查询两端使用同一套确定性分词：

* 连续 CJK 片段生成重叠二元组（bigram），长度 2–10 的片段额外保留整词；
* ASCII/数字按字母数字串切分，保留 ``@昵称``、型号（含数字）、URL 片段；
* 索引文本以空格连接 token，交给 FTS5 ``unicode61``。

同一个 :func:`tokenize_document` 用于写索引，:func:`tokenize_query` 用于查询，
版本号 ``TOKENIZER_VERSION`` 参与索引身份，修改时必须重建索引。
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

TOKENIZER_VERSION = "zh-bigram-v1"

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_ASCII_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.+#@/-]*|\d+(?:[.\-:]\d+)*")
_HANDLE_RE = re.compile(r"@[A-Za-z0-9_\u4e00-\u9fff.\-]{1,40}")
_QUOTED_RE = re.compile(r"[“\"「『《]([^”\"」』》]{1,80})[”\"」』》]")
_MODEL_RE = re.compile(
    r"(?:[A-Za-z][A-Za-z0-9]*(?:[ \-][A-Za-z0-9][A-Za-z0-9]*)*[ \-]?\d{2,}[A-Za-z0-9\-]*)"
    r"|(?:[A-Za-z]{2,}[ \-]\d{1,4}[A-Za-z]?)"
)
_NUMBER_RE = re.compile(r"\b\d{4,}\b")

#: 只剔除问句脚手架，不剔除动作/宾语（动作另有结构化过滤）。
_QUESTION_STOPWORDS = {
    "最近", "近期", "刚才", "刚刚", "今天", "今日", "昨天", "前天", "现在", "目前",
    "一次", "一下", "什么", "什么时候", "啥时候", "哪些", "哪个", "哪次", "哪里",
    "怎么", "怎么样", "如何", "为什么", "有没有", "是否", "请问", "帮我", "帮忙",
    "找一下", "找找", "看看", "查一下", "查查", "告诉我", "我想", "我要", "知道",
    "那个", "这个", "那篇", "这篇", "那些", "这些", "后来", "然后", "还有",
    "我们", "你们", "他们", "我的", "你的", "他的", "她的", "它的", "关于",
    "吗", "呢", "吧", "啊", "呀", "了", "的", "地", "得", "是", "在", "有",
    "和", "与", "跟", "或", "以及", "比较", "大概", "具体",
    # 动作词由结构化 action 过滤处理；从内容词项中剔除，避免“查看”命中所有单元。
    "查看", "浏览", "看过", "看了", "看到", "看见", "浏览了", "打开", "输入", "编辑", "发送", "发出", "回复",
    "关注", "哪些", "哪种", "几个", "几条", "几次", "相关",
    "完成", "提交", "支付", "购买", "接收", "收到", "点赞", "收藏", "分享",
    "找", "查找", "翻", "聊", "聊聊", "看",
    # 泛化连接词/量词，不承载检索内容。
    "里", "中", "上", "下", "关于", "有关", "记录", "内容", "一下", "次", "个",
    "条", "篇", "段", "都", "也", "还", "又", "再", "把", "被", "给", "对",
}


def normalize(text: str) -> str:
    """NFKC 归一化 + 小写 + 连续空白压缩。"""
    if not text:
        return ""
    value = unicodedata.normalize("NFKC", str(text)).lower()
    value = value.replace("\u3000", " ")
    return re.sub(r"\s+", " ", value).strip()


def _cjk_terms(run: str) -> list[str]:
    terms: list[str] = []
    size = len(run)
    if size == 1:
        return [run]
    for index in range(size - 1):
        terms.append(run[index:index + 2])
    if 2 <= size <= 10:
        terms.append(run)
    return terms


def tokenize_document(text: str) -> list[str]:
    """把文本展开成供 FTS5 索引的空格分隔 token。"""
    value = normalize(text)
    if not value:
        return []
    terms: list[str] = []
    for match in _CJK_RE.finditer(value):
        terms.extend(_cjk_terms(match.group(0)))
    for match in _ASCII_RE.finditer(value):
        token = match.group(0).strip("._-/")
        if len(token) >= 2 or token.isdigit():
            terms.append(token)
    # 去重但保持首次出现顺序，避免重复 bigram 膨胀 BM25。
    seen: set[str] = set()
    ordered: list[str] = []
    for term in terms:
        if term not in seen:
            seen.add(term)
            ordered.append(term)
    return ordered


def tokenize_query(question: str) -> list[str]:
    """查询词：只剔除问句脚手架，保留产品名、型号、人名和动作词。"""
    value = normalize(question)
    terms: list[str] = []
    for match in _CJK_RE.finditer(value):
        run = match.group(0)
        # 去掉以脚手架词开头/结尾的片段，避免“最近一次看”里的“一看”噪声。
        for word in sorted(_QUESTION_STOPWORDS, key=len, reverse=True):
            if len(run) >= len(word):
                run = run.replace(word, " ")
        for piece in run.split():
            if not piece:
                continue
            if len(piece) == 1:
                terms.append(piece)
            else:
                # 查询侧只用 bigram：不把跨词边界的整段（如“京东看直播”）当成一个
                # 必须连续出现的短语，避免漏掉“京东…直播间”这类记录。
                terms.extend(piece[index:index + 2] for index in range(len(piece) - 1))
    for match in _ASCII_RE.finditer(value):
        token = match.group(0).strip("._-/")
        if token in _QUESTION_STOPWORDS:
            continue
        if len(token) >= 2 or token.isdigit():
            terms.append(token)
    seen: set[str] = set()
    ordered: list[str] = []
    for term in terms:
        if term and term not in seen:
            seen.add(term)
            ordered.append(term)
    return ordered


def fts_match_expr(terms: Iterable[str]) -> str:
    """把 token 列表拼成 FTS5 MATCH 表达式（OR，带引号转义）。"""
    quoted: list[str] = []
    for term in terms:
        clean = str(term).replace('"', '""').strip()
        if not clean:
            continue
        quoted.append(f'"{clean}"')
    return " OR ".join(quoted)


def overlap_ratio(query_terms: Iterable[str], document_terms: Iterable[str]) -> float:
    q = {term for term in query_terms if term}
    if not q:
        return 0.0
    d = set(document_terms)
    return len(q & d) / len(q)


def extract_entities(text: str) -> list[dict[str, str]]:
    """抽取用于精确实体/标题/型号命中的短语。

    返回 ``[{"kind": "...", "value": "...", "norm": "..."}]``，与问句中的引号内容、
    @昵称、型号、长数字对应。调用方只把它作为额外召回通道，不据此生成 SQL。
    """
    value = normalize(text)
    result: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, raw: str) -> None:
        raw = str(raw).strip()
        norm = normalize(raw)
        if len(norm) < 2:
            return
        key = (kind, norm)
        if key in seen:
            return
        seen.add(key)
        result.append({"kind": kind, "value": raw, "norm": norm})

    for match in _QUOTED_RE.finditer(str(text)):
        add("quoted", match.group(1))
    for match in _HANDLE_RE.finditer(str(text)):
        add("handle", match.group(0))
    for match in _MODEL_RE.finditer(str(text)):
        add("model", match.group(0))
    for match in _NUMBER_RE.finditer(value):
        add("number", match.group(0))
    return result


def entity_terms_for_document(values: Iterable[str]) -> list[tuple[str, str, str]]:
    """把文档中的实体字段展开成 ``(kind, norm, raw)``，供精确索引。"""
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw in values:
        if not raw:
            continue
        text = str(raw).strip()
        norm = normalize(text)
        if len(norm) < 2:
            continue
        for kind, candidate in _entity_candidates(text):
            cnorm = normalize(candidate)
            if len(cnorm) < 2:
                continue
            key = (kind, cnorm)
            if key in seen:
                continue
            seen.add(key)
            out.append((kind, cnorm, candidate))
    return out


def _entity_candidates(text: str) -> list[tuple[str, str]]:
    values: list[tuple[str, str]] = [("object", text)]
    for match in _HANDLE_RE.finditer(text):
        values.append(("handle", match.group(0)))
    for match in _MODEL_RE.finditer(text):
        values.append(("model", match.group(0)))
    for match in _QUOTED_RE.finditer(text):
        values.append(("quoted", match.group(1)))
    # 去掉常见界面后缀，便于“微信”命中“微信聊天界面”。
    stripped = re.sub(r"(聊天界面|聊天列表|视频详情页|详情页|应用|页面|界面|列表)$", "", text).strip()
    if stripped and stripped != text and len(stripped) >= 2:
        values.append(("object", stripped))
    return values


__all__ = [
    "TOKENIZER_VERSION",
    "normalize",
    "tokenize_document",
    "tokenize_query",
    "fts_match_expr",
    "overlap_ratio",
    "extract_entities",
    "entity_terms_for_document",
]
