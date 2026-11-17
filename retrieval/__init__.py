"""用户近期行为检索与问答 Web 的检索/会话核心包。

模块边界：

* :mod:`retrieval.source`    只读源事件库快照、事件/事实/证据投影
* :mod:`retrieval.tokenize`  中文预分词、FTS 查询与实体抽取
* :mod:`retrieval.embedding` Qwen3-Embedding 本地离线编码
* :mod:`retrieval.index`     检索库迁移、单元构建、FTS/向量增量索引
* :mod:`retrieval.query`     时间/意图解释、混合召回、最近一次、分页快照
* :mod:`retrieval.answer`    证据上下文、VLM 回答与引用解析
* :mod:`retrieval.store`     会话、请求、SSE、引用、反馈、审计持久化
* :mod:`retrieval.scheduler_client` 共享模型调度客户端
"""

__version__ = "1.0.0"
