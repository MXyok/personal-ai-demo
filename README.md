# 手机截图理解与情景记忆系统

> **本文档是项目唯一文档。** 2026-11-17 起，根目录与 `docs/` 下的需求、实施、验收、交付类
> `.md` 已全部清理，内容合并到本文件；历史版本可在 git 提交历史中查看。
> `prompts/**/*.md` 是运行时提示词资产（代码依赖），不属于文档，保留。

系统处理每隔 1–5 秒采集的手机截图：先做单图理解（OCR + VLM 描述），再在此之上提供
事件聚合、检索问答/画像，以及 v2「多索引 + 多轮迭代检索 + 事件动态重建」的情景记忆。

---

## 0. 当前状态快照（2026-11-17 15:00）

| 项 | 当前值 |
| --- | --- |
| 原始截图 | `data/raw_img` 8148 个文件，按 sha256 去重后 **7564 张** |
| 数据时间 | 2026-11-10 09:12:00 ~ 18:35:14（单日） |
| OCR / VLM 结果 | `data/ocr_result`、`data/vlm_result` 各 8148 份 |
| v2 结构化理解 | 7564 条（100% 完成） |
| v2 索引 | 7564 FTS 文档、7564 向量、46290 实体、4928 应用、7564 活动 |
| v2 事件 | 283 个（68 persistent + 215 查询事件）；关系 206 条（BEFORE 71 / CONTAINS 7 / RELATED_TO 128） |
| v2 查询 | 23 个已完成查询；391 次模型调用，累计 1110 秒 |
| 正式事件库 | `data/event_store/events.sqlite3`：1356 个事件、57036 帧、1534 条事实（2.8 GB） |
| 检索/画像库 | `data/retrieval/retrieval.sqlite3`（297 MB，含 FTS/向量/会话/画像表） |
| 自动化测试 | **151 项全部通过** |
| 网页端 | `http://127.0.0.1:8770/`（`0.0.0.0:8770`，当前运行中，向量预热完成） |
| 演示报告 | `data/episodic/reports/episodic_report_20261117_133817.{html,md,json}` |

---

## 1. 能力总览

| 子系统 | 能力 | 入口 |
| --- | --- | --- |
| 批量理解 | 锁屏筛选（SSIM）→ OCR（PP-OCRv5）→ VLM（Qwen3-VL）单图中文描述；分阶段、断点续跑、多进程并发 | `run.py` / `main.py` |
| 事件聚合 | SQLite 业务状态、稳定 frame_id、边界判定、事实/摘要、回看复核、版本化导出与一致性核验 | `run.py --stage events` |
| 检索问答 Web + 画像 | 事件级 FTS + Qwen3-Embedding 向量检索、多轮回答、会话/反馈；画像与意图推断 | `scripts/retrieval_service.sh`、`web_app/` |
| v2 情景记忆 | 截图级六类索引、LLM Query 规划、多轮迭代检索、事件动态重建、长期记忆、无主题时间线 | `em.py` |
| v2 网页端 | 提问、进度、带引用回答、事件时间线、证据截图、检索轮次 | `em.py web` |
| 鸿蒙预览 | ArkTS 工程（总览/主题/意图/证据）与静态网页预览；本机未编译 | `harmony_profile/` |

---

## 2. 架构

```text
data/raw_img
   │
   ▼
[批量理解] 锁屏筛选(SSIM) → OCR(11433) → VLM(11434) → data/ocr_result + data/vlm_result
   │
   ├──────────────► [事件聚合] SQLite 事件库 → 版本化导出/核验
   │                        │
   │                        ▼
   │                 [检索问答 Web] FTS + 向量 → 回答/画像（web_app）
   │
   └──────────────► [v2 情景记忆] 结构化理解 → 六类索引
                            │
                            ▼
                    LLM 规划 → 多索引检索 → RRF → 时间扩展
                            │            ▲
                            ▼            │
                      证据分析 ── 下一轮 Query
                            │
                            ▼
                    事件重建/摘要/关系/长期记忆
                            │
                            ▼
                   回答（[S:xxxxxx] 引用）→ CLI / 网页端
```

v2 与既有事件库相互独立：v2 直接基于截图归档与 OCR/VLM 结果建自己的库，
不读写 `data/event_store`；检索问答 Web 继续使用事件库。

---

## 3. 目录结构

```text
20261109手机意图识别/
├── README.md                 # 唯一文档（本文件）
├── run.py / main.py          # 批量流水线 / 单图示例
├── em.py                     # v2 情景记忆统一入口
├── config/config.yaml        # 全部配置（ocr/vlm/filter/events/retrieval/profile/episodic/web…）
├── prompts/                  # 运行时提示词（vlm、event、retrieval、profile、episodic）
├── src/                      # 批量流水线：配置/扫描/OCR/VLM/调度/进度/断点
├── tools/                    # OCR/VLM/SSIM/锁屏/事件聚合/评测/调度器等工具
├── retrieval/                # 检索问答：FTS、向量、查询、回答、来源、存储
├── user_profile/             # 画像与意图推断（特征/分组/推断/任务/存储）
├── web_app/                  # 检索问答 Web（FastAPI + 静态页面 + 手机只读接口）
├── episodic_memory/          # v2：config/api/storage/ingestion/understanding/indexing/
│                             #     retrieval/events/orchestration/evaluation/cli/web + static
├── tests/                    # 151 项 unittest（含 v2 假 API 测试与 fixtures）
├── scripts/                  # 检索服务/索引/Windows LAN 代理脚本
├── harmony_profile/          # 鸿蒙 ArkTS 工程与预览
├── data/                     # 全部数据与派生库（git 忽略）
├── models/                   # Embedding 本地权重（git 忽略）
└── logs/                     # 运行日志（git 忽略）
```

---

## 4. 快速开始

### 4.1 环境

| 环境 | 版本 | 用途 |
| --- | --- | --- |
| `.venv/bin/python` | 3.14 | `run.py`、`main.py` 批量流水线（numpy/Pillow/requests/PyYAML） |
| `.venv_retrieval/bin/python` | 3.12 | v2（`em.py`）与检索 Web（torch/transformers/fastapi/uvicorn） |
| `.venv_browser` | 3.12 | 浏览器 QA 工具 |

依赖文件：基础流水线用 `requirements.txt`；v2 与检索 Web 用 `requirements-retrieval.txt`
（torch/transformers 仅在本地 Embedding 时需要）。

远程服务（Ollama / OCR）：

| 服务 | 地址 | 模型 |
| --- | --- | --- |
| OCR | `http://192.168.0.215:11433` | PP-OCRv5_server_det + rec |
| VLM / LLM | `http://192.168.0.215:11434` | `qwen3-vl-8b-local:latest`（可选 `qwen3.8-27b-local-mtp`） |
| Embedding | 本地复用 `models/Qwen3-Embedding-0.6B` | 1024 维；可切 HTTP 或关闭 |

### 4.2 批量理解

```bash
cd /mnt/d/work/20261109手机意图识别
.venv/bin/python run.py --check                 # 环境 + 远程服务自检
.venv/bin/python run.py --stage all --jobs 4    # 筛选 → OCR → VLM（4 进程并发）
.venv/bin/python run.py --stage ocr --limit 20  # 小规模验证
.venv/bin/python run.py --stage validate        # 完整性检查
```

### 4.3 v2 情景记忆

```bash
PY=.venv_retrieval/bin/python
$PY em.py status
$PY em.py ingest                  # 接入归档，复用已有 OCR/VLM 结果（sha256 去重）
$PY em.py index --rebuild         # 六类索引（含向量；首次约 3–5 分钟）
$PY em.py ask "2026-11-10 上午我做了什么？"
$PY em.py run "近三十天会议日程"   # 自动补齐接入/索引后提问
$PY em.py demo                    # 4 个演示问题 + JSON/MD/HTML 报告
$PY em.py web --host 0.0.0.0 --port 8770
$PY em.py watch --interval 30     # 轮询新增截图并增量索引
```

### 4.4 检索问答 Web / 画像（既有子系统）

```bash
./scripts/retrieval_service.sh start|status|restart|stop
# WSL Web 8768，Windows LAN 代理 8765，模型调度器 8766
.venv_retrieval/bin/python -m tools.retrieval_index --config config/config.yaml --once
```

### 4.5 测试

```bash
.venv_retrieval/bin/python -m unittest discover -s tests -t .
# Ran 151 tests ... OK
.venv/bin/python -m unittest discover -s tests -t .   # 旧流水线测试（缺 fastapi 时少一项导入）
```

---

## 5. 批量理解流水线（`src/` + `tools/`）

| 阶段 | 说明 | 关键配置 |
| --- | --- | --- |
| Stage 0 锁屏筛选 | 参考截图 SSIM > 0.48 判定锁屏，删除/移出/预演；清单可追溯 | `filter.*` |
| Stage 1 OCR | 原分辨率调用 PP-OCRv5，渲染 Markdown（原文 + 行坐标/置信度 + Issues） | `ocr.*` |
| Stage 2 VLM | 图片缩放 0.5 + OCR 全文 → 一段 ≤300 token 中文描述；超长自动压缩 | `vlm.*` |
| 并发 | `ProcessPoolExecutor` 多进程；所有进程请求同一服务地址（同一 IP） | `ocr/vlm.max_concurrency`、`--jobs` |
| 断点续跑 | `data/processing_manifest.jsonl` 记录 sha256/状态/指纹；原图或 OCR 变化自动重跑 | `pipeline.resume` |
| 完整性 | 数量、一一对应、空文件、失败任务；`validate` 阶段 | — |

输出：`data/ocr_result/<相对路径>.md`、`data/vlm_result/<相对路径>.md`、`data/filter_report.json`、
`data/filter_removed.csv`、`data/processing_manifest.jsonl`、`logs/process.log`。

质量约束：VLM 只输出一段中文自然语言，不写标题/列表/JSON/文件名/分辨率；锁屏描述过滤状态栏；
OCR 使用原图分辨率（减半会丢失约 30% 文字）。

---

## 6. 事件聚合（`tools/event_*` + `run.py --stage events`）

正式实现使用 SQLite 业务状态、独立原图证据池、稳定 `frame_id`，支持：

- 导入/预检、逐帧消费、same/new/defer 边界、待定回看与暂停复核；
- 事实结构化、纠错链、摘要生成与修订；
- 版本化重算、租约与 CAS、失败恢复；
- 不可变快照导出、`current.json` 指针、manifest 哈希与一致性核验；
- 事件目录即事实来源（**不再生成全局 `events.jsonl` 索引**）。

```bash
.venv/bin/python run.py --stage events --event-op ingest --stream-id phone-01 \
  --input-dir data/raw_img --input-root data/raw_img
.venv/bin/python run.py --stage events --event-op run --stream-id phone-01 \
  --input-manifest data/incoming/batch-001.jsonl
.venv/bin/python run.py --stage events --event-op resume --stream-id phone-01
.venv/bin/python run.py --stage events --event-op finalize --stream-id phone-01 --run-id run-...
.venv/bin/python run.py --stage events --event-op export  --stream-id phone-01 --run-id run-...
.venv/bin/python run.py --stage events --event-op verify  --stream-id phone-01 --run-id run-... --expect-final
```

输出根：`data/event_store/`（`events.sqlite3`、`evidence/`、`derived/`、`exports/<stream>/<run>/`）。
当前库含 1356 个事件、57036 个运行帧、1534 条事实。

---

## 7. 检索问答 Web 与画像（既有子系统）

- 检索库：`data/retrieval/retrieval.sqlite3`（297 MB），源事件库只读；FTS5 中文 bigram +
  Qwen3-Embedding 1024 维向量；会话、引用、反馈独立存储。
- 回答：证据卡片 → 上下文构建 → 引用校验 → 回答；首卡目标 3 秒、完整回答目标 15 秒。
- 画像：`profile_*` 表，兴趣/偏好/重复模式/近期意图（三次独立证据规则）、证据引用与用户修正。
- Web：`web_app/`（FastAPI），WSL 监听 8768，Windows LAN 代理 8765，模型调度器 8766。
- 手机只读接口：`/api/mobile/events`，不调用模型。
- 启动/停止/状态：`scripts/retrieval_service.sh`；索引：`scripts/retrieval_index.sh`。

> 该子系统的历史验收/实施文档已合并进本文件；代码与数据库仍按原实现运行。

---

## 8. v2 情景记忆（`em.py` / `episodic_memory/`）

### 8.1 数据与索引

独立库 `data/episodic/episodic.sqlite3`，主要表：

| 表 | 内容 |
| --- | --- |
| `screenshots` | 截图身份、sha256、路径、采集时间、设备、状态 |
| `understandings` | app/page/activity/topics/entities/摘要/可见文字/置信度/模型与提示词版本 |
| `screenshot_entities` / `_apps` / `_activities` | 实体、应用、活动倒排 |
| `screenshot_fts` | FTS5（中文 bigram 预分词） |
| `screenshot_vectors` | 1024 维 float32 向量 |
| `query_sessions` / `retrieval_rounds` / `retrieval_hits` | 查询、每轮 Query/统计/决策、证据来源与首次命中轮次 |
| `events` / `event_screenshots` / `event_entities` / `event_activities` / `event_apps` | 事件与可追溯截图 |
| `event_relations` | BEFORE / AFTER / CONTAINS / RELATED_TO / OVERLAPS |
| `event_fts` / `event_vectors` | 事件级索引 |
| `llm_calls` | 每次模型调用：stage、模型、prompt_sha、原始响应、解析结果、耗时 |

六类截图索引：语义（向量）、关键词（FTS）、实体（精确/归一化）、时间（范围）、应用、活动。
事件级同样有 FTS/向量/实体/活动/应用索引。

### 8.2 多轮检索

```text
Question
  → Query 规划（1–4 条具体 Query，指定索引；时间+主题判为 mixed）
  → 多索引执行 → RRF 融合 → 时间邻域扩展（±15s，限锚点/重叠/预算）
  → LLM 证据分析（摘要/新实体/缺口/下一轮 Query/key_evidence/充分性）
  → 停止（轮数 5 / 候选 500 / 连续 2 轮无新增 / 重复 Query / LLM 充分）
```

- 证据行格式：`[S:xxxxxx] 时间 · 应用 · 摘要 · 实体 · 来源`，最多 30 行进入 prompt；
- 提问包含“近 N 天/周/月/年”时按自然语言解析；当前日期无数据时回退到最近有数据时段并说明；
- 时间与主题同时出现时（如“近三十天会议日程”），主题词必须进入检索；时间只作为过滤条件；
- 每条证据记录命中通道、首次轮次和分数，可回放。

### 8.3 事件动态重建

- 连续性 = 语义（向量余弦）+ 实体 Jaccard + 活动 + 时间衰减；
- 低于阈值分割，落入歧义区间（0.30–0.62）的相邻对交 LLM 复核；
- 每个事件有标题、1–3 句摘要、置信度、全部截图与角色（event_start/evidence/event_end）；
- 自动建立 BEFORE/OVERLAPS；共享实体且语义相近建立 RELATED_TO；
- 高置信度事件固化为 `persistent`；含“未涉及/未提及”的免责摘要不固化；支持 `revise` 保留修订历史；
- 事件重建前使用 `key_evidence`（LLM 选出的相关截图）与主题词过滤，避免无关活动混入。

### 8.4 无主题时间线

“昨天做了什么 / 最近在忙什么 / 近三十天会议日程”类问题：

1. 解析时间范围 → 先算实际有数据范围，只在有数据时段内切窗口（窗口默认 120 分钟，最多 8 个）；
2. 每窗口抽代表性截图 → LLM 概括活动/实体并生成补充 Query；
3. 空窗口明确标记“无数据”，不能推断为没有活动；
4. 请求范围与实际范围不一致时，回答开头必须说明覆盖限制。

### 8.5 CLI

| 命令 | 说明 |
| --- | --- |
| `em.py init/status` | 初始化 / 状态统计 |
| `em.py ingest [--limit --since --manifest]` | 接入归档（sha256 去重） |
| `em.py understand [--limit]` | 对缺少描述的截图调用 VLM |
| `em.py structure [--limit]` | 对存量描述做 LLM 结构化 |
| `em.py index [--rebuild] [--no-vectors]` | 构建/补齐索引 |
| `em.py ask "问题" [--max-rounds --start --end]` | 多轮检索 → 事件 → 回答 |
| `em.py run "问题"` | 自动补齐接入/索引后提问 |
| `em.py web [--host --port]` | 网页端 |
| `em.py watch --interval 30` | 轮询新截图增量接入 |
| `em.py demo [--limit --question]` | 演示 + 报告 |
| `em.py evaluate --cases file.json` | Recall@K / Precision@K 批跑 |
| `em.py events "查询"` / `em.py revise --event-id` | 长期事件检索 / 修订 |
| `em.py search "查询"` | 查看索引融合命中 |

### 8.6 提示词

运行时模板在 `prompts/episodic/`，不属于文档：

| 文件 | 阶段 | 输出 |
| --- | --- | --- |
| `query_planning.md` | 第一轮规划 | query_type / queries / time_range |
| `evidence_analysis.md` | 每轮证据分析 | 缺口 / 下一轮 Query / key_evidence / 充分性 |
| `temporal_overview.md` | 无主题时间线 | 窗口活动 / 补充 Query / 时间缺口 |
| `event_boundary.md` | 歧义边界复核 | 是否分割 |
| `event_summary.md` | 事件摘要 | 标题 / 摘要 / 活动 / 置信度 |
| `answer.md` | 最终回答 | 带 `[S:xxxxxx]` 引用的回答 |
| `screenshot_understanding.md` | 新截图 VLM | 结构化 JSON |
| `structure_existing.md` | 存量描述结构化 | 结构化 JSON |

所有调用经 `complete_json`：JSON 模式、schema 校验、最多 2 次修复重试、失败降级，
每次尝试写入 `llm_calls`。

### 8.7 网页端

`em.py web`（默认 `0.0.0.0:8770`）：

- 页面：状态栏、示例问题、提问、进度、带引用回答、事件时间线、证据缩略图/原图、
  每轮 Query/统计、缺失信息；
- API：`GET /api/status`、`POST /api/ask`、`GET /api/jobs/{id}`、
  `GET /api/shot/{id}/thumb|image`、`GET /api/cases`、`GET /api/health`；
- 任务后台执行 + 轮询；首次启动预热 Embedding（约 70 秒）；
- 当前进程 `data/episodic/web.pid`，日志 `logs/episodic_web.log`。

---

## 9. 配置

`config/config.yaml` 主要段：

| 段 | 内容 |
| --- | --- |
| `paths` | 原始图、OCR/VLM 结果、manifest、日志、提示词 |
| `ocr` / `vlm` | 服务地址、模型、缩放、超时/重试、并发数、输出上限 |
| `pipeline` | 递归、断点续跑、进度、limit |
| `filter` | SSIM 参考图/阈值/动作/并行数 |
| `events` | 事件聚合：存储、提示词、图像、上下文、推理、导出、摘要 |
| `retrieval` | 检索 Web：源库、索引、Embedding、VLM、时延目标 |
| `profile` | 画像规则/阈值/核验/任务/提示词 |
| `scheduler` | 模型调度器地址与并发 |
| `web` | 旧检索 Web 监听 |
| `episodic` | v2：数据库、数据源、LLM/Vision/Embedding、检索、时间线、事件、报告、网页 |

环境变量覆盖：`OCR_SERVICE_URL`、`VLM_SERVICE_URL`、`VLM_MODEL`、
`LLM_BASE_URL/LLM_API_KEY/LLM_MODEL`、`VISION_BASE_URL/VISION_API_KEY/VISION_MODEL`、
`EMBEDDING_BASE_URL/EMBEDDING_API_KEY/EMBEDDING_MODEL`。

---

## 10. 测试与实测

### 10.1 自动化测试

```bash
.venv_retrieval/bin/python -m unittest discover -s tests -t .
# Ran 151 tests ... OK
```

覆盖：批量流水线（扫描/OCR/VLM/断点/并发）、SSIM 筛选、事件聚合（SQLite/恢复/导出/核验）、
检索核心、画像、v2 API 客户端、六类索引、RRF、多轮/重复/停滞停止、时间窗口与覆盖回退、
事件分割与边界复核、长期记忆、网页端、端到端问答。

### 10.2 真实演示（4 题，2026-11-17 13:38）

报告：`data/episodic/reports/episodic_report_20261117_133817.html`（另有 md/json）。

| 问题 | 轮数 | 证据 | 事件 |
| --- | --- | --- | --- |
| EmboMiX 机器人调研 | 3 | 90 | 3 |
| 2026-11-10 上午做了什么 | 5 | 270 | 10 |
| 2026-11-10 主要忙什么 | 4 | 271 | 10 |
| 微信里和谁聊过华为 | 4 | 288 | 9 |

平均：4.0 轮、229.8 条证据、8.0 个事件、61.1 秒/题。4 题 `sufficient` 均为 false
（模型对“调研过程/后续动作”保持保守，输出缺口而非编造）。

### 10.3 混合时间+主题复测（2026-11-17 14:40）

问题：`近三十天会议日程`（3 轮，33.7 秒）

> 近三十天内仅确认 2026-11-10 下午 2–4 点有一场会议，由刘思聪老师在微信群通知，
> 项目 3 汇报 20 分钟，项目 1 和 2 各 10 分钟，并邀请核心同学参加 [S:8d7578]。
> 其他日期无会议证据，无法覆盖近三十天全部日程。

只重建出 1 个“会议时间通知”事件；报告请求范围 30 天、实际只有 11-10 09:12–18:35 有截图，
其余日期不能推断为没有会议。

---

## 11. 运维

| 项 | 位置/命令 |
| --- | --- |
| v2 网页端 | `data/episodic/web.pid`；`kill $(cat data/episodic/web.pid)` 后重新 `em.py web` |
| v2 日志 | `logs/episodic_web.log`、`logs/episodic.log` |
| 检索 Web | `scripts/retrieval_service.sh start|status|restart|stop`；日志 `logs/retrieval_web.log`、`logs/retrieval_scheduler.log` |
| 批量任务 | `logs/process.log`；建议 `nohup .venv/bin/python -u run.py --stage all --jobs 4 > logs/run_full.out 2>&1 &` |
| 事件聚合 | 退出码：0 正常、2 配置/预检、3 需复核、4 重试耗尽、5 租约竞争、6 导出失败、7 核验失败 |

---

## 12. 已知限制

1. 原始截图只有 **2026-11-10 一天**；相对时间（昨天/近三十天）会明确报告覆盖不足，不能补出其他日期。
2. v2 默认复用项目既有的 Qwen3-Embedding 本地权重（检索 Web 已在用），不是新部署；
   如需完全外置改 `episodic.embedding.mode=http`，或 `disabled` 降级为关键词检索。
3. 归档理解以确定性规则抽取 app/实体为主；需要更高质量可运行 `em.py structure`（LLM，成本较高）。
4. 4 题演示的 `sufficient` 均为 false；模型偏保守，不代表检索一定失败。
5. 华为类用例帧级 Recall@20 偏低（连续帧密集、期望集含 108 帧/22 个时段），更适合按事件/时段评估。
6. Embedding 首次加载约 70 秒；CLI 每次进程启动都会重新加载，批量任务应在同一进程内完成。
7. 检索 Web 与画像子系统只保留代码与数据，历史验收数据已随文档清理；如需复核需重新批跑。
8. 单用户、无鉴权；网页端仅建议本机/局域网使用。
9. `prompts/**/*.md` 是代码资产，修改后需重启进程生效（模板在进程内缓存）。

---

## 13. 关键设计决策

- **不新增模型服务**：LLM/Vision 走既有 Ollama HTTP；Embedding 复用既有本地权重或 HTTP 接口。
- **单图理解与事件构建分离**：截图入库不做事件划分，事件按查询动态重建。
- **时间与主题正交**：时间只作为过滤/覆盖约束，主题词必须有对应 Query（mixed 问题）。
- **证据可追溯**：回答强制 `[S:xxxxxx]`；事件保存全部截图 ID/角色/时间；模型调用全量审计。
- **有界迭代**：轮数、候选、重复、停滞、充分性五类停止；失败可降级为启发式或部分结果。
- **不破坏既有系统**：v2 使用独立数据库与配置段，原流水线、事件库、检索库保持不变。

---

## 14. 近期提交

| 提交 | 内容 |
| --- | --- |
| `d17dd86` | 修复“近 N 天+主题”被当成纯时间检索；覆盖回退与主题过滤；151 项测试 |
| `6153040` | v2 网页端（提问/进度/事件时间线/证据截图） |
| `dcd7091` | 长期事件检索只返回 persistent |
| `c5758ae` | 补齐 BEFORE/AFTER/OVERLAPS 与长期记忆质量过滤 |
| `4f7fe21` | watch 轮询与文档 |
| `bb5a300` | v2 情景记忆主体（Phase 1–6） |
| `feed1a1` | 取消事件导出全局索引 |
| `89a1f67` | OCR/VLM 多进程并发 |
| `0f16f4f` | git 初始化基线 |

## 15. 使用例程

/data2/cwx1552025/personal-ai 下的 models/ 和两套 Python 虚拟环境由项目版本共用。每个版本保留自己的 data/ 和 logs/。

流程：Windows 通过 HDC 采集 → SCP 上传 → 服务器 OCR → VLM 图像理解 → 事件聚合 → 检索索引 → SSH 隧道访问 Web。以下复用本机已部署的模型和虚拟环境，不需要恢复旧库。

### 1. 服务器：启动服务

SSH 登录后，在项目目录执行；**端口已有服务时不要重复启动**。项目中的 OCR 与 Qwen3-VL 均固定使用 GPU 0；调度器和 Web 为 CPU 服务。Qwen3-VL 使用单卡、上下文上限 8192、显存预算比例 0.3。

```bash
cd /data2/cwx1552025/personal-ai/personal-ai-26-12
R=data/live_capture/replay-ohqmsznp
export R
ss -ltnp | grep -E ':(11433|8000|8766|8768) '

# GPU 0 OCR（11433）
nohup env CUDA_VISIBLE_DEVICES=0 OCR_DEVICE=gpu:0 PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True ../.venv_retrieval/bin/python -c 'import sys; sys.path.append("../.venv_vllm/lib/python3.10/site-packages"); import uvicorn; uvicorn.run("tools.local_cpu_ocr:app", host="127.0.0.1", port=11433)' > logs/local_gpu0_ocr.log 2>&1 </dev/null &
# Qwen3-VL（8000，GPU 0）
nohup env CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ../.venv_vllm/bin/python -m vllm.entrypoints.openai.api_server --model "../models/Qwen3-VL-8B-Instruct" --served-model-name Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 --max-model-len 8192 --gpu-memory-utilization 0.3 --enforce-eager > logs/vllm-vision-replacement.log 2>&1 </dev/null &
# 调度器（8766）和 Web（8768）
nohup ../.venv_retrieval/bin/python -m tools.model_scheduler --config config/config.yaml --host 127.0.0.1 --port 8766 > logs/scheduler-live.log 2>&1 </dev/null &
nohup ../.venv_retrieval/bin/python -m web_app --config "$R/web.yaml" --host 127.0.0.1 --port 8768 > "$R/web.log" 2>&1 </dev/null &

# 等服务就绪后检查
for api in 11433/health 8000/v1/models 8766/healthz 8768/api/health; do curl -fsS "http://127.0.0.1:$api"; printf '\n'; done
```

### 2. Windows：采集并上传

连接并解锁手机，在电脑的 Git Bash 中执行。脚本手动启动，每 20 秒截一张，5 分钟自动停止，最多 15 张。

```bash
'D:/Program Files/Huawei/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe' list targets
python D:/Hermes/profiles/mobicom/hdc_capture.py
# 把 <截图目录> 替换为脚本打印的目录（Git Bash 中可用 D:/... 格式）
scp "<截图目录>"/*.jpg cwx1552025@123.60.230.57:/data2/cwx1552025/personal-ai/personal-ai-26-12/data/live_capture/incoming/
```

不要用本机脚本的 `--upload` 参数更新当前网页：它会触发旧 `ingest.sh`，写入旧事件库，不是网页当前使用的重跑库。

### 3. 服务器：处理并入库

回到第 1 步的服务器终端。不要同时运行两批入库任务。已有 OCR/VLM 结果会复用；聚合若报告 `model_failure`，不能视为整批完成。

```bash
L="$PWD/data/live_capture"
PY=.venv_retrieval/bin/python
(
  set -e
  umask 077
  flock -x 9
  shopt -s nullglob
  for f in "$L"/incoming/*.jpg; do chmod 600 "$f"; mv -n "$f" "$L/raw/"; done
  "$PY" run.py --config "$R/pipeline.yaml" --stage ocr --jobs 1
  "$PY" run.py --config "$R/pipeline.yaml" --stage vlm --jobs 1
  "$PY" run.py --config "$R/pipeline.yaml" --stage events --event-op run --stream-id phone-01 --device-id phone-01 --input-dir "$L/raw" --input-root "$L/raw"
) 9>"$L/ingest.lock"
```

Web 会轮询同一事件库并更新索引。Web 停止时也可手动建索引：`.venv_retrieval/bin/python -m tools.retrieval_index --config "$R/web.yaml" --once`。

### 4. Windows：打开网页

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8768:127.0.0.1:8768 cwx1552025@123.60.230.57
```

保持隧道窗口打开，浏览器访问 <http://127.0.0.1:8768/>，按实际采集时间查询事件和截图证据。


---

*最后更新：2026-11-17。本文档是唯一文档；如需追溯已删除的历史文档，请使用 `git log` / `git show`。*


v2 精简调整：删除额外的 LLM 高层目标归组及其固定置信度父事件，保留截图级检索、事件重建和时间/相关关系。充分性按配置阈值原值判定，未配置 LLM 或没有命中证据时不标记充分；预算耗尽仅表示停止。历史归组数据保留用于审计。

事件入口冲突降级：相邻帧的入口匹配提示与 new 判断冲突时，先按原预算请求模型修复；若最终仍是该冲突，则自动提交 defer，保存两帧证据、失败调用和不确定原因，不采纳非法响应中的事实。后续帧可回填待定区；连续待定达到原有阈值仍走回看/人工复核。网络、结构格式及历史引用错误仍按原逻辑暂停。


## 16. 分层记忆与主动建议

Web 的后台任务从 `retrieval.source_db` 读取当前设备和正式运行版本。证据映射按截图 SHA-256 和设备关联正式事件、事实、截图和 v2 持久事件。它在 `data/layered` 下为每个来源、设备和运行版本建立独立的派生库。启用 `sync_episodic` 时，正式事件中的已确认截图会复用现有描述和证据图接入同设备的 v2 索引，已有截图按 SHA-256 去重。

```yaml
layered:
  enabled: true
  data_dir: data/layered
  poll_seconds: 15
  use_model: false
  profile_samples: 1
  sync_episodic: false
proactive:
  enabled: false
```

`use_model: true` 启用现有调度器中的后台文本推理。短期会话优先采用机主操作和入口证据，过期会话不再参与在线消歧。长期画像从已关闭的机主事件按时间分块递推，保留变更依据和证据定位，在线读出时叠加有效的人工偏好与纠偏。`profile_samples` 大于 1 时使用冻结预测器选取候选画像，可用 `layered.predictor_model` 指定与调度器兼容的模型。

```bash
python em.py --config config/config.yaml layered sync
python em.py --config config/config.yaml layered context
python em.py --config config/config.yaml layered events --after 0 --limit 20
python em.py --config config/config.yaml layered lookup <frame_id>
python em.py --config config/config.yaml layered profile-eval
python em.py --config config/config.yaml layered grpo-export data/layered/grpo.jsonl
python em.py layered proactive-eval <labeled_cases.json>
python -m short_term.prompt_opt --config config/config.yaml --db <short_term.sqlite3>
```

提示优化仅从已结束会话构造离线样例，按时间划分训练、验证和测试。需要发布验证通过的提示版本时加 `--publish`。画像评估从过去的记录预测后续行为，评分由行为代理标签推导。GRPO 命令导出训练样例。真实接受率、排序提升和训练效果需用后续行为及反馈测量。

`em.py watch` 会读取事件库水位。在采集端用原子重命名提交准备完毕的正式事件 JSONL 时，可额外配置 `layered.formal_watch.enabled`、`manifest_dir`、`input_root` 和 `stream_id`。`events.store` 和 `retrieval.source_db` 需指向同一活动库。`frames_per_poll` 默认 16。清单可附 `device_state` 对象，包含前台应用或包名及设备状态。手机侧需要实际采集并提供这些字段。

### 鸿蒙单机采集与推送

服务器安装 DevEco SDK 的 \`hdc\` 后，在「主动建议」中查看连通状态。可设置 \`hdc.executable\` 为绝对路径，并用 \`hdc.device_serial\` 绑定机主手机。未指定序列号时，仅在恰好一台设备在线时选定目标，进程内保持绑定。点击「单次抓取」验证后，可开启定时采集。运行时开关在进程重启后恢复为 \`hdc.enabled\` 的配置值。

实时截图经 \`hdc\` 下载后进入 \`layered.live_ingest.incoming_dir\` 对应的采集流程，通过隔离的清单目录交给正式微批。配置中的 \`layered.formal_watch.events_store\` 指向检索正在使用的机主源库，\`stream_id\` 和 \`device_id\` 也须一致。无法确认亮屏及解锁时会跳过截图。无法获取任一防打扰标志时不会主动建议。

接受建议并复核草稿后，可选择「确认发送」将 Markdown 或日程送到手机。日程查看器不可用时，界面会显示送达路径并保留 Web 下载。移动只读服务默认监听服务器本地 8769。「连接手机只读页」为已授权的设备建立反向转发，手机浏览器可打开 \`http://127.0.0.1:8769/static/harmony_preview.html\` 并提交接受或拒绝。可用 \`hdc.light_touch\` 开启手机浏览器前台页面的待处理提示。

### 自动提示词评测

\`layered.po4isr_auto\` 默认在新增 10 个已关闭会话且通过 24 小时冷却后，使用模型调度器的后台优先级评测。验证集和测试集的解析率均需达到 100%，且两者的平均 NDCG@5 增益均需达到 0.03，才会自动发布。系统评测页显示自动状态，可回滚至默认提示词。GRPO 页面仍提供样本导出。

主动建议开启后需要与事件匹配的近期设备状态，来源可以是正式帧清单或 `proactive.device_state` 指向的 JSON 文件。文件须含 `device_id`、带时区的 `observed_at` 和明确的布尔值 `locked`、`do_not_disturb`、`in_call`、`full_screen_video`、`gaming`。Web 和鸿蒙前台卡片支持查看草稿、稍后处理和拒绝。确认时复核同一来源的机主事实和截图，仍有效的证据用于生成草稿。已确认且有有效证据的草稿使用记录可作为服务偏好信号。四象限离线评估读取标注的 `pushed`、`needed`、`accepted` 布尔字段。建议和反馈沿用本项目的受信网络服务配置。


## 17. 实时摄取与 PIRF 状态机

Web 的「实时监控」页展示当前及挂起意图、反思清理、跃迁日志和截图处理进度。即使实时摄取关闭，仍可查看正式事件上的 PIRF 结果。PIRF 以新增或有更新的正式事件为输入，默认观察最近 10 条事件。它使用具备机主及截图证据的事件执行 CREATE、RESUME 或 UPDATE，噪声记为 IDLE，完成、放弃及过期线程以 DELETE 软删除并保留审计。

两个实时开关默认关闭。启用端到端实时链路前，确认 `events.store` 与 `retrieval.source_db` 指向同一个可追加的活动事件库，事件证据目录、设备和时间流都匹配该库。用单个 Web worker，或者运行独立的目录处理进程，两种方式择一。

```yaml
layered:
  enabled: true
  pirf_window_size: 10
  formal_watch:
    enabled: false
    manifest_dir: data/live_capture/manifests
    input_root: data/live_capture/live_input
    stream_id: live-default
    device_id: live-default
    frames_per_poll: 16
  live_ingest:
    enabled: false
    incoming_dir: data/live_capture/incoming
    filter_lockscreen: true
    dedupe_sha256: true
    max_upload_mb: 20
    sync_wait_timeout_seconds: 0
```

启用后可在实时监控页上传测试截图，也可通过下面的采集脚本走本机 SSH 隧道。参数 `-DeviceId` 必须匹配服务端设备标识，`-DeviceStatePath` 可指向采集端提供的真实设备状态 JSON。

```powershell
.\scripts\live_capture_upload.ps1 -ApiBaseUrl http://127.0.0.1:18768 -DeviceId live-default
```

上传接口默认返回 202。worker 复用 OCR、VLM、锁屏 SSIM 和 SHA-256 去重。生成完整的原子清单后即唤醒正式微批与分层刷新。目录入口在文件大小和写入时间连续稳定后登记，登记完成会清理来源文件。摄取、跃迁和微批回执使用 SQLite WAL。临时的事件模型故障将保留已入队的正式帧，后台后续按事件引擎的断点机制重试。独立目录模式使用 `python -m memory_core.live_ingest --config config/config.yaml`，它会同时运行目录采集和已启用的正式微批。

### 手机连接

「此刻」里的「实时监控」仅在可见并开启自动刷新时轮询。顶栏可开启投屏或 HDC 桥接。投屏需在浏览器授权共享窗口，服务端 USB 模式只使用服务器本机检测到的设备。页面下载的脚本会跟随桥接会话的 2、5、10、20 秒设置，用户在 Web 断开或更换会话时停止。独立运行原采集脚本可继续使用本地指定间隔。

手机实时研判在截图完成 OCR 和 VLM 后更新，使用当前连接收到的描述。未开启正式微批时，监控仍可展示读图摘要和临时研判。正式 PIRF 跃迁由对应的正式事件驱动。


### 层次化记忆与端口

正式事件库（只读） → 按来源、设备和运行版本隔离的证据投影 → 短期会话与 PIRF → 长期 LUPE 偏好和状态触发例程 → 个性化问答与主动草稿。短期和开放域主题匹配复用本地 Embedding，失效时继续使用词面和事件证据。画像演化默认采样 3 次，通过共享调度器以后台优先级执行，模型候选有条件地由冻结预测器选优。

主 Web 使用 8768，移动端独立端口默认 8769，模型调度器使用 8766。独立情景记忆使用 8770，主服务默认关闭周期同步，控制台启动情景记忆时按需同步。旧画像默认关闭自动构建，历史读取路由继续可用。画像演化页支持查看效用和确认、停用例程，系统评测支持时间留出例程评测。

例程配置位于 layered.routine，默认至少 3 次、2 个独立窗口才晋级，21 天无复现后休眠。layered.semantic.enabled 控制语义匹配，layered.semantic.topic_threshold 控制主题合并阈值。prompts/retrieval_answer_v1.md、tools/events.py 与 tools/evaluate_events.py 是仍被运行路径或回归依赖的 legacy 资产。

Regression: `.venv_retrieval/bin/python -m unittest discover -s tests -t .` (204 tests).
