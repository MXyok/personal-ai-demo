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
- 自动建立 BEFORE/OVERLAPS；共享实体且语义相近建立 RELATED_TO；LLM 可归组父事件（CONTAINS）；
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
| `event_group.md` | 事件归组 | 父事件分组 |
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

---

*最后更新：2026-11-17。本文档是唯一文档；如需追溯已删除的历史文档，请使用 `git log` / `git show`。*
