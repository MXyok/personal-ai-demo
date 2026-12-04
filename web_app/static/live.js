/* 实时监控与手机连接采集控制器（2/5/10/20s 实时截屏 + 意图分析） */
'use strict';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const nowPanel = $('#now-view');
const livePanel = $('#live-view');
const pollToggle = $('#live-poll');
const uploadBtn = $('#live-upload');
const fileInput = $('#live-image');
const statusEl = $('#live-status');
const resultEl = $('#live-result');

const STAGE_META = {
  received: { label: '已接收', cls: '' },
  filtered_duplicate: { label: '重复帧', cls: '' },
  filtered_lock: { label: '锁屏过滤', cls: '' },
  ocr_done: { label: 'OCR 完成', cls: 'accent' },
  vlm_done: { label: 'VLM 完成', cls: 'accent' },
  manifest_written: { label: '已解析', cls: 'ok' },
  ingested: { label: '已入库', cls: 'ok' },
  failed: { label: '失败', cls: 'danger' },
};

const INTENT_STAGE = {
  exploring: '探索中',
  comparison_and_decision: '对比决策',
  in_progress: '进行中',
  completed: '已完成',
};

const URGENCY = { low: '低', medium: '中', high: '高' };

const ACTION_META = {
  CREATE: { label: '新起任务', cls: 'pirf-create' },
  UPDATE: { label: '持续推进', cls: 'pirf-update' },
  RESUME: { label: '切回继续', cls: 'pirf-resume' },
  IDLE: { label: '暂留观望', cls: 'pirf-idle' },
  DELETE: { label: '反思清理', cls: 'pirf-delete' },
};

const L = {
  intervalMs: 5000,
  timer: null,
  controller: null,
  phone: { connected: false, status: 'disconnected', mode: 'screen', interval_seconds: 5, session_frames: 0 },
  selectedMode: 'screen',
  selectedInterval: 5,
  stream: null,
  captureTimer: null,
  capturingFrame: false,
  localFrames: 0,
  canvas: document.createElement('canvas'),
};

function el(tag, className = '', text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = String(text);
  return node;
}

function toast(msg) {
  if (window.WorkbenchApp && window.WorkbenchApp.toast) {
    window.WorkbenchApp.toast(msg);
  }
}

function showModal(id) {
  if (window.WorkbenchApp && window.WorkbenchApp.showModal) window.WorkbenchApp.showModal(id);
  else $(`#${id}`)?.classList.add('show');
}

function closeModal(id) {
  if (window.WorkbenchApp && window.WorkbenchApp.closeModal) window.WorkbenchApp.closeModal(id);
  else $(`#${id}`)?.classList.remove('show');
}

function fmtClock(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (!Number.isFinite(d.valueOf())) return '';
  const p = (n) => String(n).padStart(2, '0');
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

async function apiJson(path, options = {}) {
  const init = { ...options };
  if (init.body && typeof init.body === 'object' && !(init.body instanceof FormData) && !(init.body instanceof Blob)) {
    init.headers = { 'Content-Type': 'application/json', ...(init.headers || {}) };
    init.body = JSON.stringify(init.body);
  }
  const res = await fetch(path, init);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = typeof data.detail === 'string' ? data.detail : (data.detail?.message || data.message || `HTTP ${res.status}`);
    throw new Error(msg);
  }
  return data;
}

const sourceSelect = $('#workbench-source');
const sourceButton = $('#workbench-source-apply');
const importToggle = $('#live-import');
let sourceStatus = null;
let sourceBusy = false;

function renderSourceControls() {
  const selected = sourceSelect.value;
  const sources = sourceStatus?.sources || [];
  if (sourceStatus) {
    sourceSelect.replaceChildren(...sources.map((source) =>
      new Option(`${source.label} · ${source.device_id}${source.writable ? '' : '（只读）'}`, source.id)));
    sourceSelect.value = sources.some((source) => source.id === selected) ? selected : sourceStatus.current;
  }
  const busy = sourceBusy || sourceStatus?.switching;
  const changed = Boolean(sourceSelect.value && sourceSelect.value !== sourceStatus?.current);
  sourceSelect.disabled = Boolean(busy || sources.length < 2);
  sourceButton.disabled = Boolean(busy || !changed);
  sourceButton.textContent = sourceStatus?.switching ? '正在切换…' : (changed ? '确认切换' : '当前使用中');
  importToggle.checked = Boolean(sourceStatus?.enabled);
  importToggle.disabled = Boolean(busy || !sourceStatus?.can_import);
  importToggle.title = sourceStatus && !sourceStatus.can_import ? '当前事件库没有可追加的活动时间流' : '';

  const cur = sources.find((s) => s.id === (sourceSelect.value || sourceStatus?.current));
  const wBadge = $('#source-writable-badge');
  if (wBadge && cur) {
    wBadge.textContent = cur.writable ? '可实时追加' : '只读历史库';
    wBadge.className = `pill-badge ${cur.writable ? 'ok' : ''}`;
  }
  const sNote = $('#source-switch-note');
  if (sNote) {
    if (sourceStatus?.switching) sNote.textContent = '正在重启加载所选事件库，请稍候…';
    else if (changed) sNote.textContent = '已选择新数据源，点击「确认切换」生效';
    else sNote.textContent = `共 ${sources.length} 个可用数据源`;
  }
  const aggPill = $('#agg-status-pill');
  if (aggPill && sourceStatus) {
    if (!sourceStatus.can_import) {
      aggPill.textContent = '只读不可聚合';
      aggPill.className = 'pill-badge';
    } else if (sourceStatus.enabled) {
      aggPill.textContent = '自动聚合中';
      aggPill.className = 'pill-badge ok';
    } else {
      aggPill.textContent = '已暂停入库';
      aggPill.className = 'pill-badge warn';
    }
  }
}

function renderAggregationProgress(agg) {
  const phaseEl = $('#agg-phase-text');
  const pctEl = $('#agg-percent-text');
  const trackEl = $('#agg-progress-track');
  const fillEl = $('#agg-progress-fill');
  const chipsEl = $('#agg-breakdown');
  if (!phaseEl || !fillEl) return;

  const data = agg || {
    enabled: false, status: 'idle', percent: 0,
    live_total: 0, live_parsing: 0, live_waiting: 0, live_ingested: 0,
    live_filtered: 0, live_failed: 0,
    store_stable_seq: 0, store_max_seq: 0, store_unprocessed: 0,
  };
  const pct = Math.max(0, Math.min(100, Number(data.percent || 0)));
  const isBusy = data.status === 'parsing' || data.status === 'aggregating';

  const phaseMap = {
    parsing: `正在 OCR / VLM 解析实时截图（剩余 ${data.live_parsing} 帧）…`,
    aggregating: data.live_waiting > 0
      ? `正在将 ${data.live_waiting} 帧已解析截图聚合到当前事件库…`
      : `正在聚合事件库待处理帧（剩余 ${data.store_unprocessed} 帧）…`,
    done: data.live_total > 0
      ? `实时采集 ${data.live_ingested}/${data.live_total} 帧已全部聚合入库`
      : `当前事件库已全部聚合完成（seq ${data.store_stable_seq}/${data.store_max_seq}）`,
    paused: data.live_total > 0
      ? `聚合入库已暂停 · 已解析 ${data.live_waiting + data.live_ingested}/${data.live_total} 帧（开启开关后自动入库）`
      : '聚合入库已暂停 · 开启开关后新截图将自动聚合到当前事件库',
    idle: '已就绪 · 连接手机或上传截图后将实时显示聚合进度',
  };

  phaseEl.textContent = phaseMap[data.status] || phaseMap.idle;
  pctEl.textContent = `${Math.round(pct)}%`;
  if (trackEl) trackEl.setAttribute('aria-valuenow', String(Math.round(pct)));
  fillEl.style.width = `${pct}%`;
  fillEl.className = `agg-bar-fill ${isBusy ? 'is-busy' : ''} ${data.status === 'done' ? 'is-done' : ''} ${data.status === 'paused' ? 'is-paused' : ''}`;

  if (chipsEl) {
    chipsEl.innerHTML = '';
    const items = [];
    if (data.live_total > 0 || data.live_filtered > 0) {
      items.push(['解析中', data.live_parsing, data.live_parsing > 0 ? 'accent' : '']);
      items.push(['待聚合', data.live_waiting, data.live_waiting > 0 ? 'warn' : '']);
      items.push(['已入库', data.live_ingested, data.live_ingested > 0 ? 'ok' : '']);
      if (data.live_filtered > 0) items.push(['已过滤', data.live_filtered, '']);
      if (data.live_failed > 0) items.push(['失败', data.live_failed, 'danger']);
    }
    if (data.store_max_seq > 0) {
      items.push(['事件库水位', `${data.store_stable_seq}/${data.store_max_seq}`, data.store_unprocessed > 0 ? 'warn' : 'ok']);
    }
    items.forEach(([label, val, cls]) => {
      const chip = el('span', `agg-chip ${cls}`);
      chip.append(el('span', 'agg-chip-k', label), el('b', '', String(val)));
      chipsEl.append(chip);
    });
  }
}

async function refreshSourceControls() {
  if (sourceBusy) return;
  try {
    const data = await apiJson('/api/workbench/source');
    if (sourceBusy) return;
    sourceStatus = data;
    renderSourceControls();
  } catch (error) {
    if (!sourceStatus) toast(`无法读取数据源：${error.message}`);
  }
}

sourceSelect.addEventListener('change', renderSourceControls);
sourceButton.addEventListener('click', async () => {
  const target = sourceSelect.value;
  sourceBusy = true;
  renderSourceControls();
  try {
    const result = await apiJson('/api/workbench/source', { method: 'PUT', body: { source_id: target } });
    if (!result.switching) return;
    sourceStatus.switching = true;
    toast('正在切换数据源…');
    for (let attempt = 0; attempt < 40; attempt += 1) {
      await new Promise((resolve) => window.setTimeout(resolve, 1000));
      const status = await apiJson('/api/workbench/source').catch(() => null);
      if (status && !status.switching) {
        if (status.current !== target) throw new Error('事件库未切换');
        window.location.reload();
        return;
      }
    }
    toast('等待数据源切换超时，请刷新页面查看状态');
  } catch (error) {
    toast(`无法切换数据源：${error.message}`);
  } finally {
    sourceBusy = false;
    await refreshSourceControls();
    renderSourceControls();
  }
});

importToggle.addEventListener('change', async () => {
  const enabled = importToggle.checked;
  sourceBusy = true;
  renderSourceControls();
  try {
    const result = await apiJson('/api/workbench/live-import', { method: 'PUT', body: { enabled } });
    sourceStatus.enabled = result.enabled;
    toast(result.enabled ? '已开启截图聚合入库' : '已暂停截图聚合入库');
    if (isLiveVisible()) refreshLive();
  } catch (error) {
    toast(`无法更改入库设置：${error.message}`);
  } finally {
    sourceBusy = false;
    renderSourceControls();
  }
});

function isLiveVisible() {
  return Boolean(
    nowPanel && livePanel &&
    nowPanel.classList.contains('active') &&
    !livePanel.hidden &&
    !document.hidden
  );
}

/* ------------------------------------------------------------------ 实时监控渲染 */
const EMPTY_BOX_SVG = `<svg width="42" height="42" viewBox="0 0 48 48" fill="none" aria-hidden="true">
  <path d="M8 16L24 8L40 16V33L24 41L8 33V16Z" fill="#e6ebf2" stroke="#94a3b8" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="M8 16L24 24L40 16" stroke="#94a3b8" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="M24 24V41" stroke="#94a3b8" stroke-width="1.8"/>
  <path d="M16 12L32 20" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="3 3"/>
</svg>`;

function renderEmpty(rootId, title, subtitle = '', compact = false) {
  const root = $(rootId);
  if (!root) return;
  const stage = el('div', `empty-box-stage ${compact ? 'compact' : ''}`);
  const ico = el('div', 'empty-box-icon');
  ico.innerHTML = EMPTY_BOX_SVG;
  stage.append(ico, el('strong', 'empty-box-title', title));
  if (subtitle) stage.append(el('span', 'empty-box-sub', subtitle));
  root.replaceChildren(stage);
}

function actionBadge(action) {
  const meta = ACTION_META[action] || { label: '变更', cls: '' };
  const badge = el('span', 'pill-badge ' + meta.cls, meta.label);
  badge.title = action || '';
  return badge;
}

function decisionSource(source) {
  return el('span', 'mini', source === 'model' ? '模型研判' : '规则兜底');
}

function renderThreadCard(item, isActive) {
  const card = el('article', `live-thread-card ${isActive ? 'is-active' : ''}`);
  const head = el('div', 'lt-head');
  head.append(
    el('strong', 'lt-title', item.description || '未命名意图'),
    actionBadge(item.last_action),
    decisionSource(item.source),
  );
  card.append(head);

  const pct = Math.round((item.confidence || 0) * 100);
  const meta = el('div', 'lt-meta');
  meta.append(
    el('span', 'mini', INTENT_STAGE[item.stage] || '进行中'),
    el('span', 'mini', `紧迫度：${URGENCY[item.urgency] || '一般'}`),
    el('span', 'mini ok', `置信度 ${pct}%`),
  );
  card.append(meta);

  const entities = (item.entities || []).filter(Boolean);
  if (entities.length) {
    const tags = el('div', 'tag-row');
    entities.slice(0, 6).forEach((name) => tags.append(el('span', 'chip-tag entity', name)));
    if (entities.length > 6) tags.append(el('span', 'mini', `+${entities.length - 6}`));
    card.append(tags);
  }
  if (item.delete_reason) {
    card.append(el('p', 'small muted lt-note', item.delete_reason));
  }
  return card;
}

function renderTransitionRow(item) {
  const row = el('div', 'live-rail-item');
  const head = el('div', 'lr-head');
  head.append(
    actionBadge(item.action),
    decisionSource(item.source),
    el('span', 'small muted', fmtClock(item.as_of)),
  );
  row.append(head);
  if (item.intent_description) row.append(el('strong', 'lr-target', item.intent_description));
  if ((item.evidence_frame_ids || []).length) {
    const evidence = el('button', 'btn-inline', '查看截图依据');
    evidence.addEventListener('click', () => window.WorkbenchApp?.openFrameViewer(item.evidence_frame_ids));
    row.append(evidence);
  }
  if (item.reason) row.append(el('div', 'lr-reason', item.reason));
  if (item.observation) {
    const obs = el('p', 'small muted lr-obs', item.observation);
    row.append(obs);
  }
  return row;
}

function renderFrameCard(item, allFrames) {
  const card = el('article', 'live-frame-card');
  const validUrl = /^\/api\/live\/screenshots\/[a-f0-9]{32}$/.test(item.image_url || '');
  if (validUrl) {
    const thumbBtn = el('button', 'lf-thumb');
    thumbBtn.type = 'button';
    thumbBtn.title = '查看大图';
    const img = document.createElement('img');
    img.loading = 'lazy';
    img.alt = '实时截图';
    img.src = item.image_url;
    thumbBtn.append(img);
    thumbBtn.addEventListener('click', () => {
      const imgs = allFrames
        .filter((f) => /^\/api\/live\/screenshots\/[a-f0-9]{32}$/.test(f.image_url || ''))
        .map((f) => ({
          frame_id: f.ingest_id,
          capture_time: f.captured_at,
          thumb_url: f.image_url,
          image_url: f.image_url,
        }));
      const idx = Math.max(0, imgs.findIndex((f) => f.frame_id === item.ingest_id));
      if (window.WorkbenchApp?.openViewer) {
        window.WorkbenchApp.openViewer(imgs, idx, {});
        return;
      }
      window.open(item.image_url, '_blank', 'noopener');
    });
    card.append(thumbBtn);
  }

  const body = el('div', 'lf-body');
  const st = STAGE_META[item.stage] || { label: item.stage || '处理中', cls: '' };
  const top = el('div', 'lf-top');
  top.append(
    el('span', `pill-badge ${st.cls}`, st.label),
    el('span', 'small muted', fmtClock(item.captured_at)),
  );
  body.append(top);

  const latency = [];
  if (item.ocr_ms) latency.push(`OCR ${item.ocr_ms}ms`);
  if (item.vlm_ms) latency.push(`VLM ${item.vlm_ms}ms`);
  if (latency.length) body.append(el('div', 'small muted', latency.join(' · ')));

  if (item.error) body.append(el('p', 'lf-err', item.error));
  else if (item.vlm_excerpt) body.append(el('p', 'lf-excerpt', item.vlm_excerpt));

  card.append(body);
  return card;
}

function renderLiveIntent(intent) {
  const card = $('#live-intent-card');
  const pmBox = $('#pm-intent-box');
  if (!intent || !intent.summary) {
    if (card) card.hidden = true;
    if (pmBox) pmBox.hidden = true;
    return;
  }
  const stageLabel = INTENT_STAGE[intent.stage] || '阶段未知';
  const confidence = typeof intent.confidence === 'number'
    ? `置信度 ${Math.round(intent.confidence * 100)}%` : '截图摘要';
  const metaText = `${stageLabel} · ${confidence} · 基于最近 ${intent.frame_count || 1} 帧 · 更新于 ${fmtClock(intent.updated_at)}`;

  if (card) {
    card.hidden = false;
    $('#live-intent-meta').textContent = metaText;
    $('#live-intent-summary').textContent = intent.summary;
    const tags = $('#live-intent-tags');
    tags.innerHTML = '';
    (intent.keywords || []).forEach((kw) => tags.append(el('span', 'chip-tag entity', kw)));
  }
  if (pmBox) {
    pmBox.hidden = false;
    $('#pm-intent-text').textContent = `${intent.summary}（${stageLabel} · ${confidence}）`;
    const tags = $('#pm-intent-tags');
    tags.innerHTML = '';
    (intent.keywords || []).forEach((kw) => tags.append(el('span', 'chip-tag entity', kw)));
  }
}

function renderLiveState(data) {
  const enabled = Boolean(data.live_ingest_enabled);
  if (statusEl) {
    statusEl.textContent = enabled
      ? (data.formal_watch_enabled ? '实时摄取与入库运行中' : '实时截屏与解析就绪')
      : '实时摄取待开启（点击「连接手机」自动启用）';
    statusEl.className = `pill-badge ${enabled ? 'ok' : ''}`;
  }
  const label = $('#live-anchor-label');
  if (label) label.textContent = data.anchor === 'latest_event' && data.view_as_of
    ? '历史回放 · ' + new Date(data.thread_as_of || data.view_as_of).toLocaleString('zh-CN') : '实时视角';
  L.intervalMs = Math.max(2000, (data.poll_seconds || 5) * 1000);

  const threads = data.intent_threads || [];
  const active = threads.filter((t) => t.id === data.active_intent_id);
  const suspended = threads.filter((t) => t.status === 'suspended');
  const deleted = data.deleted_intents || [];
  const transitions = data.recent_transitions || [];
  const activity = $('#live-trajectory-as-of');
  if (activity) activity.textContent = data.anchor === 'latest_event' && data.view_as_of
    ? '轨迹截至 ' + new Date(data.view_as_of).toLocaleString('zh-CN') : '';
  const frames = data.frames || [];

  if ($('#kpi-active')) $('#kpi-active').textContent = String(active.length);
  if ($('#kpi-suspended')) $('#kpi-suspended').textContent = String(suspended.length);
  if ($('#kpi-transitions')) $('#kpi-transitions').textContent = String(transitions.length);
  if ($('#kpi-frames')) $('#kpi-frames').textContent = String(frames.length);
  if ($('#live-suspended-count')) $('#live-suspended-count').textContent = String(suspended.length);
  if ($('#live-deleted-count')) $('#live-deleted-count').textContent = String(deleted.length);

  if (active.length) $('#live-active').replaceChildren(...active.map((t) => renderThreadCard(t, true)));
  else renderEmpty('#live-active', '暂无活动意图', '', true);

  if (suspended.length) $('#live-suspended').replaceChildren(...suspended.map((t) => renderThreadCard(t, false)));
  else renderEmpty('#live-suspended', '暂无挂起意图', '', true);

  if (deleted.length) $('#live-deleted').replaceChildren(...deleted.slice(0, 12).map((t) => renderThreadCard(t, false)));
  else renderEmpty('#live-deleted', '暂无已清理记录', '', true);

  if (transitions.length) $('#live-transitions').replaceChildren(...transitions.map(renderTransitionRow));
  else renderEmpty('#live-transitions', '暂无意图跃迁记录', '状态流转将在此实时呈现');

  if (frames.length) $('#live-frames').replaceChildren(...frames.map((f) => renderFrameCard(f, frames)));
  else renderEmpty('#live-frames', '暂无实时截图', '点击上方「连接手机」或「上传截图」开始');

  if (data.phone) updatePhoneUI(data.phone);
  renderLiveIntent(data.live_intent || (data.phone && data.phone.latest_intent));
  renderAggregationProgress(data.aggregation);
}

async function refreshLive() {
  if (!isLiveVisible() || L.controller) return;
  const current = new AbortController();
  L.controller = current;
  try {
    const mode = $('#live-anchor')?.value || 'auto';
    async function read(anchor) {
      const res = await fetch('/api/live/state?anchor=' + anchor, { signal: current.signal });
      if (!res.ok) throw new Error(String(res.status));
      return res.json();
    }
    let data = await read(mode === 'latest_event' ? mode : 'realtime');
    if (mode === 'auto' && !data.active_intent_id && !data.phone?.connected && data.data_end) {
      data = await read('latest_event');
    }
    if (isLiveVisible()) renderLiveState(data);
  } catch (err) {
    if (err.name !== 'AbortError' && statusEl) {
      statusEl.textContent = '实时状态暂不可用';
      statusEl.className = 'pill-badge warn';
    }
  } finally {
    if (L.controller === current) {
      L.controller = null;
      if (isLiveVisible() && pollToggle && pollToggle.checked) {
        L.timer = window.setTimeout(refreshLive, L.intervalMs);
      }
    }
  }
}

function syncLivePolling() {
  window.clearTimeout(L.timer);
  if (!isLiveVisible()) {
    L.controller?.abort();
    L.controller = null;
    return;
  }
  refreshSourceControls();
  refreshLive();
}

/* ------------------------------------------------------------------ 手机连接状态与采集控制 */
function updatePhoneUI(phone) {
  L.phone = { ...L.phone, ...(phone || {}) };
  const effectiveStatus = L.phone.status || 'disconnected';
  const interval = L.phone.interval_seconds || L.selectedInterval || 5;
  L.selectedInterval = interval;

  const btn = $('#phone-connect-btn');
  const label = $('#phone-connect-label');
  if (btn && label) {
    btn.classList.remove('is-waiting', 'is-live');
    if (effectiveStatus === 'capturing') {
      btn.classList.add('is-live');
      label.textContent = `手机已连接 · ${interval}s`;
    } else if (effectiveStatus === 'waiting') {
      btn.classList.add('is-waiting');
      label.textContent = `等待截图 · ${interval}s`;
    } else {
      label.textContent = '连接手机';
    }
  }

  const dot = $('#pm-dot');
  const stateText = $('#pm-state-text');
  const stateSub = $('#pm-state-sub');
  const framesBadge = $('#pm-frames-badge');
  const disconnectBtn = $('#pm-disconnect');
  const card = $('#phone-status-card');

  if (dot && stateText && stateSub) {
    dot.classList.remove('is-live', 'is-waiting');
    card?.classList.remove('is-live', 'is-waiting');
    if (effectiveStatus === 'capturing') {
      dot.classList.add('is-live');
      card?.classList.add('is-live');
      stateText.textContent = isLocalScreen ? `投屏实时采集中（每 ${interval} 秒）` : `手机已连接 · 实时接收中（${interval}s）`;
      stateSub.textContent = L.phone.last_frame_at
        ? `最近一帧：${fmtClock(L.phone.last_frame_at)} · OCR 与意图分析自动运行`
        : '画面稳定传输中，系统正在自动分析当前意图';
    } else if (effectiveStatus === 'waiting') {
      dot.classList.add('is-waiting');
      card?.classList.add('is-waiting');
      stateText.textContent = `服务端已就绪 · 等待手机截图（间隔 ${interval}s）`;
      stateSub.textContent = L.phone.last_error || '请在电脑端运行桥接命令，或切换到「投屏窗口实时采集」';
    } else {
      stateText.textContent = '未连接手机';
      stateSub.textContent = '选择采集间隔并连接手机，即可实时截屏并分析用户意图';
    }
  }
  if (framesBadge) {
    const cnt = Math.max(L.localFrames, L.phone.session_frames || 0);
    framesBadge.textContent = `${cnt} 帧`;
    framesBadge.className = `pill-badge ${cnt > 0 ? 'ok' : ''}`;
  }
  if (disconnectBtn) {
    disconnectBtn.hidden = effectiveStatus === 'disconnected';
  }

  $$('#pm-intervals .interval-btn').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.interval) === interval);
  });
  updateBridgeHelpers(interval);

  const usbBtn = $('#pm-start-usb');
  const usbNote = $('#pm-usb-note');
  if (usbBtn && usbNote) {
    const devs = L.phone.usb_devices || [];
    if (L.phone.usb_tool && devs.length) {
      usbBtn.hidden = false;
      usbNote.textContent = `服务端本机已检测到 ${L.phone.usb_tool.toUpperCase()} 设备：${devs.join(', ')}`;
    } else {
      usbBtn.hidden = true;
      usbNote.textContent = L.phone.last_error || '若手机连在你的个人电脑上，直接运行上方 PowerShell 命令即可推送到本服务。';
    }
  }

  renderLiveIntent(L.phone.latest_intent);
}

function updateBridgeHelpers(interval) {
  const origin = window.location.origin;
  const quote = (value) => "'" + String(value).replaceAll("'", "''") + "'";
  const device = L.phone.device_id ? ' -DeviceId ' + quote(L.phone.device_id) : '';
  const cmd = `.\\scripts\\live_capture_upload.ps1 -ApiBaseUrl ${quote(origin)} -IntervalSeconds ${interval} -FollowPhoneSession${device}`;
  const cmdEl = $('#pm-bridge-cmd');
  if (cmdEl) cmdEl.textContent = cmd;
  const dl = $('#pm-download-script');
  if (dl) dl.href = `/api/live/phone/script?interval=${interval}&base_url=${encodeURIComponent(origin)}`;
}

async function pollPhoneStatus() {
  const stream = L.stream;
  const connectedAt = L.phone.connected_at;
  try {
    const data = await apiJson('/api/live/phone/status');
    if (stream !== L.stream || connectedAt !== L.phone.connected_at) return;
    if (L.stream && (!data.connected || data.mode !== 'screen' || data.connected_at !== L.screenConnectedAt)) {
      await stopScreenCapture(false);
    }
    updatePhoneUI(data);
  } catch {
    // ignore background errors
  }
}

async function changeInterval(sec) {
  if (L.changingInterval) return;
  L.changingInterval = true;
  try {
    const data = await apiJson('/api/live/phone/interval', {
      method: 'POST', body: { interval_seconds: sec },
    });
    updatePhoneUI(data);
    if (L.stream) scheduleNextScreenCapture();
    toast(`截图采集间隔已切换为 ${sec} 秒`);
  } catch (error) {
    toast(`无法更改采集间隔：${error.message}`);
  } finally {
    L.changingInterval = false;
  }
}

function switchPhoneMode(mode) {
  L.selectedMode = mode;
  $$('#pm-modes .subtab').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
  $('#pm-mode-screen').hidden = mode !== 'screen';
  $('#pm-mode-bridge').hidden = mode !== 'bridge';
}

/* ------------------------------------------------------------------ 浏览器投屏/窗口实时采集 */
async function startScreenCapture() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
    toast('当前浏览器不支持窗口捕获，请使用右侧「USB / HDC 手机直连」方式');
    switchPhoneMode('bridge');
    return;
  }
  if (L.startingScreen || L.stream) return;
  L.startingScreen = true;
  let stream;
  let connected = false;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: { ideal: 2, max: 5 } }, audio: false,
    });
    const track = stream.getVideoTracks()[0];
    if (!track || track.readyState !== 'live') return;
    const phoneData = await apiJson('/api/live/phone/connect', {
      method: 'POST', body: { mode: 'screen', interval_seconds: L.selectedInterval },
    });
    connected = true;
    L.stream = stream;
    L.screenConnectedAt = phoneData.connected_at;
    L.localFrames = 0;
    track.addEventListener('ended', () => { if (L.stream === stream) stopScreenCapture(true); });
    if (track.readyState !== 'live') {
      await stopScreenCapture(true);
      return;
    }
    const video = $('#pm-video');
    video.srcObject = stream;
    $('#pm-preview-wrap').hidden = false;
    await video.play();
    if (L.stream !== stream) return;
    $('#pm-start-screen').hidden = true;
    $('#pm-stop-screen').hidden = false;
    updatePhoneUI(phoneData);
    window.clearTimeout(L.captureTimer);
    L.captureTimer = window.setTimeout(captureAndUploadScreenFrame, 500);
  } catch (err) {
    if (connected) await stopScreenCapture(true);
    if (err.name !== 'NotAllowedError') toast(`启动采集失败：${err.message}`);
  } finally {
    if (stream && L.stream !== stream) stream.getTracks().forEach((track) => track.stop());
    L.startingScreen = false;
  }
}

function scheduleNextScreenCapture() {
  window.clearTimeout(L.captureTimer);
  if (!L.stream) return;
  L.captureTimer = window.setTimeout(() => captureAndUploadScreenFrame(), L.selectedInterval * 1000);
}

async function captureAndUploadScreenFrame() {
  if (!L.stream || L.capturingFrame) return;
  const video = $('#pm-video');
  if (!video || !video.videoWidth || !video.videoHeight) {
    scheduleNextScreenCapture();
    return;
  }
  const stream = L.stream;
  const controller = new AbortController();
  L.captureRequest = controller;
  L.capturingFrame = true;
  try {
    const maxW = 1080;
    const scale = video.videoWidth > maxW ? maxW / video.videoWidth : 1;
    L.canvas.width = Math.round(video.videoWidth * scale);
    L.canvas.height = Math.round(video.videoHeight * scale);
    const ctx2d = L.canvas.getContext('2d');
    ctx2d.drawImage(video, 0, 0, L.canvas.width, L.canvas.height);
    const blob = await new Promise((resolve) => L.canvas.toBlob(resolve, 'image/jpeg', 0.88));
    if (blob && L.stream === stream) {
      const nowIso = new Date().toISOString();
      const fname = `screen_${Date.now()}_${Math.random().toString(36).slice(2, 6)}.jpg`;
      const res = await fetch(`/api/live/screenshots/${fname}?captured_at=${encodeURIComponent(nowIso)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'image/jpeg' },
        body: blob,
        signal: controller.signal,
      });
      const data = await res.json().catch(() => ({}));
      if (L.stream !== stream) return;
      if (res.ok) {
        L.localFrames += 1;
        const meta = $('#pm-preview-meta');
        if (meta) {
          const st = STAGE_META[data.stage]?.label || data.stage || '已上传';
          meta.textContent = `已采集第 ${L.localFrames} 帧 · ${fmtClock(nowIso)} · ${st}`;
        }
        updatePhoneUI({ ...L.phone, status: 'capturing', last_frame_at: nowIso, session_frames: L.localFrames });
        if (isLiveVisible()) refreshLive();
      } else {
        $('#pm-preview-meta').textContent = `上传失败 · ${typeof data.detail === 'string' ? data.detail : res.status}`;
      }
    }
  } catch (err) {
    if (err.name !== 'AbortError') $('#pm-preview-meta').textContent = '截图上传失败，将继续重试';
  } finally {
    L.captureRequest = null;
    L.capturingFrame = false;
    if (L.stream) scheduleNextScreenCapture();
  }
}

async function stopScreenCapture(notifyServer = true) {
  window.clearTimeout(L.captureTimer);
  L.captureTimer = null;
  const stream = L.stream;
  L.stream = null;
  L.screenConnectedAt = null;
  L.captureRequest?.abort();
  if (stream) stream.getTracks().forEach((t) => t.stop());
  const video = $('#pm-video');
  if (video) video.srcObject = null;
  if ($('#pm-preview-wrap')) $('#pm-preview-wrap').hidden = true;
  if ($('#pm-start-screen')) $('#pm-start-screen').hidden = false;
  if ($('#pm-stop-screen')) $('#pm-stop-screen').hidden = true;
  if (notifyServer) {
    try {
      const data = await apiJson('/api/live/phone/disconnect', { method: 'POST' });
      updatePhoneUI(data);
    } catch {
      updatePhoneUI({ status: 'disconnected', connected: false });
    }
    toast('已停止手机实时采集');
  }
}

async function triggerAnalyze(silent = false) {
  try {
    const data = await apiJson('/api/live/phone/analyze', { method: 'POST' });
    if (data.phone) updatePhoneUI(data.phone);
    renderLiveIntent(data.live_intent);
    if (!silent) {
      toast(data.live_intent ? '已更新实时意图分析' : '暂无已解析的实时截图，请先采集或上传截图');
    }
  } catch (err) {
    if (!silent) toast(`分析失败：${err.message}`);
  }
}

/* ------------------------------------------------------------------ 事件绑定 */
function bindLiveAndPhone() {
  $('#live-anchor')?.addEventListener('change', () => {
    L.controller?.abort();
    L.controller = null;
    syncLivePolling();
  });
  $('#live-reanalyze')?.addEventListener('click', async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    resultEl.textContent = '模型正在归纳最近的活动记录…';
    try {
      const data = await apiJson('/api/live/reanalyze', { method: 'POST' });
      resultEl.textContent = data.published
        ? '已更新回放 · ' + data.model_sessions + ' 个模型会话，' + data.model_transitions + ' 条模型跃迁'
        : '本次没有生成新的模型结果';
      if (data.published) {
        $('#live-anchor').value = 'latest_event';
        window.dispatchEvent(new Event('workbench:memory-updated'));
      }
      syncLivePolling();
    } catch (err) {
      resultEl.textContent = '归纳失败：' + err.message;
    } finally {
      button.disabled = false;
    }
  });
  if ($('#side-source-jump')) {
    $('#side-source-jump').addEventListener('click', () => {
      if (window.ProfileUI) window.ProfileUI.switchView('now');
      window.dispatchEvent(new CustomEvent('workbench:now-subtab', { detail: { subtab: 'live' } }));
    });
  }
  if ($('#phone-connect-btn')) {
    $('#phone-connect-btn').addEventListener('click', () => {
      pollPhoneStatus();
      showModal('phone-modal');
    });
  }
  if ($('#live-phone-btn')) {
    $('#live-phone-btn').addEventListener('click', () => {
      pollPhoneStatus();
      showModal('phone-modal');
    });
  }
  $$('#pm-intervals .interval-btn').forEach((btn) => {
    btn.addEventListener('click', () => changeInterval(Number(btn.dataset.interval)));
  });
  $$('#pm-modes .subtab').forEach((btn) => {
    btn.addEventListener('click', () => switchPhoneMode(btn.dataset.mode));
  });
  if ($('#pm-start-screen')) $('#pm-start-screen').addEventListener('click', startScreenCapture);
  if ($('#pm-stop-screen')) $('#pm-stop-screen').addEventListener('click', () => stopScreenCapture(true));

  if ($('#pm-start-bridge')) {
    $('#pm-start-bridge').addEventListener('click', async () => {
      try {
        const data = await apiJson('/api/live/phone/connect', {
          method: 'POST',
          body: { mode: 'bridge', interval_seconds: L.selectedInterval },
        });
        updatePhoneUI(data);
        toast(`服务端实时接收已开启（${L.selectedInterval}s 间隔），请在电脑运行采集命令`);
        if (isLiveVisible()) refreshLive();
      } catch (err) {
        toast(`开启失败：${err.message}`);
      }
    });
  }
  if ($('#pm-start-usb')) {
    $('#pm-start-usb').addEventListener('click', async () => {
      try {
        const data = await apiJson('/api/live/phone/connect', {
          method: 'POST',
          body: { mode: 'usb', interval_seconds: L.selectedInterval },
        });
        updatePhoneUI(data);
        toast('已启动服务端 USB 手机实时采集');
      } catch (err) {
        toast(`USB 启动失败：${err.message}`);
      }
    });
  }
  if ($('#pm-copy-cmd')) {
    $('#pm-copy-cmd').addEventListener('click', async () => {
      const cmd = $('#pm-bridge-cmd')?.textContent || '';
      try {
        await navigator.clipboard.writeText(cmd);
        toast('已复制采集命令');
      } catch {
        toast('复制失败，请手动选中复制');
      }
    });
  }
  if ($('#pm-disconnect')) {
    $('#pm-disconnect').addEventListener('click', async () => {
      await stopScreenCapture(false);
      try {
        const data = await apiJson('/api/live/phone/disconnect', { method: 'POST' });
        updatePhoneUI(data);
        toast('已断开手机连接');
      } catch (err) {
        toast(`断开失败：${err.message}`);
      }
    });
  }
  if ($('#pm-open-live')) {
    $('#pm-open-live').addEventListener('click', () => {
      closeModal('phone-modal');
      if (window.ProfileUI) window.ProfileUI.switchView('now');
      window.dispatchEvent(new CustomEvent('workbench:now-subtab', { detail: { subtab: 'live' } }));
    });
  }
  if ($('#pm-analyze-btn')) $('#pm-analyze-btn').addEventListener('click', () => triggerAnalyze(false));
  if ($('#live-analyze-now')) $('#live-analyze-now').addEventListener('click', () => triggerAnalyze(false));

  if (uploadBtn && fileInput) {
    uploadBtn.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', async () => {
      const image = fileInput.files[0];
      if (!image) return;
      uploadBtn.disabled = true;
      try {
        // 若实时摄取尚未开启，自动开启以便测试截图立即生效
        if (!L.phone.connected) {
          await apiJson('/api/live/phone/connect', {
            method: 'POST',
            body: { mode: 'bridge', interval_seconds: L.selectedInterval },
          });
        }
        const time = encodeURIComponent(new Date().toISOString());
        const suffix = image.type === 'image/png' ? '.png' : '.jpg';
        const filename = `manual-${Date.now()}-${Math.random().toString(36).slice(2, 8)}${suffix}`;
        const res = await fetch(`/api/live/screenshots/${filename}?captured_at=${time}`, {
          method: 'POST',
          headers: { 'Content-Type': image.type || 'image/png' },
          body: image,
        });
        const data = await res.json().catch(() => ({}));
        if (resultEl) {
          resultEl.textContent = res.ok
            ? `已提交 · ${STAGE_META[data.stage]?.label || data.stage}`
            : `上传失败 · ${typeof data.detail === 'string' ? data.detail : res.status}`;
        }
      } catch {
        if (resultEl) resultEl.textContent = '上传失败，请重试';
      } finally {
        fileInput.value = '';
        uploadBtn.disabled = false;
        syncLivePolling();
      }
    });
  }

  if (pollToggle) pollToggle.addEventListener('change', syncLivePolling);
  document.addEventListener('visibilitychange', syncLivePolling);
  window.addEventListener('workbench:view', syncLivePolling);
  window.addEventListener('workbench:now-subtab', syncLivePolling);
  if (nowPanel) new MutationObserver(syncLivePolling).observe(nowPanel, { attributes: true, attributeFilter: ['class'] });
  if (livePanel) new MutationObserver(syncLivePolling).observe(livePanel, { attributes: true, attributeFilter: ['hidden', 'class'] });
}

bindLiveAndPhone();
refreshSourceControls();
pollPhoneStatus();
window.setInterval(pollPhoneStatus, 10000);
syncLivePolling();
