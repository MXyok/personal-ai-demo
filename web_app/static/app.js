/* 用户近期行为检索与问答 Web 前端（同源、无外部依赖）。 */
'use strict';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const state = {
  capabilities: null,
  conversations: [],
  conversationId: null,
  conversation: null,
  filters: { preset: '24h', presetExplicit: false, device_ids: [], start: null, end: null },
  active: null,
  viewer: { frames: [], index: 0, eventVersionId: null, factId: null, originalLoaded: false, zoom: 1 },
  eventCache: new Map(),
  feedbackTarget: null,
  confirmAction: null,
  restoring: false,
};

const STAGE_ORDER = ['plan', 'cards', 'verify', 'answer'];
const STAGE_LABELS = { plan: '理解与检索', cards: '事件卡', verify: '证据核对', answer: '回答与引用' };

function escapeHtml(text) {
  return String(text == null ? '' : text)
    .split('&').join('&amp;').split('<').join('&lt;').split('>').join('&gt;')
    .split('"').join('&quot;').split("'").join('&#39;');
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

function toast(message, ms = 2600) {
  const node = $('#toast');
  node.textContent = message;
  node.classList.add('show');
  window.clearTimeout(toast._timer);
  toast._timer = window.setTimeout(() => node.classList.remove('show'), ms);
}

function formatTime(iso, withSeconds = false) {
  if (!iso) return '未知时间';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(iso);
  const now = new Date();
  const sameDay = date.toDateString() === now.toDateString();
  const opts = sameDay
    ? { hour: '2-digit', minute: '2-digit', hour12: false }
    : { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false };
  if (withSeconds) opts.second = '2-digit';
  return new Intl.DateTimeFormat('zh-CN', opts).format(date);
}

function formatDateTime(iso) {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(iso);
  return new Intl.DateTimeFormat('zh-CN', {
    year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',
    hour12: false,
  }).format(date);
}

function formatDuration(ms) {
  if (ms == null || Number.isNaN(Number(ms))) return '—';
  const value = Number(ms);
  return value < 1000 ? `${value} ms` : `${(value / 1000).toFixed(1)} s`;
}

function formatRange(start, end) {
  if (!start && !end) return '全部已有记录';
  if (!start) return `至 ${formatDateTime(end)}`;
  if (!end) return `${formatDateTime(start)} 起`;
  return `${formatDateTime(start)} ~ ${formatDateTime(end)}`;
}

function makeRequestId() {
  // HTTP 局域网页面不是 secure context，部分手机浏览器没有 crypto.randomUUID。
  // 优先用安全随机数，缺失时用时间+Math.random 生成 RFC4122 v4 形状的幂等键。
  try {
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
      return crypto.randomUUID();
    }
  } catch (_) { /* fall through */ }
  const bytes = new Uint8Array(16);
  try {
    if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
      crypto.getRandomValues(bytes);
    } else {
      for (let i = 0; i < bytes.length; i += 1) bytes[i] = Math.floor(Math.random() * 256);
    }
  } catch (_) {
    for (let i = 0; i < bytes.length; i += 1) bytes[i] = Math.floor(Math.random() * 256);
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

async function api(path, options = {}) {
  const init = { headers: { 'Content-Type': 'application/json' }, ...options };
  if (init.body && typeof init.body !== 'string') init.body = JSON.stringify(init.body);
  const response = await fetch(path, init);
  let data = null;
  try { data = await response.json(); } catch (_) { /* ignore */ }
  if (!response.ok) {
    const err = new Error((data && data.message) || `HTTP ${response.status}`);
    err.status = response.status;
    err.data = data;
    throw err;
  }
  return data;
}

/* ------------------------------------------------------------------ 初始化 */
async function init() {
  bindEvents();
  updateScope();
  try {
    await Promise.all([loadCapabilities(), loadConversations()]);
  } catch (error) {
    toast(`初始化失败：${error.message}`, 5000);
  }
  await restoreActiveRequest();
  const last = localStorage.getItem('retrieval.lastConversation');
  if (!state.conversationId && last && state.conversations.some((item) => item.conversation_id === last)) {
    try { await openConversation(last); } catch (_) { /* ignore */ }
  }
  autoResize();
}

async function loadCapabilities() {
  const data = await api('/api/capabilities');
  state.capabilities = data;
  $('#side-source').textContent = `${shortPath(data.source_db)} · ${data.source.device_id || '—'}`;
  $('#side-vector').textContent = data.source
    ? `已处理 seq ${data.source.stable_seq} / 导入 ${data.source.max_seq}`
    : '未知';
  $('#side-model').textContent = `${data.vlm_model}@${String((data.model_identity || {}).digest || '').slice(0, 8)}`;
  const sourceBadge = $('#badge-source');
  sourceBadge.className = 'badge optional ok';
  sourceBadge.querySelector('span:last-child').textContent =
    `${data.source.device_id || '当前设备'} · 处理到 ${formatTime(data.source.data_end)}`;
  const modelBadge = $('#badge-model');
  const digest = String((data.model_identity || {}).digest || '');
  modelBadge.className = `badge ${digest ? 'ok' : 'warn'}`;
  modelBadge.querySelector('span:last-child').textContent = digest ? '指定 VLM 就绪' : '模型待确认';
  const notice = $('#notice');
  const notices = [...(data.notices || [])];
  if (data.is_acceptance_fixture) {
    notice.className = 'show danger';
  } else {
    notice.className = notices.length ? 'show' : '';
  }
  notice.textContent = notices.join(' ');
  if (data.default_device_id) {
    state.filters.device_ids = [data.default_device_id];
  }
  const select = $('#device-select');
  select.innerHTML = '';
  const current = el('option', '', `当前设备 · ${data.source.device_id || data.default_device_id || '—'}`);
  current.value = data.default_device_id || data.source.device_id || '';
  select.append(current);
  const all = el('option', '', '所有设备');
  all.value = '__all__';
  select.append(all);
  select.value = current.value;
  $('#scope-summary').textContent =
    `源库 ${shortPath(data.source_db)}，数据时段 ${formatDateTime(data.source.data_start)} ~ ${formatDateTime(data.source.data_end)}；` +
    `已处理到 seq ${data.source.stable_seq}，另有 ${data.source.unprocessed_frames} 帧待聚合。` +
    (data.is_acceptance_fixture ? ' 当前为验收片段库，不是持续采集的手机源。' : '');
  renderExamples(data.examples || []);
  updateScope();
}

function renderExamples(examples) {
  const box = $('#examples');
  box.innerHTML = '';
  examples.forEach((question) => {
    const button = el('button', 'example', question);
    button.addEventListener('click', () => {
      $('#question').value = question;
      autoResize();
      sendCurrentQuestion();
    });
    box.append(button);
  });
}

function shortPath(path) {
  if (!path) return '—';
  const parts = String(path).split('/');
  return parts[parts.length - 1] || path;
}

async function loadConversations() {
  const data = await api('/api/conversations');
  state.conversations = data.conversations || [];
  renderConversations();
}

function renderConversations() {
  const list = $('#conversation-list');
  list.innerHTML = '';
  if (!state.conversations.length) {
    list.append(el('div', 'small', '还没有会话。直接在下方提问即可。'));
    list.lastChild.style.padding = '10px 12px';
    return;
  }
  state.conversations.forEach((conv) => {
    const button = el('button', 'conv-item');
    if (conv.conversation_id === state.conversationId) button.classList.add('active');
    const title = el('span', 'conv-title', conv.title || '新对话');
    const time = el('span', 'conv-time', formatTime(conv.updated_at));
    button.append(title, time);
    button.addEventListener('click', () => openConversation(conv.conversation_id));
    list.append(button);
  });
}

async function openConversation(conversationId) {
  if (!conversationId) return;
  state.conversationId = conversationId;
  localStorage.setItem('retrieval.lastConversation', conversationId);
  renderConversations();
  const data = await api(`/api/conversations/${conversationId}/messages`);
  state.conversation = data.conversation;
  $('#conversation-title').textContent = data.conversation.title || '会话';
  $('#header-subtitle').textContent =
    `${data.conversation.message_count || 0} 条消息 · 只读事件库 · 引用绑定版本`;
  const messages = $('#messages');
  messages.innerHTML = '';
  const hasMessages = (data.messages || []).length > 0;
  $('#empty-state').style.display = hasMessages ? 'none' : '';
  (data.messages || []).forEach((message) => messages.append(renderStoredMessage(message)));
  closeSidebar();
  scrollToBottom(true);
}

async function newConversation() {
  try {
    const conv = await api('/api/conversations', { method: 'POST', body: { title: '新对话' } });
    state.conversations.unshift(conv);
    state.conversationId = conv.conversation_id;
    state.conversation = conv;
    localStorage.setItem('retrieval.lastConversation', conv.conversation_id);
    renderConversations();
    $('#messages').innerHTML = '';
    $('#empty-state').style.display = '';
    $('#conversation-title').textContent = '新的查询';
    $('#header-subtitle').textContent = '只读对接事件库 · 证据来自原始截图';
    closeSidebar();
    $('#question').focus();
  } catch (error) {
    toast(`创建会话失败：${error.message}`);
  }
}

function confirmDialog(text, onConfirm) {
  $('#confirm-text').textContent = text;
  state.confirmAction = onConfirm;
  showModal('confirm-modal');
}

async function deleteConversation(conversationId) {
  confirmDialog('删除这个会话？消息、回答、引用和请求审计会被清除；事件、截图和已提交反馈不会删除。', async () => {
    try {
      await api(`/api/conversations/${conversationId}`, { method: 'DELETE' });
      state.conversations = state.conversations.filter((item) => item.conversation_id !== conversationId);
      if (state.conversationId === conversationId) {
        localStorage.removeItem('retrieval.lastConversation');
        state.conversationId = null;
        state.conversation = null;
        $('#messages').innerHTML = '';
        $('#empty-state').style.display = '';
        $('#conversation-title').textContent = '新的查询';
      }
      renderConversations();
      toast('会话已删除');
      closeModal('confirm-modal');
    } catch (error) {
      toast(`删除失败：${error.message}`);
    }
  });
}

/* ------------------------------------------------------------------ 提问 */
function buildFilters() {
  const filters = {};
  if (state.filters.presetExplicit && state.filters.preset && state.filters.preset !== 'auto') {
    filters.preset = state.filters.preset;
  }
  if (state.filters.preset === 'custom') {
    if (!state.filters.start || !state.filters.end) throw new Error('请先填写自定义开始和结束时间');
    filters.start = state.filters.start;
    filters.end = state.filters.end;
  }
  if (state.filters.device_ids && state.filters.device_ids.length) {
    filters.device_ids = state.filters.device_ids;
  } else {
    filters.all_devices = true;
  }
  return filters;
}

async function sendCurrentQuestion() {
  const input = $('#question');
  const question = input.value.trim();
  if (!question) return;
  if (state.active && !state.active.done) {
    toast('当前问题还在处理，请等它完成或取消。');
    return;
  }
  let filters;
  try { filters = buildFilters(); } catch (error) { toast(error.message); return; }
  if (!state.conversationId) {
    try {
      const conv = await api('/api/conversations', { method: 'POST', body: { title: '新对话' } });
      state.conversations.unshift(conv);
      state.conversationId = conv.conversation_id;
      localStorage.setItem('retrieval.lastConversation', conv.conversation_id);
      renderConversations();
    } catch (error) { toast(`创建会话失败：${error.message}`); return; }
  }
  input.value = '';
  autoResize();
  $('#empty-state').style.display = 'none';
  const t0 = performance.now();
  appendUserMessage(question, new Date().toISOString());
  const assistant = appendAssistantPlaceholder(t0);
  state.active = {
    requestId: null,
    conversationId: state.conversationId,
    t0,
    assistant,
    snapshotId: null,
    cards: [],
    total: 0,
    cursor: 0,
    lastSeq: 0,
    done: false,
    source: null,
  };
  setSending(true);
  try {
    const response = await api(`/api/conversations/${state.conversationId}/queries`, {
      method: 'POST',
      body: {
        question,
        client_request_id: makeRequestId(),
        timezone: 'Asia/Shanghai',
        filters,
      },
    });
    state.active.requestId = response.request_id;
    assistant.dataset.requestId = response.request_id;
    assistant.dataset.userMessageId = response.user_message_id || '';
    localStorage.setItem('retrieval.activeRequest', JSON.stringify({
      requestId: response.request_id, conversationId: state.conversationId, t0,
    }));
    subscribeRequest(response.request_id);
  } catch (error) {
    showAssistantError(assistant, `发送失败：${error.message}`);
    finishActive();
  }
}

function appendUserMessage(text, iso) {
  const wrapper = el('div', 'message user');
  const bubble = el('div', 'user-bubble');
  bubble.append(el('div', '', text));
  const meta = el('div', 'meta', formatTime(iso, true));
  bubble.append(meta);
  wrapper.append(bubble);
  $('#messages').append(wrapper);
  scrollToBottom();
  return wrapper;
}

function appendStatementMessage(text, iso) {
  const wrapper = el('div', 'message user');
  const bubble = el('div', 'statement-bubble');
  bubble.append(el('b', '', '用户补充（非截图事实）'));
  const body = el('div', '', text);
  body.style.marginTop = '3px';
  bubble.append(body, el('div', 'meta', formatTime(iso, true)));
  wrapper.append(bubble);
  $('#messages').append(wrapper);
  scrollToBottom();
  return wrapper;
}

function appendAssistantPlaceholder(t0) {
  const wrapper = el('div', 'message assistant');
  wrapper.dataset.t0 = String(t0);
  const avatar = el('div', 'avatar', 'AI');
  const body = el('div', 'assistant-body');
  const progress = el('div', 'progress');
  STAGE_ORDER.forEach((stage) => {
    const chip = el('span', 'stage');
    chip.dataset.stage = stage;
    chip.append(el('span', '', STAGE_LABELS[stage]));
    progress.append(chip);
  });
  const time = el('span', 'progress-time', '已用 0.0 s');
  progress.append(time);
  const cancel = el('button', 'link', '取消');
  cancel.style.marginLeft = '2px';
  cancel.addEventListener('click', async () => {
    if (!wrapper.dataset.requestId) { toast('请求尚未创建'); return; }
    try {
      await api(`/api/requests/${wrapper.dataset.requestId}/cancel`, { method: 'POST', body: {} });
      toast('已请求取消；已产生的内容会保留。');
    } catch (error) { toast(`取消失败：${error.message}`); }
  });
  progress.append(cancel);
  const cards = el('div', 'cards-wrap');
  const answer = el('div', 'answer-block');
  answer.style.display = 'none';
  const text = el('div', 'answer-text');
  const meta = el('div', 'answer-meta');
  const cites = el('div', 'citations');
  answer.append(text, cites, meta);
  body.append(progress, cards, answer);
  wrapper.append(avatar, body);
  $('#messages').append(wrapper);
  scrollToBottom();
  const timer = window.setInterval(() => {
    if (state.active && state.active.done) { window.clearInterval(timer); return; }
    time.textContent = `已用 ${((performance.now() - t0) / 1000).toFixed(1)} s`;
  }, 100);
  wrapper._timer = timer;
  return wrapper;
}

function setSending(sending) {
  const button = $('#send-button');
  button.disabled = sending;
  button.textContent = sending ? '…' : '↑';
}

function markStage(assistant, stage, mode) {
  const chip = assistant.querySelector(`.stage[data-stage="${stage}"]`);
  if (!chip) return;
  chip.classList.remove('active', 'done');
  if (mode) chip.classList.add(mode);
  if (stage === 'plan') {
    const idx = STAGE_ORDER.indexOf('plan');
    for (let i = idx + 1; i < STAGE_ORDER.length; i += 1) {
      const next = assistant.querySelector(`.stage[data-stage="${STAGE_ORDER[i]}"]`);
      if (next && next.classList.contains('active')) next.classList.remove('active');
    }
  }
}

function subscribeRequest(requestId) {
  const active = state.active;
  if (!active) return;
  const url = `/api/requests/${requestId}/events?after=${active.lastSeq || 0}`;
  const source = new EventSource(url);
  active.eventSource = source;
  source.addEventListener('open', () => { active.reconnecting = false; });
  source.addEventListener('status', (event) => {
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    handleStatus(data);
  });
  source.addEventListener('cards', (event) => {
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    handleCards(data);
  });
  source.addEventListener('answer_delta', (event) => {
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    handleDelta(data);
  });
  source.addEventListener('citations', (event) => {
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    handleCitations(data);
  });
  source.addEventListener('clarification', (event) => {
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    handleClarification(data);
  });
  source.addEventListener('warning', (event) => {
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    showWarning(active.assistant, data.message || data.warning || '有警告');
  });
  source.addEventListener('error', (event) => {
    if (!event.data) return;
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    showAssistantError(active.assistant, data.message || '请求失败', data.retryable);
  });
  source.addEventListener('canceled', (event) => {
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    showWarning(active.assistant, data.message || '请求已取消');
  });
  source.addEventListener('done', (event) => {
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    finishActive(data);
  });
  source.onerror = () => {
    if (!active.done) {
      showWarning(active.assistant, 'SSE 连接中断，正在自动重连；已收到的卡片和文字不会重复。');
    }
  };
}

function handleStatus(data) {
  const active = state.active;
  if (!active) return;
  const stage = data.stage || '';
  if (['planning', 'indexing', 'retrieving'].includes(stage)) markStage(active.assistant, 'plan', 'active');
  if (stage === 'cards') markStage(active.assistant, 'cards', 'active');
  if (stage === 'verifying') markStage(active.assistant, 'verify', 'active');
  if (stage === 'done') markStage(active.assistant, 'answer', 'done');
  const label = data.label || stage;
  if (label) addStageNote(active.assistant, label, data.elapsed_ms);
}

function addStageNote(assistant, label, elapsedMs) {
  let note = assistant.querySelector('.stage-note');
  if (!note) {
    note = el('div', 'small muted');
    note.className = 'stage-note small muted';
    note.style.margin = '-4px 0 8px';
    assistant.querySelector('.progress').after(note);
  }
  note.textContent = `${label}${elapsedMs != null ? ` · 服务端 ${formatDuration(elapsedMs)}` : ''}`;
}

function handleCards(data) {
  const active = state.active;
  if (!active) return;
  active.snapshotId = data.query_snapshot_id;
  active.cards = data.cards || [];
  active.total = data.total_hits || 0;
  active.cursor = active.cards.length;
  active.source = data.source_watermarks || null;
  active.cardsMeta = data;
  markStage(active.assistant, 'plan', 'done');
  markStage(active.assistant, 'cards', 'done');
  markStage(active.assistant, 'verify', 'active');
  renderCardsSection(active.assistant, data.cards || [], data, active.cursor);
  updateScopeFromCoverage(data);
  scrollIfNearBottom();
}

function handleDelta(data) {
  const active = state.active;
  if (!active) return;
  const answer = active.assistant.querySelector('.answer-block');
  const text = active.assistant.querySelector('.answer-text');
  if (answer.style.display === 'none') {
    answer.style.display = '';
    text.textContent = '';
  }
  text.append(document.createTextNode(data.text || ''));
  const cursor = el('span', 'cursor');
  text.append(cursor);
  scrollIfNearBottom();
}

function handleCitations(data) {
  const active = state.active;
  if (!active) return;
  markStage(active.assistant, 'verify', 'done');
  markStage(active.assistant, 'answer', 'done');
  const answer = active.assistant.querySelector('.answer-block');
  answer.style.display = '';
  const text = active.assistant.querySelector('.answer-text');
  text.innerHTML = renderAnswerText(data.text || '', data.citations || []);
  const citeBox = active.assistant.querySelector('.citations');
  citeBox.innerHTML = '';
  (data.citations || []).forEach((citation) => {
    citeBox.append(renderCitationChip(citation, active));
  });
  renderAnswerMeta(active.assistant, data);
  if (data.warning) showWarning(active.assistant, data.warning);
  active.assistant.querySelectorAll('.card').forEach((cardEl) => {
    const eventId = cardEl.dataset.eventId;
    const cited = (data.citations || []).some((item) => item.event_id === eventId);
    if (cited) {
      const badge = cardEl.querySelector('.verification-badge');
      if (badge) { badge.textContent = '已核对'; badge.className = 'mini ok'; }
    }
  });
  scrollIfNearBottom();
}

function renderAnswerText(text, citations) {
  const escaped = escapeHtml(text);
  const byMarker = new Map(citations.map((item) => [item.marker, item]));
  return escaped.replace(/\[([EFVP]\d{1,3})\]/g, (whole, marker) => {
    const citation = byMarker.get(marker);
    if (!citation) return whole;
    const cls = citation.type === 'fact' ? 'fact'
      : citation.type === 'frame' ? 'frame'
        : citation.type === 'profile' || citation.type === 'profile_memory' ? 'profile' : '';
    return `<button class="cite ${cls}" data-marker="${escapeHtml(marker)}">${escapeHtml(marker)}</button>`;
  });
}

function renderCitationChip(citation, active) {
  const button = el('button', `cite ${citation.type === 'fact' ? 'fact' : citation.type === 'frame' ? 'frame' : citation.type === 'profile' || citation.type === 'profile_memory' ? 'profile' : ''}`);
  button.textContent = citation.marker;
  button.title = citation.type === 'event' ? '打开事件'
    : citation.type === 'fact' ? '定位匹配事实'
      : citation.type === 'profile' ? '打开画像结论版本与证据'
        : citation.type === 'profile_memory' ? '打开用户记忆'
          : '打开命中截图';
  button.addEventListener('click', () => openCitation(citation, active));
  return button;
}

function renderAnswerMeta(assistant, data) {
  const meta = assistant.querySelector('.answer-meta');
  meta.innerHTML = '';
  const status = el('span', 'badge', verificationLabel(data.verification_status));
  status.className = `badge ${data.verification_status === 'verified' ? 'ok' : data.verification_status === 'fallback' || data.verification_status === 'unverified' ? 'warn' : ''}`;
  meta.append(status);
  const mode = data.mode === 'vlm' ? 'VLM 核对' : data.mode === 'fallback' ? '降级回答' : data.mode === 'no_hit' ? '无命中' : data.mode || '—';
  meta.append(el('span', '', `${mode} · ${data.model || ''}`));
  if (data.model_digest) meta.append(el('span', '', `digest ${String(data.model_digest).slice(0, 10)}…`));
  if (data.elapsed_ms != null) meta.append(el('span', '', `回答 ${formatDuration(data.elapsed_ms)}`));
  if (data.images) meta.append(el('span', '', `核对截图 ${data.images} 张`));
  if (data.context_stats) {
    meta.append(el('span', '', `事件 ${data.context_stats.events || 0} · 事实 ${data.context_stats.facts || 0}`));
  }
  if (data.prompt_version) meta.append(el('span', '', `${data.prompt_version} / ${String(data.prompt_sha256 || '').slice(0, 8)}`));
  const actions = el('div', 'answer-actions');
  const feedback = el('button', 'link', '标错/补充');
  feedback.addEventListener('click', () => openFeedback(assistant));
  const rerun = el('button', 'link', '按最新记录重查');
  rerun.addEventListener('click', () => rerunRequest(assistant.dataset.requestId));
  actions.append(feedback, rerun);
  meta.append(actions);
  assistant._answerMeta = data;
}

function verificationLabel(status) {
  const map = {
    verified: '已核对（模型+截图）',
    source_confirmed: '源事实（未做截图核对）',
    partial: '部分已核对',
    unverified: '未核对',
    fallback: '降级回答（未完成模型核对）',
    no_hit: '无命中',
    clarifying: '等待选择指代对象',
  };
  return map[status] || status || '—';
}

function handleClarification(data) {
  const active = state.active;
  if (!active) return;
  markStage(active.assistant, 'plan', 'done');
  const box = el('div', 'clarify');
  box.append(el('h4', '', data.reason || '请选择要指代的对象'));
  const grid = el('div', 'clarify-grid');
  (data.candidates || []).forEach((candidate) => {
    const button = el('button', 'clarify-card');
    const frame = (candidate.frames || [])[0];
    const img = el('img');
    img.alt = '';
    img.loading = 'lazy';
    img.src = frame ? frame.thumb_url : '';
    img.addEventListener('error', () => { img.style.visibility = 'hidden'; });
    const info = el('span');
    info.append(el('b', '', `#${candidate.rank} ${formatTime(candidate.observed_time)}`));
    info.append(el('div', '', candidate.summary || candidate.event_id || ''));
    button.append(img, info);
    button.addEventListener('click', () => selectClarification(data, candidate, box));
    grid.append(button);
  });
  box.append(grid);
  active.assistant.querySelector('.cards-wrap').append(box);
  scrollIfNearBottom();
}

async function selectClarification(data, candidate, box) {
  const active = state.active;
  if (!active || !active.requestId) return;
  box.querySelectorAll('button').forEach((button) => { button.disabled = true; });
  try {
    await api(`/api/requests/${active.requestId}/clarifications`, {
      method: 'POST',
      body: { event_version_id: candidate.event_version_id },
    });
    box.remove();
    active.clarifying = false;
    active.done = false;
    const answer = active.assistant.querySelector('.answer-block');
    answer.style.display = 'none';
    active.lastSeq = active.lastSeq || 0;
    if (active.eventSource) active.eventSource.close();
    subscribeRequest(active.requestId);
  } catch (error) {
    toast(`选择失败：${error.message}`);
    box.querySelectorAll('button').forEach((button) => { button.disabled = false; });
  }
}

function showWarning(assistant, message) {
  if (!assistant) return;
  let warning = assistant.querySelector('.warning');
  if (!warning) {
    warning = el('div', 'warning');
    assistant.querySelector('.cards-wrap').append(warning);
  }
  warning.textContent = message;
}

function showAssistantError(assistant, message, retryable) {
  if (!assistant) return;
  let box = assistant.querySelector('.error-box');
  if (!box) {
    box = el('div', 'error-box');
    assistant.querySelector('.cards-wrap').append(box);
  }
  box.textContent = message;
  if (retryable) {
    const retry = el('button', 'link', '重试（按最新记录重查）');
    retry.style.marginLeft = '6px';
    retry.addEventListener('click', () => rerunRequest(assistant.dataset.requestId));
    box.append(retry);
  }
  scrollIfNearBottom();
}

function finishActive(data) {
  const active = state.active;
  if (!active) return;
  active.done = true;
  setSending(false);
  window.clearInterval(active.assistant._timer);
  const progressTime = active.assistant.querySelector('.progress-time');
  if (progressTime) {
    const total = performance.now() - active.t0;
    progressTime.textContent = `端到端 ${(total / 1000).toFixed(1)} s`;
  }
  if (active.eventSource) active.eventSource.close();
  localStorage.removeItem('retrieval.activeRequest');
  const status = data && data.status;
  if (status === 'done') {
    markStage(active.assistant, 'answer', 'done');
    if (active.assistant._answerMeta == null) {
      const answer = active.assistant.querySelector('.answer-block');
      if (answer.style.display === 'none') answer.style.display = '';
    }
  }
  loadConversations().then(() => {
    const current = state.conversations.find((item) => item.conversation_id === state.conversationId);
    if (current && current.title) $('#conversation-title').textContent = current.title;
  }).catch(() => {});
  if (status === 'clarifying') {
    active.done = false;
    active.clarifying = true;
    return;
  }
  state.active = null;
  $('#question').focus();
}

function rerunRequest(requestId) {
  if (!requestId) { toast('该消息没有可重查的请求 ID'); return; }
  if (state.active && !state.active.done) { toast('请等当前回答结束'); return; }
  const t0 = performance.now();
  const assistant = appendAssistantPlaceholder(t0);
  state.active = {
    requestId: null, conversationId: state.conversationId, t0, assistant,
    snapshotId: null, cards: [], total: 0, cursor: 0, lastSeq: 0, done: false,
  };
  setSending(true);
  api(`/api/requests/${requestId}/rerun`, { method: 'POST' })
    .then((response) => {
      state.active.requestId = response.request_id;
      assistant.dataset.requestId = response.request_id;
      subscribeRequest(response.request_id);
    })
    .catch((error) => { showAssistantError(assistant, `重查失败：${error.message}`); finishActive(); });
}

/* ------------------------------------------------------------------ 卡片 */
function renderCardsSection(assistant, cards, data, cursor) {
  const wrap = assistant.querySelector('.cards-wrap');
  wrap.innerHTML = '';
  const head = el('div', 'cards-head');
  head.append(el('b', '', data.total_hits > 0 ? `找到 ${data.total_hits} 个事件` : '范围内没有匹配事件'));
  head.append(el('span', 'muted', data.ranking || ''));
  const range = data.coverage && data.coverage.effective_filters && data.coverage.effective_filters.time;
  if (range) head.append(el('span', 'muted', `· ${formatRange(range.start, range.end)}`));
  if (data.retrieval_mode === 'lexical_only') {
    const badge = el('span', 'badge warn', '仅词项/实体');
    head.append(badge);
  }
  wrap.append(head);
  if (!cards.length) {
    const empty = el('div', 'answer-block');
    empty.append(el('div', 'answer-text', '没有找到足够匹配的已确认记录。下方回答会说明已查范围；扩大范围需要你明确操作。'));
    wrap.append(empty);
    return;
  }
  const grid = el('div', 'cards');
  cards.forEach((card, index) => grid.append(renderCard(card, index)));
  wrap.append(grid);
  if (cursor < (data.total_hits || 0) && data.query_snapshot_id) {
    const more = el('div', 'load-more');
    const button = el('button', 'btn', `加载更多（已显示 ${cursor} / ${data.total_hits}）`);
    button.addEventListener('click', () => loadMoreCards(assistant, data.query_snapshot_id, cursor));
    more.append(button);
    wrap.append(more);
  }
}

function renderCard(card, index) {
  const node = el('article', 'card');
  node.dataset.eventId = card.event_id;
  node.dataset.eventVersionId = card.event_version_id;
  const top = el('div', 'card-top');
  top.append(el('div', 'rank', String(index + 1)));
  const time = el('div', 'card-time');
  time.append(el('b', '', formatTime(card.matched_observed_time || card.last_seen, true)));
  time.append(el('span', '', `事件 ${card.event_id} · ${card.status === 'open' ? '开放事件' : '已结束'}`));
  const chips = el('div', 'card-chips');
  const verify = el('span', 'mini warn verification-badge', '源记录·待核对');
  chips.append(verify);
  if (card.pending_frame_count) chips.append(el('span', 'mini warn', `待定帧 ${card.pending_frame_count}`));
  if (card.chain_length > 1) chips.append(el('span', 'mini', `接续链 ${card.chain_length}`));
  if (card.app) chips.append(el('span', 'mini', card.app));
  time.append(chips);
  top.append(time);
  node.append(top);

  const body = el('div', 'card-body');
  body.append(el('div', 'card-summary', card.summary || '（源摘要为空）'));
  const facts = el('ul', 'facts');
  (card.matched_facts || []).slice(0, 4).forEach((fact) => {
    const item = el('li');
    item.append(el('b', '', `${fact.subject || ''}${fact.action || ''}`));
    item.append(document.createTextNode(`${fact.object || ''}${fact.result ? ` · ${fact.result}` : ''} `));
    item.append(el('span', 'muted', formatTime(fact.observed_time || fact.created_at, true)));
    facts.append(item);
  });
  if (facts.children.length) body.append(facts);
  const thumbs = el('div', 'thumbs');
  (card.matched_frames || []).slice(0, 2).forEach((frame) => {
    const button = el('button', 'thumb');
    const img = el('img');
    img.loading = 'lazy';
    img.src = frame.thumb_url;
    img.alt = `截图 ${frame.frame_id}`;
    img.addEventListener('error', () => {
      img.remove();
      button.append(el('span', 'small muted', '缩略图不可用'));
    });
    button.append(img);
    button.append(el('span', 'frame-tag', `seq ${frame.seq || '—'}`));
    button.addEventListener('click', async (event) => {
      event.stopPropagation();
      const matched = card.matched_frames || [];
      let frames = matched;
      let index = matched.indexOf(frame);
      if ((card.frame_count || 0) > matched.length) {
        try {
          const payload = await getEvent(card.event_version_id);
          frames = payload.frames || matched;
          const found = frames.findIndex((item) => item.frame_id === frame.frame_id);
          if (found >= 0) index = found;
        } catch (_) { /* 版本尚未落库时退回命中帧 */ }
      }
      openViewer(frames, Math.max(0, index), {
        eventVersionId: card.event_version_id, factId: null,
      });
    });
    thumbs.append(button);
  });
  if (thumbs.children.length) body.append(thumbs);
  node.append(body);

  const foot = el('div', 'card-foot');
  foot.append(el('span', 'muted', `共 ${card.frame_count || 0} 帧`));
  if (card.matched_observed_time) {
    foot.append(el('span', 'muted', `匹配事实观测 ${formatTime(card.matched_observed_time, true)}`));
  }
  const detail = el('button', 'link', '详情与全部截图');
  detail.addEventListener('click', (event) => {
    event.stopPropagation();
    openEvent(card.event_version_id, null, null);
  });
  foot.append(detail);
  node.append(foot);
  node.addEventListener('click', () => openEvent(card.event_version_id, null, null));
  return node;
}

async function loadMoreCards(assistant, snapshotId, cursor) {
  try {
    const data = await api(`/api/queries/${snapshotId}/cards?cursor=${cursor}`);
    const wrap = assistant.querySelector('.cards-wrap');
    const grid = wrap.querySelector('.cards');
    const more = wrap.querySelector('.load-more');
    if (more) more.remove();
    (data.cards || []).forEach((card, offset) => grid.append(renderCard(card, cursor + offset)));
    if (data.next_cursor != null) {
      const moreBox = el('div', 'load-more');
      const button = el('button', 'btn', `加载更多（已显示 ${data.next_cursor} / ${data.total_hits}）`);
      button.addEventListener('click', () => loadMoreCards(assistant, snapshotId, data.next_cursor));
      moreBox.append(button);
      wrap.append(moreBox);
    }
  } catch (error) {
    toast(`加载更多失败：${error.message}`);
  }
}

function updateScopeFromCoverage(data) {
  const filters = (data.coverage && data.coverage.effective_filters) || {};
  const time = filters.time || {};
  $('#effective-range').textContent = formatRange(time.start, time.end);
  const watermarks = data.source_watermarks || (data.coverage && data.coverage.source_watermarks) || {};
  if (watermarks.stable_seq != null) {
    $('#badge-watermark').className = 'badge optional warn';
    $('#badge-watermark').querySelector('span:last-child').textContent =
      `处理到 ${formatTime(watermarks.data_end)} · 待聚合 ${watermarks.unprocessed_frames || 0} 帧`;
    $('#index-meta').textContent = `源水位 seq ${watermarks.stable_seq}/${watermarks.max_seq}`;
  }
}

/* ------------------------------------------------------------------ 历史消息 */
function renderStoredMessage(message) {
  if (message.role === 'user' && message.source_kind === 'user_statement') {
    return renderStoredStatement(message);
  }
  if (message.role === 'user') {
    const wrapper = el('div', 'message user');
    const bubble = el('div', 'user-bubble');
    bubble.append(el('div', '', message.content));
    bubble.append(el('div', 'meta', formatTime(message.created_at, true)));
    wrapper.append(bubble);
    return wrapper;
  }
  if (message.role !== 'assistant') return el('div');
  const wrapper = el('div', 'message assistant');
  const avatar = el('div', 'avatar', 'AI');
  const body = el('div', 'assistant-body');
  const cardsWrap = el('div', 'cards-wrap');
  if (message.cards && message.cards.length) {
    const data = {
      total_hits: message.total_hits || message.cards.length,
      ranking: '历史快照（原始版本）',
      query_snapshot_id: message.query_snapshot_id,
      coverage: {},
    };
    const head = el('div', 'cards-head');
    head.append(el('b', '', `当时展示 ${data.total_hits} 个事件`));
    head.append(el('span', 'muted', '历史快照，引用绑定原始版本'));
    cardsWrap.append(head);
    const grid = el('div', 'cards');
    message.cards.forEach((card, index) => grid.append(renderCard(card, index)));
    cardsWrap.append(grid);
    if (message.query_snapshot_id && message.cards.length < data.total_hits) {
      const more = el('div', 'load-more');
      const button = el('button', 'btn', `加载更多（已显示 ${message.cards.length} / ${data.total_hits}）`);
      button.addEventListener('click', () => loadMoreCards(wrapper, message.query_snapshot_id, message.cards.length));
      more.append(button);
      cardsWrap.append(more);
    }
  }
  const answer = el('div', 'answer-block');
  const text = el('div', 'answer-text');
  text.innerHTML = renderAnswerText(message.content || '', message.citations || []);
  const cites = el('div', 'citations');
  (message.citations || []).forEach((citation) => {
    const chip = el('button', 'cite');
    chip.textContent = citation.marker;
    chip.title = citation.type === 'event' ? '打开事件'
      : citation.type === 'fact' ? '定位事实' : '打开截图';
    chip.addEventListener('click', () => openCitation(citation, { cards: message.cards || [] }));
    cites.append(chip);
  });
  answer.append(text, cites);
  const meta = el('div', 'answer-meta');
  const badge = el('span', 'badge', verificationLabel(message.verification_status));
  meta.append(badge);
  meta.append(el('span', '', `原始版本 ${message.answer_version || '—'}`));
  const actions = el('div', 'answer-actions');
  const feedback = el('button', 'link', '标错/补充');
  feedback.addEventListener('click', () => openFeedback(wrapper, message));
  const rerun = el('button', 'link', '按最新记录重查');
  rerun.addEventListener('click', () => rerunRequest(message.request_id));
  actions.append(feedback, rerun);
  meta.append(actions);
  answer.append(meta);
  wrapper.dataset.requestId = message.request_id || '';
  wrapper.dataset.messageId = message.message_id || '';
  body.append(cardsWrap, answer);
  wrapper.append(avatar, body);
  return wrapper;
}

function renderStoredStatement(message) {
  const wrapper = el('div', 'message user');
  const bubble = el('div', 'statement-bubble');
  bubble.append(el('b', '', '用户补充（非截图事实）'));
  const body = el('div', '', message.content);
  body.style.marginTop = '3px';
  bubble.append(body, el('div', 'meta', formatTime(message.created_at, true)));
  wrapper.append(bubble);
  return wrapper;
}

/* ------------------------------------------------------------------ 引用跳转 */
function findCardByEventId(eventId, active) {
  const cards = (active && active.cards) || [];
  if (active && active.cardsMeta) {
    // live 分页加载过的卡片在 DOM 中，active.cards 只保存首屏。
  }
  if (active && active.assistant) {
    const node = active.assistant.querySelector(`.card[data-event-id="${eventId}"]`);
    if (node) {
      return { event_version_id: node.dataset.eventVersionId, event_id: eventId };
    }
  }
  const fromActive = cards.find((card) => card.event_id === eventId);
  if (fromActive) return fromActive;
  const fromMessages = $$('.card').find((node) => node.dataset.eventId === eventId);
  return fromMessages
    ? { event_version_id: fromMessages.dataset.eventVersionId, event_id: eventId }
    : null;
}

async function openCitation(citation, active) {
  if (citation.type === 'profile' || citation.type === 'profile_memory') {
    if (window.ProfileUI && typeof window.ProfileUI.openCitation === 'function') {
      window.ProfileUI.openCitation(citation);
    } else {
      toast('画像详情组件尚未加载');
    }
    return;
  }
  const card = findCardByEventId(citation.event_id, active);
  if (!card) {
    toast('这条引用的原始事件版本不在当前页面，打开会话后重试。');
    return;
  }
  if (citation.type === 'frame') {
    try {
      const payload = await getEvent(card.event_version_id);
      const frames = payload.frames || [];
      const index = Math.max(0, frames.findIndex((frame) => frame.frame_id === citation.frame_id));
      openViewer(frames, index, { eventVersionId: card.event_version_id, factId: citation.fact_id });
      closeModal('event-modal');
    } catch (error) {
      toast(`打开截图失败：${error.message}`);
    }
    return;
  }
  await openEvent(card.event_version_id, citation.fact_id, null);
}

/* ------------------------------------------------------------------ 事件详情 */
async function getEvent(eventVersionId) {
  if (state.eventCache.has(eventVersionId)) return state.eventCache.get(eventVersionId);
  const payload = await api(`/api/events/${eventVersionId}`);
  state.eventCache.set(eventVersionId, payload);
  return payload;
}

async function openEvent(eventVersionId, factId, frameId) {
  if (!eventVersionId) return;
  $('#event-modal-body').innerHTML = '<div class="small muted">正在读取事件版本…</div>';
  showModal('event-modal');
  try {
    const payload = await getEvent(eventVersionId);
    renderEventDetail(payload, factId);
    if (frameId) {
      const frames = payload.frames || [];
      const index = Math.max(0, frames.findIndex((frame) => frame.frame_id === frameId));
      openViewer(frames, index, { eventVersionId, factId });
    }
  } catch (error) {
    $('#event-modal-body').innerHTML = `<div class="error-box">读取事件失败：${escapeHtml(error.message)}</div>`;
  }
}

function renderEventDetail(payload, factId) {
  const body = $('#event-modal-body');
  body.innerHTML = '';
  const event = payload.event || {};
  $('#event-modal-title').textContent = `事件 ${event.event_id || payload.event_id || ''}`;
  body.append(el('div', 'event-summary', event.summary || '（源摘要为空）'));
  const meta = el('div', 'event-meta');
  meta.append(el('span', `badge ${event.status === 'open' ? 'warn' : 'ok'}`, event.status === 'open' ? '开放事件' : '已结束'));
  meta.append(el('span', 'badge', `摘要 ${event.summary_state || '—'}`));
  meta.append(el('span', 'badge', `区间 ${formatDateTime(event.first_seen)} ~ ${formatDateTime(event.last_seen)}`));
  meta.append(el('span', 'badge', `run ${payload.run_id || '—'}`));
  if (payload.source_state_version) meta.append(el('span', 'badge', `state ${payload.source_state_version}`));
  body.append(meta);
  if (event.continues_from) {
    body.append(el('div', 'small muted', `接续自 ${event.continues_from}；分段时间独立展示，不推断持续操作。`));
  }

  body.append(el('div', 'section-title', `有效事实（${(payload.facts || []).length}）`));
  const facts = el('div', 'fact-list');
  (payload.facts || []).forEach((fact) => {
    const row = el('div', 'fact-row');
    if (factId && fact.fact_id === factId) {
      row.style.borderColor = '#60a5fa';
      row.style.background = '#eff6ff';
    }
    row.append(el('span', 'time', formatTime(fact.observed_time || fact.created_at, true)));
    const content = el('div');
    content.append(el('b', '', `${fact.subject || ''}${fact.action || ''}`));
    content.append(document.createTextNode(`${fact.object || ''}${fact.result ? ` · 结果：${fact.result}` : ''}`));
    content.append(el('div', 'small muted', `${fact.fact_id} · ${fact.status} · 证据 ${fact.frame_count || 0} 帧`));
    row.append(content);
    facts.append(row);
  });
  body.append(facts);

  const chain = [...(payload.continues_chain || [])];
  const children = payload.continues_to || [];
  if (chain.length > 1 || children.length) {
    body.append(el('div', 'section-title', '接续链'));
    const box = el('div', 'chain');
    chain.forEach((item) => {
      box.append(el('div', 'chain-item', `${formatDateTime(item.first_seen)} · ${item.event_id} · ${(item.summary || '').slice(0, 120)}`));
    });
    children.forEach((item) => {
      box.append(el('div', 'chain-item', `↳ ${formatDateTime(item.first_seen)} · ${item.event_id} · ${(item.summary || '').slice(0, 120)}`));
    });
    body.append(box);
  }

  if ((payload.pending_frames || []).length) {
    body.append(el('div', 'section-title', `待定帧（${payload.pending_frames.length}，不作为确定行为）`));
    const grid = el('div', 'frame-grid');
    payload.pending_frames.forEach((frame) => grid.append(renderFrameCell(frame, payload, true)));
    body.append(grid);
  }

  body.append(el('div', 'section-title', `全部确认帧（${(payload.frames || []).length}）`));
  const grid = el('div', 'frame-grid');
  (payload.frames || []).forEach((frame) => grid.append(renderFrameCell(frame, payload, false)));
  body.append(grid);

  const note = el('div', 'small muted');
  note.style.marginTop = '14px';
  note.textContent = '源摘要可能含上游误读；事实与截图是证据。截图查看器先加载缩略图，原图按需加载。';
  body.append(note);
}

function renderFrameCell(frame, payload, pending) {
  const button = el('button', `frame-cell ${pending ? 'pending' : ''}`);
  const img = el('img');
  img.loading = 'lazy';
  img.src = frame.thumb_url;
  img.alt = `截图 seq ${frame.seq}`;
  img.addEventListener('error', () => { img.style.display = 'none'; button.append(el('span', '', '不可用')); });
  button.append(img, el('span', '', `seq ${frame.seq}`));
  button.addEventListener('click', () => {
    const frames = pending ? payload.pending_frames : payload.frames;
    openViewer(frames, frames.indexOf(frame), { eventVersionId: payload.event_version_id, factId: null });
  });
  return button;
}

/* ------------------------------------------------------------------ 查看器 */
function openViewer(frames, index, meta) {
  const list = (frames || []).filter((frame) => frame && frame.evidence_version_id);
  if (!list.length) { toast('没有可查看的截图'); return; }
  state.viewer = {
    frames: list,
    index: Math.min(Math.max(0, index || 0), list.length - 1),
    eventVersionId: meta && meta.eventVersionId,
    factId: meta && meta.factId,
    originalLoaded: false,
    zoom: 1,
  };
  showModal('viewer-modal');
  renderViewer();
}

function renderViewer() {
  const viewer = state.viewer;
  const frame = viewer.frames[viewer.index];
  const img = $('#viewer-image');
  viewer.originalLoaded = false;
  img.src = frame.thumb_url;
  img.style.transform = 'scale(1)';
  img.onerror = () => { img.alt = '截图加载失败'; };
  $('#viewer-info').innerHTML = `<b>seq ${frame.seq || '—'} · ${escapeHtml(formatTime(frame.capture_time, true))}</b><br>${escapeHtml(frame.frame_id || '')} · ${escapeHtml(String(frame.sha256 || '').slice(0, 16))}…`;
  $('#viewer-meta').textContent = `第 ${viewer.index + 1} / ${viewer.frames.length} 张 · 缩略图`;
  $('#viewer-original').textContent = '加载原图';
  const thumbs = $('#viewer-thumbs');
  thumbs.innerHTML = '';
  viewer.frames.forEach((item, idx) => {
    const button = el('button', idx === viewer.index ? 'active' : '');
    const thumb = el('img');
    thumb.loading = 'lazy';
    thumb.src = item.thumb_url;
    thumb.alt = `第 ${idx + 1} 张`;
    button.append(thumb);
    button.addEventListener('click', () => { viewer.index = idx; renderViewer(); });
    thumbs.append(button);
  });
  $('#viewer-prev').disabled = viewer.index <= 0;
  $('#viewer-next').disabled = viewer.index >= viewer.frames.length - 1;
}

function viewerStep(delta) {
  const viewer = state.viewer;
  const next = viewer.index + delta;
  if (next < 0 || next >= viewer.frames.length) return;
  viewer.index = next;
  renderViewer();
}

function viewerZoom(delta) {
  const viewer = state.viewer;
  viewer.zoom = Math.min(3, Math.max(1, viewer.zoom + delta));
  $('#viewer-image').style.transform = `scale(${viewer.zoom})`;
  $('#viewer-meta').textContent = `第 ${viewer.index + 1} / ${viewer.frames.length} 张 · 缩放 ${viewer.zoom.toFixed(1)}×`;
}

function loadViewerOriginal() {
  const viewer = state.viewer;
  const frame = viewer.frames[viewer.index];
  if (!frame || viewer.originalLoaded) return;
  const img = $('#viewer-image');
  img.src = frame.image_url;
  viewer.originalLoaded = true;
  $('#viewer-original').textContent = '原图已加载';
  $('#viewer-meta').textContent = `第 ${viewer.index + 1} / ${viewer.frames.length} 张 · 原图`;
}

/* ------------------------------------------------------------------ 反馈/补充 */
function openFeedback(assistant, message = null) {
  const requestId = assistant.dataset.requestId || (message && message.request_id) || '';
  const messageId = assistant.dataset.messageId || (message && message.message_id) || '';
  state.feedbackTarget = {
    conversationId: state.conversationId,
    requestId,
    messageId,
    original: {
      text: (message && message.content) || '',
      answer: (assistant._answerMeta || null),
    },
  };
  $('#feedback-comment').value = '';
  $('#feedback-suggested').value = '';
  showModal('feedback-modal');
}

async function submitFeedback() {
  const target = state.feedbackTarget || {};
  const comment = $('#feedback-comment').value.trim();
  const suggested = $('#feedback-suggested').value.trim();
  if (!comment && !suggested) { toast('请填写说明或建议'); return; }
  try {
    await api('/api/feedback', {
      method: 'POST',
      body: {
        conversation_id: target.conversationId || null,
        request_id: target.requestId || null,
        message_id: target.messageId || null,
        target_type: 'answer',
        target_id: target.requestId || '',
        kind: $('#feedback-kind').value,
        comment,
        suggested_text: suggested,
        original: target.original || {},
      },
    });
    closeModal('feedback-modal');
    toast('已提交待复核，源记录与历史回答未被覆盖。');
  } catch (error) {
    toast(`提交失败：${error.message}`);
  }
}

async function submitStatement() {
  const text = $('#statement-text').value.trim();
  if (!text) { toast('请填写补充内容'); return; }
  if (!state.conversationId) {
    try {
      const conv = await api('/api/conversations', { method: 'POST', body: { title: '新对话' } });
      state.conversations.unshift(conv);
      state.conversationId = conv.conversation_id;
      localStorage.setItem('retrieval.lastConversation', conv.conversation_id);
      renderConversations();
    } catch (error) { toast(`创建会话失败：${error.message}`); return; }
  }
  try {
    const data = await api(`/api/conversations/${state.conversationId}/statements`, {
      method: 'POST', body: { content: text },
    });
    closeModal('statement-modal');
    $('#statement-text').value = '';
    appendStatementMessage(text, data.message.created_at);
    toast('已保存为用户陈述，不进入行为索引。');
  } catch (error) {
    toast(`保存失败：${error.message}`);
  }
}

/* ------------------------------------------------------------------ 条件栏 */
function setPreset(preset) {
  state.filters.preset = preset;
  state.filters.presetExplicit = true;
  state.filters.start = null;
  state.filters.end = null;
  $$('#preset-chips .chip').forEach((chip) => {
    chip.classList.toggle('active', chip.dataset.preset === preset);
  });
  $('#custom-range').classList.toggle('show', preset === 'custom');
  if (preset === 'custom') {
    const now = new Date();
    const oneDayAgo = new Date(now.getTime() - 24 * 3600 * 1000);
    $('#range-start').value = toLocalInput(oneDayAgo);
    $('#range-end').value = toLocalInput(now);
  }
  updateScope();
}

function toLocalInput(date) {
  const pad = (value) => String(value).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function applyCustomRange() {
  const start = $('#range-start').value;
  const end = $('#range-end').value;
  if (!start || !end) { toast('请填写开始和结束时间'); return; }
  if (new Date(start) >= new Date(end)) { toast('开始时间必须早于结束时间'); return; }
  state.filters.preset = 'custom';
  state.filters.start = new Date(start).toISOString();
  state.filters.end = new Date(end).toISOString();
  $('#custom-range').classList.remove('show');
  updateScope();
}

function updateScope() {
  const presetLabels = {
    '24h': '最近24小时', '30m': '刚才30分钟', today: '今天', yesterday: '昨天',
    all: '全部已有记录', custom: '自定义范围', auto: '自动解释',
  };
  let label = presetLabels[state.filters.preset] || '最近24小时';
  if (!state.filters.presetExplicit && state.filters.preset !== 'custom') {
    label = '自动解释（默认最近24小时）';
  }
  if (state.filters.preset === 'custom' && state.filters.start && state.filters.end) {
    label = formatRange(state.filters.start, state.filters.end);
  }
  $('#scope-text').textContent = label;
  const device = $('#device-select').value;
  $('#scope-device').textContent = device === '__all__' ? '所有设备' : (device || '当前设备');
  $('#scope-extra').textContent = '';
}

async function restoreActiveRequest() {
  const raw = localStorage.getItem('retrieval.activeRequest');
  if (!raw) return;
  let saved;
  try { saved = JSON.parse(raw); } catch (_) { localStorage.removeItem('retrieval.activeRequest'); return; }
  try {
    const status = await api(`/api/requests/${saved.requestId}`);
    if (!status || !status.request) { localStorage.removeItem('retrieval.activeRequest'); return; }
    const reqStatus = status.request.status;
    if (!['queued', 'running', 'clarifying'].includes(reqStatus)) {
      localStorage.removeItem('retrieval.activeRequest');
      if (saved.conversationId) await openConversation(saved.conversationId);
      return;
    }
    if (saved.conversationId) await openConversation(saved.conversationId);
    $('#empty-state').style.display = 'none';
    const t0 = performance.now() - 1000;
    const assistant = appendAssistantPlaceholder(t0);
    state.active = {
      requestId: saved.requestId, conversationId: saved.conversationId, t0, assistant,
      snapshotId: null, cards: [], total: 0, cursor: 0, lastSeq: 0, done: false,
    };
    assistant.dataset.requestId = saved.requestId;
    setSending(true);
    subscribeRequest(saved.requestId);
    toast('已重新连接正在进行的请求；会重放已产生的事件。');
  } catch (_) {
    localStorage.removeItem('retrieval.activeRequest');
  }
}

/* ------------------------------------------------------------------ 弹层/事件 */
function showModal(id) {
  const modal = document.getElementById(id);
  if (modal) modal.classList.add('show');
}
function closeModal(id) {
  const modal = document.getElementById(id);
  if (modal) modal.classList.remove('show');
}

function openSidebar() {
  $('#sidebar').classList.add('open');
  $('#sidebar-overlay').classList.add('show');
}
function closeSidebar() {
  $('#sidebar').classList.remove('open');
  $('#sidebar-overlay').classList.remove('show');
}

function scrollToBottom(force = false) {
  const scroll = $('#chat-scroll');
  const near = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 220;
  if (force || near) scroll.scrollTop = scroll.scrollHeight;
}
function scrollIfNearBottom() {
  const scroll = $('#chat-scroll');
  if (scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 260) {
    scroll.scrollTop = scroll.scrollHeight;
  }
}

function autoResize() {
  const input = $('#question');
  input.style.height = 'auto';
  input.style.height = `${Math.min(180, input.scrollHeight)}px`;
}

function bindEvents() {
  $('#send-button').addEventListener('click', sendCurrentQuestion);
  $('#question').addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      sendCurrentQuestion();
    }
  });
  $('#question').addEventListener('input', autoResize);
  $('#new-conversation').addEventListener('click', newConversation);
  $('#menu-button').addEventListener('click', openSidebar);
  $('#sidebar-close').addEventListener('click', closeSidebar);
  $('#sidebar-overlay').addEventListener('click', closeSidebar);
  $('#refresh-button').addEventListener('click', async () => {
    try {
      await loadCapabilities();
      if (state.conversationId) await openConversation(state.conversationId);
      else await loadConversations();
      toast('已刷新');
    } catch (error) { toast(`刷新失败：${error.message}`); }
  });
  $('#preset-chips').addEventListener('click', (event) => {
    const chip = event.target.closest('.chip');
    if (!chip) return;
    setPreset(chip.dataset.preset);
  });
  $('#device-select').addEventListener('change', (event) => {
    const value = event.target.value;
    state.filters.device_ids = value === '__all__' ? [] : (value ? [value] : []);
    updateScope();
  });
  $('#range-apply').addEventListener('click', applyCustomRange);
  $('#range-cancel').addEventListener('click', () => {
    $('#custom-range').classList.remove('show');
    setPreset('24h');
  });
  $('#statement-button').addEventListener('click', () => showModal('statement-modal'));
  $('#statement-submit').addEventListener('click', submitStatement);
  $('#feedback-submit').addEventListener('click', submitFeedback);
  $('#confirm-ok').addEventListener('click', () => {
    const action = state.confirmAction;
    closeModal('confirm-modal');
    state.confirmAction = null;
    if (action) action();
  });
  $$('[data-close]').forEach((button) => {
    button.addEventListener('click', () => closeModal(button.dataset.close));
  });
  $$('.modal').forEach((modal) => {
    modal.addEventListener('click', (event) => {
      if (event.target === modal) closeModal(modal.id);
    });
  });
  $('#viewer-prev').addEventListener('click', () => viewerStep(-1));
  $('#viewer-next').addEventListener('click', () => viewerStep(1));
  $('#viewer-zoom-in').addEventListener('click', () => viewerZoom(0.25));
  $('#viewer-zoom-out').addEventListener('click', () => viewerZoom(-0.25));
  $('#viewer-zoom-reset').addEventListener('click', () => viewerZoom(-10));
  $('#viewer-original').addEventListener('click', loadViewerOriginal);
  $('#viewer-all').addEventListener('click', async () => {
    const eventVersionId = state.viewer.eventVersionId;
    if (!eventVersionId) { toast('该截图没有可用的事件版本'); return; }
    closeModal('viewer-modal');
    await openEvent(eventVersionId, state.viewer.factId, null);
  });
  $('#viewer-image').addEventListener('wheel', (event) => {
    if (!event.ctrlKey) return;
    event.preventDefault();
    viewerZoom(event.deltaY < 0 ? 0.25 : -0.25);
  }, { passive: false });
  $('#viewer-image').addEventListener('dblclick', () => {
    state.viewer.zoom = state.viewer.zoom > 1 ? 1 : 2;
    $('#viewer-image').style.transform = `scale(${state.viewer.zoom})`;
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      $$('.modal.show').forEach((modal) => closeModal(modal.id));
    }
    if ($('#viewer-modal').classList.contains('show')) {
      if (event.key === 'ArrowLeft') viewerStep(-1);
      if (event.key === 'ArrowRight') viewerStep(1);
    }
  });
}

init();
