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
  conversationLoad: 0,
  pendingConversationId: null,
  restoring: false,
  useLayeredContext: true,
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
  if (sourceBadge) {
    sourceBadge.className = 'badge optional ok';
    sourceBadge.querySelector('span:last-child').textContent =
      `${data.source.device_id || '当前设备'} · 处理到 ${formatTime(data.source.data_end)}`;
  }
  const modelBadge = $('#badge-model');
  const digest = String((data.model_identity || {}).digest || '');
  if (modelBadge) {
    modelBadge.className = `badge ${digest ? 'ok' : 'warn'}`;
    modelBadge.querySelector('span:last-child').textContent = digest ? '指定 VLM 就绪' : '模型待确认';
  }
  const statusPill = $('#system-status-pill');
  if (statusPill) {
    const ok = Boolean(digest) && !data.is_acceptance_fixture;
    statusPill.className = `status-pill ${ok ? 'ok' : 'warn'}`;
    statusPill.title = `${data.source.device_id || '当前设备'} · seq ${data.source.stable_seq}/${data.source.max_seq} · ${data.vlm_model}`;
    const label = statusPill.querySelector('.status-label');
    if (label) label.textContent = ok ? `就绪 · ${data.source.device_id || '设备'}` : '查看系统状态';
  }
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
    list.append(el('div', 'small muted', '还没有会话，直接在下方提问即可。'));
    list.lastChild.style.padding = '10px 12px';
    return;
  }
  state.conversations.forEach((conv) => {
    const row = el('div', 'conv-row');
    if (conv.conversation_id === state.conversationId) row.classList.add('active');
    const button = el('button', 'conv-item');
    button.type = 'button';
    if (conv.conversation_id === state.conversationId) button.classList.add('active');
    const title = el('span', 'conv-title', conv.title || '新对话');
    const time = el('span', 'conv-time', formatTime(conv.updated_at));
    button.append(title, time);
    button.addEventListener('click', () => openConversation(conv.conversation_id));

    const del = el('button', 'conv-del');
    del.type = 'button';
    del.title = '删除会话';
    del.setAttribute('aria-label', `删除会话 ${conv.title || '新对话'}`);
    del.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M19 6l-1 14H6L5 6"/></svg>';
    del.addEventListener('click', (event) => {
      event.stopPropagation();
      deleteConversation(conv.conversation_id);
    });

    row.append(button, del);
    list.append(row);
  });
}

async function openConversation(conversationId) {
  if (!conversationId) return;
  const load = ++state.conversationLoad;
  state.pendingConversationId = conversationId;
  try {
    const data = await api(`/api/conversations/${encodeURIComponent(conversationId)}/messages`);
    if (load !== state.conversationLoad) return;
    state.conversationId = conversationId;
    localStorage.setItem('retrieval.lastConversation', conversationId);
    renderConversations();
    state.conversation = data.conversation;
    $('#conversation-title').textContent = data.conversation.title || '会话';
    $('#header-subtitle').textContent =
      `${data.conversation.message_count || 0} 条消息 · 只读事件库 · 引用绑定版本`;
    const messages = $('#messages');
    messages.replaceChildren(...(data.messages || []).map(renderStoredMessage));
    const active = state.active;
    if (active?.conversationId === conversationId && !active.done) messages.append(active.assistant);
    $('#empty-state').style.display = messages.childElementCount ? 'none' : '';
    closeSidebar();
    scrollToBottom(true);
  } catch (error) {
    if (load === state.conversationLoad) toast(`打开会话失败：${error.message}`);
  } finally {
    if (load === state.conversationLoad) state.pendingConversationId = null;
  }
}

async function newConversation() {
  const load = ++state.conversationLoad;
  state.pendingConversationId = null;
  try {
    const conv = await api('/api/conversations', { method: 'POST', body: { title: '新对话' } });
    state.conversations.unshift(conv);
    if (load !== state.conversationLoad) { renderConversations(); return; }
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
      if (state.active?.conversationId === conversationId && !state.active.done && !state.active.clarifying) {
        toast('该会话仍在生成回答，请先取消或等待结束');
        return;
      }
      await api(`/api/conversations/${encodeURIComponent(conversationId)}`, { method: 'DELETE' });
      if (state.pendingConversationId === conversationId) {
        state.conversationLoad += 1;
        state.pendingConversationId = null;
      }
      if (state.active?.conversationId === conversationId) {
        state.active.eventSource?.close();
        window.clearInterval(state.active.assistant._timer);
        state.active = null;
        localStorage.removeItem('retrieval.activeRequest');
        setSending(false);
      }
      state.conversations = state.conversations.filter((item) => item.conversation_id !== conversationId);
      if (state.conversationId === conversationId) {
        localStorage.removeItem('retrieval.lastConversation');
        state.conversationId = null;
        state.conversation = null;
        $('#messages').innerHTML = '';
        $('#empty-state').style.display = '';
        $('#conversation-title').textContent = '新的对话';
        $('#header-subtitle').textContent = '';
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
  assistant._question = question;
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
        use_layered_context: state.useLayeredContext,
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

  const thinking = el('details', 'thinking-box is-live');
  const summary = el('summary', 'thinking-summary');
  const dot = el('span', 'thinking-dot');
  const title = el('span', 'thinking-title', '正在思考 · 检索与核对相关记录…');
  const time = el('span', 'progress-time', '0.0s');
  const cancel = el('button', 'link thinking-cancel', '取消');
  cancel.type = 'button';
  cancel.addEventListener('click', async (event) => {
    event.preventDefault();
    event.stopPropagation();
    if (!wrapper.dataset.requestId) { toast('请求尚未创建'); return; }
    try {
      await api(`/api/requests/${wrapper.dataset.requestId}/cancel`, { method: 'POST', body: {} });
      toast('已请求取消；已产生的内容会保留。');
    } catch (error) { toast(`取消失败：${error.message}`); }
  });
  const toggleHint = el('span', 'thinking-chevron', '展开思考');
  summary.append(dot, title, time, cancel, toggleHint);

  const thinkingBody = el('div', 'thinking-body');
  const progress = el('div', 'progress');
  STAGE_ORDER.forEach((stage) => {
    const chip = el('span', 'stage');
    chip.dataset.stage = stage;
    chip.append(el('span', '', STAGE_LABELS[stage]));
    progress.append(chip);
  });
  const cards = el('div', 'cards-wrap');
  const cites = el('div', 'citations');
  thinkingBody.append(el('div', 'reasoning-notes'), cards, cites, progress);
  thinking.append(summary, thinkingBody);
  thinking.addEventListener('toggle', () => {
    toggleHint.textContent = thinking.open ? '收起思考' : '查看思考';
  });

  const answer = el('div', 'answer-block');
  answer.style.display = 'none';
  const text = el('div', 'answer-text');
  const meta = el('div', 'answer-meta');
  answer.append(text, meta);

  body.append(thinking, answer);
  wrapper.append(avatar, body);
  $('#messages').append(wrapper);
  scrollToBottom();
  const timer = window.setInterval(() => {
    if (state.active && state.active.done) { window.clearInterval(timer); return; }
    time.textContent = `${((performance.now() - t0) / 1000).toFixed(1)}s`;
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
    if (state.active !== active || active.eventSource !== source) return;
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    handleStatus(data);
  });
  source.addEventListener('cards', (event) => {
    if (state.active !== active || active.eventSource !== source) return;
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    handleCards(data);
  });
  source.addEventListener('answer_delta', (event) => {
    if (state.active !== active || active.eventSource !== source) return;
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    handleDelta(data);
  });
  source.addEventListener('citations', (event) => {
    if (state.active !== active || active.eventSource !== source) return;
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    handleCitations(data);
  });
  source.addEventListener('clarification', (event) => {
    if (state.active !== active || active.eventSource !== source) return;
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    handleClarification(data);
  });
  source.addEventListener('warning', (event) => {
    if (state.active !== active || active.eventSource !== source) return;
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    showWarning(active.assistant, data.message || data.warning || '有警告');
  });
  source.addEventListener('error', (event) => {
    if (state.active !== active || active.eventSource !== source) return;
    if (!event.data) return;
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    showAssistantError(active.assistant, data.message || '请求失败', data.retryable);
  });
  source.addEventListener('canceled', (event) => {
    if (state.active !== active || active.eventSource !== source) return;
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    showWarning(active.assistant, data.message || '请求已取消');
  });
  source.addEventListener('done', (event) => {
    if (state.active !== active || active.eventSource !== source) return;
    const data = JSON.parse(event.data);
    active.lastSeq = Number(event.lastEventId || active.lastSeq);
    finishActive(data);
  });
  source.onerror = () => {
    if (state.active === active && active.eventSource === source && !active.done) {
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
    note = el('div', 'stage-note small muted');
    const prog = assistant.querySelector('.progress');
    if (prog) prog.after(note);
  }
  if (note) note.textContent = `${label}${elapsedMs != null ? ` · 服务端 ${formatDuration(elapsedMs)}` : ''}`;
  const title = assistant.querySelector('.thinking-title');
  if (title && label && !assistant.querySelector('.thinking-box')?.classList.contains('is-done')) {
    title.textContent = `正在思考 · ${label}`;
  }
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
  const title = active.assistant.querySelector('.thinking-title');
  if (title) {
    title.textContent = data.total_hits > 0
      ? `正在思考 · 找到 ${data.total_hits} 条相关事件，正在核对截图并整理回答…`
      : '正在思考 · 范围内未命中事件，正在整理说明…';
  }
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
  text.querySelector('.cursor')?.remove();
  text.append(document.createTextNode(data.text || ''));
  const cursor = el('span', 'cursor');
  text.append(cursor);
  scrollIfNearBottom();
}

function bindInlineCitations(textEl, citations, ctx) {
  const byMarker = new Map((citations || []).map((item) => [item.marker, item]));
  textEl.querySelectorAll('.cite[data-marker]').forEach((btn) => {
    const citation = byMarker.get(btn.dataset.marker);
    if (citation) btn.addEventListener('click', () => openCitation(citation, ctx));
  });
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
  bindInlineCitations(text, data.citations || [], active);
  const citeBox = active.assistant.querySelector('.citations');
  if (citeBox) {
    citeBox.innerHTML = '';
    if ((data.citations || []).length) {
      citeBox.append(el('span', 'small muted', '引用定位：'));
      (data.citations || []).forEach((citation) => {
        citeBox.append(renderCitationChip(citation, active));
      });
    }
  }
  const thinking = active.assistant.querySelector('.thinking-box');
  if (thinking) {
    thinking.classList.remove('is-live');
    thinking.classList.add('is-done');
    const title = thinking.querySelector('.thinking-title');
    if (title) title.textContent = thinkingTitle(active.total ?? active.cards.length, data.images);
    renderReasoningNotes(thinking.querySelector('.reasoning-notes'), data.reasoning_notes);
    renderTechnicalDetails(thinking.querySelector('.thinking-body'), data);
  }
  if (active.cardsMeta) {
    renderCardsSection(active.assistant, active.cards, {...active.cardsMeta, citations: data.citations}, active.cursor);
  }
  renderAnswerMeta(active.assistant, data);
  scrollIfNearBottom();
}

function thinkingTitle(records, images) {
  return '已思考 · 找到 ' + (records || 0) + ' 条相关记录'
    + (images > 0 ? '，核对 ' + images + ' 张截图' : '');
}

function renderReasoningNotes(section, notes) {
  section.replaceChildren();
  if (!Array.isArray(notes) || !notes.length) return;
  const list = el('ul');
  notes.forEach(({ label, text }) => {
    const item = el('li');
    item.append(el('b', '', label), document.createTextNode('　' + text));
    list.append(item);
  });
  section.append(el('b', '', '思考与依据'), list);
}

function renderTechnicalDetails(body, data) {
  const values = [
    data.model,
    data.model_digest && 'digest ' + String(data.model_digest).slice(0, 10) + '…',
    data.prompt_version && data.prompt_version + ' / ' + String(data.prompt_sha256 || '').slice(0, 8),
  ].filter(Boolean);
  if (!values.length) return;
  const details = el('details', 'technical-details muted');
  details.append(el('summary', '', '技术详情'), el('div', '', values.join(' · ')));
  body.append(details);
}

function citationTitle(citation) {
  if (citation.type === 'lupe') return '查看记忆 · ' + (citation.display_summary || citation.lupe_key);
  if (citation.type === 'profile') return citation.display_summary
    ? '关于' + citation.display_summary + '的判断' : '查看这项判断的依据';
  if (citation.type === 'profile_memory') return '查看你明确留下的记忆';
  if (citation.type === 'frame') return citation.capture_time
    ? '查看 ' + formatTime(citation.capture_time) + ' 的截图' : '查看截图';
  return citation.display_summary ? String(citation.display_summary).slice(0, 100) : '查看相关记录';
}

function renderAnswerText(text, citations) {
  const escaped = escapeHtml(text);
  const byMarker = new Map(citations.map((item) => [item.marker, item]));
  return escaped.replace(/\[([EFVP]\d{1,6})\]/g, (whole, marker) => {
    const citation = byMarker.get(marker);
    if (!citation) return whole;
    const cls = citation.type === 'fact' ? 'fact'
      : citation.type === 'frame' ? 'frame'
        : ['profile', 'profile_memory', 'lupe'].includes(citation.type) ? 'profile' : '';
    return `<button class="cite inline-cite ${cls}" title="${escapeHtml(citationTitle(citation))}" data-marker="${escapeHtml(marker)}">${escapeHtml(marker)}</button>`;
  });
}

function renderCitationChip(citation, active) {
  const button = el('button', `cite ${citation.type === 'fact' ? 'fact' : citation.type === 'frame' ? 'frame' : ['profile', 'profile_memory', 'lupe'].includes(citation.type) ? 'profile' : ''}`);
  button.textContent = citation.marker;
  button.title = citationTitle(citation);
  button.addEventListener('click', () => openCitation(citation, active));
  return button;
}

function renderAnswerMeta(assistant, data) {
  const meta = assistant.querySelector('.answer-meta');
  meta.innerHTML = '';
  const status = el('span', 'badge', verificationLabel(data.verification_status));
  status.className = `badge ${data.verification_status === 'verified' ? 'ok' : data.verification_status === 'fallback' || data.verification_status === 'unverified' ? 'warn' : ''}`;
  meta.append(status);
  if (data.elapsed_ms != null) meta.append(el('span', '', '用时 ' + formatDuration(data.elapsed_ms)));
  if (data.images) meta.append(el('span', '', '核对截图 ' + data.images + ' 张'));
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
    verified: '已核对',
    source_confirmed: '依据已有记录',
    partial: '部分已核对',
    unverified: '未核对',
    fallback: '未完成截图核对',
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
  const body = active.assistant.querySelector('.assistant-body');
  const answer = active.assistant.querySelector('.answer-block');
  if (body && answer) body.insertBefore(box, answer);
  else active.assistant.querySelector('.cards-wrap').append(box);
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
    const body = assistant.querySelector('.assistant-body');
    if (body) body.append(warning);
    else assistant.querySelector('.cards-wrap').append(warning);
  }
  warning.textContent = message;
}

function showAssistantError(assistant, message, retryable) {
  if (!assistant) return;
  let box = assistant.querySelector('.error-box');
  if (!box) {
    box = el('div', 'error-box');
    const body = assistant.querySelector('.assistant-body');
    if (body) body.append(box);
    else assistant.querySelector('.cards-wrap').append(box);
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
  const cancelBtn = active.assistant.querySelector('.thinking-cancel');
  if (cancelBtn) cancelBtn.remove();
  const thinking = active.assistant.querySelector('.thinking-box');
  if (thinking) {
    thinking.classList.remove('is-live');
    thinking.classList.add('is-done');
    const hint = thinking.querySelector('.thinking-chevron');
    if (hint) hint.textContent = thinking.open ? '收起思考' : '查看思考';
  }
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
  const applied = data.applied_context || null;
  if (applied && applied.available) {
    if (applied.enabled === false) {
      wrap.append(el('div', 'context-hint-bar muted-bar', '本次仅查历史记录，未结合记忆'));
    } else if (applied.used) {
      const memory = el('ul', 'applied-memory context-hint-bar');
      const short = applied.short;
      if (applied.intent_thread) {
        const thread = applied.intent_thread;
        memory.append(el('li', '', '引用意图线程 · ' + thread.description +
          '（' + (thread.status === 'suspended' ? '已挂起' : '进行中') + ' · ' + thread.id + '）'));
      } else if (short?.summary) {
        const when = short.session_end ? '（' + formatTime(short.session_end, true) + '）' : '';
        const what = applied.reference ? '用焦点理解指代' : '参考焦点';
        memory.append(el('li', '', (applied.replay ? '回放最近会话 · ' : '') + what + when + ' · ' + short.summary));
      } else if (applied.reference) {
        memory.append(el('li', '', '结合最近会话理解指代 · ' + applied.reference));
      }
      const long = applied.long || {};
      const ranking = applied.ranking_hints || {};
      const add = (description, values) => {
        if (values?.length) memory.append(el('li', '', description + ' · ' + values.join('、')));
      };
      add('参考偏好', long.labels);
      add('排斥或已纠正的偏好', long.avoided);
      add('参考交互习惯', long.style);
      if (applied.reranked) {
        add('优先展示', ranking.positive);
        add('降低优先级', ranking.negative);
      }
      if (memory.children.length) wrap.append(memory);
      if (applied.reference) {
        const btn = el('button', 'btn-inline', '关闭记忆后重查');
        btn.addEventListener('click', () => {
          setUseLayeredContext(false);
          if (assistant._question) {
            $('#question').value = assistant._question;
            sendCurrentQuestion();
          }
        });
        wrap.append(btn);
      }
    }
  }
  const head = el('div', 'cards-head');
  head.append(el('b', '', '相关记录与截图'));
  if (applied && applied.reranked) {
    const rb = el('span', 'badge ok', '按相关度 · 当前会话与长期偏好重排');
    head.append(rb);
    const labels = (applied.long && applied.long.labels) || [];
    if (labels.length) {
      head.append(el('span', 'mini pref-hit', `参考偏好：${labels.slice(0, 3).join(' / ')}`));
    }
  } else {
    head.append(el('span', 'muted', data.ranking || ''));
  }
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
  wrap._renderedCards = cards;
  wrap._cardsData = data;
  const byEvent = new Map();
  (data.citations || []).forEach((citation) => {
    if (!citation.event_id) return;
    const rank = citation.type === 'frame' ? 2 : 1;
    byEvent.set(citation.event_id, Math.max(rank, byEvent.get(citation.event_id) || 0));
  });
  const ranked = cards.map((card, index) => ({ card, index, rank: byEvent.get(card.event_id) || 0 }));
  ranked.sort((left, right) => right.rank - left.rank);
  ranked.slice(0, 3).forEach(({ card, index, rank }) => grid.append(renderCard(card, index, rank)));
  wrap.append(grid);
  if (ranked.length > 3) {
    const remaining = el('details', 'remaining-cards');
    const label = '其余 ' + (ranked.length - 3) + ' 条记录';
    const toggle = el('summary', '', '展开' + label);
    const extra = el('div', 'cards');
    ranked.slice(3).forEach(({ card, index, rank }) => extra.append(renderCard(card, index, rank)));
    remaining.addEventListener('toggle', () => {
      toggle.textContent = (remaining.open ? '收起' : '展开') + label;
    });
    remaining.append(toggle, extra);
    wrap.append(remaining);
  }
  if (cursor < (data.total_hits || 0) && data.query_snapshot_id) {
    const more = el('div', 'load-more');
    const button = el('button', 'btn', `加载更多（已显示 ${cursor} / ${data.total_hits}）`);
    button.addEventListener('click', () => loadMoreCards(assistant, data.query_snapshot_id, cursor));
    more.append(button);
    wrap.append(more);
  }
}

function renderCard(card, index, citationRank = 0) {
  const node = el('article', 'card');
  node.dataset.eventId = card.event_id;
  node.dataset.eventVersionId = card.event_version_id;
  const top = el('div', 'card-top');
  top.append(el('div', 'rank', String(index + 1)));
  const time = el('div', 'card-time');
  time.append(el('b', '', formatTime(card.matched_observed_time || card.last_seen, true)));
  const chips = el('div', 'card-chips');
  if (card.app) chips.append(el('span', 'mini', card.app));
  chips.append(el('span', citationRank === 2 ? 'mini ok' : 'mini',
    citationRank === 2 ? '引用了截图' : citationRank === 1 ? '已引用' : '已有记录'));
  if (card.pending_frame_count) chips.append(el('span', 'mini warn', '待核对截图 ' + card.pending_frame_count + ' 张'));
  time.append(chips);
  top.append(time);
  node.append(top);

  const body = el('div', 'card-body');
  body.append(el('div', 'card-summary', card.summary || '（源摘要为空）'));
  const thumbs = el('div', 'thumbs');
  (card.matched_frames || []).slice(0, 2).forEach((frame) => {
    const button = el('button', 'thumb');
    const img = el('img');
    img.loading = 'lazy';
    img.src = frame.thumb_url;
    img.alt = '查看截图';
    img.addEventListener('error', () => {
      img.remove();
      button.append(el('span', 'small muted', '缩略图不可用'));
    });
    button.append(img);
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
  const frameCount = card.frame_count || card.matched_frames?.length || 0;
  if (frameCount) foot.append(el('span', 'muted', '共 ' + frameCount + ' 张截图'));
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
    const cards = [...wrap._renderedCards, ...(data.cards || [])];
    renderCardsSection(assistant, cards, { ...wrap._cardsData, total_hits: data.total_hits },
      data.next_cursor ?? data.total_hits);
    const remaining = wrap.querySelector('.remaining-cards');
    if (remaining) remaining.open = true;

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
    const wm = $('#badge-watermark');
    if (wm) {
      wm.className = 'badge optional warn';
      wm.querySelector('span:last-child').textContent =
        `处理到 ${formatTime(watermarks.data_end)} · 待聚合 ${watermarks.unprocessed_frames || 0} 帧`;
    }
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
  const hasCards = Boolean(message.cards && message.cards.length);
  const hasCites = Boolean(message.citations && message.citations.length);

  if (hasCards || hasCites || message.applied_context || message.reasoning_notes?.length) {
    const thinking = el('details', 'thinking-box is-done');
    const summary = el('summary', 'thinking-summary');
    const totalHits = message.total_hits || (message.cards || []).length;
    const titleText = thinkingTitle(totalHits, message.images);
    const toggleHint = el('span', 'thinking-chevron', '查看思考');
    summary.append(el('span', 'thinking-dot'), el('span', 'thinking-title', titleText), toggleHint);
    thinking.addEventListener('toggle', () => {
      toggleHint.textContent = thinking.open ? '收起思考' : '查看思考';
    });

    const thinkingBody = el('div', 'thinking-body');
    const cardsWrap = el('div', 'cards-wrap');
    const notes = el('div', 'reasoning-notes');
    renderReasoningNotes(notes, message.reasoning_notes);
    thinkingBody.append(notes, cardsWrap);
    thinking.append(summary, thinkingBody);
    body.append(thinking);
    wrapper.append(avatar, body);
    if (hasCards || message.applied_context) {
      wrapper._question = message.query_question;
      renderCardsSection(wrapper, message.cards || [], {
        total_hits: totalHits, ranking: '历史快照（原始版本）',
        query_snapshot_id: message.query_snapshot_id, applied_context: message.applied_context,
        citations: message.citations,
      }, (message.cards || []).length);
    }
    const cites = el('div', 'citations');
    if (hasCites) {
      cites.append(el('span', 'small muted', '引用定位：'));
      (message.citations || []).forEach((citation) => {
        cites.append(renderCitationChip(citation, { cards: message.cards || [] }));
      });
    }
    thinkingBody.append(cites);
    renderTechnicalDetails(thinkingBody, message);
  }

  const answer = el('div', 'answer-block');
  const text = el('div', 'answer-text');
  text.innerHTML = renderAnswerText(message.content || '', message.citations || []);
  bindInlineCitations(text, message.citations || [], { cards: message.cards || [] });
  answer.append(text);
  const meta = el('div', 'answer-meta');
  const badge = el('span', 'badge', verificationLabel(message.verification_status));
  meta.append(badge);
  if (message.elapsed_ms != null) meta.append(el('span', '', '用时 ' + formatDuration(message.elapsed_ms)));
  if (message.images) meta.append(el('span', '', '核对截图 ' + message.images + ' 张'));
  const actions = el('div', 'answer-actions');
  const feedback = el('button', 'link', '标错/补充');
  feedback.addEventListener('click', () => openFeedback(wrapper, message));
  const rerun = el('button', 'link', '重新检索');
  rerun.addEventListener('click', () => rerunRequest(message.request_id));
  actions.append(feedback, rerun);
  meta.append(actions);
  answer.append(meta);
  wrapper.dataset.requestId = message.request_id || '';
  wrapper.dataset.messageId = message.message_id || '';
  body.append(answer);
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
  const cards = active?.cards || [];
  const fromContext = cards.find((card) => card.event_id === eventId);
  if (fromContext) return fromContext;
  const node = active?.assistant && $$('.card', active.assistant).find((card) => card.dataset.eventId === eventId);
  return node ? { event_version_id: node.dataset.eventVersionId } : null;
}

async function openCitation(citation, active) {
  if (citation.type === 'lupe') {
    window.LupeUI?.openCitation(citation);
    return;
  }
  if (citation.type === 'profile' || citation.type === 'profile_memory') {
    if (window.ProfileUI && typeof window.ProfileUI.openCitation === 'function') {
      window.ProfileUI.openCitation(citation);
    } else {
      toast('画像详情组件尚未加载');
    }
    return;
  }
  const eventVersionId = citation.event_version_id || findCardByEventId(citation.event_id, active)?.event_version_id;
  if (!eventVersionId) {
    toast('这条引用的原始事件版本不在当前页面，打开会话后重试。');
    return;
  }
  if (citation.type === 'frame') {
    try {
      const payload = await getEvent(eventVersionId);
      const frames = payload.frames || [];
      const index = frames.findIndex((frame) => frame.frame_id === citation.frame_id);
      if (index < 0) { toast('这条引用的截图在原始事件版本中不可用'); return; }
      openViewer(frames, index, { eventVersionId, factId: citation.fact_id });
      closeModal('event-modal');
    } catch (error) {
      toast(`打开截图失败：${error.message}`);
    }
    return;
  }
  await openEvent(eventVersionId, citation.fact_id, null);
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
  const list = (frames || []).filter((frame) => frame && (frame.evidence_version_id || frame.frame_id || frame.thumb_url));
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

function openFrameViewer(frameIds, index = 0) {
  const frames = (frameIds || []).filter(Boolean).map((fid) => ({
    frame_id: fid,
    seq: '—',
    capture_time: '',
    sha256: '',
    thumb_url: `/api/memory/frames/${encodeURIComponent(fid)}/thumbnail?w=480`,
    image_url: `/api/memory/frames/${encodeURIComponent(fid)}/image`,
  }));
  openViewer(frames, index, {});
}

function setUseLayeredContext(enabled) {
  state.useLayeredContext = Boolean(enabled);
  const toggle = $('#use-layered-toggle');
  if (toggle) toggle.checked = state.useLayeredContext;
  const strip = $('#memory-context-strip');
  if (strip) strip.classList.toggle('is-off', !state.useLayeredContext);
}

function renderViewer() {
  const viewer = state.viewer;
  const frame = viewer.frames[viewer.index];
  const img = $('#viewer-image');
  viewer.originalLoaded = false;
  viewer.zoom = 1;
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
  $('#feedback-kind').value = 'correction';
  const refs = $('#feedback-profile-refs');
  refs.hidden = true;
  refs.replaceChildren();
  $('#feedback-submit').disabled = false;
  showModal('feedback-modal');
}

async function submitFeedback() {
  const target = state.feedbackTarget || {};
  const comment = $('#feedback-comment').value.trim();
  const suggested = $('#feedback-suggested').value.trim();
  const kind = $('#feedback-kind').value;
  const vote = ['thumbs_up', 'thumbs_down', 'preference_inaccurate'].includes(kind);
  if (!vote && !comment && !suggested) { toast('请填写说明或建议'); return; }
  const button = $('#feedback-submit');
  button.disabled = true;
  let correctionOffered = false;
  try {
    await api('/api/feedback', {
      method: 'POST',
      body: {
        conversation_id: target.conversationId || null,
        request_id: target.requestId || null,
        message_id: target.messageId || null,
        target_type: 'answer',
        target_id: target.requestId || '',
        kind,
        comment,
        suggested_text: suggested,
        original: target.original || {},
      },
    });
    if (target.requestId && ['thumbs_down', 'preference_inaccurate'].includes(kind)) {
      const data = await api('/api/requests/' + encodeURIComponent(target.requestId) + '/layered-refs')
        .catch(() => ({ refs: [] }));
      if (state.feedbackTarget === target && data.refs?.length) {
        showAnswerCorrections(target.requestId, data.refs);
        correctionOffered = true;
      }
    }
    if (!correctionOffered && state.feedbackTarget === target) closeModal('feedback-modal');
    toast('已保存反馈');
  } catch (error) {
    toast(`提交失败：${error.message}`);
  } finally {
    if (state.feedbackTarget === target && !correctionOffered) button.disabled = false;
  }
}

function showAnswerCorrections(requestId, refs) {
  const box = $('#feedback-profile-refs');
  box.hidden = false;
  box.replaceChildren(el('p', 'small', '选择本次引用中需要纠偏的条目'));
  refs.forEach((ref) => {
    const row = el('div', 'form-row');
    row.append(el('strong', '', ref.label));
    const select = el('select');
    const isRoutine = ref.kind === 'lupe_routine';
    const choices = isRoutine ? [['disable', '停用例程'], ['negate', '否定例程']] :
      [['modify', '修改偏好'], ['negate', '否定偏好'], ['disable', '移除偏好']];
    choices.forEach(([value, label]) => {
      const option = el('option', '', label);
      option.value = value;
      select.append(option);
    });
    select.setAttribute('aria-label', '纠偏操作');
    const text = el('input');
    text.maxLength = 300;
    text.placeholder = '填写更正后的偏好';
    text.setAttribute('aria-label', '更正后的偏好');
    text.hidden = isRoutine;
    select.addEventListener('change', () => { text.hidden = select.value !== 'modify'; });
    const apply = el('button', 'btn subtle', '确认纠偏');
    apply.type = 'button';
    apply.addEventListener('click', async () => {
      if (select.value === 'modify' && !text.value.trim()) { toast('请填写更正后的偏好'); return; }
      apply.disabled = true;
      try {
        await api('/api/requests/' + encodeURIComponent(requestId) + '/layered-correction', {
          method: 'POST', body: { kind: ref.kind, key: ref.ref_key, action: select.value, text: text.value.trim() },
        });
        row.replaceChildren(el('span', 'small', ref.label + ' · 已纠偏'));
      } catch (error) {
        toast('纠偏失败：' + error.message);
        apply.disabled = false;
      }
    });
    row.append(select, text, apply);
    box.append(row);
  });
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
  const layeredToggle = $('#use-layered-toggle');
  if (layeredToggle) {
    layeredToggle.checked = state.useLayeredContext;
    layeredToggle.addEventListener('change', () => setUseLayeredContext(layeredToggle.checked));
  }
  window.WorkbenchApp = { openFrameViewer, openViewer, showModal, closeModal, toast, setUseLayeredContext };
}

init();
