/* 画像 / 当前意图视图（同源、无外部依赖）。
 *
 * 复用问答页的单用户、无登录会话；画像接口只读 profile_* 派生表。
 * 所有用户修正都绑定 assertion + scope + version；页面明确区分
 * 有支持、候选、待复核、待更新和用户否定，不把候选写成确定结论。
 */
'use strict';

const P = {
  view: 'chat',
  scope: { preset: '24h', start: null, end: null, devices: [] },
  data: null,
  timer: null,
  busy: false,
  pending: false,
  capabilities: null,
  detail: null,
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function esc(text) {
  return String(text == null ? '' : text)
    .split('&').join('&amp;').split('<').join('&lt;').split('>').join('&gt;')
    .split('"').join('&quot;').split("'").join('&#39;');
}

function node(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}

function fmtTime(iso, seconds = false) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return new Intl.DateTimeFormat('zh-CN', {
    month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',
    ...(seconds ? { second: '2-digit' } : {}), hour12: false,
  }).format(d);
}

function fmtFull(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return new Intl.DateTimeFormat('zh-CN', {
    year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit',
    minute: '2-digit', second: '2-digit', hour12: false,
  }).format(d);
}

function fmtRange(scope) {
  if (!scope) return '—';
  if (scope.preset === 'all' || (!scope.start && !scope.end)) return scope.label || '全部已有记录';
  return `${fmtFull(scope.start)} ~ ${fmtFull(scope.end)}`;
}

function toast(message, ms = 2800) {
  const box = $('#toast');
  if (!box) return;
  box.textContent = message;
  box.classList.add('show');
  window.clearTimeout(toast._timer);
  toast._timer = window.setTimeout(() => box.classList.remove('show'), ms);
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

function scopeQuery() {
  const params = new URLSearchParams();
  params.set('auto', '1');
  if (P.scope.preset && P.scope.preset !== 'custom') params.set('preset', P.scope.preset);
  if (P.scope.start) params.set('start', P.scope.start);
  if (P.scope.end) params.set('end', P.scope.end);
  if (P.scope.devicesAll) {
    params.set('devices', '__all__');
  } else if (P.scope.devices && P.scope.devices.length) {
    params.set('devices', P.scope.devices.join(','));
  }
  return params.toString();
}

/* ------------------------------------------------------------------ 视图切换 */
const VIEW_TITLES = {
  now: '此刻与实时监控',
  profile: '偏好画像',
  timeline: '行为时间线',
};
let savedChatTitle = '';

function switchView(view, load = true) {
  const prevView = P.view;
  const titleEl = $('#conversation-title');
  if (titleEl) {
    if (prevView === 'chat' && view !== 'chat') {
      savedChatTitle = titleEl.textContent || '新的对话';
    }
    if (view === 'chat') {
      if (savedChatTitle) titleEl.textContent = savedChatTitle;
    } else if (VIEW_TITLES[view]) {
      titleEl.textContent = VIEW_TITLES[view];
    }
  }
  P.view = view;
  $$('.view-tab').forEach((tab) => tab.classList.toggle('active', tab.dataset.view === view));
  $$('.view-panel').forEach((panel) => panel.classList.toggle('active', panel.id === `${view}-view`));
  window.dispatchEvent(new CustomEvent('workbench:view', { detail: { view, load } }));
  if (!load) return;
  if (view === 'profile' && $('#profile-legacy-panel') && !$('#profile-legacy-panel').hidden) {
    loadProfile(false);
  }
  if (view === 'intent') loadIntent(false);
}

function bindTabs() {
  $$('.view-tab').forEach((tab) => {
    tab.addEventListener('click', () => switchView(tab.dataset.view));
  });
}

/* ------------------------------------------------------------------ 范围 */
function bindScope() {
  const onPreset = (event) => {
    const chip = event.target.closest('.chip');
    if (!chip) return;
    const preset = chip.dataset.preset;
    if (!preset) return;
    if (preset === 'custom') {
      $('#profile-custom-range').classList.add('show');
      return;
    }
    P.scope = { preset, start: null, end: null, devices: P.scope.devices, devicesAll: P.scope.devicesAll };
    syncChips();
    $('#profile-custom-range').classList.remove('show');
    refreshActive();
  };
  if ($('#profile-presets')) $('#profile-presets').addEventListener('click', onPreset);
  if ($('#intent-presets')) $('#intent-presets').addEventListener('click', onPreset);
  if ($('#profile-custom-chip')) {
    $('#profile-custom-chip').addEventListener('click', (event) => {
      event.stopPropagation();
      $('#profile-custom-range').classList.add('show');
    });
  }
  if ($('#profile-range-cancel')) {
    $('#profile-range-cancel').addEventListener('click', () => {
      $('#profile-custom-range').classList.remove('show');
    });
  }
  if ($('#profile-range-apply')) {
    $('#profile-range-apply').addEventListener('click', () => {
      const start = $('#profile-range-start').value;
      const end = $('#profile-range-end').value;
      if (!start && !end) { toast('请至少填写开始或结束时间'); return; }
      P.scope = {
        preset: 'custom',
        start: start ? new Date(start).toISOString() : null,
        end: end ? new Date(end).toISOString() : null,
        devices: P.scope.devices,
      };
      syncChips();
      $('#profile-custom-range').classList.remove('show');
      refreshActive();
    });
  }
  if ($('#profile-device')) {
    $('#profile-device').addEventListener('change', (event) => {
      const value = event.target.value;
      P.scope.devices = value === '__all__' ? [] : (value ? [value] : []);
      P.scope.devicesAll = value === '__all__';
      refreshActive();
    });
  }
  if ($('#profile-analyze')) $('#profile-analyze').addEventListener('click', () => triggerAnalyze());
  if ($('#profile-refresh')) $('#profile-refresh').addEventListener('click', () => refreshActive());
  if ($('#intent-refresh')) $('#intent-refresh').addEventListener('click', () => loadIntent(false));
  if ($('#memory-submit')) $('#memory-submit').addEventListener('click', submitMemory);
}

function syncChips() {
  $$('#profile-presets .chip, #intent-presets .chip').forEach((chip) => {
    chip.classList.toggle('active', chip.dataset.preset === P.scope.preset);
  });
}

function refreshActive() {
  loadProfile(false);
}

function scopeFilters() {
  const filters = {};
  if (P.scope.preset && P.scope.preset !== 'custom') filters.preset = P.scope.preset;
  if (P.scope.start) filters.start = P.scope.start;
  if (P.scope.end) filters.end = P.scope.end;
  if (P.scope.devicesAll) {
    filters.all_devices = true;
    filters.device_ids = [];
  } else if (P.scope.devices && P.scope.devices.length) {
    filters.device_ids = P.scope.devices;
  }
  return filters;
}

async function triggerAnalyze() {
  try {
    toast('已提交分析任务，后台排队执行…');
    await api('/api/profile/analyze', { method: 'POST', body: { filters: scopeFilters(), auto: true } });
    window.setTimeout(() => loadProfile(false), 600);
  } catch (error) {
    toast(`提交失败：${error.message}`);
  }
}

async function loadDevices() {
  try {
    const data = await api('/api/capabilities');
    P.capabilities = data;
  } catch (_) {
    P.capabilities = null;
  }
  const select = $('#profile-device');
  if (!select) return;
  select.innerHTML = '';
  const current = node('option', '', `当前设备 · ${(P.capabilities && P.capabilities.source && P.capabilities.source.device_id) || '—'}`);
  current.value = (P.capabilities && P.capabilities.default_device_id) || '';
  select.append(current);
  const all = node('option', '', '所有设备');
  all.value = '__all__';
  select.append(all);
  select.value = current.value;
  if (current.value) P.scope.devices = [current.value];
}

/* ------------------------------------------------------------------ 加载 */
async function loadProfile(poll = false) {
  if (P.busy) {
    if (!poll) P.pending = true;
    return;
  }
  P.busy = true;
  if (!poll) {
    $('#profile-notice').innerHTML = '';
    $('#profile-progress').hidden = true;
    if (!P.data) {
      $('#profile-content').innerHTML = '<div class="empty-state small"><h3>正在读取画像…</h3><p>后台分析会先返回进度，不阻塞问答。</p></div>';
    }
  }
  try {
    const data = await api(`/api/profile/overview?${scopeQuery()}`);
    P.data = data;
    renderOverview(data);
    schedulePoll(data);
  } catch (error) {
    if (!poll) {
      $('#profile-notice').className = 'notice danger show';
      $('#profile-notice').textContent = `画像加载失败：${error.message}`;
    }
  } finally {
    P.busy = false;
    if (P.pending) {
      P.pending = false;
      window.setTimeout(() => loadProfile(false), 80);
    }
  }
}

function schedulePoll(data) {
  window.clearTimeout(P.timer);
  P.timer = null;
  const status = data && data.analysis ? data.analysis.status : '';
  if (['queued', 'running'].includes(status) && P.view === 'profile') {
    P.timer = window.setTimeout(() => loadProfile(true), 2200);
  }
}

function renderOverview(data) {
  const scope = data.scope || {};
  const wm = data.watermark || {};
  $('#profile-watermark').textContent = wm.source_run_id
    ? `源 ${wm.source_run_id} · state ${wm.source_state_version} · seq ${wm.stable_seq} · ${fmtTime(wm.last_success_at, true)}`
    : '该范围尚未分析';
  const noticeBox = $('#profile-notice');
  const notices = [...(data.notices || [])];
  noticeBox.innerHTML = '';
  noticeBox.className = notices.length ? 'notice show' : 'notice';
  notices.forEach((text) => {
    const line = node('div', 'notice-line', text);
    noticeBox.append(line);
  });
  const progress = $('#profile-progress');
  const status = data.analysis ? data.analysis.status : 'unknown';
  if (['queued', 'running'].includes(status)) {
    progress.hidden = false;
    const job = (data.jobs || []).find((item) => item.status === status) || {};
    const p = job.progress || (data.analysis && data.analysis.progress) || {};
    progress.innerHTML = '';
    progress.append(node('b', '', status === 'running' ? '后台分析中' : '已排队等待分析'));
    progress.append(node('span', '', ` ${p.stage || 'queued'}${p.done != null ? ` · ${p.done}/${p.total}` : ''}${p.assertion ? ` · ${p.assertion}` : ''}`));
    const bar = node('div', 'bar');
    const fill = node('i');
    const total = Number(p.total || 0);
    const done = Number(p.done || 0);
    fill.style.width = total ? `${Math.max(4, Math.round(done / total * 100))}%` : '24%';
    bar.append(fill);
    progress.append(bar);
  } else {
    progress.hidden = true;
  }
  renderProfileContent(data);
  renderIntentContent(data);
}

function sectionTitle(title, count, extra = '') {
  const head = node('div', 'profile-section-head');
  head.append(node('h3', '', title));
  if (count != null) head.append(node('span', 'badge', String(count)));
  if (extra) head.append(node('span', 'small muted', extra));
  return head;
}

function renderProfileContent(data) {
  const box = $('#profile-content');
  box.innerHTML = '';
  const supported = data.supported || [];
  const candidates = data.candidates || [];
  const review = [...(data.needs_review || []), ...(data.needs_update || [])];
  const memories = data.memories || [];

  const memHead = sectionTitle('用户明确记忆', memories.length, '独立来源，与截图行为证据分开');
  const memSection = node('section', 'profile-section');
  memSection.append(memHead);
  const memActions = node('div', 'profile-actions');
  const addMem = node('button', 'btn primary small', '＋ 记住一条');
  addMem.id = 'memory-button';
  addMem.addEventListener('click', openMemoryModal);
  memActions.append(addMem);
  memSection.append(memActions);
  if (!memories.length) {
    memSection.append(node('p', 'muted small', '没有生效中的明确记忆。普通聊天不会自动写入。'));
  } else {
    const grid = node('div', 'memory-grid');
    memories.forEach((memory) => grid.append(renderMemory(memory)));
    memSection.append(grid);
  }
  box.append(memSection);

  const supSection = node('section', 'profile-section');
  supSection.append(sectionTitle('有支持的结论', supported.length, '达到类型门槛且关键证据已核验'));
  if (!supported.length) {
    supSection.append(node('p', 'muted small', '当前范围没有达到门槛的正式结论；可展开候选，或切换范围。空结果不等于用户没有兴趣。'));
  } else {
    const groups = ['intent', 'interest', 'preference', 'pattern'];
    groups.forEach((type) => {
      const items = supported.filter((item) => item.assertion_type === type);
      if (!items.length) return;
      const group = node('div', 'profile-group');
      group.append(node('h4', '', typeName(type)));
      const grid = node('div', 'profile-grid');
      items.forEach((item) => grid.append(renderCard(item, false)));
      group.append(grid);
      supSection.append(group);
    });
  }
  box.append(supSection);

  if (candidates.length) {
    const details = node('details', 'profile-section fold');
    const summary = node('summary', '');
    summary.append(node('b', '', `候选（证据有限） ${candidates.length}`));
    summary.append(node('span', 'muted small', '未达门槛或核验未完成，不能当成确定结论'));
    details.append(summary);
    const grid = node('div', 'profile-grid');
    candidates.forEach((item) => grid.append(renderCard(item, true)));
    details.append(grid);
    box.append(details);
  }

  if (review.length) {
    const details = node('details', 'profile-section fold danger-fold');
    details.open = true;
    const summary = node('summary', '');
    summary.append(node('b', '', `待复核 / 待更新 ${review.length}`));
    summary.append(node('span', 'muted small', '直接反证、核验矛盾或源证据失效；不冒充最新结论'));
    details.append(summary);
    const grid = node('div', 'profile-grid');
    review.forEach((item) => grid.append(renderCard(item, false, true)));
    details.append(grid);
    box.append(details);
  }

  if ((data.negated || []).length) {
    const details = node('details', 'profile-section fold');
    const summary = node('summary', '');
    summary.append(node('b', '', `用户否定 ${data.negated.length}`));
    details.append(summary);
    const grid = node('div', 'profile-grid');
    data.negated.forEach((item) => grid.append(renderCard(item, false)));
    details.append(grid);
    box.append(details);
  }

  const jobSection = node('section', 'profile-section small');
  jobSection.append(sectionTitle('分析任务与水位', null, '模型调用在事务外，失败不改用户意图阶段'));
  const wm = data.watermark || {};
  const stats = data.stats || {};
  jobSection.append(node('p', 'muted',
    `分析状态 ${data.analysis ? data.analysis.status : '—'}；源 ${wm.source_run_id || '—'}；`
    + `state_version ${wm.source_state_version ?? '—'}；observed/stable seq ${wm.observed_seq ?? '—'}/${wm.stable_seq ?? '—'}；`
    + `数据时段 ${fmtFull(wm.data_start)} ~ ${fmtFull(wm.data_end)}。`
  ));
  jobSection.append(node('p', 'muted',
    `结论 ${stats.supported || 0} 有支持 / ${stats.candidates || 0} 候选 / ${stats.needs_review || 0} 待复核；`
    + `分析任务 ${JSON.stringify((data.analysis && data.analysis.queue) || {})}。`
  ));
  const jobs = (data.jobs || []).slice(0, 4);
  if (jobs.length) {
    const list = node('ul', 'job-list');
    jobs.forEach((job) => {
      const li = node('li', '');
      li.append(node('span', 'mini', job.status));
      li.append(node('span', '', ` ${job.kind} · ${job.scope_key || ''} · ${fmtTime(job.created_at, true)}`));
      if (job.error) li.append(node('span', 'danger-text', ` ${String(job.error).slice(0, 120)}`));
      list.append(li);
    });
    jobSection.append(list);
  }
  box.append(jobSection);
}

function renderMemory(memory) {
  const card = node('article', 'memory-card');
  card.dataset.testid = 'memory-card';
  card.dataset.memoryId = memory.memory_id;
  card.append(node('div', 'memory-text', memory.statement_text));
  const meta = node('div', 'memory-meta');
  meta.append(node('span', '', `生效 ${fmtFull(memory.effective_from)}${memory.effective_to ? ` ~ ${fmtFull(memory.effective_to)}` : ' 起（撤销前持续）'}`));
  meta.append(node('span', 'mini', '用户自述'));
  card.append(meta);
  const actions = node('div', 'profile-actions');
  const revoke = node('button', 'link danger-text', '撤销');
  revoke.addEventListener('click', async () => {
    if (!window.confirm('撤销这条明确记忆？原始事件和截图不会删除，历史记录保留。')) return;
    try {
      await api(`/api/profile/memories/${encodeURIComponent(memory.memory_id)}/revoke`, { method: 'POST' });
      toast('已撤销该记忆');
      loadProfile(false);
    } catch (error) { toast(`撤销失败：${error.message}`); }
  });
  actions.append(revoke);
  card.append(actions);
  return card;
}

function typeName(type) {
  return {
    intent: '近期目标 / 意图', interest: '兴趣主题', preference: '选择偏好', pattern: '本次观测内的重复模式',
    memory: '用户记忆',
  }[type] || type;
}

function levelLabel(item) {
  if (item.user_state === 'negated') return '用户已否定';
  if (item.review_state === 'needs_update' || item.scope_status === 'needs_update') return '待更新';
  if (item.review_state === 'needs_review') return '待复核';
  if (item.maturity === 'supported') {
    return { strong: '支持较充分', some: '有一定支持', limited: '证据有限' }[item.support_level] || '有支持';
  }
  return '证据有限（候选）';
}

function stageLabel(stage) {
  return { unknown: '阶段未知', in_progress: '进行中', completed: '已完成', abandoned: '用户声明放弃' }[stage] || '—';
}

function renderCard(item, candidate = false, review = false) {
  const card = node('article', `profile-card ${candidate ? 'candidate' : ''} ${review ? 'review' : ''}`);
  card.dataset.testid = 'profile-card';
  card.dataset.versionId = item.version_id;
  card.dataset.assertionId = item.assertion_id;
  card.dataset.type = item.assertion_type;
  const top = node('div', 'profile-card-top');
  const badges = node('div', 'profile-badges');
  badges.append(node('span', `mini type-${item.assertion_type}`, typeName(item.assertion_type)));
  badges.append(node('span', `mini ${item.maturity === 'supported' ? 'ok' : 'warn'}`, levelLabel(item)));
  if (item.intent_stage && item.intent_stage !== 'unknown') {
    badges.append(node('span', 'mini stage-tag', stageLabel(item.intent_stage)));
  }
  if (item.user_state === 'confirmed') badges.append(node('span', 'mini ok', '用户已确认'));
  top.append(badges);
  top.append(node('span', 'small muted', `v${item.version_no}`));
  card.append(top);
  card.append(node('h4', 'profile-name', item.canonical_name || item.object_label || '未命名结论'));
  card.append(node('div', 'profile-text', item.text || ''));
  const meta = node('div', 'profile-meta');
  meta.append(node('span', '', `独立支持 ${item.support_count ?? 0}`));
  meta.append(node('span', '', `范围 ${fmtRange(item.scope)}`));
  meta.append(node('span', '', `更新 ${fmtTime(item.generated_at, true)}`));
  if (item.verification && item.verification.verified) meta.append(node('span', 'mini ok', '关键证据已核验'));
  else meta.append(node('span', 'mini warn', '核验未完成'));
  if (item.counter_count) meta.append(node('span', 'mini warn', `反证 ${item.counter_count}`));
  card.append(meta);
  if ((item.steps || []).length) {
    const steps = node('ol', 'profile-steps');
    item.steps.slice(0, 6).forEach((step) => {
      const li = node('li');
      li.append(node('b', '', fmtTime(step.observed_time, true)));
      li.append(node('span', '', ` ${step.action}${step.object_label ? ` ${String(step.object_label).slice(0, 80)}` : ''}`));
      steps.append(li);
    });
    card.append(steps);
  }
  if ((item.alternatives || []).length) {
    const details = node('details', 'profile-alt');
    details.append(node('summary', '', '备选解释 / 限制'));
    const ul = node('ul');
    item.alternatives.slice(0, 4).forEach((alt) => ul.append(node('li', '', alt)));
    details.append(ul);
    card.append(details);
  }
  if (review && item.review_reason) {
    card.append(node('div', 'review-note', `待复核原因：${item.review_reason}`));
  }
  if ((item.evidence_preview || []).length) {
    const thumbs = node('div', 'profile-thumbs');
    item.evidence_preview.slice(0, 3).forEach((ev) => {
      if (!ev.sha256) return;
      const a = node('a', 'profile-thumb');
      a.href = `/api/profile/evidence/${ev.sha256}/image`;
      a.target = '_blank';
      a.rel = 'noopener';
      const img = node('img');
      img.loading = 'lazy';
      img.src = `/api/profile/evidence/${ev.sha256}/thumbnail?w=320`;
      img.alt = `证据 ${ev.event_id || ''}`;
      a.append(img);
      a.append(node('span', 'thumb-tag', ev.event_id || '截图'));
      thumbs.append(a);
    });
    if (thumbs.children.length) card.append(thumbs);
  }
  const actions = node('div', 'profile-actions');
  const detail = node('button', 'link', '详情与证据');
  detail.addEventListener('click', () => openDetail(item.version_id));
  actions.append(detail);
  if (!review && item.assertion_status !== 'removed') {
    actions.append(actionButton('确认', item, 'confirm', 'ok'));
    actions.append(actionButton('否定', item, 'negate'));
    actions.append(actionButton('修改', item, 'modify'));
  }
  if (item.assertion_status === 'removed' || item.scope_status === 'removed') {
    actions.append(actionButton('恢复', item, 'restore', 'ok'));
  } else {
    actions.append(actionButton('移除', item, 'remove', 'danger'));
  }
  card.append(actions);
  return card;
}

function actionButton(label, item, action, cls = '') {
  const button = node('button', `link ${cls === 'danger' ? 'danger-text' : cls === 'ok' ? 'ok-text' : ''}`, label);
  button.dataset.action = action;
  button.addEventListener('click', () => {
    if (action === 'modify') {
      const next = window.prompt('修改这条画像结论（会保留原推断和历史版本）：', item.text || '');
      if (next == null) return;
      if (!next.trim()) { toast('修改内容不能为空'); return; }
      override(item, action, next.trim());
      return;
    }
    const prompts = {
      confirm: '确认这条结论？确认状态与行为证据分开保存。',
      negate: '否定这条结论？你的否定优先，之后的新冲突会进入待复核。',
      remove: '移除这条画像条目？原始事件和截图不会删除；旧证据不会自动复活该条目。',
      restore: '恢复这条画像条目？只有你明确确认后才恢复。',
    };
    if (!window.confirm(prompts[action] || '继续？')) return;
    override(item, action, '');
  });
  return button;
}

async function override(item, action, newText) {
  try {
    await api(`/api/profile/assertions/${encodeURIComponent(item.assertion_id)}/overrides`, {
      method: 'POST',
      body: {
        action, scope_key: item.scope_key, new_text: newText || '', note: `web ${action}`,
      },
    });
    toast(action === 'remove' ? '已移除；旧证据不会自动恢复条目' : '已保存用户修正');
    loadProfile(false);
    if (P.detail && P.detail.version_id === item.version_id) {
      openDetail(item.version_id);
    }
  } catch (error) {
    toast(`操作失败：${error.message}`);
  }
}

/* ------------------------------------------------------------------ 意图视图 */
async function loadIntent(poll = false) {
  const current = P.data && P.data.scope;
  const sameScope = current && current.preset === P.scope.preset
    && String(current.start || '') === String(P.scope.start || '')
    && String(current.end || '') === String(P.scope.end || '');
  if (!P.data || !sameScope) {
    await loadProfile(false);
    return;
  }
  renderIntentContent(P.data);
}

function renderIntentContent(data) {
  const box = $('#intent-content');
  if (!box) return;
  $('#intent-watermark').textContent = data.watermark && data.watermark.source_run_id
    ? `源 ${data.watermark.source_run_id} · state ${data.watermark.source_state_version} · ${fmtTime(data.watermark.last_success_at, true)}`
    : '该范围尚未分析';
  box.innerHTML = '';
  const intents = [...(data.supported || []), ...(data.candidates || []), ...(data.needs_review || []), ...(data.needs_update || [])]
    .filter((item) => item.assertion_type === 'intent');
  const notice = $('#intent-notice');
  notice.innerHTML = '';
  notice.className = (data.notices || []).length ? 'notice show' : 'notice';
  (data.notices || []).forEach((text) => notice.append(node('div', 'notice-line', text)));
  if (!intents.length) {
    box.append(node('p', 'muted', '当前范围没有形成意图条目。普通浏览只产生候选，空结果不代表没有目标；可切换“全部”或自定义历史范围。'));
    return;
  }
  const stages = ['in_progress', 'completed', 'unknown', 'abandoned'];
  stages.forEach((stage) => {
    const items = intents.filter((item) => item.intent_stage === stage);
    if (!items.length) return;
    const section = node('section', 'profile-section');
    section.append(sectionTitle(stageLabel(stage), items.length));
    const grid = node('div', 'intent-grid');
    items.forEach((item) => grid.append(renderIntentCard(item)));
    section.append(grid);
    box.append(section);
  });
}

function renderIntentCard(item) {
  const card = node('article', 'profile-card intent-card');
  card.dataset.testid = 'intent-card';
  card.dataset.versionId = item.version_id;
  const top = node('div', 'profile-card-top');
  const badges = node('div', 'profile-badges');
  badges.append(node('span', 'mini type-intent', stageLabel(item.intent_stage)));
  badges.append(node('span', `mini ${item.maturity === 'supported' ? 'ok' : 'warn'}`, levelLabel(item)));
  if (item.review_state === 'needs_review' || item.review_state === 'needs_update') {
    badges.append(node('span', 'mini warn', item.review_state === 'needs_update' ? '待更新' : '待复核'));
  }
  top.append(badges);
  top.append(node('span', 'small muted', `v${item.version_no}`));
  card.append(top);
  card.append(node('h4', 'profile-name', item.canonical_name || '意图'));
  card.append(node('div', 'profile-text', item.text || ''));
  if ((item.steps || []).length) {
    const timeline = node('ol', 'intent-timeline');
    item.steps.forEach((step) => {
      const li = node('li');
      li.append(node('time', '', fmtTime(step.observed_time, true)));
      li.append(node('b', '', `${step.action}${step.object_label ? ` ${String(step.object_label).slice(0, 90)}` : ''}`));
      if (step.stage_after && step.stage_after !== 'unknown') li.append(node('span', 'mini', stageLabel(step.stage_after)));
      timeline.append(li);
    });
    card.append(timeline);
  }
  const meta = node('div', 'profile-meta');
  meta.append(node('span', '', `步骤支持 ${item.support_count ?? 0}`));
  meta.append(node('span', '', `范围 ${fmtRange(item.scope)}`));
  if (item.coverage && item.coverage.stage_reason) meta.append(node('span', '', item.coverage.stage_reason));
  card.append(meta);
  const actions = node('div', 'profile-actions');
  const detail = node('button', 'link', '详情与证据');
  detail.addEventListener('click', () => openDetail(item.version_id));
  actions.append(detail);
  actions.append(actionButton('确认', item, 'confirm', 'ok'));
  actions.append(actionButton('否定', item, 'negate'));
  if (item.assertion_status === 'removed') actions.append(actionButton('恢复', item, 'restore', 'ok'));
  card.append(actions);
  return card;
}

/* ------------------------------------------------------------------ 详情 */
async function openDetail(versionId) {
  if (!versionId) return;
  try {
    const detail = await api(`/api/profile/assertions/${encodeURIComponent(versionId)}`);
    P.detail = detail;
    renderDetail(detail);
    $('#profile-detail-modal').classList.add('show');
  } catch (error) {
    toast(`读取详情失败：${error.message}`);
  }
}

function renderDetail(detail) {
  const box = $('#profile-detail-body');
  box.innerHTML = '';
  $('#profile-detail-title').textContent = `${typeName(detail.assertion_type)} · ${detail.canonical_name || ''}`;
  const head = node('div', 'detail-head');
  head.append(node('span', `mini type-${detail.assertion_type}`, typeName(detail.assertion_type)));
  head.append(node('span', `mini ${detail.maturity === 'supported' ? 'ok' : 'warn'}`, levelLabel(detail)));
  head.append(node('span', 'mini', `版本 v${detail.version_no}`));
  head.append(node('span', 'mini', `用户态度 ${detail.user_state || 'unconfirmed'}`));
  head.append(node('span', 'mini', `阶段 ${stageLabel(detail.intent_stage)}`));
  head.append(node('span', 'mini', `范围 ${fmtRange(detail.scope)}`));
  box.append(head);
  box.append(node('div', 'detail-text', detail.text || ''));
  const meta = node('div', 'profile-meta');
  meta.append(node('span', '', `支持单元 ${detail.support_count}；不同动作类型 ${detail.distinct_action_types}`));
  meta.append(node('span', '', `生成 ${fmtFull(detail.generated_at)}`));
  meta.append(node('span', '', `规则 ${detail.rules_version} / 提示词 ${detail.prompt_version}`));
  if (detail.source_binding && detail.source_binding.run_id) {
    meta.append(node('span', '', `源 ${detail.source_binding.run_id} · state ${detail.source_binding.state_version} · seq ${detail.source_binding.stable_seq}`));
  }
  if (detail.verification && detail.verification.verified) meta.append(node('span', 'mini ok', '关键证据已核验'));
  box.append(meta);
  if (detail.review_reason) box.append(node('div', 'review-note', `复核说明：${detail.review_reason}`));

  if ((detail.steps || []).length) {
    box.append(node('h4', 'detail-h', '意图步骤与阶段变化'));
    const ol = node('ol', 'intent-timeline detail-timeline');
    detail.steps.forEach((step) => {
      const li = node('li');
      li.append(node('time', '', fmtFull(step.observed_time)));
      li.append(node('b', '', `${step.action}${step.object_label ? ` ${step.object_label}` : ''}`));
      li.append(node('span', 'small muted', ` ${step.stage_before} → ${step.stage_after}`));
      if (step.basis) li.append(node('div', 'small muted', step.basis));
      ol.append(li);
    });
    box.append(ol);
  }

  if ((detail.alternatives || []).length) {
    box.append(node('h4', 'detail-h', '备选解释 / 限制'));
    const ul = node('ul', 'detail-list');
    detail.alternatives.forEach((item) => ul.append(node('li', '', item)));
    box.append(ul);
  }
  if ((detail.counter_evidence || []).length) {
    box.append(node('h4', 'detail-h danger-text', '反证 / 冲突'));
    const ul = node('ul', 'detail-list danger-list');
    detail.counter_evidence.forEach((item) => ul.append(node('li', '', `${item.observed_time || ''} ${item.reason || ''} ${item.text || ''}`)));
    box.append(ul);
  }
  if (detail.coverage && Object.keys(detail.coverage).length) {
    const details = node('details', 'detail-fold');
    details.append(node('summary', '', '覆盖与核验信息'));
    const pre = node('pre', 'coverage-pre', JSON.stringify(detail.coverage, null, 2));
    details.append(pre);
    box.append(details);
  }

  const evidence = (detail.evidence || []).filter((item) => item.role === 'support');
  box.append(node('h4', 'detail-h', `支持证据（${evidence.length} 条事实/截图链接）`));
  if (!evidence.length) {
    box.append(node('p', 'muted small', '没有可定位的支持证据链接。'));
  } else {
    const list = node('div', 'evidence-list');
    evidence.slice(0, 60).forEach((link) => {
      const row = node('div', 'evidence-row');
      if (link.sha256) {
        const a = node('a', 'evidence-thumb');
        a.href = `/api/profile/evidence/${link.sha256}/image`;
        a.target = '_blank';
        a.rel = 'noopener';
        const img = node('img');
        img.loading = 'lazy';
        img.src = `/api/profile/evidence/${link.sha256}/thumbnail?w=320`;
        img.alt = '证据截图';
        a.append(img);
        row.append(a);
      }
      const body = node('div', 'evidence-body');
      body.append(node('div', 'small', `${link.evidence_type === 'frame' ? '截图' : '事实'} · ${link.observed_time ? fmtFull(link.observed_time) : ''} · ${link.event_id || ''} / ${link.fact_id || ''}`));
      if (link.event_summary) body.append(node('div', 'evidence-summary', link.event_summary));
      if (link.fact_text) body.append(node('div', 'small muted', link.fact_text));
      if (link.frame_caption) body.append(node('div', 'small muted', String(link.frame_caption).slice(0, 300)));
      if (link.locator && link.locator.dedupe_reason) body.append(node('div', 'small muted', `去重：${link.locator.dedupe_reason}`));
      row.append(body);
      list.append(row);
    });
    box.append(list);
  }

  box.append(node('h4', 'detail-h', '版本历史'));
  const history = node('div', 'version-list');
  (detail.versions || []).slice(0, 12).forEach((version) => {
    const row = node('div', `version-row ${version.version_id === detail.version_id ? 'current' : ''}`);
    row.append(node('span', 'mini', `v${version.version_no}`));
    row.append(node('span', 'small', `${version.maturity} / ${version.support_level} / ${version.user_state} / ${version.validity}`));
    row.append(node('span', 'small muted', fmtTime(version.generated_at, true)));
    const open = node('button', 'link', '查看');
    open.addEventListener('click', () => openDetail(version.version_id));
    row.append(open);
    history.append(row);
  });
  box.append(history);

  if ((detail.overrides || []).length) {
    box.append(node('h4', 'detail-h', '用户修正记录'));
    const ul = node('ul', 'detail-list');
    detail.overrides.forEach((item) => {
      ul.append(node('li', '', `${fmtFull(item.created_at)} · ${item.action} · ${item.status}${item.new_text ? ` · ${item.new_text}` : ''}`));
    });
    box.append(ul);
  }
  if ((detail.query_refs || []).length) {
    box.append(node('h4', 'detail-h', '引用过此结论版本的回答'));
    const ul = node('ul', 'detail-list');
    detail.query_refs.forEach((item) => {
      ul.append(node('li', '', `请求 ${item.request_id} · ${fmtFull(item.created_at)}`));
    });
    box.append(ul);
  }
  if ((detail.derivations || []).length) {
    box.append(node('h4', 'detail-h', '推导关系（底层证据不重复计票）'));
    const ul = node('ul', 'detail-list');
    detail.derivations.forEach((item) => {
      ul.append(node('li', '', `${item.parent_version_id} → ${item.child_version_id}（${item.relation}）`));
    });
    box.append(ul);
  }
  const actions = node('div', 'profile-actions detail-actions');
  if (detail.assertion_status === 'removed' || detail.scope_status === 'removed') {
    actions.append(actionButton('恢复', detail, 'restore', 'ok'));
  } else {
    actions.append(actionButton('确认', detail, 'confirm', 'ok'));
    actions.append(actionButton('否定', detail, 'negate'));
    actions.append(actionButton('修改', detail, 'modify'));
    actions.append(actionButton('移除', detail, 'remove', 'danger'));
  }
  box.append(actions);
}

/* ------------------------------------------------------------------ 记忆 */
function openMemoryModal() {
  $('#memory-statement').value = '';
  $('#memory-from').value = '';
  $('#memory-to').value = '';
  $('#memory-modal').classList.add('show');
}

function localToIso(value) {
  if (!value) return null;
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? null : d.toISOString();
}

async function submitMemory() {
  const statement = $('#memory-statement').value.trim();
  if (!statement) { toast('请填写要记住的内容'); return; }
  try {
    await api('/api/profile/memories', {
      method: 'POST',
      body: {
        statement,
        effective_from: localToIso($('#memory-from').value),
        effective_to: localToIso($('#memory-to').value),
        explicit_remember: true,
      },
    });
    $('#memory-modal').classList.remove('show');
    toast('已保存为独立用户记忆');
    window.dispatchEvent(new CustomEvent('workbench:memory-updated'));
    loadProfile(false);
  } catch (error) { toast(`保存失败：${error.message}`); }
}

/* ------------------------------------------------------------------ 入口 */
async function openCitation(citation) {
  switchView('profile', false);
  window.dispatchEvent(new CustomEvent('workbench:profile-subtab', { detail: { subtab: 'legacy' } }));
  await loadProfile(false);
  if (citation.type === 'profile_memory') {
    const memoryId = String(citation.memory_id || citation.id || '');
    const card = $$('[data-memory-id]').find(
      (item) => item.getAttribute('data-memory-id') === memoryId
    );
    if (card) {
      card.scrollIntoView({ block: 'center' });
      card.classList.add('highlight');
      window.setTimeout(() => card.classList.remove('highlight'), 2400);
    } else {
      toast('该记忆已撤销或不在当前范围');
    }
    return;
  }
  const versionId = citation.version_id || citation.id;
  if (versionId) openDetail(versionId);
}

function initProfileUi() {
  bindTabs();
  bindScope();
  loadDevices();
  syncChips();
}

window.ProfileUI = {
  init: initProfileUi,
  refresh: () => refreshActive(),
  openCitation,
  openDetail,
  switchView,
};

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initProfileUi);
} else {
  initProfileUi();
}
