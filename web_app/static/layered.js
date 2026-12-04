/* 个人 AI 工作台前端控制器：记忆胶囊、此刻与主动、LUPE 长期画像与演化、L1 时间线与系统评测 */
'use strict';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const W = {
  detail: null,
  proactiveStatus: null,
  suggestions: [],
  knownSuggestionIds: new Set(),
  selectedSessionId: null,
  nowSubtab: 'overview',
  profileSubtab: 'board',
  timelineSubtab: 'events',
  timelineExpanded: new Set(),
  timelineRequest: null,
  timelineFilter: null,
  timeline: { offset: 0, limit: 40, total: 0, items: [], app: '', q: '', owner: false, persistent: false },
  editTarget: null,
  toastTimer: null,
};

const DIM_META = {
  stable: { title: '长期稳定偏好', sub: '持续稳定的兴趣方向，影响问答与推荐排序', cls: 'dim-stable' },
  active: { title: '近期关注主题', sub: '最近一段时间内活跃关注的内容', cls: 'dim-active' },
  avoid: { title: '明确排斥项', sub: '你明确拒绝或否定的内容，系统会自动避开', cls: 'dim-avoid' },
  style: { title: '交互习惯', sub: '影响回答的组织形式与详略程度', cls: 'dim-style' },
};

const OP_LABELS = {
  Add: { label: '新增', cls: 'op-add' },
  Strengthen: { label: '强化', cls: 'op-strengthen' },
  Weaken: { label: '衰减', cls: 'op-weaken' },
  Keep: { label: '保留', cls: 'op-keep' },
  Ignore: { label: '忽略噪声', cls: 'op-ignore' },
};

const STAGE_LABELS = {
  exploring: '探索阶段', comparing: '对比决策', comparison_and_decision: '对比决策',
  executing: '执行推进', in_progress: '进行中', verifying: '核对确认',
  completed: '已完成', browsing: '轻量浏览', unknown: '分析中',
};

const DOMAIN_LABELS = {
  content_consumption: '内容浏览',
  shopping_research: '购物决策',
  work_productivity: '效率办公',
  social_communication: '社交沟通',
  travel_planning: '出行规划',
  learning_research: '学习科研',
  entertainment: '影音娱乐',
  finance: '金融理财',
  lifestyle: '生活服务',
  mixed: '综合行为',
  general: '日常会话',
};

const URGENCY_LABELS = { high: '高', medium: '中', low: '低', unknown: '一般' };

const EMPTY_BOX_SVG = `<svg width="42" height="42" viewBox="0 0 48 48" fill="none" aria-hidden="true">
  <path d="M8 16L24 8L40 16V33L24 41L8 33V16Z" fill="#e6ebf2" stroke="#94a3b8" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="M8 16L24 24L40 16" stroke="#94a3b8" stroke-width="1.8" stroke-linejoin="round"/>
  <path d="M24 24V41" stroke="#94a3b8" stroke-width="1.8"/>
  <path d="M16 12L32 20" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="3 3"/>
</svg>`;

function createEmptyBox(title, subtitle = '', compact = false) {
  const stage = el('div', `empty-box-stage ${compact ? 'compact' : ''}`);
  const ico = el('div', 'empty-box-icon');
  ico.innerHTML = EMPTY_BOX_SVG;
  stage.append(ico, el('strong', 'empty-box-title', title));
  if (subtitle) stage.append(el('span', 'empty-box-sub', subtitle));
  return stage;
}

function el(tag, className = '', text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = String(text);
  return node;
}

function fmtTime(iso, withDate = false) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  const pad = (n) => String(n).padStart(2, '0');
  const t = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  if (!withDate) return t;
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${t}`;
}

function fmtDate(iso) {
  if (!iso) return '未知日期';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso).slice(0, 10);
  const pad = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

function toast(msg) {
  if (window.WorkbenchApp && window.WorkbenchApp.toast) {
    window.WorkbenchApp.toast(msg);
    return;
  }
  const box = $('#toast');
  if (!box) return;
  box.textContent = msg;
  box.classList.add('show');
  window.setTimeout(() => box.classList.remove('show'), 2600);
}

function openFrames(frameIds, index = 0) {
  if (window.WorkbenchApp && window.WorkbenchApp.openFrameViewer) {
    window.WorkbenchApp.openFrameViewer(frameIds, index);
  }
}

function showModal(id) {
  if (window.WorkbenchApp && window.WorkbenchApp.showModal) {
    window.WorkbenchApp.showModal(id);
  } else {
    const m = $(`#${id}`);
    if (m) m.classList.add('show');
  }
}

function closeModal(id) {
  if (window.WorkbenchApp && window.WorkbenchApp.closeModal) {
    window.WorkbenchApp.closeModal(id);
  } else {
    const m = $(`#${id}`);
    if (m) m.classList.remove('show');
  }
}

async function request(path, options = {}) {
  const init = { ...options };
  if (init.body && typeof init.body === 'object' && !(init.body instanceof FormData)) {
    init.headers = { 'Content-Type': 'application/json', ...(init.headers || {}) };
    init.body = JSON.stringify(init.body);
  }
  const res = await fetch(path, init);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = (typeof data.detail === 'string' ? data.detail : data.detail?.message) || data.message || `HTTP ${res.status}`;
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return data;
}

function renderThumbStrip(frameIds, maxCount = 4) {
  const wrap = el('div', 'wb-thumbs');
  const list = (frameIds || []).filter(Boolean);
  list.slice(0, maxCount).forEach((fid, idx) => {
    const btn = el('button', 'wb-thumb');
    btn.type = 'button';
    btn.title = `查看截图 ${idx + 1}`;
    const img = el('img');
    img.loading = 'lazy';
    img.alt = `证据截图 ${idx + 1}`;
    img.src = `/api/memory/frames/${encodeURIComponent(fid)}/thumbnail?w=240`;
    btn.append(img);
    btn.addEventListener('click', () => openFrames(list, idx));
    wrap.append(btn);
  });
  if (list.length > maxCount) {
    const more = el('button', 'wb-thumb-more', `+${list.length - maxCount}`);
    more.type = 'button';
    more.addEventListener('click', () => openFrames(list, maxCount));
    wrap.append(more);
  }
  return wrap;
}

/* ------------------------------------------------------------------ 顶部记忆胶囊 + 全局状态 */
async function loadLayeredDetail() {
  const data = await request('/api/memory/layered/detail');
  W.detail = data;
  renderMemoryStrip(data);
  renderShortTermSection(data);
  renderLupeBoard(data);
  return data;
}

function renderMemoryStrip(data) {
  const strip = $('#memory-context-strip');
  if (!strip) return;
  if (!data || !data.enabled) {
    strip.hidden = true;
    return;
  }
  strip.hidden = false;
  const recent = (data.short?.recent || []).find((session) => session.dominant?.summary);
  const active = data.short?.dominant;
  const dom = active || recent?.dominant;
  const shortEl = $('#strip-short-text');
  if (dom && dom.summary) {
    const since = active ? '' : '最近焦点（' + fmtTime(recent.end, true) + '） · ';
    shortEl.textContent = since + dom.summary;
    $('#strip-short-pill').classList.remove('empty');
  } else {
    shortEl.textContent = '当前无活跃短期会话';
    $('#strip-short-pill').classList.add('empty');
  }

  const long = data.long || {};
  $('#strip-long-ver').textContent = long.version != null ? `画像 v${long.version}` : '画像';
  const activeLabels = (long.assertions || [])
    .filter((a) => a.status === 'active' && ['stable', 'active', 'style'].includes(a.dimension))
    .slice(0, 4)
    .map((a) => a.label || a.text);
  const labels = $('#strip-long-text');
  labels.replaceChildren(...(activeLabels.length
    ? activeLabels.map((label) => el('span', 'chip-tag', label))
    : [el('span', '', '暂无生效偏好')]));

}

/* ------------------------------------------------------------------ 视图 2：此刻与实时监控 */
function switchNowSubtab(subtab) {
  W.nowSubtab = subtab;
  $$('#now-subtabs .subtab').forEach((b) => b.classList.toggle('active', b.dataset.subtab === subtab));
  const ov = $('#now-overview-panel');
  const lv = $('#live-view');
  if (ov) ov.hidden = subtab !== 'overview';
  if (lv) lv.hidden = subtab !== 'live';
  if (subtab === 'overview') loadNowView();
  window.dispatchEvent(new CustomEvent('workbench:now-subtab', { detail: { subtab } }));
}

async function loadNowView() {
  await Promise.all([
    loadLayeredDetail().catch(() => {}),
    loadProactiveStatusAndSuggestions().catch(() => {}),
  ]);
}

async function loadProactiveStatusAndSuggestions(isBackground = false) {
  let statusData = null;
  try {
    statusData = await request('/api/proactive/status');
    W.proactiveStatus = statusData;
  } catch {
    statusData = null;
  }
  renderNowStatusBar(statusData);
  renderProactiveMetrics(statusData);

  if (!statusData || !statusData.enabled) {
    W.suggestions = [];
    updateBellBadge(0);
    renderProactiveCards([], statusData);
    return;
  }
  try {
    const data = await request('/api/proactive/suggestions?limit=10');
    const items = data.suggestions || [];
    const newOnes = items.filter((it) => !W.knownSuggestionIds.has(it.id));
    items.forEach((it) => W.knownSuggestionIds.add(it.id));
    W.suggestions = items;
    updateBellBadge(items.length);
    renderProactiveCards(items, statusData);
    if (isBackground && newOnes.length) {
      showProactiveToast(newOnes[0]);
    }
  } catch {
    const st = $('#proactive-status');
    if (st) st.textContent = '暂时无法读取主动建议。';
  }
}

function updateBellBadge(count) {
  const badge = $('#proactive-bell-count');
  const tabDot = $('#now-tab-dot');
  if (badge) {
    badge.textContent = String(count);
    badge.hidden = count <= 0;
  }
  if (tabDot) tabDot.hidden = count <= 0;
  const strip = $('#strip-proactive');
  if (strip) {
    strip.hidden = count <= 0;
    strip.textContent = count + ' 条待处理建议';
  }
  const countBadge = $('#proactive-count-badge');
  if (countBadge) {
    countBadge.textContent = `${count} 条待处理`;
    countBadge.className = `badge ${count > 0 ? 'ok' : ''}`;
  }
}

function showProactiveToast(item) {
  const box = $('#proactive-toast');
  if (!box) return;
  $('#pt-title').textContent = item.purpose || '新建议';
  $('#pt-body').textContent = item.response || '检测到可能需要协助的任务草稿。';
  box.hidden = false;
  if (W.toastTimer) window.clearTimeout(W.toastTimer);
  W.toastTimer = window.setTimeout(() => { box.hidden = true; }, 8000);
}

function renderNowStatusBar(st) {
  const bar = $('#now-status-text');
  const dot = $('#now-status-dot');
  if (!bar) return;
  const dev = (st && st.device_id) || (W.detail && W.detail.device_id) || '当前设备';
  const ds = (st && st.device_state) || {};
  const fg = ds.foreground_app ? `前台: ${ds.foreground_app}` : '前台: 未上报';
  const dnd = ds.dnd || ds.do_not_disturb;
  const dndLabel = dnd ? '勿扰中（已静默）' : '正常（非勿扰）';
  const enabledLabel = st && st.enabled ? '主动服务已开启' : '主动服务未开启（仅记录与分析）';
  bar.textContent = `设备: ${dev} · ${fg} · 状态: ${dndLabel} · ${enabledLabel}`;
  if (dot) dot.className = `wb-status-dot ${dnd ? 'warn' : (st && st.enabled ? 'ok' : 'muted')}`;
}

function renderProactiveMetrics(st) {
  const box = $('#proactive-metrics-box');
  const gate = $('#proactive-gate-meta');
  if (!box) return;
  box.innerHTML = '';
  const m = (st && st.metrics) || null;
  const stats = [
    ['已推送', m ? m.pushed : '—', ''],
    ['已采纳', m ? m.accepted : '—', 'ok'],
    ['静默保护', m ? m.silent : '—', ''],
    ['误打扰', m ? m.FD : '—', m && m.FD > 0 ? 'danger' : ''],
  ];
  stats.forEach(([label, value, cls]) => {
    const cell = el('div', `metric-cell ${cls}`);
    cell.append(el('span', 'metric-label', label), el('b', 'metric-val', value));
    box.append(cell);
  });
  if (gate) {
    const g = (st && (st.gate || st.configured)) || {};
    const th = g.threshold != null ? Number(g.threshold).toFixed(2) : '0.72';
    const cool = g.cooldown_remaining > 0 ? `冷却剩余 ${Math.ceil(g.cooldown_remaining / 60)} 分钟` : '冷却: 无';
    const wd = m && m.wrong_direction ? ` · 方向偏差: ${m.wrong_direction}` : '';
    gate.textContent = `门控阈值: ${th} · ${cool}${wd}`;
  }
}

const EVALUATION_REASON = {
  passed: '证据和时机通过门控',
  unsupported_intent: '最近会话还缺少足够的意图证据',
  unverified_event: '无法确认是机主的未完成任务',
  no_task: '这次没有找到适合主动帮忙的任务',
  no_owner_event: '当前数据源没有可以评估的机主事件',
  cooldown: '仍在防打扰冷却期',
  interruption: '当前时机不适合打扰',
  stale_or_unverified_state: '无法验证设备状态',
  reward_gate: '时机评分未达到推送门槛',
  evaluation_in_progress: '已有评估在进行中',
  model_unavailable: '模型暂时无法完成评估',
  evaluation_expired: '上次评估已超时',
};

function evaluationText(item) {
  const score = item.acceptance_score == null ? '' : ' · 时机评分 ' + Math.round(item.acceptance_score * 100) + '%';
  return (EVALUATION_REASON[item.reason] || '本次未生成新建议') + score;
}

async function evaluateLatest() {
  const button = $('#proactive-evaluate');
  const result = $('#proactive-result');
  button.disabled = true;
  result.textContent = '正在用最近行为做回放评估…';
  try {
    const { evaluation } = await request('/api/proactive/evaluate', { method: 'POST' });
    result.textContent = '回放评估 · ' + evaluationText(evaluation)
      + (evaluation.event_summary ? ' · ' + evaluation.event_summary : '');
    await loadProactiveStatusAndSuggestions();
  } catch (err) {
    result.textContent = '评估失败：' + err.message;
  } finally {
    button.disabled = false;
  }
}

async function loadHdc() {
  const output = $('#hdc-status');
  if (!output) return;
  const buttons = ['#hdc-toggle', '#hdc-capture', '#hdc-mobile'].map((id) => $(id));
  const reasons = {
    hdc_unavailable: '服务器缺少 hdc', hdc_timeout: '手机探测超时', no_device: '手机未连接',
    configured_device_offline: '已绑定的手机未连接', multiple_devices: '请配置目标手机序列号',
    locked_or_unknown: '已锁屏或无法确认屏幕状态', source_mismatch: '采集设备与正式时间流不一致',
    pipeline_unavailable: '正式微批未就绪', received: '截图已进入微批队列',
    filtered_duplicate: '已过滤重复截图', busy: '手机采集中', failed: '截图拉取失败',
  };
  function render(data) {
    buttons[0].textContent = data.enabled ? '暂停手机采集' : '启用手机采集';
    output.textContent = [
      data.connected ? '手机已连接' : (reasons[data.reason] || '手机连接不可用'),
      data.enabled ? '定时采集已开启' : '定时采集已暂停',
      reasons[data.capture], data.state?.foreground_app, data.state_complete === false ? '防打扰状态待确认' : '',
    ].filter(Boolean).join(' · ');
  }
  async function action(path, body) {
    buttons.forEach((button) => { button.disabled = true; });
    try {
      const data = await request(path, { method: 'POST', body });
      if (data.url) output.textContent = '请用已连接手机的浏览器打开 ' + data.url;
      else render(data);
      return data;
    } catch (error) {
      output.textContent = error.message;
    } finally {
      buttons.forEach((button) => { button.disabled = false; });
    }
  }
  try {
    let data = await request('/api/hdc/status?refresh=true');
    render(data);
    buttons[0].onclick = async () => { data = (await action('/api/hdc/toggle', { enabled: !data.enabled })) || data; };
    buttons[1].onclick = () => action('/api/hdc/capture');
    buttons[2].onclick = () => action('/api/hdc/mobile');
  } catch (error) {
    output.textContent = error.message;
  }
}

function renderProactiveCards(items, st) {
  const box = $('#proactive-cards');
  const statusEl = $('#proactive-status');
  if (!box) return;
  box.innerHTML = '';
  if ($('#proactive-evaluate')) $('#proactive-evaluate').hidden = !st?.enabled;
  if (!st || !st.enabled) {
    statusEl.textContent = '';
    box.append(createEmptyBox('主动推送已关闭', '在 config.yaml 开启 proactive.enabled 后自动生成建议'));
    return;
  }
  if (!items.length) {
    statusEl.textContent = '';
    box.append(createEmptyBox('暂无待处理建议', '防打扰守护生效中，仅在必要时机提示'));
    return;
  }
  statusEl.textContent = '';
  items.forEach((item) => {
    const card = el('article', 'suggestion-card-v2');
    const head = el('div', 'sc-head');
    head.append(el('strong', '', item.purpose || item.task || '待确认建议'));
    if (item.acceptance_score != null) {
      head.append(el('span', 'pill-badge ok', `把握度 ${(Number(item.acceptance_score) * 100).toFixed(0)}%`));
    }
    if (item.simulation) head.append(el('span', 'pill-badge warn', '回放评估'));
    card.append(head);
    card.append(el('p', 'sc-desc', item.response || ''));
    card.append(el('p', 'small muted', evaluationText(item)));
    if (item.event_summary) card.append(el('p', 'sc-desc', item.event_summary));

    const evIds = item.event_ids || [];
    const frIds = item.frame_ids || [];
    if (evIds.length || frIds.length) {
      const evLine = el('div', 'sc-evidence');
      evLine.append(el('span', 'small muted', `依据：关联 ${evIds.length} 个事件 · ${frIds.length} 张截图`));
      if (frIds.length) {
        const viewBtn = el('button', 'btn-inline', '查看截图');
        viewBtn.type = 'button';
        viewBtn.addEventListener('click', () => openFrames(frIds, 0));
        evLine.append(viewBtn);
      }
      card.append(evLine);
    }

    const actions = el('div', 'suggestion-actions');
    const defs = [
      ['查看生成草稿', 'accept', '', 'btn primary'],
      ['稍后再说', 'ignore', 'busy', 'btn'],
      ['不需要', 'reject', 'no_need', 'btn'],
      ['方向不对', 'reject', 'wrong_direction', 'btn'],
    ];
    defs.forEach(([label, action, reason, cls]) => {
      const btn = el('button', cls, label);
      btn.type = 'button';
      btn.addEventListener('click', async () => {
        actions.querySelectorAll('button').forEach((b) => { b.disabled = true; });
        try {
          const { suggestion } = await request(
            `/api/proactive/suggestions/${encodeURIComponent(item.id)}/feedback`,
            { method: 'POST', body: { action, reason } },
          );
          if (suggestion && suggestion.draft) {
            openDraftModal(suggestion.draft, suggestion.id);
          }
          card.remove();
          toast(action === 'accept' ? '已采纳草稿并记录反馈' : '已记录反馈并更新防打扰指标');
          await Promise.allSettled([loadProactiveStatusAndSuggestions(), loadLayeredDetail()]);
        } catch (err) {
          toast(err.status === 409 ? '该建议已处理' : `反馈失败：${err.message}`);
          actions.querySelectorAll('button').forEach((b) => { b.disabled = false; });
        }
      });
      actions.append(btn);
    });
    card.append(actions);
    box.append(card);
  });
}

function openDraftModal(draft, decisionId) {
  const title = $('#draft-modal-title');
  const body = $('#draft-modal-body');
  if (!body) return;
  title.textContent = draft.title || '结构化草稿';
  body.innerHTML = '';

  const evList = draft.evidence || [];
  const frameIds = evList.map((e) => e.frame_id).filter(Boolean);

  const mdLines = [`# ${draft.title || '草稿'}`, ''];
  const list = el('ul', 'draft-sections');
  (draft.sections || []).forEach((sec, idx) => {
    const li = el('li');
    li.append(el('span', '', sec));
    if (frameIds[idx]) {
      const badge = el('button', 'btn-inline draft-cite', `[截图 ${idx + 1}]`);
      badge.type = 'button';
      badge.addEventListener('click', () => openFrames(frameIds, idx));
      li.append(' ', badge);
    }
    list.append(li);
    mdLines.push(`- ${sec}`);
  });
  if (draft.markdown) {
    body.append(el('pre', 'coverage-pre', draft.markdown));
    mdLines.splice(2, mdLines.length, draft.markdown);
  }
  body.append(list);

  if (frameIds.length) {
    body.append(el('h4', 'detail-h', `关联核实证据（${frameIds.length} 张截图）`));
    body.append(renderThumbStrip(frameIds, 6));
  }

  if (draft.gaps && draft.gaps.length) {
    const gapBox = el('div', 'draft-gaps');
    gapBox.append(el('b', '', '待核对缺口说明'));
    const ul = el('ul');
    draft.gaps.forEach((g) => {
      ul.append(el('li', '', g));
      mdLines.push(`> 待核对：${g}`);
    });
    gapBox.append(ul);
    body.append(gapBox);
  }

  const actions = el('div', 'modal-actions');
  const copyBtn = el('button', 'btn primary', '复制 Markdown');
  copyBtn.type = 'button';
  copyBtn.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(mdLines.join('\n'));
      toast('已复制草稿 Markdown');
    } catch {
      toast('复制失败，请手动选中复制');
    }
  });
  const closeBtn = el('button', 'btn', '关闭');
  closeBtn.type = 'button';
  closeBtn.addEventListener('click', () => closeModal('draft-modal'));
  actions.append(closeBtn, copyBtn);
  for (const [name, content, type] of [
    ['草稿.md', mdLines.join('\n'), 'text/markdown'],
    ['日程.ics', draft.calendar_ics, 'text/calendar'],
  ]) {
    if (!content) continue;
    const button = el('button', 'btn', '下载 ' + name);
    button.type = 'button';
    button.addEventListener('click', () => {
      const url = URL.createObjectURL(new Blob([content], { type }));
      const a = el('a');
      a.href = url;
      a.download = name;
      a.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 5000);
    });
    actions.append(button);
  }
  const format = draft.calendar_ics ? 'ics' : ['compare', 'research', 'notes'].includes(draft.kind) ? 'markdown' : '';
  if (decisionId && format && evList.length) {
    const push = el('button', 'btn subtle', format === 'ics' ? '确认发送日程到手机' : '确认发送草稿到手机');
    const result = el('p', 'small');
    result.setAttribute('role', 'status');
    push.addEventListener('click', async () => {
      push.disabled = true;
      try {
        const data = await request('/api/proactive/suggestions/' + encodeURIComponent(decisionId) + '/hdc', {
          method: 'POST', body: { format, confirmed: true },
        });
        result.textContent = data.ok ? '已送达手机 · ' + data.path + (data.manual_import ? ' · 请在手机打开文件导入' : '') :
          '手机传输未完成，可下载或复制草稿。';
        push.disabled = data.ok;
      } catch (error) {
        result.textContent = error.message + '。仍可下载或复制草稿。';
        push.disabled = false;
      }
    });
    actions.append(push, result);
  }
  body.append(actions);
  showModal('draft-modal');
}

function renderShortTermSection(data) {
  const tabsEl = $('#short-thread-tabs');
  const detailEl = $('#short-session-detail');
  const modeBadge = $('#short-mode-badge');
  if (!tabsEl || !detailEl) return;
  tabsEl.innerHTML = '';
  detailEl.innerHTML = '';

  const short = (data && data.short) || {};
  const active = short.sessions || [];
  const recent = short.recent || [];
  const all = [...active, ...recent];

  if (!all.length) {
    if (modeBadge) modeBadge.textContent = '暂无会话';
    detailEl.append(createEmptyBox('暂无短期会话记录', '持续产生行为事件后自动聚合跨应用意图'));
    return;
  }

  if (!W.selectedSessionId || !all.some((s) => s.session_id === W.selectedSessionId)) {
    W.selectedSessionId = all[0].session_id;
  }

  all.forEach((s, idx) => {
    const isActive = s.status === 'active';
    const btn = el('button', `thread-pill ${s.session_id === W.selectedSessionId ? 'active' : ''}`);
    btn.type = 'button';
    const dot = el('span', `tp-dot ${isActive ? 'live' : 'closed'}`);
    const domainName = DOMAIN_LABELS[s.domain] || s.domain || '会话';
    const label = `${isActive ? '活跃' : '近期'} · ${domainName} ${idx + 1}`;
    btn.append(dot, document.createTextNode(label));
    btn.addEventListener('click', () => {
      W.selectedSessionId = s.session_id;
      renderShortTermSection(W.detail);
    });
    tabsEl.append(btn);
  });

  const current = all.find((s) => s.session_id === W.selectedSessionId) || all[0];
  if (modeBadge) {
    modeBadge.textContent = `${current.status === 'active' ? '活跃会话' : '近期已结束会话'} · ${current.mode === 'model' ? 'LLM 推理' : '规则基线'}`;
    modeBadge.className = `badge ${current.status === 'active' ? 'ok' : ''}`;
  }

  const dom = current.dominant || {};
  const domBox = el('div', 'dominant-box');
  domBox.append(el('p', 'dom-summary', dom.summary || '该会话暂未形成明确主题。'));

  const domHead = el('div', 'dom-head');
  if (dom.confidence != null) {
    domHead.append(el('span', 'pill-badge ok', `置信度 ${Number(dom.confidence).toFixed(2)}`));
  }
  if (dom.stage) {
    domHead.append(el('span', 'pill-badge', STAGE_LABELS[dom.stage] || dom.stage));
  }
  if (dom.urgency) {
    domHead.append(el('span', 'pill-badge warn', `紧迫度：${URGENCY_LABELS[dom.urgency] || dom.urgency}`));
  }
  domHead.append(el('span', 'small muted', `${fmtTime(current.start, true)} – ${fmtTime(current.end)}`));
  domBox.append(domHead);

  const tagsRow = el('div', 'tag-row');
  const seenApps = new Set();
  const apps = (current.apps || []).filter((a) => {
    const k = String(a || '').trim().toLowerCase();
    if (!k || seenApps.has(k)) return false;
    seenApps.add(k);
    return true;
  });
  apps.slice(0, 6).forEach((app) => tagsRow.append(el('span', 'chip-tag app', app)));
  const entities = (dom.entities || []).filter(Boolean);
  entities.slice(0, 8).forEach((ent) => tagsRow.append(el('span', 'chip-tag entity', ent)));
  if (entities.length > 8) tagsRow.append(el('span', 'mini', `+${entities.length - 8}`));
  const constraints = dom.constraints || {};
  Object.entries(constraints).forEach(([k, v]) => {
    tagsRow.append(el('span', 'chip-tag constraint', `${k}: ${v}`));
  });
  if (tagsRow.childElementCount) domBox.append(tagsRow);

  if ((dom.evidence_frame_ids || []).length) {
    domBox.append(renderThumbStrip(dom.evidence_frame_ids, 5));
  }
  detailEl.append(domBox);

  const combos = current.combinations || [];
  if (combos.length) {
    const fold = el('details', 'combo-fold');
    fold.append(el('summary', '', `查看推理依据（${combos.length} 组行为片段）`));
    const comboWrap = el('div', 'combo-list');
    combos.forEach((c, idx) => {
      const row = el('div', 'combo-item');
      const top = el('div', 'combo-head');
      top.append(
        el('b', '', `片段 ${idx + 1}${idx === 0 ? ' · 主导' : ''}`),
        el('span', 'pill-badge', `置信度 ${Number(c.confidence || 0).toFixed(2)}`),
        el('span', 'small muted', `${(c.event_ids || []).length} 个事件 · ${(c.evidence_frame_ids || []).length} 张截图`),
      );
      row.append(top);
      if (c.inferred_intent) row.append(el('div', 'combo-intent', c.inferred_intent));
      if (c.pattern) row.append(el('div', 'combo-pattern', c.pattern));
      if ((c.evidence_frame_ids || []).length) {
        row.append(renderThumbStrip(c.evidence_frame_ids, 4));
      }
      comboWrap.append(row);
    });
    fold.append(comboWrap);
    detailEl.append(fold);
  }
}

/* ------------------------------------------------------------------ 视图 3：长期画像（LUPE） */
function switchProfileSubtab(subtab) {
  W.profileSubtab = subtab;
  $$('#profile-subtabs .subtab').forEach((b) => b.classList.toggle('active', b.dataset.subtab === subtab));
  $('#profile-board-panel').hidden = subtab !== 'board';
  $('#profile-history-panel').hidden = subtab !== 'history';
  $('#profile-legacy-panel').hidden = subtab !== 'legacy';
  if (subtab === 'board') loadLayeredDetail().catch(() => {});
  if (subtab === 'history') loadProfileHistory().catch(() => {});
  if (subtab === 'legacy' && window.ProfileUI) window.ProfileUI.refresh();
}

function renderLupeBoard(data) {
  const dimsBox = $('#lupe-dimensions');
  const sumBar = $('#lupe-summary-bar');
  if (!dimsBox) return;
  dimsBox.innerHTML = '';

  const long = (data && data.long) || {};
  const verBadge = $('#lupe-version-badge');
  if (verBadge) verBadge.textContent = long.version != null ? `v${long.version}` : '未生成';
  const pinnedBadge = $('#lupe-pinned-badge');
  const resumeBtn = $('#lupe-resume-btn');
  if (pinnedBadge) pinnedBadge.hidden = !long.pinned;
  if (resumeBtn) resumeBtn.hidden = !long.pinned;

  if (sumBar) {
    sumBar.textContent = long.version != null
      ? `最近更新：${fmtTime(long.created_at, true)} · 分块事件 ${long.input_count || 0} 条 · ${long.reason || '按证据递推演化'}`
      : '暂无 LUPE 演化画像，等待后端自动聚合或点击“按时段深度复盘”。';
  }

  const assertions = (long.assertions || []).filter((a) => a && a.status !== 'removed');
  if (!assertions.length) {
    dimsBox.append(createEmptyBox('暂无结构化长期偏好', '行为分块累积后自动演化偏好画像'));
    return;
  }

  ['stable', 'active', 'avoid', 'style'].forEach((dim) => {
    const items = assertions.filter((a) => a.dimension === dim);
    const meta = DIM_META[dim];
    const sec = el('section', `wb-card dim-section ${meta.cls}`);
    const head = el('div', 'wb-card-head');
    const titleWrap = el('div');
    const h4 = el('h4', 'dim-title');
    h4.append(el('span', 'dim-dot'), document.createTextNode(meta.title));
    titleWrap.append(h4, el('p', 'wb-sub', meta.sub));
    head.append(titleWrap, el('span', 'pill-badge', `${items.length} 条`));
    sec.append(head);

    if (!items.length) {
      sec.append(createEmptyBox('暂无该维度条目', '', true));
    } else {
      const grid = el('div', 'lupe-grid');
      items.forEach((item) => grid.append(renderLupeCard(item)));
      sec.append(grid);
    }
    dimsBox.append(sec);
  });
}

function renderLupeCard(item) {
  const card = el('article', `lupe-card ${item.locked ? 'is-locked' : ''} ${item.dimension === 'avoid' ? 'is-avoid' : ''}`);
  const top = el('div', 'lc-top');
  top.append(el('strong', 'lc-label', item.label || item.key));
  const badges = el('div', 'lc-badges');
  if (item.locked) badges.append(el('span', 'pill-badge ok', '已锁定'));
  if (item.support_count) badges.append(el('span', 'mini', `${item.support_count} 次佐证`));
  top.append(badges);
  card.append(top);

  card.append(el('p', 'lc-text', item.text || ''));

  const scorePct = Math.round(Math.max(0, Math.min(1, Number(item.score || 0))) * 100);
  const meter = el('div', 'lc-meter');
  const bar = el('div', 'lc-bar');
  const fill = el('i');
  fill.style.width = `${scorePct}%`;
  bar.append(fill);
  meter.append(bar, el('span', 'small muted', `${scorePct}%`));
  card.append(meter);

  const meta = el('div', 'lc-meta');
  if (item.last_supported) meta.append(el('span', '', `最近 ${fmtTime(item.last_supported, true)}`));
  const fCount = (item.frame_ids || []).length;
  meta.append(el('span', '', `${fCount} 张截图`));
  card.append(meta);

  const actions = el('div', 'lc-actions');
  const evBtn = el('button', 'btn-inline', '证据');
  evBtn.type = 'button';
  evBtn.addEventListener('click', () => openLupeEvidenceModal(item));
  actions.append(evBtn);

  if (item.locked) {
    const revokeBtn = el('button', 'btn-inline', '撤销锁定');
    revokeBtn.type = 'button';
    revokeBtn.addEventListener('click', () => submitLupeOverride(item, 'revoke', ''));
    actions.append(revokeBtn);
  } else {
    const lockBtn = el('button', 'btn-inline', '锁定');
    lockBtn.type = 'button';
    lockBtn.addEventListener('click', () => submitLupeOverride(item, 'confirm', item.text || ''));
    actions.append(lockBtn);
  }

  const editBtn = el('button', 'btn-inline', '修改');
  editBtn.type = 'button';
  editBtn.addEventListener('click', () => {
    W.editTarget = item;
    $('#lupe-edit-label').value = item.label || item.key;
    $('#lupe-edit-text').value = item.text || '';
    showModal('lupe-edit-modal');
  });
  actions.append(editBtn);

  if (item.dimension !== 'avoid') {
    const negBtn = el('button', 'btn-inline danger-text', '不准确');
    negBtn.type = 'button';
    negBtn.addEventListener('click', () => submitLupeOverride(item, 'negate', ''));
    actions.append(negBtn);
  }
  const remove = el('button', 'btn-inline danger-text', '从偏好移除');
  remove.type = 'button';
  remove.addEventListener('click', () => submitLupeOverride(item, 'remove', ''));
  actions.append(remove);
  card.append(actions);
  return card;
}

async function submitLupeOverride(item, action, text) {
  try {
    await request('/api/memory/profile/overrides', {
      method: 'POST',
      body: {
        key: item.key,
        label: item.label || item.key,
        action,
        text: text || '',
        aliases: item.aliases || [],
      },
    });
    const labels = { confirm: '已确认并锁定该偏好', modify: '已保存修改并锁定', negate: '已标记为排斥并锁定', revoke: '已撤销人工锁定' };
    toast(labels[action] || '已更新');
    await loadLayeredDetail();
  } catch (err) {
    toast(`操作失败：${err.message}`);
  }
}

function openLupeEvidenceModal(item) {
  const title = $('#lupe-evidence-title');
  const body = $('#lupe-evidence-body');
  if (!body) return;
  title.textContent = '依据 · ' + (item.label || item.key) + (item.version != null ? ' · 画像 v' + item.version : '');
  body.innerHTML = '';
  body.append(el('div', 'detail-text', item.text || ''));
  const frames = item.frame_ids || [];
  const events = item.event_ids || [];
  body.append(el('h4', 'detail-h', `支撑截图（${frames.length} 张，点击可放大查看原图）`));
  if (frames.length) {
    body.append(renderThumbStrip(frames, 12));
  } else {
    body.append(el('p', 'small muted', '该条目由人工记忆或锁定产生，无关联截图。'));
  }
  if (events.length) {
    body.append(el('h4', 'detail-h', `关联事件 ID（${events.length} 条）`));
    const tags = el('div', 'tag-row');
    events.slice(0, 24).forEach((eid) => tags.append(el('span', 'chip-tag', eid)));
    body.append(tags);
  }
  showModal('lupe-evidence-modal');
}

async function loadRoutines() {
  const output = $('#routine-list');
  const data = await request('/api/memory/routines').catch(() => null);
  output.replaceChildren();
  if (!data?.routines?.length) {
    output.textContent = '尚无例程。跨时段重复出现的操作才会成为活跃例程。';
    return;
  }
  const states = { candidate: '候选', active: '活跃', dormant: '休眠', disabled: '已停用' };
  data.routines.slice(0, 20).forEach((item) => {
    const group = el('div', 'kv-row', (item.routine_type === 'time_habit' ? '时段习惯 · ' + item.target_app
      : item.trigger_context.previous_app + ' → ' + item.target_app)
      + ' · ' + states[item.status] + ' · ' + item.support_count + ' 次');
    const frames = item.evidence_frame_ids || [];
    if (frames.length) {
      const badge = el('button', 'btn ghost', '查看证据');
      badge.addEventListener('click', () => openFrames(frames, 0));
      group.append(badge);
    }
    for (const [action, label] of item.override ? [['revoke', '撤销纠偏']] : [['confirm', '确认'], ['disable', '停用']]) {
      const button = el('button', 'btn ghost', label);
      button.addEventListener('click', () => runAction(button, group, async () => {
        await request('/api/memory/routines/' + encodeURIComponent(item.routine_id) + '/' + action, { method: 'POST' });
        await loadRoutines();
      }));
      group.append(button);
    }
    output.append(group);
  });
}

async function loadProfileHistory() {
  loadRoutines().catch(() => {});
  const box = $('#lupe-history-list');
  if (!box) return;
  box.innerHTML = '';
  box.append(el('p', 'small muted', '正在加载画像演化历史…'));
  const data = await request('/api/memory/profile/history?limit=25');
  box.innerHTML = '';
  const versions = data.versions || [];
  const scored = versions.filter((row) => row.utility != null).slice(0, 8).reverse();
  if (scored.length) {
    const trend = el('section', 'wb-card');
    trend.append(el('h4', '', '下游预测效用趋势'));
    scored.forEach(({ version, utility }) => {
      const meter = el('meter');
      meter.value = utility;
      meter.min = 0;
      meter.max = 1;
      const row = el('div', 'kv-row', 'v' + version + ' · ' + Number(utility).toFixed(3));
      row.append(meter);
      trend.append(row);
    });
    box.append(trend);
  }
  if (!versions.length) {
    box.append(createEmptyBox('暂无演化版本历史', '画像发生更新后将按版本记录轨迹'));
    return;
  }
  versions.forEach((v) => {
    const isHead = v.version === data.head;
    const item = el('article', `wb-card history-item ${isHead ? 'is-head' : ''}`);
    const head = el('div', 'hi-head');
    head.append(
      el('strong', 'hi-ver', `v${v.version}`),
      el('span', 'small muted', fmtTime(v.created_at, true)),
      el('span', 'badge', `分块 ${v.input_count || 0} 事件 · 活跃 ${v.assertion_count || 0} 条`),
    );
    if (v.utility != null) head.append(el('span', 'badge ok', `效用 ${Number(v.utility).toFixed(3)}`));
    const right = el('div', 'hi-actions');
    if (isHead) {
      right.append(el('span', 'badge ok', data.pinned ? '当前生效（已锁定）' : '当前生效版本'));
    } else {
      const rb = el('button', 'btn', '回滚到此版本');
      rb.type = 'button';
      rb.addEventListener('click', async () => {
        rb.disabled = true;
        try {
          await request(`/api/memory/profile/rollback/${v.version}`, { method: 'POST' });
          toast(`已回滚至 v${v.version}（已锁定，可随时恢复自动演化）`);
          await Promise.all([loadProfileHistory(), loadLayeredDetail()]);
        } catch (err) {
          toast(`回滚失败：${err.message}`);
          rb.disabled = false;
        }
      });
      right.append(rb);
    }
    head.append(right);
    item.append(head);

    if (v.reason) item.append(el('p', 'hi-reason', v.reason));

    const badges = el('div', 'op-badges');
    ['Add', 'Strengthen', 'Weaken', 'Keep', 'Ignore'].forEach((op) => {
      const cnt = (v.op_counts && v.op_counts[op]) || 0;
      if (!cnt) return;
      const meta = OP_LABELS[op] || { label: op, cls: '' };
      badges.append(el('span', `op-badge ${meta.cls}`, `${meta.label} ${cnt}`));
    });
    item.append(badges);

    if ((v.operations || []).length) {
      const det = el('details', 'hi-ops');
      det.append(el('summary', '', `展开演化明细（${v.operations.length} 条非忽略原语）`));
      const ul = el('ul', 'op-list');
      v.operations.forEach((op) => {
        const li = el('li');
        const meta = OP_LABELS[op.op] || { label: op.op, cls: '' };
        li.append(el('span', `op-badge ${meta.cls}`, meta.label), ' ', el('b', '', op.key || ''), ` — ${op.reason || ''}`);
        ul.append(li);
      });
      det.append(ul);
      item.append(det);
    }
    box.append(item);
  });
}

/* ------------------------------------------------------------------ 视图 4：时间线与系统 */
function switchTimelineSubtab(subtab) {
  W.timelineSubtab = subtab;
  $$('#timeline-subtabs .subtab').forEach((b) => b.classList.toggle('active', b.dataset.subtab === subtab));
  $('#timeline-events-panel').hidden = subtab !== 'events';
  $('#timeline-system-panel').hidden = subtab !== 'system';
  const titleEl = $('#timeline-page-title');
  if (titleEl) titleEl.textContent = subtab === 'system' ? '系统与评测' : '行为时间线';
  const headerTitle = $('#conversation-title');
  if (headerTitle && $('#timeline-view')?.classList.contains('active')) {
    headerTitle.textContent = subtab === 'system' ? '系统与评测' : '行为时间线';
  }
  if (subtab === 'events') loadTimeline(true).catch(() => {});
  if (subtab === 'system') loadSystemDashboard().catch(() => {});
}

async function loadTimeline(reset = true) {
  if (!reset && (W.timelineRequest || W.timeline.offset >= W.timeline.total)) return;
  W.timelineRequest?.abort();
  const controller = new AbortController();
  W.timelineRequest = controller;
  const filter = JSON.stringify([W.timeline.app, W.timeline.q, W.timeline.owner, W.timeline.persistent]);
  const offset = reset ? 0 : W.timeline.offset;
  const params = new URLSearchParams({ limit: String(W.timeline.limit), offset: String(offset) });
  if (W.timeline.app) params.set('app', W.timeline.app);
  if (W.timeline.q) params.set('q', W.timeline.q);
  if (W.timeline.owner) params.set('owner', '1');
  if (W.timeline.persistent) params.set('persistent', '1');
  const moreBtn = $('#tl-load-more');
  if (moreBtn) moreBtn.disabled = true;
  try {
    const data = await request(`/api/memory/timeline?${params.toString()}`, { signal: controller.signal });
    if (W.timelineRequest !== controller) return;
    if (reset && W.timelineFilter !== filter) W.timelineExpanded.clear();
    W.timelineFilter = filter;
    W.timeline.total = data.total || 0;
    const batch = data.events || [];
    const previous = reset ? [] : W.timeline.items;
    const combined = new Map(previous.map((item) => [item.id || item.event_id, item]));
    batch.forEach((item) => combined.set(item.id || item.event_id, item));
    W.timeline.items = Array.from(combined.values());
    W.timeline.offset = offset + batch.length;
    if (!batch.length) W.timeline.offset = W.timeline.total;

    const appSel = $('#tl-app-filter');
    if (appSel && appSel.options.length <= 1) {
      (data.apps || []).forEach(([name, count]) => {
        const opt = el('option', '', `${name} (${count})`);
        opt.value = name;
        appSel.append(opt);
      });
    }
    $('#tl-total-meta').textContent = `共 ${W.timeline.total} 条事件 · 已加载 ${W.timeline.items.length} 条`;
    if (moreBtn) moreBtn.hidden = W.timeline.offset >= W.timeline.total;
    renderTimelineList();
  } catch (error) {
    if (W.timelineRequest === controller && error.name !== 'AbortError') {
      $('#tl-total-meta').textContent = `时间线加载失败 · ${error.message}`;
    }
  } finally {
    if (W.timelineRequest === controller) {
      W.timelineRequest = null;
      if (moreBtn) moreBtn.disabled = false;
    }
  }
}

const APP_PALETTE = ['#2563eb', '#0ea5a4', '#7c3aed', '#ea580c', '#059669', '#db2777', '#4f46e5', '#0284c7'];

function appColor(name) {
  if (!name) return '#64748b';
  let h = 0;
  for (let i = 0; i < name.length; i += 1) h = (h * 31 + name.charCodeAt(i)) >>> 0;
  return APP_PALETTE[h % APP_PALETTE.length];
}

function extractNodeKeywords(ev) {
  const kws = [];
  const push = (raw) => {
    const t = String(raw || '').trim();
    if (!t || t.length < 2 || t.length > 16) return;
    if (/^(这是一张|页面|应用|加载中|当前|系统)/.test(t)) return;
    if (!kws.includes(t)) kws.push(t);
  };
  (ev.concepts || []).forEach(push);
  (ev.entities || []).forEach(push);
  if (!kws.length && ev.summary) {
    const clean = String(ev.summary).replace(/\s+/g, ' ').trim();
    push(clean.slice(0, 14) + (clean.length > 14 ? '…' : ''));
  }
  return kws.slice(0, 4);
}

function shortNodeTitle(ev) {
  const action = (ev.action || '').trim();
  const sum = String(ev.summary || '').replace(/\s+/g, ' ').trim();
  if (!sum) return action || '记录节点';
  const stripped = action && sum.startsWith(action) ? sum.slice(action.length).trim() : sum;
  const firstClause = stripped.split(/[，。；\n]/)[0].trim() || stripped;
  const prefix = action ? `${action} · ` : '';
  const body = firstClause.length > 26 ? `${firstClause.slice(0, 26)}…` : firstClause;
  return `${prefix}${body}`;
}

function renderTimelineList() {
  const box = $('#timeline-list');
  if (!box) return;
  box.innerHTML = '';
  if (!W.timeline.items.length) {
    syncTimelineExpandButton();
    box.append(createEmptyBox('没有匹配的行为记录', '尝试调整筛选条件或清空关键词'));
    return;
  }
  const groups = new Map();
  W.timeline.items.forEach((ev) => {
    const day = fmtDate(ev.start || ev.end);
    if (!groups.has(day)) groups.set(day, []);
    groups.get(day).push(ev);
  });

  let idxCounter = 0;
  groups.forEach((list, day) => {
    const grp = el('section', 'tl-day-group');
    const dayHead = el('div', 'tl-day-head');
    dayHead.append(el('span', 'tl-day-pill', day), el('span', 'small muted', `${list.length} 个动态节点`));
    grp.append(dayHead);

    const rail = el('div', 'tl-node-rail');
    list.forEach((ev) => {
      const nodeId = ev.id || ev.event_id || String(idxCounter);
      const isOpen = W.timelineExpanded.has(nodeId);
      const color = appColor(ev.app);

      const node = el('article', `tl-node ${isOpen ? 'is-open' : ''}`);
      node.style.setProperty('--node-color', color);
      node.style.setProperty('--node-delay', `${Math.min(idxCounter, 14) * 28}ms`);
      idxCounter += 1;

      const trigger = el('button', 'tl-node-trigger');
      trigger.type = 'button';
      trigger.setAttribute('aria-expanded', String(isOpen));

      const dot = el('span', 'tl-node-dot');
      const time = el('span', 'tl-node-time', fmtTime(ev.start));
      const appTag = el('span', 'tl-node-app', ev.app || '系统');

      const center = el('div', 'tl-node-main');
      center.append(el('div', 'tl-node-title', shortNodeTitle(ev)));
      const kwRow = el('div', 'tl-node-kws');
      extractNodeKeywords(ev).forEach((kw) => kwRow.append(el('span', 'tl-kw', kw)));
      if (kwRow.childElementCount) center.append(kwRow);

      const right = el('div', 'tl-node-right');
      const fCount = ev.frame_count || (ev.frame_ids || []).length;
      if (fCount) right.append(el('span', 'mini', `${fCount} 图`));
      if (ev.persistent) right.append(el('span', 'mini ok', '固化'));
      const chev = el('span', 'tl-node-chev', isOpen ? '收起' : '详情');
      right.append(chev);

      trigger.append(dot, time, appTag, center, right);

      const detail = el('div', 'tl-node-detail');
      detail.hidden = !isOpen;

      const fillDetail = () => {
        if (detail.dataset.filled) return;
        detail.dataset.filled = '1';
        const metaRow = el('div', 'tl-detail-meta');
        metaRow.append(
          el('span', 'small muted', `${fmtTime(ev.start, true)} – ${fmtTime(ev.end)}`),
          el('span', `pill-badge ${ev.subject === '机主' ? 'ok' : ''}`, ev.subject || '未知'),
        );
        if (ev.action) metaRow.append(el('span', 'mini', ev.action));
        const entry = typeof ev.entry_trace === 'object' && ev.entry_trace
          ? ev.entry_trace.title || ev.entry_trace.source : ev.entry_trace;
        if (entry) metaRow.append(el('span', 'mini', `入口：${entry}`));
        detail.append(metaRow);

        detail.append(el('p', 'tl-detail-summary', ev.summary || '（无详细摘要）'));

        if ((ev.entities || []).length) {
          const tags = el('div', 'tag-row');
          ev.entities.forEach((ent) => tags.append(el('span', 'chip-tag entity', ent)));
          detail.append(tags);
        }
        if ((ev.frame_ids || []).length) {
          detail.append(renderThumbStrip(ev.frame_ids, 6));
        }
      };

      if (isOpen) fillDetail();

      trigger.addEventListener('click', () => {
        const next = !node.classList.contains('is-open');
        node.classList.toggle('is-open', next);
        trigger.setAttribute('aria-expanded', String(next));
        detail.hidden = !next;
        chev.textContent = next ? '收起' : '详情';
        if (next) {
          W.timelineExpanded.add(nodeId);
          fillDetail();
        } else {
          W.timelineExpanded.delete(nodeId);
        }
        syncTimelineExpandButton();
      });

      node.append(trigger, detail);
      rail.append(node);
    });
    grp.append(rail);
    box.append(grp);
  });

  syncTimelineExpandButton();
}

function allTimelineNodesOpen() {
  return W.timeline.items.length > 0 && W.timeline.items.every(
    (item, index) => W.timelineExpanded.has(item.id || item.event_id || String(index)),
  );
}

function syncTimelineExpandButton() {
  const button = $('#tl-expand-all');
  if (!button) return;
  button.disabled = W.timeline.items.length === 0;
  button.textContent = allTimelineNodesOpen() ? '收起全部' : '展开全部';
}

const system = { job: null, timer: null, pollCount: 0, busy: false, upload: false, loading: false };
const taskNames = {
  po4isr_prompt_optimization: 'PO4ISR 提示词优化',
  lupe_profile_predictor: 'LUPE 偏好预测',
  pirf_transition: 'PIRF 状态归纳',
  retrieval_answer: '对话问答',
  profile_verify: '画像核证',
};
const taskName = (kind) => taskNames[kind] || kind || '模型任务';
const ratio = (n) => n == null ? '—' : `${(n * 100).toFixed(1)}%`;
const scoreText = (n) => n == null ? '—' : Number(n).toFixed(3);

function statsTable(headers, rows, className = '') {
  const table = el('table', `system-table ${className}`);
  const labels = table.createTHead().insertRow();
  headers.forEach((label) => {
    const th = el('th', '', label);
    th.scope = 'col';
    labels.append(th);
  });
  const body = table.createTBody();
  rows.forEach((values) => {
    const row = body.insertRow();
    values.forEach((value, index) => {
      const cell = el(index === 0 ? 'th' : 'td');
      if (index === 0) cell.scope = 'row';
      cell.append(value);
      row.append(cell);
    });
  });
  const wrap = el('div', 'system-table-wrap');
  wrap.append(table);
  return wrap;
}

function metrics(rows) {
  const grid = el('div', 'system-metrics');
  rows.forEach(([label, value]) => {
    const tile = el('div', 'system-metric');
    tile.append(el('strong', '', value), el('span', 'small muted', label));
    grid.append(tile);
  });
  return grid;
}

function renderScheduler(data) {
  const node = $('#scheduler-summary');
  node.replaceChildren();
  if (!data?.ok) {
    node.append(el('p', 'small muted', '暂时无法连接共享调度器。'));
    return;
  }
  const more = data.pending_counts_partial ? '≥' : '';
  node.append(metrics([
    ['前台待处理', more + data.interactive_pending], ['后台待处理', more + data.background_pending],
    ['已完成', data.completed], ['失败', data.failed], ['已取消', data.canceled],
  ]));
  if (data.pending_counts_partial) {
    node.append(el('p', 'small muted', `当前调度器提供部分优先级数据，待处理总数 ${data.pending_total}。`));
  }
  const running = (data.running || []).map((task) =>
    `${taskName(task.kind)} · 优先级 ${task.priority} · ${task.elapsed_seconds ?? '—'} 秒`);
  node.append(el('p', 'small', running.length ? `正在执行：${running.join(' / ')}` : '当前没有模型调用。'));
  if (data.recent?.length) {
    const statuses = { done: '完成', error: '失败', canceled: '取消', interrupted: '中断' };
    node.append(statsTable(['最近任务', '状态', '耗时'], data.recent.map((item) => [
      taskName(item.kind), statuses[item.status] || item.status,
      item.run_ms == null ? '—' : `${(item.run_ms / 1000).toFixed(1)} 秒`,
    ])));
  }
}

async function copyAddress(url) {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(url);
    return;
  }
  const field = el('textarea');
  field.value = url;
  field.style.position = 'fixed';
  field.style.opacity = '0';
  document.body.append(field);
  field.select();
  const copied = document.execCommand('copy');
  field.remove();
  if (!copied) throw new Error('请手动复制显示的地址');
}

async function loadMobile() {
  const node = $('#mobile-service-summary');
  const info = await request('/api/mobile/status').catch(() => null);
  node.replaceChildren();
  if (!info) {
    node.append(el('p', 'small muted', '无法读取移动端服务状态。'));
    return;
  }
  const service = info.standalone;
  const active = service.state !== 'stopped';
  const port = $('#mobile-port');
  if (document.activeElement !== port && (!port.dataset.set || active)) port.value = service.port;
  port.dataset.set = '1';
  port.disabled = active;
  $('#mobile-start').hidden = active;
  $('#mobile-start').disabled = !service.enabled;
  $('#mobile-stop').hidden = !active;
  const status = service.running ? '运行中' : active ? '正在启动' : service.enabled ? '未开启' : '配置已停用';
  node.append(el('div', `system-status ${service.running ? 'is-up' : 'is-down'}`, status));
  if (info.source) {
    const source = info.source;
    node.append(el('p', 'small muted', `主服务 ${info.main.port} · 数据版本 ${source.state_version ?? '—'} · 截图 ${source.frame_count ?? '—'} · 最近记录 ${fmtTime(source.data_end, true)}`));
  }
  if (service.running) {
    (service.addresses || []).forEach((url) => {
      const row = el('div', 'system-actions');
      const copy = el('button', 'btn ghost', '复制接入地址');
      copy.type = 'button';
      copy.addEventListener('click', () => copyAddress(url)
        .then(() => { $('#mobile-service-message').textContent = '已复制接入地址。'; })
        .catch((err) => { $('#mobile-service-message').textContent = err.message; }));
      row.append(el('code', '', url), copy);
      node.append(row);
    });
  }
}

async function loadEpisodic() {
  const node = $('#episodic-summary');
  const data = await request('/api/episodic/status').catch(() => null);
  node.replaceChildren();
  if (!data) {
    node.append(el('p', 'small muted', '无法读取情景记忆服务状态。'));
    return;
  }
  const status = data.external ? '外部运行中' : data.running ? '运行中' :
    data.state === 'starting' ? '正在启动' : '未开启';
  node.append(el('div', `system-status ${data.running ? 'is-up' : 'is-down'}`, `${status} · ${data.port}`));
  node.append(el('p', 'small muted', data.sync.available ?
    `已同步 ${data.sync.screenshots} 张截图、${data.sync.events} 条有效事件` : '尚无可读的情景记忆同步数据。'));
  if (data.last_exit != null && data.last_exit !== 0) {
    node.append(el('p', 'small system-errors', `进程已退出（${data.last_exit}），请查看服务器日志。`));
  }
  $('#episodic-start').hidden = data.managed || data.running;
  $('#episodic-stop').hidden = !data.managed;
  const link = $('#episodic-open');
  link.hidden = !data.running;
  link.href = data.url;
}

function quadrant(label, count) {
  const node = el('div', '', label);
  node.append(el('strong', '', count));
  return node;
}

function renderProactive(report) {
  const node = $('#proactive-eval-result');
  node.replaceChildren();
  if (!report) {
    node.append(el('p', 'small muted', '上传数据或运行示例后，这里会显示四象限和评分。'));
    return;
  }
  node.append(statsTable(['系统判断', '用户需要', '用户不需要'], [
    ['已推送', quadrant('正确触达 CD', report.CD), quadrant('误打扰 FD', report.FD)],
    ['保持静默', quadrant('漏报 MN', report.MN), quadrant('正确静默 NR', report.NR)],
  ], 'system-matrix'));
  node.append(el('p', 'small muted',
    `方向偏离 ${report.wrong_direction} · 有效样本 ${report.total_labeled} / ${report.total}`));
  node.append(metrics([
    ['精准率', ratio(report.precision)], ['召回率', ratio(report.recall)], ['F1', ratio(report.f1)],
    ['误打扰率', ratio(report.false_alarm_rate)], ['方向准确率', ratio(report.direction_accuracy)],
  ]));
  if (report.invalid_rows?.length) {
    const list = el('ul', 'small system-errors');
    report.invalid_rows.forEach(({ line, fields }) => {
      const errors = Object.entries(fields).map(([key, message]) => `${key} ${message}`);
      list.append(el('li', '', `第 ${line} 行：${errors.join('，')}`));
    });
    node.append(el('p', 'small', `有 ${report.unlabeled} 条格式异常，最多显示前 10 条。`), list);
  }
}

function renderPo4isr(report) {
  const node = $('#po4isr-result');
  node.replaceChildren();
  if (!report) return;
  const sizes = Object.entries(report.candidate_count_histogram || {})
    .map(([count, cases]) => `${count} 个候选 × ${cases} 案例`);
  if (sizes.length) node.append(el('p', 'small muted', `实际候选分布：${sizes.join(' · ')}`));
  const reasons = {
    no_labeled_prefix_or_target: '缺少可用前缀或目标', missing_target_summary: '目标无摘要',
    no_chronological_prefix: '无时间上可用的前缀', no_prior_distinct_negative: '无先前可比候选',
    domain_needs_three_cases: '领域案例少于 3 条',
  };
  const skipped = Object.entries(report.skipped_reasons || {}).map(([key, n]) => `${reasons[key] || key} ${n}`);
  if (skipped.length) node.append(el('p', 'small muted', `未纳入比较：${skipped.join(' · ')}`));
  if (report.status === 'no_valid_rankings') {
    node.append(el('p', 'small muted', '模型未返回可用排序，本次无法比较提示词版本。'));
    return;
  }
  if (!report.test) {
    node.append(el('p', 'small muted', '历史数据不足，尚无法划分训练、验证和保留样本。'));
    return;
  }
  const rows = Object.entries(report.test).flatMap(([domain, values]) =>
    [['基线', values.baseline], ['胜出版本', values.selected]].map(([type, row]) => [
      `${domain} · ${type}`, scoreText(row['ndcg@1']), scoreText(row['ndcg@5']), ratio(row['recall@5']),
    ]));
  node.append(statsTable(['保留样本', 'NDCG@1', 'NDCG@5', 'Recall@5'], rows));
  node.append(el('p', 'small muted',
    `排序解析成功率 ${ratio(report.parse_success_rate)} · ${report.published ? '已发布' : '未发布'}`));
}

function renderLupe(report) {
  const node = $('#lupe-result');
  node.replaceChildren();
  if (!report) return;
  if (report.status !== 'evaluated') {
    const message = report.status === 'no_valid_predictions' ?
      '本次模型输出没有可用的偏好分。' : '暂无可用于严格时间切分的历史行为。';
    node.append(el('p', 'small muted', message));
  }
  node.append(metrics([
    ['平均绝对误差', scoreText(report.mae)], ['平均 Reward', scoreText(report.average_reward)],
    ['NDCG@1', scoreText(report.ndcg?.['1'])], ['NDCG@5', scoreText(report.ndcg?.['5'])],
    ['NDCG@10', scoreText(report.ndcg?.['10'])], ['解析成功率', ratio(report.parse_success_rate)],
  ]));
  node.append(el('p', 'small muted',
    `可评分切分点 ${report.count} / ${report.cutoff_count}（可用 ${report.available_cutoffs ?? report.cutoff_count}） · 解析失败 ${report.parse_failures} · 负样本不足的切分点 ${report.reduced_negative_cutoffs}`));
}

function renderJob(job) {
  const node = $(`#${job.kind}-job`);
  node.replaceChildren();
  const statusText = { running: job.cancel_requested ? '正在取消' : '后台运行中', done: '评测完成',
    failed: '评测失败', canceled: '已取消' };
  node.append(el('strong', '', statusText[job.status] || job.status));
  if (job.status === 'running') {
    const progress = job.progress || {};
    const bar = el('progress');
    bar.setAttribute('aria-label', '评测进度');
    if (progress.total > 0) {
      bar.max = progress.total;
      bar.value = progress.completed;
    }
    const steps = progress.total ? ` · ${progress.completed}/${progress.total}` : '';
    node.append(el('p', 'small muted', `${job.phase || '正在准备'}${steps} · 已提交 ${progress.model_calls || 0} 次模型调用`), bar);
    if (job.logs?.length) {
      const log = el('details', 'system-details');
      log.append(el('summary', '', '任务日志'), el('pre', 'coverage-pre', job.logs.join('\n')));
      node.append(log);
    }
    const stop = el('button', 'btn ghost', '取消评测');
    stop.type = 'button';
    stop.disabled = job.cancel_requested;
    stop.addEventListener('click', () => runAction(stop, node, async () => {
      handleJob(await request(`/api/eval/jobs/${job.job_id}/cancel`, { method: 'POST' }));
    }));
    node.append(stop);
  } else if (job.error) {
    node.append(el('p', 'system-errors', job.error));
  }
}

function handleJob(job) {
  if (system.job && system.job.job_id !== job.job_id) {
    $(`#${system.job.kind}-job`).replaceChildren();
  }
  system.job = job;
  const active = job.status === 'running';
  $('#po4isr-form button[type=submit]').disabled = active;
  $('#lupe-run').disabled = active;
  renderJob(job);
  if (job.result) (job.kind === 'po4isr' ? renderPo4isr : renderLupe)(job.result);
}

function watchingSystem() {
  return W.timelineSubtab === 'system' && $('#timeline-view').classList.contains('active') && !document.hidden;
}

function scheduleSystemPoll() {
  window.clearTimeout(system.timer);
  const active = system.job?.status === 'running';
  if (!active && !watchingSystem()) return;
  system.timer = window.setTimeout(async () => {
    const updates = [];
    const job = system.job;
    if (job?.status === 'running') {
      updates.push(request(`/api/eval/jobs/${job.job_id}`).then((current) => {
        if (system.job?.job_id !== current.job_id) return;
        handleJob(current);
        if (current.status !== 'running' && watchingSystem()) return loadSystemDashboard();
      }).catch((error) => {
        if (error.status === 404) handleJob({ ...job, status: 'failed', error: error.message });
      }));
    }
    if (watchingSystem()) {
      updates.push(request('/api/system/scheduler').then(renderScheduler).catch(() => renderScheduler(null)));
      if (!active || ++system.pollCount % 3 === 0) updates.push(loadMobile(), loadEpisodic());
    }
    await Promise.allSettled(updates);
    scheduleSystemPoll();
  }, active ? 3000 : 10000);
}

async function runAction(button, output, action) {
  button.disabled = true;
  try {
    await action();
  } catch (error) {
    output.append(el('p', 'small system-errors', error.message));
  } finally {
    button.disabled = false;
  }
}

function bindSystem() {
  const mobileMessage = $('#mobile-service-message');
  const episodicMessage = $('#episodic-message');
  for (const [id, endpoint, refresh, output] of [
    ['mobile-start', '/api/mobile/service/start', loadMobile, mobileMessage],
    ['mobile-stop', '/api/mobile/service/stop', loadMobile, mobileMessage],
    ['episodic-start', '/api/episodic/service/start', loadEpisodic, episodicMessage],
    ['episodic-stop', '/api/episodic/service/stop', loadEpisodic, episodicMessage],
  ]) {
    const btn = $(`#${id}`);
    btn.addEventListener('click', () => runAction(btn, output, async () => {
      output.replaceChildren();
      const port = $('#mobile-port');
      if (id === 'mobile-start' && (!port.value || !port.reportValidity())) return;
      const body = id === 'mobile-start' ? { port: Number(port.value) } : undefined;
      const state = await request(endpoint, { method: 'POST', body });
      await refresh();
      if (state.state === 'starting') {
        for (let i = 0; i < 4; i++) {
          await new Promise((resolve) => window.setTimeout(resolve, 500));
          await refresh();
        }
      }
    }));
  }
  $('#mobile-check').addEventListener('click', (event) => runAction(event.currentTarget, mobileMessage, async () => {
    mobileMessage.textContent = '正在检测三个接口…';
    const result = await request('/api/mobile/service/check');
    const rows = result.results.map(({ path, ok, status }) => [path, ok ? '通过' : `不可用（${status ?? '未连接'}）`]);
    mobileMessage.replaceChildren(statsTable([result.target === 'standalone' ? '独立端口' : '主服务', '连通性'], rows));
  }));
  const sample = $('#proactive-sample');
  const fileInput = $('#proactive-file');
  const runDataset = async (body) => {
    if (system.upload) return;
    system.upload = sample.disabled = fileInput.disabled = true;
    const output = $('#proactive-eval-result');
    output.textContent = '正在评测数据集…';
    try {
      renderProactive(await request('/api/eval/proactive/run', { method: 'POST', body }));
      await loadSystemDashboard();
    } catch (error) {
      output.replaceChildren(el('p', 'system-errors', error.message));
    } finally {
      system.upload = sample.disabled = fileInput.disabled = false;
    }
  };
  let template;
  const getTemplate = async () => template || (template = await request('/api/eval/proactive/template'));
  getTemplate().then((rows) => { $('#proactive-example').textContent = JSON.stringify(rows, null, 2); }).catch(() => {
    $('#proactive-example').textContent = '[{"pushed": true, "needed": true, "accepted": true}]';
  });
  sample.addEventListener('click', () => getTemplate().then(runDataset).catch((err) => {
    $('#proactive-eval-result').textContent = err.message;
  }));
  fileInput.addEventListener('change', () => {
    if (!fileInput.files.length) return;
    const form = new FormData();
    form.append('file', fileInput.files[0]);
    fileInput.value = '';
    runDataset(form);
  });
  const startJob = async (kind, body) => {
    if (system.busy || system.job?.status === 'running') return;
    system.busy = true;
    const output = $(`#${kind}-job`);
    output.textContent = '正在提交评测…';
    try {
      handleJob(await request(`/api/eval/${kind}/run`, { method: 'POST', body }));
      request('/api/system/scheduler').then(renderScheduler).catch(() => {});
      scheduleSystemPoll();
    } catch (error) {
      output.textContent = error.message;
      if (error.status === 409) await loadSystemDashboard();
    } finally {
      system.busy = false;
    }
  };
  $('#po4isr-rollback').addEventListener('click', (event) => {
    runAction(event.currentTarget, $('#po4isr-auto'), async () => {
      await request('/api/eval/po4isr/rollback', { method: 'POST' });
      await loadSystemDashboard();
      toast('已回滚到默认提示词');
    });
  });
  const form = $('#po4isr-form');
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    const values = new FormData(form);
    startJob('po4isr', {
      rounds: Number(values.get('rounds')), budget: Number(values.get('budget')),
      candidate_count: Number(values.get('candidate_count')), publish: values.has('publish'),
    });
  });
  $('#lupe-run').addEventListener('click', () => startJob('lupe', {}));
  $('#grpo-preview').addEventListener('click', (event) => {
    const output = $('#grpo-result');
    runAction(event.currentTarget, output, async () => {
      output.textContent = '正在读取已同步数据…';
      const data = await request('/api/eval/grpo/preview');
      output.replaceChildren(el('p', 'small', data.count ?
        `${data.count} 条样本 · ${fmtTime(data.start, true)} 至 ${fmtTime(data.end, true)}` :
        '尚未形成符合严格时间切分条件的训练样本。'));
      if (!data.count) return;
      const link = el('a', 'btn', '下载 JSONL');
      link.href = '/api/eval/grpo/download';
      link.download = 'lupe-grpo.jsonl';
      const detail = el('details', 'system-details');
      detail.append(el('summary', '', '查看脱敏样本结构'), el('pre', 'coverage-pre', JSON.stringify(data.example, null, 2)));
      output.append(link, detail);
    });
  });
  $$('[data-system-target]').forEach((btn) => btn.addEventListener('click', () => {
    window.ProfileUI?.switchView('timeline');
    switchTimelineSubtab('system');
    document.getElementById(btn.dataset.systemTarget)?.scrollIntoView({ block: 'start' });
  }));
  document.addEventListener('visibilitychange', scheduleSystemPoll);
}

async function loadSystemDashboard() {
  if (system.loading) return;
  system.loading = true;
  try {
  const [health, evalData, proactive] = await Promise.all([
    request('/api/health').catch(() => null),
    request('/api/system/evaluation').catch(() => null),
    request('/api/proactive/status').catch(() => null),
    loadMobile(), loadEpisodic(),
  ]);

  renderScheduler(health?.scheduler?.stats);
  const hb = $('#sys-health-box');
  if (hb) {
    hb.innerHTML = '';
    if (!health) {
      hb.append(el('p', 'small muted', '暂时无法获取系统健康信息。'));
    } else {
      const idx = health.index || {};
      const src = health.source || {};
      const rows = [
        ['服务状态', health.ok ? (health.degraded ? '降级运行（无向量）' : '正常运行') : '异常'],
        ['运行时长', `${Math.round((health.uptime_seconds || 0) / 60)} 分钟`],
        ['源库水位', src.stable_seq != null ? `seq ${src.stable_seq} / ${src.max_seq}` : (src.ok ? '已连接' : '未连接')],
        ['检索索引', `单元 ${idx.unit_count || 0} · FTS ${idx.fts_count || 0} · 向量 ${idx.vector_count || 0}`],
        ['VLM 模型', (health.models && health.models.vlm) || '—'],
        ['调度器', health.scheduler && health.scheduler.ok ? '在线' : '离线'],
      ];
      rows.forEach(([k, v]) => {
        const r = el('div', 'kv-row');
        r.append(el('span', 'kv-k', k), el('b', 'kv-v', v));
        hb.append(r);
      });
    }
  }

  const lb = $('#sys-layered-box');
  if (lb) {
    lb.innerHTML = '';
    const s = (evalData && evalData.settings) || {};
    const rows = [
      ['分层记忆总开关', evalData && evalData.enabled ? '已启用' : '未启用'],
      ['模型推理（use_model）', s.use_model ? '已开启' : '关闭（规则模式）'],
      ['情景同步（sync_episodic）', s.sync_episodic ? '已开启' : '关闭'],
      ['LUPE 采样（Best-of-G）', `profile_samples = ${s.profile_samples || 1}`],
      ['主动防打扰服务', s.proactive ? '已启用' : '未启用'],
      ['后台轮询间隔', `${s.poll_seconds || 15} 秒`],
    ];
    rows.forEach(([k, v]) => {
      const r = el('div', 'kv-row');
      r.append(el('span', 'kv-k', k), el('b', 'kv-v', v));
      lb.append(r);
    });
  }

  const ready = evalData?.ready || {};
  const po = evalData?.po4isr;
  const auto = evalData?.po4isr_auto;
  const autoStates = { waiting: '等待新会话', running: '正在评测', evaluated: '评测完成',
    rolled_back: '已回滚', insufficient_history: '评测样本不足', error: '评测失败',
    no_valid_rankings: '评分解析失败', interrupted: '上次评测中断' };
  $('#po4isr-auto').textContent = auto?.enabled ?
    '自动评测 · ' + (autoStates[auto.state] || auto.state) + ' · 新增会话 ' +
      auto.new_sessions + '/' + auto.min_new_sessions + (auto.cooldown_remaining_seconds ?
        ' · 冷却剩余 ' + Math.ceil(auto.cooldown_remaining_seconds / 60) + ' 分钟' : '') :
    '自动评测未启用';
  const routes = (po?.prompts || []).map((p) => `${p.scope} → ${p.version}`);
  $('#po4isr-ready').textContent = ready.po4isr ?
    `${ready.po4isr.sessions} 个已关闭会话 · 约 ${ready.po4isr.cases} 个候选案例 · ${po?.runs || 0} 次评测 · ${routes.join('；') || '使用默认提示词'}` :
    '暂无可读取的短期会话。';
  $('#lupe-ready').textContent = ready.lupe ?
    `${ready.lupe.interactions} 条有效历史行为 · 当前画像 ${evalData.lupe?.latest_version ?? '尚未演化'}` :
    '暂无可读取的长期画像事件。';
  if (evalData?.job && system.job?.job_id !== evalData.job.job_id) handleJob(evalData.job);
  if (po?.latest) renderPo4isr(po.latest.report);
  if (evalData?.lupe?.latest) renderLupe(evalData.lupe.latest);

  const live = proactive?.metrics;
  $('#proactive-live-stats').textContent = live ? `在线反馈累计：推送 ${live.pushed} · 接受 ${live.accepted}` : '';
  const calibration = proactive?.calibration || [];
  if (calibration.length) {
    $('#proactive-live-stats').append(statsTable(['任务 / 场景 / 来源', '接受率', '误打扰率', '阈值偏移'],
      calibration.slice(0, 8).map((row) => [row.kind + ' / ' + row.domain + ' / ' + row.trigger_source,
        ratio(row.acceptance_rate), ratio(row.false_alarm_rate), ratio(row.threshold_offset)])));
  }
  if (!system.upload) renderProactive(evalData?.reports?.find((item) => item.data?.kind === 'proactive')?.data);
  const repCard = $('#eval-reports-card');
  const repBox = $('#eval-reports-box');
  const reports = (evalData && evalData.reports) || [];
  if (repCard && repBox) {
    repCard.hidden = !reports.length;
    repBox.innerHTML = '';
    reports.forEach((rep) => {
      const det = el('details', 'hi-ops');
      det.append(el('summary', '', rep.name), el('pre', 'coverage-pre', JSON.stringify(rep.data, null, 2)));
      repBox.append(det);
    });
  }
  } finally {
    system.loading = false;
    scheduleSystemPoll();
  }
}

/* ------------------------------------------------------------------ 事件绑定与启动 */
window.LupeUI = { openCitation(citation) {
  window.ProfileUI?.switchView('profile');
  switchProfileSubtab('board');
  openLupeEvidenceModal({
    key: citation.lupe_key, label: citation.display_summary,
    text: citation.lupe_text, frame_ids: citation.frame_ids, event_ids: citation.event_ids,
    version: citation.lupe_version,
  });
} };

function bindWorkbench() {
  $('#proactive-evaluate')?.addEventListener('click', evaluateLatest);
  loadHdc();
  window.setInterval(() => {
    if (!document.hidden && !$('#hdc-toggle')?.disabled) loadHdc();
  }, 45000);
  $('#proactive-upload')?.addEventListener('click', () => {
    switchNowSubtab('live');
    $('#live-upload')?.click();
  });
  $('#strip-proactive')?.addEventListener('click', () => {
    window.ProfileUI?.switchView('now');
    switchNowSubtab('overview');
  });
  if ($('#proactive-bell')) {
    $('#proactive-bell').addEventListener('click', () => {
      if (window.ProfileUI) window.ProfileUI.switchView('now');
    });
  }
  if ($('#system-status-pill')) {
    $('#system-status-pill').addEventListener('click', () => {
      if (window.ProfileUI) window.ProfileUI.switchView('timeline');
      switchTimelineSubtab('system');
    });
  }
  if ($('#strip-short-pill')) {
    $('#strip-short-pill').addEventListener('click', () => {
      if (window.ProfileUI) window.ProfileUI.switchView('now');
    });
  }
  if ($('#strip-long-pill')) {
    $('#strip-long-pill').addEventListener('click', () => {
      if (window.ProfileUI) window.ProfileUI.switchView('profile');
      switchProfileSubtab('board');
    });
  }
  if ($('#pt-close')) $('#pt-close').addEventListener('click', () => { $('#proactive-toast').hidden = true; });
  if ($('#pt-open')) {
    $('#pt-open').addEventListener('click', () => {
      $('#proactive-toast').hidden = true;
      if (window.ProfileUI) window.ProfileUI.switchView('now');
    });
  }

  $$('#now-subtabs .subtab').forEach((btn) => {
    btn.addEventListener('click', () => switchNowSubtab(btn.dataset.subtab));
  });
  if ($('#now-refresh')) {
    $('#now-refresh').addEventListener('click', () => {
      if (W.nowSubtab === 'live') {
        window.dispatchEvent(new CustomEvent('workbench:now-subtab', { detail: { subtab: 'live' } }));
      } else {
        loadNowView();
      }
    });
  }

  $$('#profile-subtabs .subtab').forEach((btn) => {
    btn.addEventListener('click', () => switchProfileSubtab(btn.dataset.subtab));
  });
  if ($('#open-memory-modal-btn')) {
    $('#open-memory-modal-btn').addEventListener('click', () => showModal('memory-modal'));
  }
  if ($('#lupe-refresh-btn')) {
    $('#lupe-refresh-btn').addEventListener('click', () => {
      if (W.profileSubtab === 'history') loadProfileHistory().catch(() => {});
      else if (W.profileSubtab === 'legacy' && window.ProfileUI) window.ProfileUI.refresh();
      else loadLayeredDetail().catch(() => {});
    });
  }
  if ($('#lupe-resume-btn')) {
    $('#lupe-resume-btn').addEventListener('click', async () => {
      try {
        await request('/api/memory/profile/resume', { method: 'POST' });
        toast('已恢复长期画像自动演化');
        await Promise.all([loadLayeredDetail(), loadProfileHistory()]);
      } catch (err) {
        toast(`恢复失败：${err.message}`);
      }
    });
  }
  if ($('#lupe-edit-submit')) {
    $('#lupe-edit-submit').addEventListener('click', async () => {
      if (!W.editTarget) return;
      const text = $('#lupe-edit-text').value.trim();
      if (!text) { toast('请输入描述内容'); return; }
      closeModal('lupe-edit-modal');
      await submitLupeOverride(W.editTarget, 'modify', text);
      W.editTarget = null;
    });
  }

  bindSystem();
  $('#routine-refresh')?.addEventListener('click', () => loadRoutines().catch(() => {}));
  $('#routine-eval')?.addEventListener('click', (event) => runAction(event.currentTarget, $('#routine-eval-result'), async () => {
    const data = await request('/api/eval/routines');
    $('#routine-eval-result').replaceChildren(metrics([
      ['验证样本', data.tested], ['精准率', ratio(data.precision)], ['假例程误报率', ratio(data.false_routine_rate)],
    ]));
  }));
  $$('#timeline-subtabs .subtab').forEach((btn) => {
    btn.addEventListener('click', () => switchTimelineSubtab(btn.dataset.subtab));
  });
  if ($('#timeline-refresh-btn')) {
    $('#timeline-refresh-btn').addEventListener('click', () => {
      if (W.timelineSubtab === 'system') loadSystemDashboard().catch(() => {});
      else loadTimeline(true).catch(() => {});
    });
  }
  if ($('#tl-app-filter')) {
    $('#tl-app-filter').addEventListener('change', (e) => {
      W.timeline.app = e.target.value;
      loadTimeline(true).catch(() => {});
    });
  }
  let searchTimer = null;
  if ($('#tl-search')) {
    $('#tl-search').addEventListener('input', (e) => {
      W.timeline.q = e.target.value;
      window.clearTimeout(searchTimer);
      W.timelineRequest?.abort();
      searchTimer = window.setTimeout(() => loadTimeline(true).catch(() => {}), 260);
    });
  }
  if ($('#tl-owner-only')) {
    $('#tl-owner-only').addEventListener('change', (e) => {
      W.timeline.owner = e.target.checked;
      loadTimeline(true).catch(() => {});
    });
  }
  if ($('#tl-persistent-only')) {
    $('#tl-persistent-only').addEventListener('change', (e) => {
      W.timeline.persistent = e.target.checked;
      loadTimeline(true).catch(() => {});
    });
  }
  if ($('#tl-expand-all')) {
    $('#tl-expand-all').addEventListener('click', () => {
      const allOpen = allTimelineNodesOpen();
      W.timelineExpanded.clear();
      if (!allOpen) {
        W.timeline.items.forEach((ev, i) => W.timelineExpanded.add(ev.id || ev.event_id || String(i)));
      }
      renderTimelineList();
    });
  }
  if ($('#tl-load-more')) {
    $('#tl-load-more').addEventListener('click', () => loadTimeline(false).catch(() => {}));
  }

  window.addEventListener('workbench:view', (event) => {
    const view = event.detail && event.detail.view;
    if (view === 'now') switchNowSubtab(W.nowSubtab);
    if (view === 'profile') switchProfileSubtab(W.profileSubtab);
    if (view === 'timeline') switchTimelineSubtab(W.timelineSubtab);
    else scheduleSystemPoll();
  });
  window.addEventListener('workbench:now-subtab', (event) => {
    const sub = event.detail && event.detail.subtab;
    if (sub && sub !== W.nowSubtab) switchNowSubtab(sub);
  });
  window.addEventListener('workbench:profile-subtab', (event) => {
    const sub = event.detail && event.detail.subtab;
    if (sub) switchProfileSubtab(sub);
  });
  window.addEventListener('workbench:memory-updated', () => {
    loadLayeredDetail().catch(() => {});
  });
}

bindWorkbench();
loadLayeredDetail().catch(() => {});
loadProactiveStatusAndSuggestions(false).catch(() => {});
window.setInterval(() => {
  loadProactiveStatusAndSuggestions(true).catch(() => {});
}, 45000);
