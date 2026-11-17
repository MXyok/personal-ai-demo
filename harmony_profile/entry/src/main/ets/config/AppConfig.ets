import { ScopePreset, TabItem } from '../model/ProfileModels';

/** 局域网内当前检索/画像 Web。真机与电脑需在同一网段。 */
export const API_BASE: string = 'http://192.168.0.215:8765';

/** 仅用于展示的说明；真正请求以 API_BASE 为准。 */
export const API_LABEL: string = '192.168.0.215:8765';

export const PRESETS: ScopePreset[] = [
  { key: '24h', label: '24 小时', hint: '默认页面范围' },
  { key: 'yesterday', label: '昨天', hint: '昨天整日' },
  { key: 'all', label: '全部', hint: '已有全部记录' }
];

export const TABS: TabItem[] = [
  { key: 'overview', label: '总览', subtitle: 'OVERVIEW' },
  { key: 'interest', label: '主题', subtitle: 'INTERESTS' },
  { key: 'intent', label: '意图', subtitle: 'INTENTS' },
  { key: 'evidence', label: '证据', subtitle: 'EVIDENCE' }
];
