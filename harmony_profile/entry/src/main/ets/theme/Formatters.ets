import { ProfileItem, ScopeInfo, StepInfo } from '../model/ProfileModels';
import { Theme } from './Theme';

export interface MetaInfo {
  label: string;
  color: string;
  soft: string;
}

export function typeMeta(type: string): MetaInfo {
  if (type === 'intent') {
    return { label: '近期目标', color: Theme.violet, soft: Theme.violetSoft };
  }
  if (type === 'pattern') {
    return { label: '重复模式', color: Theme.cyanDeep, soft: Theme.cyanSoft };
  }
  if (type === 'preference') {
    return { label: '选择偏好', color: Theme.amber, soft: Theme.amberSoft };
  }
  return { label: '兴趣主题', color: Theme.primary, soft: Theme.blueSoft };
}

export function levelMeta(level: string): MetaInfo {
  if (level === 'strong') {
    return { label: '支持较充分', color: Theme.primary, soft: Theme.blueSoft };
  }
  if (level === 'some') {
    return { label: '有一定支持', color: Theme.cyanDeep, soft: Theme.cyanSoft };
  }
  return { label: '证据有限', color: Theme.amber, soft: Theme.amberSoft };
}

export function stageMeta(stage: string): MetaInfo {
  if (stage === 'in_progress') {
    return { label: '进行中', color: Theme.primary, soft: Theme.blueSoft };
  }
  if (stage === 'completed') {
    return { label: '已完成', color: Theme.green, soft: Theme.greenSoft };
  }
  if (stage === 'abandoned') {
    return { label: '用户声明放弃', color: Theme.rose, soft: Theme.roseSoft };
  }
  return { label: '阶段未知', color: Theme.muted, soft: Theme.surfaceSoft };
}

export function itemStateMeta(item: ProfileItem): MetaInfo {
  if (item.user_state === 'negated') {
    return { label: '用户已否定', color: Theme.rose, soft: Theme.roseSoft };
  }
  if (item.scope_status === 'removed' || item.assertion_status === 'removed') {
    return { label: '用户已移除', color: Theme.rose, soft: Theme.roseSoft };
  }
  if (item.review_state === 'needs_update' || item.scope_status === 'needs_update') {
    return { label: '待更新', color: Theme.amber, soft: Theme.amberSoft };
  }
  if (item.review_state === 'needs_review') {
    return { label: '待复核', color: Theme.rose, soft: Theme.roseSoft };
  }
  if (item.maturity === 'supported') {
    return { label: '有支持', color: Theme.green, soft: Theme.greenSoft };
  }
  return { label: '候选', color: Theme.amber, soft: Theme.amberSoft };
}

export function pad2(value: number): string {
  return value < 10 ? `0${value}` : `${value}`;
}

export function formatDateTime(value: string | null | undefined): string {
  if (!value) {
    return '—';
  }
  const d: Date = new Date(value);
  if (isNaN(d.getTime())) {
    return value;
  }
  return `${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

export function formatTime(value: string | null | undefined): string {
  if (!value) {
    return '—';
  }
  const d: Date = new Date(value);
  if (isNaN(d.getTime())) {
    return value;
  }
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

export function formatRange(scope: ScopeInfo | undefined): string {
  if (!scope) {
    return '全部已有记录';
  }
  if (scope.preset === 'all') {
    return '全部已有记录';
  }
  if (!scope.start && !scope.end) {
    return scope.label || '全部已有记录';
  }
  return `${formatDateTime(scope.start)} ~ ${formatDateTime(scope.end)}`;
}

export function stageLabel(stage: string): string {
  return stageMeta(stage).label;
}

export function shortRun(value: string | undefined): string {
  if (!value) {
    return '—';
  }
  return value.length > 18 ? `${value.slice(0, 12)}…${value.slice(-4)}` : value;
}

export function stepTitle(step: StepInfo): string {
  const object: string = step.object_label ? step.object_label : '';
  return `${step.action}${object ? ` · ${object}` : ''}`;
}
