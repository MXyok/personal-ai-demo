/**
 * 画像 API 数据模型（与 /api/profile/overview、/api/profile/assertions/{id} 对齐）。
 * 字段全部显式声明，避免 ArkTS 的隐式 any / 索引签名问题。
 */

export interface ScopeInfo {
  scope_key: string;
  start: string | null;
  end: string | null;
  start_ts?: number | null;
  end_ts?: number | null;
  preset: string;
  expression: string;
  label: string;
  timezone: string;
  device_ids: string[];
  all_devices?: boolean;
}

export interface CountsInfo {
  supported: number;
  candidates: number;
  needs_review: number;
  needs_update: number;
  removed: number;
  negated: number;
}

export interface ScopePreset {
  key: string;
  label: string;
  hint: string;
}

export interface TabItem {
  key: string;
  label: string;
  subtitle: string;
}

export interface SuggestionDraft {
  title: string;
  sections: string[];
}

export interface ProactiveSuggestion {
  id: string;
  purpose: string;
  response: string;
  expires_at: number;
  draft?: SuggestionDraft;
}

export interface SuggestionsResponse {
  suggestions: ProactiveSuggestion[];
}

export interface SuggestionFeedbackResponse {
  suggestion: ProactiveSuggestion;
}

export interface SuggestionFeedbackBody {
  action: string;
  reason: string;
}

export interface VerificationInfo {
  verified?: boolean;
  checked_units?: number;
  total_units?: number;
  supports?: number;
  contradicts?: number;
  model?: string;
  model_digest?: string;
  prompt_version?: string;
  coverage_note?: string;
}

export interface CoverageInfo {
  stage_reason?: string;
  observations?: number;
  events?: number;
  attribution_conflicts_excluded?: number;
}

export interface SourceBinding {
  run_id?: string;
  state_version?: number;
  observed_seq?: number;
  stable_seq?: number;
  data_start?: string | null;
  data_end?: string | null;
  captured_at?: string;
  rules_version?: string;
  prompt_version?: string;
}

export interface StepInfo {
  step_id?: string;
  step_no: number;
  action: string;
  object_label: string;
  observed_time: string;
  stage_before: string;
  stage_after: string;
  fact_id?: string;
  basis?: string;
  frame_ids?: string[];
}

export interface EvidenceInfo {
  link_id?: string;
  unit_id?: string;
  role?: string;
  evidence_type?: string;
  run_id?: string;
  event_id?: string;
  fact_id?: string;
  frame_id?: string;
  sha256?: string;
  observed_time?: string;
  reason?: string;
  thumb_url?: string;
  image_url?: string;
  event_summary?: string;
  fact_text?: string;
  frame_caption?: string;
  frame_capture_time?: string;
}

export interface CounterInfo {
  event_id?: string;
  fact_id?: string;
  frame_id?: string;
  sha256?: string;
  observed_time?: string;
  reason?: string;
  text?: string;
}

export interface VersionInfo {
  version_id: string;
  version_no: number;
  maturity: string;
  support_level: string;
  intent_stage: string;
  user_state: string;
  validity: string;
  review_state: string;
  generated_at: string;
  text?: string;
}

export interface OverrideInfo {
  override_id?: string;
  action?: string;
  status?: string;
  new_text?: string;
  note?: string;
  created_at?: string;
}

export interface QueryRefInfo {
  ref_id?: string;
  request_id?: string;
  message_id?: string;
  assertion_version_id?: string;
  answer_version?: string;
  created_at?: string;
}

export interface ProfileItem {
  assertion_id: string;
  assertion_type: string;
  object_label: string;
  scene_label: string;
  assertion_status: string;
  removed_reason?: string;
  concept_id?: string;
  canonical_name: string;
  concept_type?: string;
  scope_key: string;
  scope_status: string;
  version_id: string;
  version_no: number;
  text: string;
  maturity: string;
  support_level: string;
  intent_stage: string;
  user_state: string;
  validity: string;
  review_state: string;
  review_reason?: string;
  support_count: number;
  distinct_action_types?: number;
  grouping_rule?: string;
  rules_version?: string;
  prompt_version?: string;
  generated_at: string;
  fact_link_count?: number;
  counter_count?: number;
  version_count?: number;
  aliases?: string[];
  alternatives?: string[];
  counter_evidence?: CounterInfo[];
  coverage?: CoverageInfo;
  verification?: VerificationInfo;
  scope?: ScopeInfo;
  source_binding?: SourceBinding;
  steps?: StepInfo[];
  evidence_preview?: EvidenceInfo[];
}

export interface ProfileDetail extends ProfileItem {
  evidence: EvidenceInfo[];
  versions: VersionInfo[];
  overrides: OverrideInfo[];
  query_refs: QueryRefInfo[];
  derivations?: Object[];
  scope_label?: string;
  evidence_count?: number;
}

export interface MemoryInfo {
  memory_id: string;
  statement_text: string;
  effective_from: string;
  effective_to?: string | null;
  revoked_at?: string | null;
  status: string;
  source_kind?: string;
  created_at?: string;
}

export interface WatermarkInfo {
  scope_key: string;
  source_run_id: string;
  source_state_version: number;
  observed_seq: number;
  stable_seq: number;
  data_start: string | null;
  data_end: string | null;
  rules_version: string;
  prompt_version: string;
  assertions_supported: number;
  assertions_candidate: number;
  last_success_at: string;
  coverage?: CoverageInfo;
}

export interface SourceInfo {
  snapshot_id?: string;
  stream_id?: string;
  device_id?: string;
  run_id?: string;
  active_run_id?: string;
  run_status?: string;
  state_version?: number;
  observed_seq?: number;
  stable_seq?: number;
  data_start?: string | null;
  data_end?: string | null;
  frame_count?: number;
  max_seq?: number;
  event_count?: number;
  fact_count?: number;
  unprocessed_frames?: number;
}

export interface AnalysisInfo {
  status: string;
  job_id?: string;
  updated_at?: string;
}

export interface StatsInfo {
  profile_concepts?: number;
  profile_assertions?: number;
  profile_assertion_versions?: number;
  profile_support_units?: number;
  profile_evidence_links?: number;
  profile_memories?: number;
  profile_overrides?: number;
  profile_analysis_jobs?: number;
  profile_verification_cache?: number;
  profile_query_refs?: number;
  supported?: number;
  candidates?: number;
  needs_review?: number;
  needs_update?: number;
}

export interface ModelIdentity {
  name?: string;
  digest?: string;
  endpoint?: string;
}

export interface ProfileSettings {
  enabled?: boolean;
  rules_version?: string;
  dedupe_window_minutes?: number;
}

export interface ProfileOverview {
  scope: ScopeInfo;
  counts: CountsInfo;
  analysis?: AnalysisInfo;
  watermark?: WatermarkInfo;
  source?: SourceInfo;
  source_error?: string | null;
  supported: ProfileItem[];
  candidates: ProfileItem[];
  needs_review: ProfileItem[];
  needs_update: ProfileItem[];
  removed: ProfileItem[];
  negated: ProfileItem[];
  memories: MemoryInfo[];
  notices: string[];
  jobs?: Object[];
  stats?: StatsInfo;
  model_identity?: ModelIdentity;
  profile?: ProfileSettings;
}

export const EMPTY_SCOPE: ScopeInfo = {
  scope_key: '',
  start: null,
  end: null,
  preset: 'all',
  expression: '',
  label: '全部已有记录',
  timezone: 'Asia/Shanghai',
  device_ids: []
};

export const EMPTY_ITEM: ProfileItem = {
  assertion_id: '',
  assertion_type: 'interest',
  object_label: '',
  scene_label: '',
  assertion_status: 'active',
  canonical_name: '',
  scope_key: '',
  scope_status: 'current',
  version_id: '',
  version_no: 0,
  text: '',
  maturity: 'candidate',
  support_level: 'limited',
  intent_stage: 'unknown',
  user_state: 'unconfirmed',
  validity: 'current',
  review_state: 'none',
  support_count: 0,
  generated_at: ''
};

export const EMPTY_DETAIL: ProfileDetail = {
  assertion_id: '',
  assertion_type: 'interest',
  object_label: '',
  scene_label: '',
  assertion_status: 'active',
  canonical_name: '',
  scope_key: '',
  scope_status: 'current',
  version_id: '',
  version_no: 0,
  text: '',
  maturity: 'candidate',
  support_level: 'limited',
  intent_stage: 'unknown',
  user_state: 'unconfirmed',
  validity: 'current',
  review_state: 'none',
  support_count: 0,
  generated_at: '',
  evidence: [],
  versions: [],
  overrides: [],
  query_refs: []
};
