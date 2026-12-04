import { API_LABEL, PRESETS, TABS } from '../config/AppConfig';
import { ProfileApi } from '../service/ProfileApi';
import {
  EMPTY_DETAIL,
  MemoryInfo,
  ProactiveSuggestion,
  ProfileDetail,
  ProfileItem,
  ProfileOverview,
  ScopePreset,
  SuggestionDraft,
  TabItem
} from '../model/ProfileModels';
import { Theme } from '../theme/Theme';
import {
  formatDateTime,
  formatRange,
  shortRun
} from '../theme/Formatters';
import {
  EmptyView,
  ErrorView,
  InfoRow,
  KpiCard,
  LoadingView,
  SectionHeader,
  TechBackground,
  TypeBar
} from '../components/Common';
import { RingChart, SupportRanking } from '../components/Charts';
import { ItemRow, ProfileCard } from '../components/ItemCard';
import { DetailOverlay } from '../components/DetailOverlay';

@Entry
@Component
struct Index {
  @State overview: ProfileOverview | null = null;
  @State preset: string = 'all';
  @State selectedTab: number = 0;
  @State loading: boolean = false;
  @State error: string = '';
  @State detail: ProfileDetail = EMPTY_DETAIL;
  @State detailLoading: boolean = false;
  @State detailVisible: boolean = false;
  @State detailError: string = '';
  @State showCandidates: boolean = false;
  @State suggestion: ProactiveSuggestion | null = null;
  @State suggestionSending: boolean = false;
  @State suggestionError: string = '';
  @State suggestionDraft: SuggestionDraft | null = null;
  private suggestionLoading: boolean = false;

  aboutToAppear(): void {
    this.load();
  }

  onPageShow(): void {
    this.loadSuggestion();
  }

  private async loadSuggestion(): Promise<void> {
    if (this.suggestionLoading || this.suggestionSending || this.suggestionDraft !== null) {
      return;
    }
    this.suggestionLoading = true;
    try {
      const suggestions: ProactiveSuggestion[] = await ProfileApi.suggestions();
      this.suggestion = suggestions.length > 0 ? suggestions[0] : null;
      this.suggestionError = '';
    } catch (_) {
      this.suggestion = null;
    } finally {
      this.suggestionLoading = false;
    }
  }

  private async sendSuggestionFeedback(action: string, reason: string): Promise<void> {
    const current: ProactiveSuggestion | null = this.suggestion;
    if (current === null || this.suggestionSending) {
      return;
    }
    this.suggestionSending = true;
    this.suggestionError = '';
    try {
      const result: ProactiveSuggestion = await ProfileApi.suggestionFeedback(current.id, action, reason);
      this.suggestion = null;
      this.suggestionDraft = result.draft || null;
    } catch (err) {
      if (this.errorText(err as Object) === 'HTTP 409') {
        this.suggestion = null;
      } else {
        this.suggestionError = '反馈暂未保存。';
      }
    } finally {
      this.suggestionSending = false;
    }
  }

  private errorText(err: Object): string {
    if (err instanceof Error) {
      return err.message;
    }
    return JSON.stringify(err);
  }

  private async load(): Promise<void> {
    this.loadSuggestion();
    this.loading = true;
    this.error = '';
    try {
      const data: ProfileOverview = await ProfileApi.overview(this.preset);
      this.overview = data;
    } catch (err) {
      this.error = this.errorText(err as Object);
    } finally {
      this.loading = false;
    }
  }

  private switchPreset(key: string): void {
    if (this.preset === key && this.overview !== null) {
      return;
    }
    this.preset = key;
    this.load();
  }

  private async openDetail(item: ProfileItem): Promise<void> {
    if (!item.version_id) {
      return;
    }
    this.detailVisible = true;
    this.detailLoading = true;
    this.detailError = '';
    this.detail = EMPTY_DETAIL;
    try {
      this.detail = await ProfileApi.detail(item.version_id);
    } catch (err) {
      this.detailError = this.errorText(err as Object);
    } finally {
      this.detailLoading = false;
    }
  }

  private closeDetail(): void {
    this.detailVisible = false;
    this.detail = EMPTY_DETAIL;
    this.detailError = '';
  }

  private itemsOf(type: string): ProfileItem[] {
    if (!this.overview) {
      return [];
    }
    const all: ProfileItem[] = [];
    this.overview.supported.forEach((item: ProfileItem) => all.push(item));
    this.overview.candidates.forEach((item: ProfileItem) => all.push(item));
    this.overview.needs_review.forEach((item: ProfileItem) => all.push(item));
    this.overview.needs_update.forEach((item: ProfileItem) => all.push(item));
    this.overview.negated.forEach((item: ProfileItem) => all.push(item));
    this.overview.removed.forEach((item: ProfileItem) => all.push(item));
    return all.filter((item: ProfileItem) => item.assertion_type === type);
  }

  private supportedOf(type: string): ProfileItem[] {
    if (!this.overview) {
      return [];
    }
    return this.overview.supported.filter((item: ProfileItem) => item.assertion_type === type);
  }

  private candidatesOf(type: string): ProfileItem[] {
    if (!this.overview) {
      return [];
    }
    return this.overview.candidates.filter((item: ProfileItem) => item.assertion_type === type);
  }

  private topSupported(limit: number): ProfileItem[] {
    if (!this.overview) {
      return [];
    }
    const copy: ProfileItem[] = this.overview.supported.slice();
    copy.sort((a: ProfileItem, b: ProfileItem) => b.support_count - a.support_count);
    return copy.slice(0, limit);
  }

  private countForType(type: string): number {
    if (!this.overview) {
      return 0;
    }
    return this.overview.supported.filter((item: ProfileItem) => item.assertion_type === type).length;
  }

  private maxTypeCount(): number {
    let max: number = 1;
    const types: string[] = ['interest', 'intent', 'pattern', 'preference'];
    types.forEach((type: string) => {
      const count: number = this.countForType(type);
      if (count > max) {
        max = count;
      }
    });
    return max;
  }

  private intentCount(stage: string): number {
    let n: number = 0;
    this.itemsOf('intent').forEach((item: ProfileItem) => {
      if (item.intent_stage === stage) {
        n += 1;
      }
    });
    return n;
  }

  private totalPending(): number {
    if (!this.overview) {
      return 0;
    }
    return this.overview.counts.needs_review + this.overview.counts.needs_update;
  }

  private supportUnits(): number {
    return this.overview?.stats?.profile_support_units ?? 0;
  }

  private evidenceLinks(): number {
    return this.overview?.stats?.profile_evidence_links ?? 0;
  }

  // ------------------------------------------------------------------ 顶部
  @Builder
  Header() {
    Row({ space: 10 }) {
      Stack({ alignContent: Alignment.Center }) {
        Text('P')
          .fontSize(20)
          .fontWeight(FontWeight.Bold)
          .fontColor(Color.White)
      }
      .width(42)
      .height(42)
      .borderRadius(14)
      .linearGradient({
        angle: 135,
        colors: [['#2563EB', 0.0], ['#06B6D4', 1.0]]
      })
      .shadow({ radius: 14, color: '#332563EB', offsetX: 0, offsetY: 6 })

      Column({ space: 2 }) {
        Text('行为画像 · 数据雷达')
          .fontSize(18)
          .fontWeight(FontWeight.Bold)
          .fontColor(Theme.ink)
          .maxLines(1)
        Text('PROFILE INTELLIGENCE / PHONE-01')
          .fontSize(8)
          .letterSpacing(1.4)
          .fontColor(Theme.faint)
          .maxLines(1)
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)

      Column({ space: 2 }) {
        Row({ space: 4 }) {
          Circle()
            .width(6)
            .height(6)
            .fill(this.overview ? Theme.green : Theme.amber)
          Text(this.overview ? '数据在线' : '待连接')
            .fontSize(9)
            .fontColor(this.overview ? Theme.green : Theme.amber)
        }
        Text(API_LABEL)
          .fontSize(7)
          .fontColor(Theme.faint)
      }
      .alignItems(HorizontalAlign.End)
    }
    .width('100%')
    .padding({ left: 16, right: 16, top: 14, bottom: 8 })
  }

  @Builder
  ScopeBar() {
    Column({ space: 6 }) {
      Row({ space: 6 }) {
        ForEach(PRESETS, (presetItem: ScopePreset) => {
          Text(presetItem.label)
            .fontSize(11)
            .fontColor(this.preset === presetItem.key ? Color.White : Theme.inkSoft)
            .backgroundColor(this.preset === presetItem.key ? Theme.primary : Theme.surface)
            .borderRadius(999)
            .border({
              width: 1,
              color: this.preset === presetItem.key ? Theme.primary : Theme.line
            })
            .padding({ left: 12, right: 12, top: 6, bottom: 6 })
            .onClick(() => this.switchPreset(presetItem.key))
        }, (presetItem: ScopePreset) => presetItem.key)

        Blank()

        Text('刷新')
          .fontSize(10)
          .fontColor(Theme.primary)
          .padding({ left: 10, right: 10, top: 6, bottom: 6 })
          .backgroundColor(Theme.blueSoft)
          .borderRadius(999)
          .onClick(() => this.load())
      }
      .width('100%')

      Row() {
        Text(formatRange(this.overview?.scope))
          .fontSize(9)
          .fontColor(Theme.muted)
          .maxLines(1)
        Blank()
        Text(this.overview?.source?.device_id ?? 'phone-01')
          .fontSize(9)
          .fontColor(Theme.faint)
      }
      .width('100%')
    }
    .width('100%')
    .padding({ left: 16, right: 16, top: 4, bottom: 4 })
  }

  // ------------------------------------------------------------------ Tab
  @Builder
  TabBar() {
    Row({ space: 2 }) {
      ForEach(TABS, (tab: TabItem, index: number) => {
        Column({ space: 4 }) {
          Text(tab.label)
            .fontSize(12)
            .fontWeight(this.selectedTab === index ? FontWeight.Bold : FontWeight.Normal)
            .fontColor(this.selectedTab === index ? Theme.primary : Theme.muted)
          Text(tab.subtitle)
            .fontSize(7)
            .letterSpacing(1.0)
            .fontColor(this.selectedTab === index ? Theme.cyanDeep : Theme.faint)
          Row()
            .width(this.selectedTab === index ? 18 : 0)
            .height(3)
            .borderRadius(2)
            .linearGradient({
              angle: 90,
              colors: [['#2563EB', 0.0], ['#06B6D4', 1.0]]
            })
        }
        .layoutWeight(1)
        .height(46)
        .alignItems(HorizontalAlign.Center)
        .justifyContent(FlexAlign.Center)
        .onClick(() => {
          this.selectedTab = index;
        })
      }, (tab: TabItem) => tab.key)
    }
    .width('100%')
    .padding({ left: 12, right: 12, top: 6, bottom: 2 })
    .backgroundColor(Theme.surface)
    .borderRadius(14)
    .border({ width: 1, color: Theme.line })
    .margin({ left: 16, right: 16, bottom: 8 })
  }

  // ------------------------------------------------------------------ 总览
  @Builder
  OverviewTab() {
    Column({ space: 12 }) {
      Flex({ wrap: FlexWrap.Wrap, justifyContent: FlexAlign.SpaceBetween }) {
        KpiCard({
          label: '有支持的结论', value: `${this.overview?.counts.supported ?? 0}`,
          hint: '达到类型门槛', accent: Theme.primary, soft: Theme.blueSoft, icon: '+'
        }).width('48%').margin({ bottom: 10 })
        KpiCard({
          label: '候选 · 证据有限', value: `${this.overview?.counts.candidates ?? 0}`,
          hint: '不冒充确定结论', accent: Theme.amber, soft: Theme.amberSoft, icon: '○'
        }).width('48%').margin({ bottom: 10 })
        KpiCard({
          label: '待复核 / 待更新', value: `${this.totalPending()}`,
          hint: '优先展示水位', accent: Theme.rose, soft: Theme.roseSoft, icon: '!'
        }).width('48%').margin({ bottom: 10 })
        KpiCard({
          label: '用户否定', value: `${this.overview?.counts.negated ?? 0}`,
          hint: '显式修正优先', accent: Theme.muted, soft: Theme.surfaceSoft, icon: '×'
        }).width('48%').margin({ bottom: 10 })
        KpiCard({
          label: '支持单元', value: `${this.supportUnits()}`,
          hint: '去重后可审计', accent: Theme.cyanDeep, soft: Theme.cyanSoft, icon: '◇'
        }).width('48%').margin({ bottom: 10 })
        KpiCard({
          label: '证据链接', value: `${this.evidenceLinks()}`,
          hint: '事实/截图可定位', accent: Theme.violet, soft: Theme.violetSoft, icon: '↗'
        }).width('48%').margin({ bottom: 10 })
      }
      .width('100%')

      Column({ space: 10 }) {
        SectionHeader({ title: '支持结构', subtitle: 'SUPPORT MIX' })
        Row({ space: 10 }) {
          RingChart({
            supported: this.overview?.counts.supported ?? 0,
            candidates: this.overview?.counts.candidates ?? 0,
            review: this.overview?.counts.needs_review ?? 0,
            negated: this.overview?.counts.negated ?? 0
          })
          Column({ space: 8 }) {
            this.Legend(Theme.primary, '有支持', this.overview?.counts.supported ?? 0)
            this.Legend(Theme.amber, '候选', this.overview?.counts.candidates ?? 0)
            this.Legend(Theme.rose, '待复核', this.overview?.counts.needs_review ?? 0)
            this.Legend(Theme.muted, '用户否定', this.overview?.counts.negated ?? 0)
          }
          .width(150)
          .alignItems(HorizontalAlign.Start)
        }
        .width('100%')
      }
      .width('100%')
      .padding({ left: 14, right: 14, top: 4, bottom: 12 })
      .backgroundColor(Theme.surface)
      .borderRadius(Theme.radius)
      .border({ width: 1, color: Theme.line })
      .shadow({ radius: 18, color: '#0D0F1F3D', offsetX: 0, offsetY: 6 })

      Column({ space: 8 }) {
        SectionHeader({
          title: '主题分布', subtitle: 'INTEREST / INTENT / PATTERN',
          actionText: '查看主题', onAction: () => {
            this.selectedTab = 1;
          }
        })
        TypeBar({
          label: '兴趣', value: this.countForType('interest'), max: this.maxTypeCount(),
          color: Theme.primary, soft: Theme.blueSoft
        })
        TypeBar({
          label: '意图', value: this.countForType('intent'), max: this.maxTypeCount(),
          color: Theme.violet, soft: Theme.violetSoft
        })
        TypeBar({
          label: '重复模式', value: this.countForType('pattern'), max: this.maxTypeCount(),
          color: Theme.cyan, soft: Theme.cyanSoft
        })
        TypeBar({
          label: '选择偏好', value: this.countForType('preference'), max: this.maxTypeCount(),
          color: Theme.amber, soft: Theme.amberSoft
        })
      }
      .width('100%')
      .padding({ left: 14, right: 14, top: 4, bottom: 12 })
      .backgroundColor(Theme.surface)
      .borderRadius(Theme.radius)
      .border({ width: 1, color: Theme.line })

      Column({ space: 8 }) {
        SectionHeader({ title: '支持单元排行', subtitle: 'TOP SUPPORT UNITS' })
        SupportRanking({ items: this.topSupported(5) })
      }
      .width('100%')
      .padding({ left: 14, right: 14, top: 4, bottom: 12 })
      .backgroundColor(Theme.surface)
      .borderRadius(Theme.radius)
      .border({ width: 1, color: Theme.line })

      if ((this.overview?.supported ?? []).length > 0) {
        Column({ space: 8 }) {
          SectionHeader({
            title: '近期目标', subtitle: 'ACTIVE INTENTS',
            actionText: '全部意图', onAction: () => {
              this.selectedTab = 2;
            }
          })
          ForEach(this.supportedOf('intent').slice(0, 2), (item: ProfileItem) => {
            ProfileCard({ item: item, showSteps: true, onOpen: (selected: ProfileItem) => this.openDetail(selected) })
          }, (item: ProfileItem) => item.version_id)
        }
        .width('100%')
      }

      if ((this.overview?.notices ?? []).length > 0) {
        Column({ space: 7 }) {
          SectionHeader({ title: '范围与水位说明', subtitle: 'COVERAGE NOTES' })
          ForEach((this.overview?.notices ?? []).slice(0, 4), (note: string) => {
            Row({ space: 7 }) {
              Circle().width(4).height(4).fill(Theme.cyan).margin({ top: 6 })
              Text(note)
                .fontSize(10)
                .fontColor(Theme.muted)
                .lineHeight(17)
                .layoutWeight(1)
            }
            .width('100%')
            .alignItems(VerticalAlign.Top)
          }, (note: string) => note)
        }
        .width('100%')
        .padding({ left: 14, right: 14, top: 4, bottom: 12 })
        .backgroundColor(Theme.surfaceSoft)
        .borderRadius(Theme.radius)
        .border({ width: 1, color: Theme.line })
      }

      this.WatermarkCard()
    }
    .width('100%')
  }

  @Builder
  Legend(color: string, label: string, value: number) {
    Row({ space: 6 }) {
      Circle().width(7).height(7).fill(color)
      Text(label)
        .fontSize(10)
        .fontColor(Theme.muted)
        .layoutWeight(1)
      Text(`${value}`)
        .fontSize(11)
        .fontWeight(FontWeight.Medium)
        .fontColor(Theme.ink)
    }
    .width('100%')
  }

  @Builder
  WatermarkCard() {
    Column({ space: 6 }) {
      SectionHeader({ title: '数据与水印', subtitle: 'SOURCE / WATERMARK' })
      InfoRow({
        label: '源版本',
        value: `${shortRun(this.overview?.watermark?.source_run_id)} · state ${this.overview?.watermark?.source_state_version ?? '—'}`
      })
      InfoRow({
        label: '处理水位',
        value: `stable seq ${this.overview?.watermark?.stable_seq ?? '—'} / ${this.overview?.source?.max_seq ?? '—'}`
      })
      InfoRow({
        label: '数据时段',
        value: `${formatDateTime(this.overview?.watermark?.data_start)} ~ ${formatDateTime(this.overview?.watermark?.data_end)}`
      })
      InfoRow({
        label: '模型',
        value: this.overview?.model_identity?.name ?? 'qwen3-vl-8b-local:latest'
      })
      InfoRow({
        label: '规则 / 提示词',
        value: `${this.overview?.watermark?.rules_version ?? '—'} / ${this.overview?.watermark?.prompt_version ?? '—'}`
      })
      InfoRow({
        label: '最近构建',
        value: formatDateTime(this.overview?.watermark?.last_success_at)
      })
    }
    .width('100%')
    .padding({ left: 14, right: 14, top: 4, bottom: 12 })
    .backgroundColor(Theme.surface)
    .borderRadius(Theme.radius)
    .border({ width: 1, color: Theme.line })
  }

  // ------------------------------------------------------------------ 主题
  @Builder
  InterestTab() {
    Column({ space: 10 }) {
      SectionHeader({
        title: '兴趣主题', subtitle: 'INTERESTS · 当前范围',
        actionText: `${this.supportedOf('interest').length} 条有支持`
      })

      if (this.supportedOf('interest').length === 0) {
        EmptyView({
          title: '当前范围没有有支持的兴趣',
          body: '源数据不在当前范围，或独立支持未达 3 次；这不等同于没有兴趣。可切到“全部”查看已构建范围。',
          actionText: '查看全部',
          onAction: () => this.switchPreset('all')
        })
      } else {
        ForEach(this.supportedOf('interest'), (item: ProfileItem) => {
          ProfileCard({ item: item, onOpen: (selected: ProfileItem) => this.openDetail(selected) })
        }, (item: ProfileItem) => item.version_id)
      }

      if (this.candidatesOf('interest').length > 0) {
        Row() {
          Text(`候选（${this.candidatesOf('interest').length}）`)
            .fontSize(12)
            .fontColor(Theme.muted)
          Blank()
          Text(this.showCandidates ? '收起' : '展开')
            .fontSize(11)
            .fontColor(Theme.primary)
        }
        .width('100%')
        .padding({ top: 8, bottom: 4 })
        .onClick(() => {
          this.showCandidates = !this.showCandidates;
        })
        if (this.showCandidates) {
          ForEach(this.candidatesOf('interest'), (item: ProfileItem) => {
            ProfileCard({ item: item, onOpen: (selected: ProfileItem) => this.openDetail(selected) })
          }, (item: ProfileItem) => item.version_id)
        }
      }
    }
    .width('100%')
  }

  // ------------------------------------------------------------------ 意图
  @Builder
  IntentTab() {
    Column({ space: 10 }) {
      SectionHeader({ title: '当前意图', subtitle: 'INTENT STAGES · 当前范围' })

      Row({ space: 6 }) {
        this.StageChip('进行中', this.intentCount('in_progress'), Theme.primary, Theme.blueSoft)
        this.StageChip('已完成', this.intentCount('completed'), Theme.green, Theme.greenSoft)
        this.StageChip('未知', this.intentCount('unknown'), Theme.muted, Theme.surfaceSoft)
        this.StageChip('放弃', this.intentCount('abandoned'), Theme.rose, Theme.roseSoft)
      }
      .width('100%')
      .padding({ top: 2, bottom: 2 })

      if (this.itemsOf('intent').length === 0) {
        EmptyView({
          title: '当前范围没有意图条目',
          body: '普通浏览只产生候选，不会强行升级为目标；可切换范围或查看全部。',
          actionText: '查看全部',
          onAction: () => this.switchPreset('all')
        })
      } else {
        ForEach(this.itemsOf('intent'), (item: ProfileItem) => {
          ProfileCard({ item: item, showSteps: true, onOpen: (selected: ProfileItem) => this.openDetail(selected) })
        }, (item: ProfileItem) => item.version_id)
      }
    }
    .width('100%')
  }

  @Builder
  StageChip(label: string, value: number, color: string, soft: string) {
    Column({ space: 1 }) {
      Text(`${value}`)
        .fontSize(16)
        .fontWeight(FontWeight.Bold)
        .fontColor(color)
      Text(label)
        .fontSize(9)
        .fontColor(Theme.muted)
    }
    .layoutWeight(1)
    .padding({ top: 8, bottom: 8 })
    .backgroundColor(soft)
    .borderRadius(11)
    .border({ width: 1, color: Theme.line })
  }

  // ------------------------------------------------------------------ 证据
  @Builder
  EvidenceTab() {
    Column({ space: 10 }) {
      SectionHeader({ title: '证据与数据源', subtitle: 'EVIDENCE / SOURCE' })

      Column({ space: 4 }) {
        InfoRow({
          label: 'API',
          value: API_LABEL,
          valueColor: Theme.primary
        })
        InfoRow({
          label: '设备',
          value: this.overview?.source?.device_id ?? 'phone-01'
        })
        InfoRow({
          label: '当前范围',
          value: formatRange(this.overview?.scope)
        })
        InfoRow({
          label: 'VLM',
          value: this.overview?.model_identity?.name ?? '—'
        })
        InfoRow({
          label: 'VLM digest',
          value: this.overview?.model_identity?.digest ?? '—'
        })
        InfoRow({
          label: '规则版本',
          value: this.overview?.profile?.rules_version ?? this.overview?.watermark?.rules_version ?? '—'
        })
      }
      .width('100%')
      .padding({ left: 14, right: 14, top: 8, bottom: 10 })
      .backgroundColor(Theme.surface)
      .borderRadius(Theme.radius)
      .border({ width: 1, color: Theme.line })

      Column({ space: 6 }) {
        SectionHeader({ title: '证据索引', subtitle: 'TRACEABLE ASSERTIONS' })
        ForEach(this.topSupported(8), (item: ProfileItem, index: number) => {
          ItemRow({
            item: item, index: index,
            onOpen: (selected: ProfileItem) => this.openDetail(selected)
          })
        }, (item: ProfileItem) => item.version_id)
      }
      .width('100%')
      .padding({ left: 10, right: 10, top: 0, bottom: 10 })
      .backgroundColor(Theme.surface)
      .borderRadius(Theme.radius)
      .border({ width: 1, color: Theme.line })

      Column({ space: 7 }) {
        SectionHeader({ title: '用户明确记忆', subtitle: 'USER MEMORY' })
        if ((this.overview?.memories ?? []).length === 0) {
          Text('当前没有生效中的用户明确记忆。')
            .fontSize(10)
            .fontColor(Theme.muted)
            .padding({ left: 4, top: 4, bottom: 6 })
        } else {
          ForEach((this.overview?.memories ?? []), (memory: MemoryInfo) => {
            Column({ space: 3 }) {
              Text(memory.statement_text)
                .fontSize(11)
                .fontColor(Theme.inkSoft)
              Text(`自 ${formatDateTime(memory.effective_from)} 起${memory.effective_to ? `至 ${formatDateTime(memory.effective_to)}` : '（撤销前持续）'}`)
                .fontSize(9)
                .fontColor(Theme.faint)
            }
            .width('100%')
            .padding(9)
            .backgroundColor(Theme.cyanSoft)
            .borderRadius(9)
          }, (memory: MemoryInfo) => memory.memory_id)
        }
      }
      .width('100%')
      .padding({ left: 14, right: 14, top: 0, bottom: 12 })
      .backgroundColor(Theme.surface)
      .borderRadius(Theme.radius)
      .border({ width: 1, color: Theme.line })

      Column({ space: 5 }) {
        SectionHeader({ title: '当前数据说明', subtitle: 'LIMITS' })
        Text('本应用只读画像 API，不修改画像、不删除事件、不触发分析。默认范围“全部已有记录”；24 小时范围在源数据滚出后可能为空，空范围不代表没有兴趣。')
          .fontSize(10)
          .fontColor(Theme.muted)
          .lineHeight(17)
      }
      .width('100%')
      .padding({ left: 14, right: 14, top: 0, bottom: 12 })
      .backgroundColor(Theme.surfaceSoft)
      .borderRadius(Theme.radius)
      .border({ width: 1, color: Theme.line })
    }
    .width('100%')
  }

  @Builder
  SuggestionCard() {
    Column({ space: 7 }) {
      if (this.suggestionDraft !== null) {
        Text(this.suggestionDraft.title)
          .fontWeight(FontWeight.Medium)
          .fontColor(Theme.ink)
        ForEach(this.suggestionDraft.sections, (section: string) => {
          Text(section)
            .fontSize(13)
            .fontColor(Theme.inkSoft)
        }, (section: string) => section)
        Button('关闭提纲')
          .fontSize(12)
          .onClick(() => {
            this.suggestionDraft = null;
          })
      } else if (this.suggestion !== null) {
        Text(this.suggestion.purpose)
          .fontWeight(FontWeight.Medium)
          .fontColor(Theme.ink)
        Text(this.suggestion.response)
          .fontSize(13)
          .fontColor(Theme.inkSoft)
        Row({ space: 6 }) {
          Button('查看提纲')
            .fontSize(12)
            .enabled(!this.suggestionSending)
            .onClick(() => this.sendSuggestionFeedback('accept', ''))
          Button('稍后')
            .fontSize(12)
            .enabled(!this.suggestionSending)
            .onClick(() => this.sendSuggestionFeedback('ignore', 'busy'))
          Button('不需要')
            .fontSize(12)
            .enabled(!this.suggestionSending)
            .onClick(() => this.sendSuggestionFeedback('reject', 'no_need'))
        }
        if (this.suggestionError) {
          Text(this.suggestionError)
            .fontSize(12)
            .fontColor(Theme.rose)
        }
      }
    }
    .alignItems(HorizontalAlign.Start)
    .width('100%')
    .padding(12)
    .backgroundColor(Theme.surface)
    .borderRadius(Theme.radiusSmall)
    .border({ width: 1, color: Theme.line })
  }

  // ------------------------------------------------------------------ 页面
  build() {
    Stack({ alignContent: Alignment.TopStart }) {
      TechBackground()

      Column() {
        this.Header()
        this.ScopeBar()

        if (this.loading && this.overview === null) {
          LoadingView({ label: '正在连接画像雷达…' })
        } else if (this.error && this.overview === null) {
          Column() {
            ErrorView({ message: this.error, apiLabel: API_LABEL, onRetry: () => this.load() })
          }
          .padding({ left: 16, right: 16, top: 20 })
        } else if (this.overview) {
          this.TabBar()

          Scroll() {
            Column({ space: 12 }) {
              if ((this.selectedTab === 0 || this.selectedTab === 2) &&
                  (this.suggestion !== null || this.suggestionDraft !== null)) {
                this.SuggestionCard()
              }
              if (this.selectedTab === 0) {
                this.OverviewTab()
              } else if (this.selectedTab === 1) {
                this.InterestTab()
              } else if (this.selectedTab === 2) {
                this.IntentTab()
              } else {
                this.EvidenceTab()
              }
            }
            .width('100%')
            .padding({ left: 16, right: 16, top: 6, bottom: 36 })
          }
          .layoutWeight(1)
          .scrollBar(BarState.Off)
          .edgeEffect(EdgeEffect.Spring)
        }
      }
      .width('100%')
      .height('100%')

      if (this.detailVisible) {
        DetailOverlay({
          detail: this.detail,
          loading: this.detailLoading,
          error: this.detailError,
          onClose: () => this.closeDetail()
        })
      }
    }
    .width('100%')
    .height('100%')
    .backgroundColor(Theme.bg)
  }
}
