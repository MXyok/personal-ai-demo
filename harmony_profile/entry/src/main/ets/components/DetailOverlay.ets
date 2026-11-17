import {
  EMPTY_DETAIL,
  EvidenceInfo,
  ProfileDetail,
  QueryRefInfo,
  CounterInfo,
  StepInfo,
  VersionInfo
} from '../model/ProfileModels';
import { ProfileApi } from '../service/ProfileApi';
import { Theme } from '../theme/Theme';
import {
  formatDateTime,
  itemStateMeta,
  levelMeta,
  stageMeta,
  stepTitle,
  typeMeta
} from '../theme/Formatters';
import { InfoRow, LoadingView, MetaBadge } from './Common';
import { EvidenceThumb } from './ItemCard';

@Component
export struct DetailOverlay {
  @Prop detail: ProfileDetail = EMPTY_DETAIL;
  @Prop loading: boolean = false;
  @Prop error: string = '';
  onClose: () => void = () => {};

  @Builder
  Header() {
    Row({ space: 10 }) {
      Text('←')
        .fontSize(28)
        .fontColor(Theme.primary)
        .width(34)
        .height(34)
        .textAlign(TextAlign.Center)
        .backgroundColor(Theme.blueSoft)
        .borderRadius(11)
        .onClick(() => this.onClose())
      Column({ space: 1 }) {
        Text('结论版本与证据')
          .fontSize(16)
          .fontWeight(FontWeight.Bold)
          .fontColor(Theme.ink)
        Text('VERSION · EVIDENCE · TRACE')
          .fontSize(8)
          .letterSpacing(1.3)
          .fontColor(Theme.faint)
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)
      Text('关闭')
        .fontSize(11)
        .fontColor(Theme.muted)
        .onClick(() => this.onClose())
    }
    .width('100%')
    .padding({ left: 14, right: 14, top: 12, bottom: 10 })
    .backgroundColor(Theme.surface)
    .borderWidth({ bottom: 1 })
    .borderColor(Theme.line)
  }

  @Builder
  DetailBody(detail: ProfileDetail) {
    Column({ space: 12 }) {
      if (this.loading) {
        LoadingView({ label: '读取结论版本…' })
      }
      if (this.error) {
        Text(this.error)
          .fontSize(11)
          .fontColor(Theme.rose)
          .padding(10)
          .backgroundColor(Theme.roseSoft)
          .borderRadius(8)
      }

      Column({ space: 9 }) {
        Row({ space: 5 }) {
          MetaBadge({
            label: typeMeta(detail.assertion_type).label,
            color: typeMeta(detail.assertion_type).color,
            soft: typeMeta(detail.assertion_type).soft
          })
          MetaBadge({
            label: levelMeta(detail.support_level).label,
            color: levelMeta(detail.support_level).color,
            soft: levelMeta(detail.support_level).soft
          })
          if (detail.assertion_type === 'intent') {
            MetaBadge({
              label: stageMeta(detail.intent_stage).label,
              color: stageMeta(detail.intent_stage).color,
              soft: stageMeta(detail.intent_stage).soft
            })
          }
          Blank()
          Text(itemStateMeta(detail).label)
            .fontSize(9)
            .fontColor(itemStateMeta(detail).color)
        }
        .width('100%')

        Text(detail.canonical_name)
          .fontSize(21)
          .fontWeight(FontWeight.Bold)
          .fontColor(Theme.ink)
          .width('100%')

        Text(detail.text)
          .fontSize(12)
          .fontColor(Theme.inkSoft)
          .lineHeight(20)
          .width('100%')

        Row({ space: 14 }) {
          this.Metric(`${detail.support_count}`, '独立支持')
          this.Metric(`${detail.distinct_action_types ?? 0}`, '动作类型')
          this.Metric(`${detail.verification?.checked_units ?? 0}/${detail.verification?.total_units ?? 0}`, '核验单元')
          this.Metric(`${(detail.evidence ?? []).length}`, '证据链接')
        }
        .width('100%')
        .padding({ top: 7, bottom: 3 })

        InfoRow({ label: '范围', value: detail.scope?.label ?? detail.scope_label ?? '全部已有记录' })
        InfoRow({ label: '版本', value: `v${detail.version_no} · ${detail.validity}` })
        InfoRow({ label: '规则', value: `${detail.rules_version ?? '—'} / ${detail.prompt_version ?? '—'}` })
        InfoRow({
          label: '生成时间',
          value: formatDateTime(detail.generated_at)
        })
        if (detail.verification?.coverage_note) {
          Text(detail.verification.coverage_note)
            .fontSize(9)
            .fontColor(Theme.muted)
            .padding(8)
            .backgroundColor(Theme.cyanSoft)
            .borderRadius(8)
            .width('100%')
        }
      }
      .width('100%')
      .padding(14)
      .backgroundColor(Theme.surface)
      .borderRadius(Theme.radius)
      .border({ width: 1, color: Theme.line })

      if ((detail.steps ?? []).length > 0) {
        Column({ space: 8 }) {
          this.SubTitle('意图步骤与阶段变化', 'STEPS')
          ForEach((detail.steps ?? []), (step: StepInfo) => {
            Row({ space: 8 }) {
              Text(formatDateTime(step.observed_time))
                .fontSize(9)
                .fontColor(Theme.faint)
                .width(80)
              Column({ space: 2 }) {
                Text(stepTitle(step))
                  .fontSize(11)
                  .fontColor(Theme.inkSoft)
                  .maxLines(2)
                Text(`${step.stage_before} → ${step.stage_after}${step.basis ? ` · ${step.basis}` : ''}`)
                  .fontSize(9)
                  .fontColor(Theme.muted)
                  .maxLines(2)
              }
              .layoutWeight(1)
              .alignItems(HorizontalAlign.Start)
            }
            .width('100%')
            .padding({ top: 5, bottom: 5 })
          }, (step: StepInfo) => `${step.step_no}-${step.fact_id ?? ''}`)
        }
        .width('100%')
        .padding(14)
        .backgroundColor(Theme.surface)
        .borderRadius(Theme.radius)
        .border({ width: 1, color: Theme.line })
      }

      Column({ space: 8 }) {
        this.SubTitle(`支持证据 ${(detail.evidence ?? []).length}`, 'EVIDENCE')
        ForEach((detail.evidence ?? []).slice(0, 40), (ev: EvidenceInfo) => {
          Row({ space: 9 }) {
            if (ev.sha256) {
              EvidenceThumb({ path: ev.thumb_url ?? `/api/profile/evidence/${ev.sha256}/thumbnail?w=320`, tag: ev.event_id ?? '' })
            }
            Column({ space: 3 }) {
              Row({ space: 6 }) {
                MetaBadge({
                  label: ev.evidence_type === 'frame' ? '截图' : '事实',
                  color: ev.evidence_type === 'frame' ? Theme.violet : Theme.cyanDeep,
                  soft: ev.evidence_type === 'frame' ? Theme.violetSoft : Theme.cyanSoft
                })
                Text(formatDateTime(ev.observed_time))
                  .fontSize(9)
                  .fontColor(Theme.faint)
                Text(ev.event_id ?? '')
                  .fontSize(9)
                  .fontColor(Theme.faint)
              }
              if (ev.event_summary) {
                Text(ev.event_summary)
                  .fontSize(10)
                  .fontColor(Theme.inkSoft)
                  .maxLines(3)
                  .textOverflow({ overflow: TextOverflow.Ellipsis })
              }
              if (ev.fact_text) {
                Text(ev.fact_text)
                  .fontSize(9)
                  .fontColor(Theme.muted)
                  .maxLines(2)
              }
            }
            .layoutWeight(1)
            .alignItems(HorizontalAlign.Start)
          }
          .width('100%')
          .padding({ top: 6, bottom: 6 })
        }, (ev: EvidenceInfo) => ev.link_id ?? `${ev.event_id ?? ''}-${ev.fact_id ?? ''}-${ev.frame_id ?? ''}`)
      }
      .width('100%')
      .padding(14)
      .backgroundColor(Theme.surface)
      .borderRadius(Theme.radius)
      .border({ width: 1, color: Theme.line })

      if ((detail.alternatives ?? []).length > 0) {
        Column({ space: 6 }) {
          this.SubTitle('备选解释', 'ALTERNATIVES')
          ForEach((detail.alternatives ?? []), (alt: string) => {
            Row({ space: 7 }) {
              Circle().width(4).height(4).fill(Theme.cyan).margin({ top: 6 })
              Text(alt)
                .fontSize(10)
                .fontColor(Theme.muted)
                .layoutWeight(1)
            }
            .width('100%')
            .alignItems(VerticalAlign.Top)
          }, (alt: string) => alt)
        }
        .width('100%')
        .padding(14)
        .backgroundColor(Theme.surface)
        .borderRadius(Theme.radius)
        .border({ width: 1, color: Theme.line })
      }

      if ((detail.counter_evidence ?? []).length > 0) {
        Column({ space: 6 }) {
          this.SubTitle('反证 / 冲突', 'COUNTER')
          ForEach((detail.counter_evidence ?? []), (counter: CounterInfo) => {
            Text(`${counter.reason ?? '反证'}：${counter.text ?? ''}`)
              .fontSize(10)
              .fontColor(Theme.rose)
              .width('100%')
          }, (counter: CounterInfo) => `${counter.event_id ?? ''}-${counter.reason ?? ''}`)
        }
        .width('100%')
        .padding(14)
        .backgroundColor(Theme.roseSoft)
        .borderRadius(Theme.radius)
        .border({ width: 1, color: Theme.roseSoft })
      }

      if ((detail.versions ?? []).length > 0) {
        Column({ space: 6 }) {
          this.SubTitle('版本历史', 'VERSIONS')
          ForEach((detail.versions ?? []).slice(0, 8), (version: VersionInfo) => {
            Row({ space: 7 }) {
              Text(`v${version.version_no}`)
                .fontSize(9)
                .fontColor(version.version_id === detail.version_id ? Theme.primary : Theme.muted)
                .width(28)
              Text(`${version.maturity} / ${version.support_level} / ${version.user_state} / ${version.validity}`)
                .fontSize(9)
                .fontColor(Theme.muted)
                .layoutWeight(1)
                .maxLines(1)
              Text(formatDateTime(version.generated_at))
                .fontSize(9)
                .fontColor(Theme.faint)
            }
            .width('100%')
          }, (version: VersionInfo) => version.version_id)
        }
        .width('100%')
        .padding(14)
        .backgroundColor(Theme.surface)
        .borderRadius(Theme.radius)
        .border({ width: 1, color: Theme.line })
      }

      if ((detail.query_refs ?? []).length > 0) {
        Column({ space: 6 }) {
          this.SubTitle('引用过此版本的回答', 'CITATIONS')
          ForEach((detail.query_refs ?? []).slice(0, 5), (ref: QueryRefInfo) => {
            Text(`请求 ${ref.request_id ?? '—'} · ${formatDateTime(ref.created_at)}`)
              .fontSize(9)
              .fontColor(Theme.muted)
          }, (ref: QueryRefInfo) => ref.ref_id ?? `${ref.request_id ?? ''}-${ref.created_at ?? ''}`)
        }
        .width('100%')
        .padding(14)
        .backgroundColor(Theme.surface)
        .borderRadius(Theme.radius)
        .border({ width: 1, color: Theme.line })
      }
    }
    .width('100%')
    .padding({ left: 14, right: 14, top: 12, bottom: 40 })
  }

  @Builder
  Metric(value: string, label: string) {
    Column({ space: 2 }) {
      Text(value)
        .fontSize(18)
        .fontWeight(FontWeight.Bold)
        .fontColor(Theme.ink)
      Text(label)
        .fontSize(8)
        .fontColor(Theme.faint)
    }
    .alignItems(HorizontalAlign.Start)
  }

  @Builder
  SubTitle(title: string, subtitle: string) {
    Row() {
      Column({ space: 1 }) {
        Text(title)
          .fontSize(13)
          .fontWeight(FontWeight.Bold)
          .fontColor(Theme.ink)
        Text(subtitle)
          .fontSize(7)
          .letterSpacing(1.2)
          .fontColor(Theme.faint)
      }
      .alignItems(HorizontalAlign.Start)
      Blank()
    }
    .width('100%')
  }

  build() {
    Stack({ alignContent: Alignment.TopStart }) {
      Column()
        .width('100%')
        .height('100%')
        .backgroundColor(Theme.bg)
      Column() {
        this.Header()
        Scroll() {
          if (this.detail.version_id) {
            this.DetailBody(this.detail)
          } else if (!this.loading) {
            LoadingView({ label: '正在读取结论…' })
          }
        }
        .layoutWeight(1)
        .scrollBar(BarState.Off)
      }
      .width('100%')
      .height('100%')
    }
    .width('100%')
    .height('100%')
    .backgroundColor(Theme.bg)
  }
}

