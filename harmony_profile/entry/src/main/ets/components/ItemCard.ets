import { EMPTY_ITEM, EvidenceInfo, ProfileItem } from '../model/ProfileModels';
import { ProfileApi } from '../service/ProfileApi';
import { Theme } from '../theme/Theme';
import {
  formatDateTime,
  itemStateMeta,
  levelMeta,
  stageMeta,
  typeMeta
} from '../theme/Formatters';
import { MetaBadge } from './Common';
import { IntentTimeline } from './Charts';

@Component
export struct EvidenceThumb {
  @Prop path: string = '';
  @Prop tag: string = '';

  build() {
    Stack({ alignContent: Alignment.BottomStart }) {
      if (this.path) {
        Image(ProfileApi.assetUrl(this.path))
          .width(52)
          .height(82)
          .objectFit(ImageFit.Cover)
          .borderRadius(8)
          .backgroundColor(Theme.blueSoft)
      } else {
        Column()
          .width(52)
          .height(82)
          .borderRadius(8)
          .backgroundColor(Theme.blueSoft)
      }
      if (this.tag) {
        Text(this.tag)
          .fontSize(7)
          .fontColor(Color.White)
          .backgroundColor('#990F1F3D')
          .borderRadius(4)
          .padding({ left: 3, right: 3, top: 1, bottom: 1 })
          .margin({ left: 4, bottom: 4 })
      }
    }
    .width(52)
    .height(82)
  }
}

@Component
export struct ProfileCard {
  @Prop item: ProfileItem = EMPTY_ITEM;
  @Prop showSteps: boolean = false;
  onOpen: (item: ProfileItem) => void = () => {};

  private levelColor(): string {
    return levelMeta(this.item.support_level).color;
  }

  build() {
    Column({ space: 9 }) {
      Row({ space: 6 }) {
        MetaBadge({
          label: typeMeta(this.item.assertion_type).label,
          color: typeMeta(this.item.assertion_type).color,
          soft: typeMeta(this.item.assertion_type).soft
        })
        MetaBadge({
          label: this.item.maturity === 'supported' ? levelMeta(this.item.support_level).label : '候选 · 证据有限',
          color: this.item.maturity === 'supported' ? this.levelColor() : Theme.amber,
          soft: this.item.maturity === 'supported' ? levelMeta(this.item.support_level).soft : Theme.amberSoft
        })
        if (this.item.assertion_type === 'intent' && this.item.intent_stage !== 'unknown') {
          MetaBadge({
            label: stageMeta(this.item.intent_stage).label,
            color: stageMeta(this.item.intent_stage).color,
            soft: stageMeta(this.item.intent_stage).soft
          })
        }
        Blank()
        Text(`v${this.item.version_no}`)
          .fontSize(9)
          .fontColor(Theme.faint)
      }
      .width('100%')

      Row() {
        Text(this.item.canonical_name)
          .fontSize(16)
          .fontWeight(FontWeight.Bold)
          .fontColor(Theme.ink)
          .maxLines(2)
          .layoutWeight(1)
        if (itemStateMeta(this.item).label === '用户已否定' ||
          itemStateMeta(this.item).label === '用户已移除' ||
          itemStateMeta(this.item).label === '待复核' ||
          itemStateMeta(this.item).label === '待更新') {
          Text(itemStateMeta(this.item).label)
            .fontSize(9)
            .fontColor(itemStateMeta(this.item).color)
            .backgroundColor(itemStateMeta(this.item).soft)
            .padding({ left: 7, right: 7, top: 3, bottom: 3 })
            .borderRadius(999)
        }
      }
      .width('100%')

      Text(this.item.text)
        .fontSize(12)
        .fontColor(Theme.inkSoft)
        .lineHeight(19)
        .maxLines(this.showSteps ? 5 : 4)
        .textOverflow({ overflow: TextOverflow.Ellipsis })

      if (this.showSteps && (this.item.steps ?? []).length > 0) {
        IntentTimeline({ steps: this.item.steps ?? [], compact: true })
      }

      Row({ space: 9 }) {
        Text(`独立支持 ${this.item.support_count}`)
          .fontSize(10)
          .fontColor(Theme.muted)
        Text(`·`)
          .fontSize(10)
          .fontColor(Theme.faint)
        Text(`核验 ${(this.item.verification?.checked_units ?? 0)}/${(this.item.verification?.total_units ?? 0)}`)
          .fontSize(10)
          .fontColor(Theme.muted)
        Blank()
        Text('查看证据')
          .fontSize(11)
          .fontColor(Theme.primary)
          .onClick(() => this.onOpen(this.item))
      }
      .width('100%')

      if ((this.item.evidence_preview ?? []).length > 0) {
        Row({ space: 7 }) {
          ForEach((this.item.evidence_preview ?? []).slice(0, 3), (ev: EvidenceInfo) => {
            EvidenceThumb({ path: ev.thumb_url ?? '', tag: ev.event_id ?? '' })
          }, (ev: EvidenceInfo) => `${ev.event_id ?? ''}-${ev.frame_id ?? ''}`)
          Blank()
        }
        .width('100%')
      }

      Row({ space: 5 }) {
        Text(formatDateTime(this.item.generated_at))
          .fontSize(9)
          .fontColor(Theme.faint)
        Text('·')
          .fontSize(9)
          .fontColor(Theme.faint)
        Text(this.item.scope?.label ?? '全部已有记录')
          .fontSize(9)
          .fontColor(Theme.faint)
          .maxLines(1)
        Blank()
        if (this.item.user_state === 'confirmed') {
          Text('用户已确认')
            .fontSize(9)
            .fontColor(Theme.green)
        }
      }
      .width('100%')
    }
    .width('100%')
    .padding(14)
    .backgroundColor(Theme.surface)
    .borderRadius(Theme.radius)
    .border({
      width: 1,
      color: this.item.maturity === 'supported' ? Theme.line : Theme.amberSoft
    })
    .shadow({ radius: 16, color: '#0D0F1F3D', offsetX: 0, offsetY: 5 })
    .onClick(() => this.onOpen(this.item))
  }
}

@Component
export struct ItemRow {
  @Prop item: ProfileItem = EMPTY_ITEM;
  @Prop index: number = 0;
  onOpen: (item: ProfileItem) => void = () => {};

  build() {
    Row({ space: 10 }) {
      Text(`${this.index + 1}`)
        .fontSize(10)
        .fontColor(Theme.primary)
        .width(18)
      Column({ space: 3 }) {
        Text(this.item.canonical_name)
          .fontSize(13)
          .fontColor(Theme.ink)
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
        Text(`${typeMeta(this.item.assertion_type).label} · 支持 ${this.item.support_count} · 证据 ${(this.item.evidence_preview ?? []).length}`)
          .fontSize(9)
          .fontColor(Theme.muted)
      }
      .layoutWeight(1)
      .alignItems(HorizontalAlign.Start)
      Text('→')
        .fontSize(18)
        .fontColor(Theme.faint)
    }
    .width('100%')
    .padding({ top: 9, bottom: 9, left: 10, right: 10 })
    .borderRadius(10)
    .backgroundColor(Theme.surfaceSoft)
    .onClick(() => this.onOpen(this.item))
  }
}
