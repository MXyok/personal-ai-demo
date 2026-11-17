import { ProfileItem, StepInfo } from '../model/ProfileModels';
import { Theme } from '../theme/Theme';
import { formatTime, levelMeta, stageMeta, stepTitle } from '../theme/Formatters';
import { MetaBadge } from './Common';

@Component
export struct RingChart {
  @Prop @Watch('onDataChange') supported: number = 0;
  @Prop @Watch('onDataChange') candidates: number = 0;
  @Prop @Watch('onDataChange') review: number = 0;
  @Prop @Watch('onDataChange') negated: number = 0;

  private settings: RenderingContextSettings = new RenderingContextSettings(true);
  private context: CanvasRenderingContext2D = new CanvasRenderingContext2D(this.settings);
  private ready: boolean = false;

  onDataChange(): void {
    if (this.ready) {
      this.draw();
    }
  }

  private draw(): void {
    const size: number = 156;
    const center: number = size / 2;
    const radius: number = 62;
    const lineWidth: number = 12;
    this.context.clearRect(0, 0, size, size);
    this.context.lineWidth = lineWidth;
    this.context.lineCap = 'round';

    const total: number = this.supported + this.candidates + this.review + this.negated;
    if (total <= 0) {
      this.context.beginPath();
      this.context.strokeStyle = '#E8F0FB';
      this.context.arc(center, center, radius, 0, Math.PI * 2);
      this.context.stroke();
      return;
    }

    const segments: number[] = [this.supported, this.candidates, this.review, this.negated];
    const colors: string[] = [Theme.primary, Theme.cyan, Theme.rose, Theme.amber];
    let start: number = -Math.PI / 2;
    for (let i: number = 0; i < segments.length; i++) {
      if (segments[i] <= 0) {
        continue;
      }
      const angle: number = (segments[i] / total) * Math.PI * 2;
      this.context.beginPath();
      this.context.strokeStyle = colors[i];
      this.context.arc(center, center, radius, start + 0.02, start + angle - 0.02);
      this.context.stroke();
      start += angle;
    }
  }

  build() {
    Stack({ alignContent: Alignment.Center }) {
      Canvas(this.context)
        .width(156)
        .height(156)
        .onReady(() => {
          this.ready = true;
          this.draw();
        })

      Column({ space: 0 }) {
        Text(`${this.supported}`)
          .fontSize(30)
          .fontWeight(FontWeight.Bold)
          .fontColor(Theme.ink)
        Text('有效结论')
          .fontSize(10)
          .fontColor(Theme.muted)
        Text('SUPPORTED')
          .fontSize(7)
          .letterSpacing(1.2)
          .fontColor(Theme.faint)
      }
    }
    .width(156)
    .height(156)
  }
}

@Component
export struct SupportRanking {
  @Prop items: ProfileItem[] = [];

  private maxValue(): number {
    let max: number = 1;
    this.items.forEach((item: ProfileItem) => {
      if (item.support_count > max) {
        max = item.support_count;
      }
    });
    return max;
  }

  build() {
    Column({ space: 8 }) {
      ForEach(this.items, (item: ProfileItem, index: number) => {
        Row({ space: 9 }) {
          Text(`${index + 1}`)
            .fontSize(10)
            .fontColor(index < 3 ? Theme.primary : Theme.faint)
            .width(16)
            .fontWeight(FontWeight.Medium)
          Column({ space: 4 }) {
            Row() {
              Text(item.canonical_name)
                .fontSize(12)
                .fontColor(Theme.inkSoft)
                .maxLines(1)
                .textOverflow({ overflow: TextOverflow.Ellipsis })
                .layoutWeight(1)
              Text(`${item.support_count}`)
                .fontSize(10)
                .fontColor(Theme.muted)
            }
            .width('100%')

            Stack({ alignContent: Alignment.Start }) {
              Row()
                .width('100%')
                .height(6)
                .borderRadius(999)
                .backgroundColor(Theme.blueSoft)
              Row()
                .width(`${Math.max(5, Math.round((item.support_count / this.maxValue()) * 100))}%`)
                .height(6)
                .borderRadius(999)
                .linearGradient({
                  angle: 90,
                  colors: [[Theme.primary, 0.0], [Theme.cyan, 1.0]]
                })
            }
            .width('100%')
            .height(6)
          }
          .layoutWeight(1)
          .alignItems(HorizontalAlign.Start)
        }
        .width('100%')
        .padding({ top: 4, bottom: 4 })
      }, (item: ProfileItem) => item.version_id)
    }
    .width('100%')
  }
}

@Component
export struct IntentTimeline {
  @Prop steps: StepInfo[] = [];
  @Prop compact: boolean = false;

  build() {
    Column({ space: 0 }) {
      ForEach(this.steps.slice(0, this.compact ? 4 : 8), (step: StepInfo, index: number) => {
        Row({ space: 10 }) {
          Column() {
            Circle()
              .width(8)
              .height(8)
              .fill(index === 0 ? Theme.primary : Theme.lineStrong)
            if (index < Math.min(this.steps.length, this.compact ? 4 : 8) - 1) {
              Divider()
                .vertical(true)
                .height(28)
                .strokeWidth(1)
                .color(Theme.line)
            }
          }
          .width(10)
          .alignItems(HorizontalAlign.Center)

          Column({ space: 2 }) {
            Row({ space: 6 }) {
              Text(formatTime(step.observed_time))
                .fontSize(9)
                .fontColor(Theme.faint)
              Text(stepTitle(step))
                .fontSize(11)
                .fontColor(Theme.inkSoft)
                .maxLines(2)
                .textOverflow({ overflow: TextOverflow.Ellipsis })
                .layoutWeight(1)
            }
            .width('100%')
            if (step.basis && !this.compact) {
              Text(step.basis)
                .fontSize(9)
                .fontColor(Theme.faint)
                .maxLines(1)
            }
          }
          .layoutWeight(1)
          .alignItems(HorizontalAlign.Start)
        }
        .width('100%')
        .alignItems(VerticalAlign.Top)
      }, (step: StepInfo) => `${step.step_no}-${step.fact_id ?? ''}`)

      if (this.steps.length > (this.compact ? 4 : 8)) {
        Text(`还有 ${this.steps.length - (this.compact ? 4 : 8)} 个步骤`)
          .fontSize(9)
          .fontColor(Theme.primary)
          .margin({ left: 20, top: 4 })
      }
    }
    .width('100%')
  }
}

@Component
export struct StageSummary {
  @Prop steps: StepInfo[] = [];

  private count(stage: string): number {
    let n: number = 0;
    this.steps.forEach((step: StepInfo) => {
      if (step.stage_after === stage) {
        n += 1;
      }
    });
    return n;
  }

  build() {
    Row({ space: 6 }) {
      MetaBadge({ label: `进行中 ${this.count('in_progress')}`, color: Theme.primary, soft: Theme.blueSoft })
      MetaBadge({ label: `已完成 ${this.count('completed')}`, color: Theme.green, soft: Theme.greenSoft })
      MetaBadge({ label: `未知 ${this.count('unknown')}`, color: Theme.muted, soft: Theme.surfaceSoft })
    }
    .width('100%')
    .flexShrink(0)
  }
}

@Component
export struct LevelBar {
  @Prop level: string = 'limited';
  @Prop count: number = 0;

  build() {
    Row({ space: 7 }) {
      Circle()
        .width(6)
        .height(6)
        .fill(levelMeta(this.level).color)
      Text(levelMeta(this.level).label)
        .fontSize(10)
        .fontColor(Theme.muted)
      Text(`${this.count}`)
        .fontSize(10)
        .fontWeight(FontWeight.Medium)
        .fontColor(Theme.inkSoft)
    }
  }
}
