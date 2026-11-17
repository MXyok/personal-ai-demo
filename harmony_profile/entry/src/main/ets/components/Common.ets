import { Theme } from '../theme/Theme';

@Component
export struct TechBackground {
  private lines: number[] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

  build() {
    Stack({ alignContent: Alignment.TopStart }) {
      Column()
        .width('100%')
        .height('100%')
        .linearGradient({
          angle: 145,
          colors: [['#F9FCFF', 0.0], ['#EDF5FF', 0.52], ['#F7FAFF', 1.0]]
        })

      Circle()
        .width(300)
        .height(300)
        .fill('#D9E9FF')
        .opacity(0.45)
        .offset({ x: 260, y: -120 })

      Circle()
        .width(240)
        .height(240)
        .fill('#DDF8FF')
        .opacity(0.4)
        .offset({ x: -100, y: 520 })

      Column({ space: 36 }) {
        ForEach(this.lines, (item: number) => {
          Divider()
            .strokeWidth(1)
            .color('#E8F1FC')
            .opacity(0.6)
        })
      }
      .width('100%')
      .height('100%')
      .padding({ top: 80, bottom: 24 })
      .opacity(0.7)
    }
    .width('100%')
    .height('100%')
  }
}

@Component
export struct SectionHeader {
  @Prop title: string = '';
  @Prop subtitle: string = '';
  @Prop actionText: string = '';
  onAction: () => void = () => {};

  build() {
    Row() {
      Column({ space: 2 }) {
        Text(this.title)
          .fontSize(18)
          .fontWeight(FontWeight.Bold)
          .fontColor(Theme.ink)
        if (this.subtitle) {
          Text(this.subtitle)
            .fontSize(9)
            .letterSpacing(1.4)
            .fontColor(Theme.faint)
        }
      }
      .alignItems(HorizontalAlign.Start)
      .layoutWeight(1)

      if (this.actionText) {
        Text(this.actionText)
          .fontSize(12)
          .fontColor(Theme.primary)
          .padding({ left: 10, right: 10, top: 5, bottom: 5 })
          .backgroundColor(Theme.blueSoft)
          .borderRadius(999)
          .onClick(() => this.onAction())
      }
    }
    .width('100%')
    .padding({ left: Theme.pagePadding, right: Theme.pagePadding, top: 14, bottom: 8 })
  }
}

@Component
export struct MetaBadge {
  @Prop label: string = '';
  @Prop color: string = Theme.primary;
  @Prop soft: string = Theme.blueSoft;

  build() {
    Text(this.label)
      .fontSize(10)
      .fontWeight(FontWeight.Medium)
      .fontColor(this.color)
      .backgroundColor(this.soft)
      .borderRadius(999)
      .padding({ left: 8, right: 8, top: 3, bottom: 3 })
  }
}

@Component
export struct KpiCard {
  @Prop label: string = '';
  @Prop value: string = '0';
  @Prop hint: string = '';
  @Prop accent: string = Theme.primary;
  @Prop soft: string = Theme.blueSoft;
  @Prop icon: string = '·';

  build() {
    Column({ space: 8 }) {
      Row() {
        Stack() {
          Text(this.icon)
            .fontSize(13)
            .fontColor(this.accent)
        }
        .width(26)
        .height(26)
        .borderRadius(9)
        .backgroundColor(this.soft)
        .alignContent(Alignment.Center)

        Blank()

        Circle()
          .width(5)
          .height(5)
          .fill(this.accent)
          .opacity(0.8)
      }
      .width('100%')

      Text(this.value)
        .fontSize(26)
        .fontWeight(FontWeight.Bold)
        .fontColor(Theme.ink)
        .maxLines(1)

      Text(this.label)
        .fontSize(12)
        .fontColor(Theme.inkSoft)
        .maxLines(1)

      if (this.hint) {
        Text(this.hint)
          .fontSize(9)
          .fontColor(Theme.faint)
          .maxLines(1)
      }
    }
    .alignItems(HorizontalAlign.Start)
    .padding(13)
    .backgroundColor(Theme.surface)
    .borderRadius(Theme.radiusSmall)
    .border({ width: 1, color: Theme.line })
    .shadow({ radius: 16, color: '#100F1F3D', offsetX: 0, offsetY: 6 })
  }
}

@Component
export struct TypeBar {
  @Prop label: string = '';
  @Prop value: number = 0;
  @Prop max: number = 1;
  @Prop color: string = Theme.primary;
  @Prop soft: string = Theme.blueSoft;

  build() {
    Row({ space: 10 }) {
      Text(this.label)
        .fontSize(12)
        .fontColor(Theme.inkSoft)
        .width(68)
        .maxLines(1)

      Stack({ alignContent: Alignment.Start }) {
        Row()
          .width('100%')
          .height(8)
          .borderRadius(999)
          .backgroundColor(this.soft)

        Row()
          .width(`${Math.max(4, Math.round((this.value / Math.max(1, this.max)) * 100))}%`)
          .height(8)
          .borderRadius(999)
          .linearGradient({
            angle: 90,
            colors: [[this.color, 0.0], ['#7DD3FC', 1.0]]
          })
      }
      .layoutWeight(1)
      .height(8)

      Text(`${this.value}`)
        .fontSize(11)
        .fontWeight(FontWeight.Medium)
        .fontColor(Theme.ink)
        .width(26)
        .textAlign(TextAlign.End)
    }
    .width('100%')
    .padding({ top: 4, bottom: 4 })
  }
}

@Component
export struct EmptyView {
  @Prop title: string = '暂无数据';
  @Prop body: string = '当前范围没有可展示的画像结论。';
  @Prop actionText: string = '';
  onAction: () => void = () => {};

  build() {
    Column({ space: 10 }) {
      Stack() {
        Text('∅')
          .fontSize(28)
          .fontColor(Theme.primary)
      }
      .width(58)
      .height(58)
      .borderRadius(18)
      .backgroundColor(Theme.blueSoft)

      Text(this.title)
        .fontSize(16)
        .fontWeight(FontWeight.Bold)
        .fontColor(Theme.ink)

      Text(this.body)
        .fontSize(12)
        .fontColor(Theme.muted)
        .textAlign(TextAlign.Center)
        .maxLines(4)
        .lineHeight(19)

      if (this.actionText) {
        Text(this.actionText)
          .fontSize(12)
          .fontColor(Theme.primary)
          .padding({ left: 14, right: 14, top: 7, bottom: 7 })
          .backgroundColor(Theme.blueSoft)
          .borderRadius(999)
          .onClick(() => this.onAction())
      }
    }
    .width('100%')
    .padding({ left: 24, right: 24, top: 34, bottom: 34 })
    .backgroundColor(Theme.surface)
    .borderRadius(Theme.radius)
    .border({ width: 1, color: Theme.line })
  }
}

@Component
export struct LoadingView {
  @Prop label: string = '正在读取画像数据…';

  build() {
    Column({ space: 12 }) {
      LoadingProgress()
        .width(34)
        .height(34)
        .color(Theme.primary)
      Text(this.label)
        .fontSize(12)
        .fontColor(Theme.muted)
    }
    .width('100%')
    .padding({ top: 70, bottom: 70 })
  }
}

@Component
export struct ErrorView {
  @Prop message: string = '';
  @Prop apiLabel: string = '';
  onRetry: () => void = () => {};

  build() {
    Column({ space: 10 }) {
      Text('连接失败')
        .fontSize(16)
        .fontWeight(FontWeight.Bold)
        .fontColor(Theme.rose)
      Text(this.message)
        .fontSize(12)
        .fontColor(Theme.muted)
        .textAlign(TextAlign.Center)
        .maxLines(4)
      if (this.apiLabel) {
        Text(`API · ${this.apiLabel}`)
          .fontSize(10)
          .fontColor(Theme.faint)
      }
      Text('重新加载')
        .fontSize(12)
        .fontColor(Theme.primary)
        .padding({ left: 16, right: 16, top: 8, bottom: 8 })
        .backgroundColor(Theme.blueSoft)
        .borderRadius(999)
        .onClick(() => this.onRetry())
    }
    .width('100%')
    .padding({ left: 22, right: 22, top: 30, bottom: 30 })
    .backgroundColor(Theme.surface)
    .borderRadius(Theme.radius)
    .border({ width: 1, color: Theme.roseSoft })
  }
}

@Component
export struct InfoRow {
  @Prop label: string = '';
  @Prop value: string = '';
  @Prop valueColor: string = Theme.ink;

  build() {
    Row() {
      Text(this.label)
        .fontSize(11)
        .fontColor(Theme.muted)
        .width(88)
      Text(this.value)
        .fontSize(11)
        .fontColor(this.valueColor)
        .layoutWeight(1)
        .maxLines(2)
    }
    .width('100%')
    .padding({ top: 5, bottom: 5 })
  }
}
