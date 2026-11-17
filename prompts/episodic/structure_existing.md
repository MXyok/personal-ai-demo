# 存量描述结构化

系统已有一份由视觉模型生成的截图描述，现在需要把它整理成结构化记录，供检索与事件重建使用。

采集时间：{{CAPTURED_AT}}

## 已有描述

{{DESCRIPTION}}

## OCR 文本（可能不完整）

{{OCR_TEXT}}

## 要求

- 只根据上面两段文本抽取，不得补充未出现的信息。
- 应用名用英文规范名（WeChat、Douyin、Xiaohongshu、Taobao、Browser 等），不确定时留空。
- 活动类型从 browsing、messaging、searching、reading、watching、paying、shopping、editing、navigating、capturing、configuring、working、using 中选择。
- 实体只保留文本中出现的人物、组织、产品、平台、群聊、地点；`type` 用 person/organization/product/platform/group/place/entity。
- `content_summary` 保留描述中的核心信息，不超过 300 字。
- 只输出 JSON，格式如下。

```json
{
  "app": {"name": "WeChat", "page": "Moments"},
  "activity": {"type": "browsing", "description": "浏览朋友圈动态"},
  "entities": [{"name": "EmboMiX", "type": "product"}],
  "topics": ["社交", "机器人"],
  "content_summary": "用户浏览了关于 EmboMiX 平台发布的朋友圈动态。",
  "visible_text": "关键 OCR 文字",
  "visual_description": "",
  "confidence": 0.7
}
```
