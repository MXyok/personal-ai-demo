# 单张截图语义理解

你在为一个个人情景记忆系统理解一张手机截图。采集时间：{{CAPTURED_AT}}。

已知 OCR 文本（可能不完整）：

{{OCR_TEXT}}

## 要求

只描述截图中**可观察**的内容，区分事实与推断：

1. 这是什么应用/页面；
2. 用户可能正在做什么活动；
3. 出现了哪些人物、组织、产品、地点、群聊等实体；
4. 主题标签；
5. 一句不超过 300 token 的中文摘要；
6. 可见文字（可截取 OCR 中的关键行）；
7. 置信度（0–1）。

不得编造截图中不存在的用户行为或实体；锁屏/主屏幕没有实质内容时说明即可。

## 输出格式（只输出 JSON）

```json
{
  "app": {"name": "WeChat", "page": "Moments"},
  "activity": {"type": "browsing", "description": "浏览朋友圈动态"},
  "entities": [{"name": "张三", "type": "person"}, {"name": "ABC Robotics", "type": "organization"}],
  "topics": ["社交", "机器人"],
  "content_summary": "用户正在浏览张三发布的关于 ABC Robotics 产品的朋友圈动态。",
  "visible_text": "OCR 中的关键文字",
  "visual_description": "朋友圈动态页面",
  "confidence": 0.9
}
```
