"""对已生成的事件预测进行独立事后评分；此模块不参与推理。"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from datetime import datetime
from html import escape
import json
from pathlib import Path
import statistics

from src.config import Settings
from src.utils import atomic_write_text


def match_boundaries(gold, predicted, times, frames=1, seconds=2):
    """有序的一对一匹配。优先最大命中数，其次优先精确命中。"""
    n,m=len(gold),len(predicted)
    scores=[[(0,0)]*(m+1) for _ in range(n+1)]
    moves=[[None]*m for _ in range(n)]
    for i in reversed(range(n)):
        for j in reversed(range(m)):
            a,b=gold[i],predicted[j]
            choices=[(scores[i+1][j],"g"),(scores[i][j+1],"p")]
            if abs(a-b)<=frames and abs((times[a]-times[b]).total_seconds())<=seconds:
                hits,exact=scores[i+1][j+1]
                choices.append(((hits+1,exact+int(a==b)),"match"))
            scores[i][j],moves[i][j]=max(choices,key=lambda x:x[0])
    matches=[]
    i=j=0
    while i<n and j<m:
        move=moves[i][j]
        if move=="match": matches.append([gold[i],predicted[j]])
        if move!="p": i+=1
        if move!="g": j+=1
    return {"matches":matches, "missed":sorted(set(gold)-{g for g,_ in matches}),
            "extra":sorted(set(predicted)-{p for _,p in matches})}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def score_clip(clip, run):
    labels=json.loads((clip/"labels.json").read_text(encoding="utf-8"))
    if labels.get("review",{}).get("boundaries")!="approved" and labels.get("status")!="reviewed":
        raise ValueError(f"{clip.name} 没有已确认的边界")
    pred=json.loads((run/"prediction.json").read_text(encoding="utf-8"))
    rows=read_rows(clip/"frames.jsonl")
    pairs=read_rows(run/"pair_decisions.jsonl")
    if labels["clip_id"]!=pred["clip_id"] or len(rows)!=pred["frame_count"] or len(pairs)!=len(rows)-1:
        raise ValueError(f"{clip.name} 预测与标注输入不一致")
    archived=[]
    for e in pred["events"]:
        archived.extend(read_rows(run/"events"/e["id"]/"frames.jsonl"))
    fields=("seq","source_rel","sha256","captured_at")
    if [[r[k] for k in fields] for r in archived]!=[[r[k] for k in fields] for r in rows]:
        raise ValueError(f"{clip.name} 归档帧未能与标注清单对齐")
    times={r["seq"]:datetime.fromisoformat(r["captured_at"]) for r in rows}
    gold=[e["start_seq"] for e in labels["events"][1:]]
    predicted=[e["start_seq"] for e in pred["events"][1:]]
    if [p["to_seq"] for p in pairs if p["decision"]=="new"]!=predicted:
        raise ValueError("逐对判定与事件区间不一致")
    return {"clip_id":clip.name,"frame_count":len(rows),"gold":gold,"predicted":predicted,
            "exact":match_boundaries(gold,predicted,times,0,0),
            "tolerant":match_boundaries(gold,predicted,times),
            "gold_events":labels["events"],"predicted_events":pred["events"],
            "step_elapsed_s":round(pred["step_elapsed_s"],3),"model_calls":pred["model_calls"]}


def event_list(events):
    return "<ol>"+"".join(f"<li><b>#{e['start_seq']}</b> {escape(e['summary'])}"
                           +(" · 接续 "+escape(e["continues_from"]) if e.get("continues_from") else "")
                           +"</li>" for e in events)+"</ol>"


def report_html(evaluation, clip_root, output, audit):
    h=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>四段事件试跑对照</title>',
       '<style>*{box-sizing:border-box}body{max-width:1080px;margin:30px auto;padding:0 18px;color:#1d302b;background:#f9faf7;font:16px/1.6 system-ui,sans-serif}table{border-collapse:collapse;background:white}td,th{border:1px solid #ced9d4;padding:5px 10px;text-align:left}article{border-top:1px solid #a5b6ac;margin-top:32px}h1,h2{line-height:1.3}summary{cursor:pointer;color:#14624d}figure{margin:6px 10px 12px 0;display:inline-block;vertical-align:top}img{width:195px;max-width:40vw}figure:focus-within img{width:min(600px,85vw);max-width:85vw}.cols{display:grid;grid-template-columns:1fr 1fr;gap:18px}li{margin:6px 0}.review{background:#e7f1ea;padding:10px}code{overflow-wrap:anywhere}@media(max-width:720px){.cols{display:block}}</style><h1>四段截图事件试跑对照</h1>']
    n=evaluation["totals"]
    h.append(f'<p>{n["frames"]} 张截图，{n["pairs"]} 个相邻帧对。首帧只用于初始化。严格命中 {n["exact_hits"]} / {n["gold"]}，漏切 {n["exact_missed"]}，误切 {n["exact_extra"]}。±1 帧且相差不超过 2 秒时命中 {n["tolerant_hits"]}，漏切 {n["tolerant_missed"]}，误切 {n["tolerant_extra"]}。</p>')
    timing=evaluation["timing"]
    h.append(f'<p>步骤累计 {timing["step_total_s"]} 秒，含首帧、图片准备、模型调用和必要的纠错。实际调用模型的帧对中位数 {timing["called_pair_median_s"]} 秒。仅输出最终归属；下方逐对明细另列暂存和回填。</p>')
    baseline = evaluation.get("baseline")
    if baseline:
        old = baseline["totals"]
        h.append("<h2>两次试跑的边界结果</h2><table><tr><th>项目</th><th>首版</th><th>当前版</th></tr>")
        for key,label in [("exact_hits","精确命中"),("exact_missed","漏切"),("exact_extra","误切"),
                          ("tolerant_hits","±1 帧且 ≤2 秒命中")]:
            h.append(f"<tr><td>{label}</td><td>{old[key]}</td><td>{n[key]}</td></tr>")
        h.append("</table>")
    if audit.get("_run"):
        h.append('<p class="review">'+escape(audit["_run"])+'</p>')
    for index,c in enumerate(evaluation["clips"]):
        name=c["clip_id"]; clip=clip_root/name
        rows=read_rows(clip/"frames.jsonl"); pairs=read_rows(output/name/"pair_decisions.jsonl")
        letter=chr((69 if evaluation.get("cohort")=="validation" else 65)+index)
        h.append(f'<article><h2>{letter} · {escape(name)}</h2><p>人工切点 {c["gold"]}　模型切点 {c["predicted"]}　步骤耗时 {c["step_elapsed_s"]:.1f} 秒</p>')
        h.append('<div class="cols"><div><b>人工划分与初标摘要</b>'+event_list(c["gold_events"])+'</div><div><b>模型划分与摘要</b>'+event_list(c["predicted_events"])+'</div></div>')
        if name in audit:
            h.append('<p class="review">'+escape(audit[name])+'</p>')
        evidence_seqs = audit.get("_evidence",{}).get(name,[])
        if evidence_seqs:
            h.append("<details><summary>查看摘要核查所用截图</summary>")
            for seq in evidence_seqs:
                row=rows[seq-1]
                data=base64.b64encode((clip/row["image"]).read_bytes()).decode("ascii")
                h.append(f'<figure><figcaption>#{seq}　{row["captured_at"][11:19]}</figcaption><img tabindex="0" loading="lazy" alt="摘要核查第 {seq} 帧" src="data:image/jpeg;base64,{data}"></figure>')
            h.append("</details>")
        current_errors = set(c["exact"]["missed"] + c["exact"]["extra"])
        old_errors = set()
        if baseline:
            old_clip = next(o for o in baseline["clips"] if o["clip_id"]==name)
            old_errors = set(old_clip["exact"]["missed"]+old_clip["exact"]["extra"])
            h.append(f'<p>首版切点 {old_clip["predicted"]}。对照下列帧对可复盘两次预测的差异。</p>')
        for seq in sorted(current_errors | old_errors):
            p=pairs[seq-2]
            t=next((f'，容差对应人工 #{g} / 模型 #{b}' for g,b in c["tolerant"]["matches"] if (seq in (g,b) and g!=b)),"")
            what="漏切" if seq in c["exact"]["missed"] else "误切"
            if seq not in current_errors:
                what="已纠正的漏切" if seq in c["gold"] else "已纠正的误切"
            h.append(f'<h3>{what} · #{seq-1} → #{seq}{t}</h3><p>{escape(p["basis"])}</p>')
            for row in rows[seq-2:seq]:
                data=base64.b64encode((clip/row["image"]).read_bytes()).decode("ascii")
                h.append(f'<figure><figcaption>#{row["seq"]}　{row["captured_at"][11:19]}</figcaption><img tabindex="0" loading="lazy" alt="第 {row["seq"]} 帧" src="data:image/jpeg;base64,{data}"></figure>')
        h.append('<details><summary>查看全部帧对的判定、依据和耗时</summary><table><tr><th>帧对</th><th>观测动作 → 归属</th><th>依据</th><th>秒</th></tr>')
        for p in pairs:
            h.append(f'<tr><td>{p["from_seq"]}→{p["to_seq"]}</td><td>{escape(p["observed_action"])} → {escape(p["decision"])}</td><td>{escape(p["basis"])}</td><td>{p["elapsed_s"]:.2f}</td></tr>')
        h.append('</table></details></article>')
    html=''.join(h)+'</html>'
    if evaluation.get('cohort')=='validation':
        html=html.replace('四段事件试跑对照','独立验证四段对照').replace('四段截图事件试跑对照','独立验证截图事件对照')
    return html


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--event-set",choices=["development","validation"],default="development")
    parser.add_argument("--clip",action="append")
    parser.add_argument("--baseline",type=Path,help="可选：同一批片段的基线 evaluation.json")
    parser.add_argument("--summary-audit",type=Path,help="可选：按片段 ID 保存的人工摘要复核 JSON")
    args=parser.parse_args()
    settings=Settings.load(args.config)
    settings.select_event_set(args.event_set)
    clips=settings.path("events.clips","data/event_annotations/clips")
    output=settings.path("events.output","data/event_results")
    names=args.clip or [p.name for p in sorted(clips.iterdir()) if (p/"labels.json").is_file()]
    scores=[score_clip(clips/n,output/n) for n in names]
    totals=Counter(); called_times=[]; times=[]
    for score in scores:
        totals.update(frames=score["frame_count"],pairs=score["frame_count"]-1,
                      gold=len(score["gold"]),predicted=len(score["predicted"]),calls=score["model_calls"])
        for mode in ("exact","tolerant"):
            for what,key in (("hits","matches"),("missed","missed"),("extra","extra")):
                totals[mode+"_"+what]+=len(score[mode][key])
        pairs=read_rows(output/score["clip_id"]/"pair_decisions.jsonl")
        called_times.extend(p["elapsed_s"] for p in pairs if p["calls"])
        times.extend(p["elapsed_s"] for p in pairs)
    timing={"step_total_s":round(sum(s["step_elapsed_s"] for s in scores),2),
            "called_pair_median_s":round(statistics.median(called_times),2) if called_times else 0,
            "pair_total_s":round(sum(times),2),"pairs_with_model_call":len(called_times)}
    audit=json.loads(args.summary_audit.read_text(encoding="utf-8")) if args.summary_audit else {}
    result={"cohort":args.event_set,"totals":dict(totals),"timing":timing,"clips":scores,"summary_audit":audit}
    if args.baseline:
        earlier=json.loads(args.baseline.read_text(encoding="utf-8"))
        if {(s["clip_id"],s["frame_count"],tuple(s["gold"])) for s in scores} != {
                (s["clip_id"],s["frame_count"],tuple(s["gold"])) for s in earlier["clips"]}:
            raise ValueError("基线和本轮不是同一组片段与边界")
        result["baseline"] = {"totals":earlier["totals"], "clips":[
            {k:s[k] for k in ("clip_id","predicted","exact")} for s in earlier["clips"]]}
    atomic_write_text(output/"evaluation.json",json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    atomic_write_text(output/"四段试跑对照.html",report_html(result,clips,output,audit))
    print(json.dumps({"totals":dict(totals),"timing":timing},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
