"""按固定时间清单聚合截图。预测过程只读取图片、单图描述及可选 OCR。"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from src.utils import atomic_write_text, sha256_file
from tools.event_model import EventModel


def dump(data):
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows)


@dataclass
class Frame:
    seq: int
    time: datetime
    image: Path
    ocr: Path
    description: str
    digest: str
    source: str

    def observation(self):
        return {"帧号":self.seq,"观测时间":self.time.isoformat(),"单帧描述":self.description}


def under(root, rel):
    path=(root/rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"片段文件路径越界：{rel}")
    return path


def load_frames(settings, clip, limit):
    frames=[]
    lines=(clip/"frames.jsonl").read_text(encoding="utf-8").splitlines()
    for seq,line in enumerate(lines[:limit or None],1):
        row=json.loads(line)
        stamp=datetime.fromisoformat(row["captured_at"])
        if row["seq"]!=seq or (frames and stamp<frames[-1].time):
            raise ValueError(f"时间清单顺序错误：{clip.name} #{seq}")
        image=under(clip,row["image"])
        digest=sha256_file(image)
        if digest!=row["sha256"]:
            raise ValueError(f"截图指纹已改变：{image}")
        source=row["source_rel"]
        rel=Path(source).with_suffix(".md")
        description=under(settings.path("paths.vlm_result"),rel).read_text(encoding="utf-8").split("<!--")[0].strip()
        if not description:
            raise ValueError(f"缺少单帧描述：{source}")
        frames.append(Frame(seq,stamp,image,under(settings.path("paths.ocr_result"),rel),
                            description,digest,source))
    if not frames:
        raise ValueError(f"片段没有截图：{clip}")
    return frames


def fingerprint(settings, model, frames):
    digest=hashlib.sha256()
    for f in frames:
        ocr_hash=sha256_file(f.ocr) if f.ocr.is_file() else ""
        digest.update(dump([f.observation(),f.source,f.digest,ocr_hash]).encode())
    for item in (model.prompt,settings.section("vlm"),settings.section("events"),
                 sha256_file(Path(__file__)),sha256_file(Path(__file__).with_name("event_model.py")),
                 sha256_file(Path(__file__).with_name("event_evidence.py"))):
        digest.update(dump(item).encode())
    return digest.hexdigest()


def save_event(folder,event,frames,end):
    dest=folder/"events"/event["id"]
    images=dest/"images"
    images.mkdir(parents=True,exist_ok=True)
    rows=[]
    for frame in frames[event["start_seq"]-1:end]:
        image=images/(f'{frame.seq:06d}'+frame.image.suffix)
        if not image.exists():
            try:
                os.link(frame.image,image)
            except OSError:
                temp=image.with_name(image.name+".part")
                shutil.copyfile(frame.image,temp)
                os.replace(temp,image)
        rows.append({"seq":frame.seq,"captured_at":frame.time.isoformat(),"image":"images/"+image.name,
                     "source_rel":frame.source,"sha256":frame.digest})
    atomic_write_text(dest/"frames.jsonl",jsonl(rows))
    atomic_write_text(dest/"event.json",dump({**event,"end_seq":end,"frame_count":len(rows),
                      "first_seen":rows[0]["captured_at"],"last_seen":rows[-1]["captured_at"]}))


def close_event(model, folder, event, frames, end, decisions):
    path = folder/"events"/event["id"]/"summary_check.json"
    review = {"calls":0,"elapsed_s":0.0}
    if hasattr(model, "finalize"):
        if path.is_file():
            review = json.loads(path.read_text(encoding="utf-8"))
        else:
            start = event["start_seq"]-1
            review = model.finalize(frames[start:end], decisions[start:end], event)
            atomic_write_text(path,dump(review))
        event["summary"] = review["summary"]
    save_event(folder,event,frames,end)
    return review


def collect_pairs(frames, decisions, events):
    starts={e["start_seq"]:e for e in events}
    resolved={}
    pending=None
    for seq,result in enumerate(decisions[1:],2):
        if result["action"]=="defer":
            if pending is None: pending=seq
        elif pending is not None:
            for index in range(pending,seq+1):
                resolved[index]=(seq,result["basis"])
            pending=None
    pairs=[]
    for seq,result in enumerate(decisions[1:],2):
        later,basis=resolved.get(seq,(seq,result["basis"]))
        final_basis=basis
        if later!=seq:
            final_basis=f"第 {later} 帧回看待定区间。"+basis
        if pending is not None and seq>=pending:
            final_basis="片尾仍待定，暂归当前事件。"+result["basis"]
        pairs.append({"from_seq":seq-1,"to_seq":seq,"decision":"new" if seq in starts else "same",
                      "new_fact":result.get("new_fact","无"),"observed_action":result["action"],"basis":final_basis,"observed_basis":result["basis"],
                      "resolved_at":None if pending is not None and seq>=pending else later,
                      "gap_seconds":(frames[seq-1].time-frames[seq-2].time).total_seconds(),
                      "calls":result["calls"],"elapsed_s":result["elapsed_s"],"ocr_used":result["ocr_used"]})
    return pairs


def run_clip(settings, model, clip, out, resume, limit):
    frames=load_frames(settings,clip,limit)
    signature=fingerprint(settings,model,frames)
    folder=out/(clip.name+(f"__first{limit}" if limit else ""))
    if folder.exists() and not resume:
        backup=out/"backups"/(folder.name+"_"+uuid4().hex)
        backup.parent.mkdir(exist_ok=True)
        folder.rename(backup)
    steps=folder/"steps"
    steps.mkdir(parents=True,exist_ok=True)
    meta=folder/"input.json"
    if meta.exists():
        prior = json.loads(meta.read_text())
        accepted = {prior["fingerprint"], *prior.get("compatible_fingerprints", [])}
        if signature not in accepted:
            raise ValueError(f"{clip.name} 输入或配置已改变。使用 --force 备份后重跑。")
    if not meta.exists():
        atomic_write_text(meta,dump({"clip_id":clip.name,"fingerprint":signature,"frames":len(frames),
                                    "model":model.service.model}))
    events=[]; decisions=[]; closed=[]; pending=None
    for index,frame in enumerate(frames):
        seq=frame.seq
        step=steps/f"{seq:06d}.json"
        if step.exists():
            result=json.loads(step.read_text(encoding="utf-8"))
        else:
            if index==0:
                result=model.seed(frame)
            elif pending is None and frame.digest==frames[index-1].digest:
                result={"action":"same","summary":"","basis":"相邻图像 SHA-256 完全一致。",
                        "new_fact":"无","start_seq":0,"continues_from":"","calls":0,"elapsed_s":0.0,"ocr_used":False}
            else:
                result=model.decide(frames[index-1],frame,events,pending)
            atomic_write_text(step,dump(result))
            print(f"{clip.name} {seq}/{len(frames)} {result.get('action','seed')} {result['elapsed_s']:.2f}s",flush=True)
        decisions.append(result)
        action=result.get("action","seed")
        if action=="defer":
            if pending is None: pending=seq
            continue
        if action in ("new","seed"):
            start=result.get("start_seq",1)
            if events:
                closed.append(close_event(model,folder,events[-1],frames,start-1,decisions))
            event={"id":f"e{len(events)+1}","start_seq":start,"summary":result["summary"]}
            if result.get("subject"):
                event["subject"] = result["subject"]
            if result.get("continues_from"):
                event["continues_from"]=result["continues_from"]
            events.append(event)
        elif action=="same" and result["summary"].strip():
            events[-1]["summary"]=result["summary"].strip()
        pending=None
    if pending is not None:
        events[-1]["pending_tail_from"]=pending
    closed.append(close_event(model,folder,events[-1],frames,len(frames),decisions))
    atomic_write_text(folder/"pair_decisions.jsonl",jsonl(collect_pairs(frames,decisions,events)))
    report={"clip_id":clip.name,"model":model.service.model,"fingerprint":signature,"frame_count":len(frames),
            "model_calls":sum(d["calls"] for d in decisions+closed),"step_elapsed_s":sum(d["elapsed_s"] for d in decisions+closed),
            "events":events}
    atomic_write_text(folder/"prediction.json",dump(report))
    return report


def run_event_stage(settings, clip_names=None, *, resume=True, limit=0):
    if limit<0:
        raise ValueError("limit 必须为非负整数")
    root=settings.path("events.clips","data/event_annotations/clips")
    out=settings.path("events.output","data/event_results")
    out.mkdir(parents=True,exist_ok=True)
    clips=[under(root,n) for n in dict.fromkeys(clip_names)] if clip_names else sorted(p for p in root.iterdir() if p.is_dir())
    if not clips or any(p.parent.resolve()!=root.resolve() or not (p/"frames.jsonl").is_file() for p in clips):
        raise ValueError("需要包含 frames.jsonl 的片段目录")
    model=EventModel(settings)
    with closing(sqlite3.connect(out/".run-lock.sqlite",timeout=1)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        for clip in clips:
            started=time.perf_counter()
            report=run_clip(settings,model,clip,out,resume,limit)
            print(f"{clip.name} {report['frame_count']} 帧 / {len(report['events'])} 事件 / 本次耗时 {time.perf_counter()-started:.2f}s",flush=True)
