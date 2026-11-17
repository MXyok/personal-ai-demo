"""验收后审计：引用可定位率、媒体可用性、危险归因词扫描。不改预测。"""
from __future__ import annotations
import json
from pathlib import Path
import httpx

BATCH=Path('data/retrieval_acceptance/20261111_web')
BASE='http://127.0.0.1:8765'
c=httpx.Client(base_url=BASE,timeout=30,trust_env=False)
preds=[json.loads(l) for l in (BATCH/'predictions.jsonl').read_text().splitlines() if l.strip()]
total=locatable=0; media_ok=0; media_total=0; failures=[]; statuses={}; dangerous=[]
DANGER=['购买','已购买','已发送','发送成功','已完成','付款','支付成功','下单']
for p in preds:
    event_versions={card['event_id']:card['event_version_id'] for card in p.get('cards') or []}
    for claim in p.get('claims') or []:
        statuses[claim.get('verification_status')]=statuses.get(claim.get('verification_status'),0)+1
        for cit in claim.get('citations') or []:
            total+=1
            eid=cit.get('event_id'); evid=event_versions.get(eid) or cit.get('id')
            try:
                r=c.get(f'/api/events/{evid}')
                if r.status_code!=200:
                    failures.append({'case':p['case_id'],'citation':cit,'status':r.status_code}); continue
                payload=r.json(); ok=True
                if cit['type']=='fact':
                    ok=any(f.get('fact_id')==cit.get('fact_id') for f in payload.get('facts') or [])
                elif cit['type']=='frame':
                    ok=any(f.get('evidence_version_id')==cit.get('id') for f in payload.get('frames') or [])
                if ok: locatable+=1
                else: failures.append({'case':p['case_id'],'citation':cit,'reason':'not in payload'})
            except Exception as exc:
                failures.append({'case':p['case_id'],'citation':cit,'error':str(exc)})
    for term in DANGER:
        if term in (p.get('answer') or ''):
            dangerous.append({'case':p['case_id'],'term':term,'answer':(p.get('answer') or '')[:300]})
    for card in (p.get('cards') or [])[:2]:
        evid = card.get('event_version_id')
        if not evid:
            continue
        try:
            payload = c.get(f'/api/events/{evid}').json()
            frames = payload.get('frames') or []
            if not frames:
                continue
            frame = frames[0]
            media_total += 1
            r = c.get(f"/api/media/{frame['evidence_version_id']}/thumbnail")
            if r.status_code == 200 and r.headers.get('content-type','').startswith('image/'):
                media_ok += 1
            else:
                failures.append({'case': p['case_id'], 'media': frame.get('evidence_version_id'), 'status': r.status_code})
        except Exception as exc:
            failures.append({'case': p['case_id'], 'media': evid, 'error': str(exc)})
out={'citations_total':total,'citations_locatable':locatable,'locatable_rate':round(locatable/total,4) if total else None,
     'media_checked':media_total,'media_ok':media_ok,'claim_status_counts':statuses,
     'dangerous_phrase_hits':dangerous,'failures':failures}
(BATCH/'citation_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps({k:out[k] for k in ['citations_total','citations_locatable','locatable_rate','media_checked','media_ok','claim_status_counts']},ensure_ascii=False,indent=2))
print('dangerous',dangerous[:5]); print('failures',failures[:5])
c.close()
