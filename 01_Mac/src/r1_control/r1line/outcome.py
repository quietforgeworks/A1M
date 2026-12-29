"""Evidence-only summaries. Never load controller settings from run logs."""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import json
import math


def decision(fit,scores,*,rollback=False):
    """Keep each candidate score even if no candidate qualified for a retest."""
    for phase,field in (("baseline","scoreBaseline"),("gravity","scoreGravity"),("follow","scoreFollow"),
                        ("response","scoreResponse")):
        value=scores.get(phase)
        if type(value) in (float,int) and math.isfinite(value):
            fit[field]=value
    if rollback:
        reason="完整验收未通过，已回退原参数"
    elif fit.get("accepted"):
        reason=""
    elif fit.get("verifiedAfter") is not None or "check_new" in scores:
        reason="独立复验未改善，保留原参数"
    elif any(k in scores for k in ("gravity","follow","response","contour","gravity_contour")):
        reason="初筛未通过，未进入独立复验，保留原参数"
    else:
        reason="没有可采用的候选，保留原参数"
    fit["rejection"]=reason
    drives=fit.get("drives") or []
    if drives:
        measured=sum(bool(x.get("modelled")) for x in drives)
        used=sum(bool(x.get("trial")) for x in drives)
        if rollback or not fit.get("accepted") or fit.get("selected")!="response":
            for x in drives:x["adopted"]=False
        adopted=sum(bool(x.get("adopted")) for x in drives)
        if not used:
            fit['responseNote']=f"已拟合 {measured} 轴。本次未施加七轴响应补偿。"
        else:
            fit['responseNote']=f"拟合 {measured} 轴，实测对照 {used} 轴，采用 {adopted} 轴。"
        base=fit.get('scoreBaseline')
        if base and 'scoreResponse' in fit:
            change=100.*(fit['scoreResponse']/base-1.)
            fit['responseNote']+=f"响应评分变化 {change:+.1f}%（越低越好）。"
    return reason


def explain(state,report=None):
    """Enrich a display copy, leaving old evidence and the selected profile intact."""
    data=deepcopy(state)
    if data.get("state")!="completed":return data
    fit=data.get("fit")
    if isinstance(fit,dict) and report:
        # Pre-response history has measured friction curves but no evidence
        # of the new feed-forward being sent. Never infer actuation from fit.
        if not fit.get("drives"):
            rows=[]
            for r in (report.get("gravity") or {}).get('directional_friction',[]):
                curve=r.get('curve')
                row=dict(axis=r.get('axis'),modelled=bool(r.get('accepted')),trial=False,adopted=False)
                if (isinstance(curve,list) and len(curve)==2 and
                        all(isinstance(part,list) and len(part)>=3 for part in curve)):
                    row.update(staticPos=curve[0][0],staticNeg=curve[1][0],
                               coulombPos=curve[0][1],coulombNeg=curve[1][1],
                               viscousPos=curve[0][2],viscousNeg=curve[1][2])
                rows.append(row)
            if rows:fit["drives"]=rows
        scores=report.get("scores",{})
        if isinstance(scores,dict):
            rejection=decision(fit,scores,rollback=bool(report.get("qualification_rollback")))
            if rejection:
                prior=data.get("message","")
                if prior.startswith("复验未改善，保留原参数"):
                    data["message"]=prior.replace("复验未改善，保留原参数",rejection,1)
    return data


def last_hardware(directory=None):
    """Read the last completed XYZ hardware run even while the UI is offline."""
    base=Path(directory) if directory is not None else Path.home()/"Library/Application Support/R1-7A/R1Line"
    folder=base/"encoder"/"history"
    candidates=(p for name in ("legacy","robotune_rev488") for p in (folder/name).glob("*.json"))
    for path in sorted(candidates,key=lambda p:p.name,reverse=True):
        try:
            item=json.loads(path.read_text(encoding="utf-8"))
            result=item["result"]
            if (item["schema"]!=1 or item["source"] not in ("encoder","external")
                    or result["backend"]!=path.parent.name or result["source"]!=item["source"]
                    or result["state"]!="completed" or result["action"] not in ("verify","calibrateVerify")
                    or item.get("ticks",0)<=0 or result.get("completed",0)<=0):
                continue
            datetime.fromisoformat(item["ended"])
            scores={r["phase"]:r["score"] for r in item.get("events",[]) if r.get("kind")=="score"}
            gravity=next((r.get('fit',{}) for r in item.get('events',[]) if r.get('kind')=='fit'),{})
            summary=explain(result,dict(scores=scores,gravity=gravity,
                            qualification_rollback="已恢复原参数" in result.get("message","")))
            summary.update(ended=item["ended"],retained=True,history=False)
            summary.pop("previous",None)
            json.dumps(summary,allow_nan=False)
            return summary
        except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError):
            continue
    return None
