"""No robot imports. Replay-only decision trace, never a source of motion commands."""
from dataclasses import dataclass, replace
from pathlib import Path
from enum import Enum
import json


class Decision(str,Enum):
    STOP="停止并锁存"
    REVIEW="等待人工复核"
    WAIT="等待新观测"
    PLAN="计算候选"
    ALTERNATE="复核其余初值"
    REJECT="边界未通过"
    END="本轮结束"


@dataclass(frozen=True)
class Observation:
    frame:int
    epoch:int=1
    target:str="hole-a"
    paired:bool=True
    fresh:bool=True
    free:bool=True
    held:bool=True
    stable:bool=True
    stopped:bool=True
    contact:bool=False
    entered:bool=False
    load:bool=False
    released:bool=False
    cancelled:bool=False
    fault:bool=False


class Replay:
    """A callback can ask for calculations; it can never request motor output."""
    def __init__(self):
        self.seen=-1
        self.identity=None
        self.pending=None
        self.changed=False
        self.latched=None

    def step(self,o):
        if o.cancelled or o.fault:
            self.latched=Decision.STOP
        if self.latched:return self.latched
        if o.released:
            self.latched=Decision.END
        elif not o.held or o.entered or o.contact or o.load or not o.free or not o.stopped:
            self.latched=Decision.REVIEW
        elif self.identity and self.identity[0]!=o.epoch:
            self.latched=Decision.REVIEW
        if self.latched:
            self.pending=None
            return self.latched
        if not o.fresh or not o.paired or not o.stable or not o.target or o.frame<=self.seen:
            return Decision.WAIT
        self.seen=o.frame
        current=(o.epoch,o.target)
        if self.identity!=current:
            self.identity=current
            self.pending=None
        if self.pending==Decision.ALTERNATE:
            self.pending=None
            return Decision.ALTERNATE
        return Decision.PLAN

    def refused(self,stage):
        if self.latched:return self.latched
        if stage==Decision.PLAN:
            self.pending=Decision.ALTERNATE
            return Decision.WAIT
        self.pending=None
        return Decision.REJECT


def exercise():
    o=Observation(1)
    x=Replay()
    assert x.step(o)==Decision.PLAN
    assert x.refused(Decision.PLAN)==Decision.WAIT
    assert x.step(o)==Decision.WAIT
    assert x.step(replace(o,frame=2,target='new'))==Decision.PLAN
    assert x.step(replace(o,frame=3,epoch=2))==Decision.REVIEW
    for flag in ("cancelled","fault","entered","contact","load","released","free","held","stopped"):
        x=Replay()
        assert x.step(o)==Decision.PLAN
        x.refused(Decision.PLAN)
        bad=replace(o,**{flag:not getattr(o,flag)})
        d=x.step(bad)
        assert d in (Decision.STOP,Decision.REVIEW,Decision.END)
        assert x.step(replace(o,frame=100))==d
    x=Replay()
    for k in range(1,401):
        frame=replace(o,frame=k)
        stage=x.step(frame)
        assert stage==(Decision.PLAN if k%2 else Decision.ALTERNATE)
        x.refused(stage)
        assert x.step(frame)==Decision.WAIT
    assert x.step(replace(o,frame=401,cancelled=True))==Decision.STOP
    assert x.step(replace(o,frame=402))==Decision.STOP
    x=Replay()
    rows=[]
    for desc,obs in [('首次有效观测',o),('同帧重复通知',o),
            ('图像与姿态未配对',replace(o,frame=2,paired=False)),
            ('边界失败后出现新帧',replace(o,frame=3)),
            ('同帧再次到达',replace(o,frame=3)),
            ('目标重新定位',replace(o,frame=4,target='hole-b')),
            ('发现接触',replace(o,frame=5,contact=True)),
            ('观测恢复，仍等待人工复核',replace(o,frame=6)),
            ('收到取消',replace(o,frame=7,cancelled=True))]:
        decision=x.step(obs)
        rows.append(dict(label=desc,frame=obs.frame,decision=decision.value))
        if decision in (Decision.PLAN,Decision.ALTERNATE):x.refused(decision)
    return dict(trace=rows,valid=400,same_frame=400,terminal_checks=9)

if __name__=='__main__':
    data=exercise()
    path=Path(__file__).resolve().parents[2]/'验证/离线优化/recovery.json'
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    print('仅离线，已验证 400 次新帧决策、400 次同帧去重和 9 组停止或复核条件')
