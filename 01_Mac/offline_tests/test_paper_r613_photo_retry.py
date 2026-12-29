from collections import deque
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

import workflow
from hardware import FeedbackError, StopRequest
from perception import VisionLoss


def feedback(i, *, angle=0., command=0., velocity=0.):
    return dict(joints=[dict(q_rad=np.radians(angle),q_cmd_deg=command,dq_rad_s=velocity,stamp_ns=i)]*7,
                gripper=dict(stamp_ns=i),feedback_sequence=i)


class Capture:
    def __init__(self,monkeypatch,states,*,paper=True):
        self.now=1.
        self.frames=[]
        self.states=deque(states)
        self.events=[]
        self.stages=[]
        self.evaluated=[]
        monkeypatch.setattr(workflow,"clock",lambda:self.now)
        monkeypatch.setattr(workflow,"stamp",lambda:round(self.now*1.e9))
        m=SimpleNamespace(paper_cycle=paper,epoch=1,poll=lambda:None,state=self.read,
                          stop=Event(),ctrl=SimpleNamespace(wait_feedback=self.wait_snapshot),
                          cam=SimpleNamespace(wait_frames=self.exposure),
                          log=SimpleNamespace(note=lambda name,**data:self.events.append((name,data))))
        self.flow=workflow.JobFlow(m,lambda *args:self.stages.append(args))
        self.flow.position="at_pick"

    def read(self,**_):
        value=self.states.popleft()
        if isinstance(value,Exception):
            raise value
        return value

    def wait_snapshot(self,_sequence,timeout):
        self.now+=timeout

    def exposure(self,_epoch,*,after,wrist_prior,**_):
        self.now+=.04
        frame_id=len(self.frames)+1
        assert frame_id>wrist_prior
        self.frames.append(frame_id)
        return None,SimpleNamespace(seq=frame_id,ns=after+5_000_000,age=.04,image=frame_id)

    def judge(self,state,_pair,frame):
        self.evaluated.append(frame)
        return state["feedback_sequence"]


@pytest.mark.parametrize("changed",[
    feedback(2,angle=.15),
    feedback(2,command=.04),
    feedback(2,velocity=.08),
])
def test_near_photo_change_retries_at_same_grasp_checkpoint(monkeypatch,changed):
    c=Capture(monkeypatch,[feedback(1),changed]+[
        feedback(i,angle=.15,command=.04) for i in range(3,9)])
    rows=c.flow.stable_photos(c.judge,global_view=False)
    assert c.frames==[1,2,3,4]
    assert [r[2].seq for r in rows]==[2,3,4]
    assert c.evaluated==[2,3,4]
    assert c.flow.position=="at_pick"
    assert c.events[0][0]=="paper_photo_retry"
    assert c.stages[0][0]=="lower"


def test_unrefreshed_feedback_discards_exposure_then_collects_new_frames(monkeypatch):
    repeated=[feedback(1)]*5
    c=Capture(monkeypatch,repeated+[feedback(i) for i in range(2,8)])
    rows=c.flow.stable_photos(c.judge,global_view=False)
    assert [r[2].seq for r in rows]==[2,3,4]
    assert c.evaluated==[2,3,4]
    assert "反馈尚未刷新" in c.events[0][1]["reason"]


def test_changed_pose_discards_previously_accepted_frames(monkeypatch):
    initial=[feedback(1),feedback(2),feedback(3),feedback(4,angle=.14)]
    c=Capture(monkeypatch,initial+[feedback(i,angle=.14) for i in range(5,11)])
    rows=c.flow.stable_photos(c.judge,global_view=False)
    assert c.evaluated==[1,3,4,5]
    assert [r[2].seq for r in rows]==[3,4,5]


@pytest.mark.parametrize("failure",[StopRequest("已停止"),FeedbackError("驱动故障")])
def test_capture_retry_does_not_swallow_real_stop_or_fault(monkeypatch,failure):
    c=Capture(monkeypatch,[feedback(1),feedback(2,angle=.15),failure])
    with pytest.raises(type(failure),match=str(failure)):
        c.flow.stable_photos(c.judge,global_view=False)
    assert not c.evaluated


def test_persistent_capture_instability_enters_vision_recovery(monkeypatch):
    c=Capture(monkeypatch,[feedback(i,angle=(i%2)*.16) for i in range(1,25)])
    with pytest.raises(VisionLoss,match="姿态变化"):
        c.flow.stable_photos(c.judge,global_view=False,seconds=.18)
    assert not c.evaluated
    assert c.events[0][0]=="paper_photo_retry"


def test_close_admission_rematches_before_retrying_unissued_jaw(monkeypatch):
    import paper_ring_flow as paper
    from motion import JawPoseChanged

    flow=paper.PaperRingFlow.__new__(paper.PaperRingFlow)
    flow.contact=flow.close_started=True
    flow.wrist_offsets=[np.zeros(3)]
    flow.update=lambda *_:None
    flow.m=SimpleNamespace(reset_pick_evidence=lambda:None,log=SimpleNamespace(note=lambda *_a,**_k:None))
    state=feedback(7)
    attempts=[]
    def close_once(_self,_task):
        attempts.append("admit")
        if len(attempts)==1:
            raise JawPoseChanged("夹爪动作前姿态更新")
        return state
    def rematch(allow_offset):
        assert not (flow.contact or flow.close_started or allow_offset)
        attempts.append("rematch")
    flow.near_review=rematch
    monkeypatch.setattr(workflow.JobFlow,"close_pick",close_once)
    monkeypatch.setattr(paper,"load_evidence",lambda *_a,**_k:None)
    monkeypatch.setattr(paper,"grip",lambda _:np.array([0.,0.,38.]))
    monkeypatch.setattr(paper,"tool",lambda _:np.eye(4))
    assert flow.close_pick(SimpleNamespace(box={"z":0.})) is state
    assert attempts==["admit","rematch","admit"]
