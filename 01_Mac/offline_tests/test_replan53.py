from types import SimpleNamespace as S
import numpy as np
import pytest
from r1_control.auto_pick_native import legacy
legacy()
from r1_control import cartesian_pacing as cp,arrival,legacy_cart_motion as lm
from geometry import segment
from workflow import JobFlow,check_plan_origin

def test_replan_keeps_original_park(monkeypatch):
    park=np.zeros(7);restart=park+1;hover=park+2
    task=S(kind="battery",park=park,opened=.48,approach=segment(park,hover),
           descend=segment(hover,park+3),lift=segment(park+3,park+4),
           carry=segment(park+4,park+5),retreat=segment(park+5,park))
    monkeypatch.setattr("geometry.trial_fraction",lambda t:.7)
    monkeypatch.setattr(lm,"pose_match",lambda *a,**k:True)
    calls=[]
    def plan(label,native,path,checked,origin,*args):
        calls.append((label,path(0),path(1)))
        return [(None,None,[path(1)])],1.
    m=S(kin=None,arm=S(),kind='battery',hints={},poll=lambda:None,_plan=plan,
        state=lambda **kw:dict(buffered_rate_hz=85,stream_cap=1.5),feed=2.,
        log=S(note=lambda *a,**kw:None))
    lm.CartesianMotion.preview(m,task,restart,None,approach=segment(restart,hover))
    assert np.array_equal(calls[0][1],restart)
    exits=[b for label,a,b in calls if label=='return_empty']
    assert len(exits)==2 and all(np.array_equal(b,park) for b in exits)
    assert np.array_equal(calls[-1][-1],park)

def test_repeated_moving_frame_cannot_count_as_settled(monkeypatch):
    now=[0.];reads=[]
    monkeypatch.setattr(cp.time,"monotonic",lambda:now[0])
    monkeypatch.setattr(cp.time,"sleep",lambda dt:now.__setitem__(0,now[0]+dt))
    kin=S(fk=lambda q:S(position=q[:3],rotation=None),orientation_error_rad=lambda *_:0.)
    def read():
        stamp=[1,1,2,3,4][len(reads)];reads.append(stamp)
        return dict(mode='cartesian',fault=None,stale_channels=[],joints=[dict(q_rad=0.,q_cmd_deg=0.,dq_rad_s=0.,stamp_ns=stamp)]*7)
    cp.arrived(kin,read,np.zeros(7),since=[0]*7,tolerance=arrival.Tolerance())
    assert reads==[1,1,2,3,4]


def test_moved_origin_discards_the_old_plan_and_relocalizes(monkeypatch):
    first = {"joints": [{"q_rad": 0., "q_cmd_deg": 0.}] * 7}
    moved = {"joints": [{"q_rad": .005, "q_cmd_deg": 0.}] * 7}
    calls = []
    m = S(poll=lambda: None, log=S(note=lambda *a, **kw: None))
    flow = JobFlow(m, lambda *a: None, park=np.zeros(7))
    accepted = S()

    def plan(near_fix, restart, placement, relocation):
        calls.append(placement)
        if len(calls) == 1:
            flow.task = S()
            check_plan_origin(first, moved)
        else:
            assert flow.task is None
        return accepted

    monkeypatch.setattr(flow, "_prepare_once", plan)
    assert flow.prepare(placement="old frames") is accepted
    assert calls == ["old frames", None]


def test_stationary_miss_outside_pickup_region_can_withdraw(monkeypatch):
    now = [0.]
    reads = [0]
    monkeypatch.setattr(cp.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(cp.time, "sleep", lambda dt: now.__setitem__(0, now[0] + dt))
    kin = S(fk=lambda q: S(position=q[:3], rotation=None), orientation_error_rad=lambda *_: 0.)

    def read():
        reads[0] += 1
        return {
            "mode": "cartesian", "fault": None, "stale_channels": [],
            "joints": [dict(q_rad=.00245, q_cmd_deg=0., dq_rad_s=0., stamp_ns=reads[0])] * 7,
        }

    with pytest.raises(cp.PickupRegionMiss):
        cp.arrived(kin, read, np.zeros(7), since=[0]*7, tolerance=arrival.Tolerance(20.,3.),
                   region=lambda q: False, region_name="pickup_region", timeout=1.)
    assert .30 <= now[0] < 1.
