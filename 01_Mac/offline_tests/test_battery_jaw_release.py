from types import SimpleNamespace

import pytest
from r1_control.auto_pick_native import legacy

legacy()
import motion


@pytest.mark.parametrize(("case","expected"), [
    ("slow_release",None),
    ("slow_prepare",None),
    ("stalled","开度未继续变化"),
    ("stale","反馈停止更新"),
])
def test_battery_jaw_waits_for_measured_opening_without_reissuing(monkeypatch,case,expected):
    now=[0.]
    writes=[]
    events=[]
    goal=.80 if case=="slow_prepare" else .48
    purpose="prepare" if case=="slow_prepare" else "release"

    def read(**kw):
        elapsed=now[0]
        if not writes:
            opening=.1512
        elif case=="slow_prepare":
            opening=min(.794,.1512+.15*elapsed)
        elif case=="slow_release":
            opening=min(.472,.1512+.129*elapsed)
        else:
            opening=min(.21,.1512+.2*elapsed)
        stamp=0 if case=="stale" else round(elapsed*1e9)
        claw=dict(opening=opening,tau_nm=.17,active=True,goal_opening=goal if writes else .1415,
                  force_scale=.25,mode=1,stamp_ns=stamp,grasping=False,torque_limited=False,fault=None)
        return dict(gripper=claw,joints=[dict(q_rad=0,q_cmd_deg=0)]*7)

    monkeypatch.setattr(motion,"clock",lambda:now[0])
    gripper=SimpleNamespace(kind="battery",stable=lambda *a,**kw:read(),gate=lambda *a:None,
        poll=lambda:None,state=read,ctrl=SimpleNamespace(grip=lambda x,f:writes.append(x)),
        stop=SimpleNamespace(wait=lambda dt:now.__setitem__(0,now[0]+dt)),
        log=SimpleNamespace(note=lambda event,**kw:events.append((event,kw)),snap=lambda *a:None))
    if expected:
        with pytest.raises(motion.NoArrival,match=expected):
            motion.Motion.jaw(gripper,goal,.25,purpose=purpose)
        assert any(event=="jaw_incomplete" for event,_ in events)
    else:
        result=motion.Motion.jaw(gripper,goal,.25,purpose=purpose)
        assert result["gripper"]["opening"]>=goal-.04
        assert now[0]>2.35
    assert writes==[goal]
