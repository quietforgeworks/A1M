from types import SimpleNamespace as S
import numpy as np
from r1_control.controller import pace_j2
from r1_control.protection import limits
from r1_control.cartesian_pacing import pose_match
def test_logged_j2(monkeypatch):
    monkeypatch.setitem(limits,'j2',2.35)
    measured=np.zeros(7);measured[1]=np.radians(101.151)
    cmd=np.zeros(7);cmd[1]=np.radians(99.21)
    step=np.full(7,np.radians(-.1))
    assert np.allclose(pace_j2(cmd,cmd+step,measured),cmd+step)
    for _ in range(15):
        cmd=pace_j2(cmd,cmd+step,measured)
        assert abs(np.degrees(cmd[1]-measured[1]))<=2.35+1e-10
    assert np.allclose(pace_j2(cmd,cmd-step,measured),cmd-step)
def test_same_tcp_different_elbow():
    kin=S(fk=lambda q:S(position=q[:3],rotation=None),orientation_error_rad=lambda *_:0.)
    q=np.zeros(7);ref=q.copy();ref[5]=23.72
    assert pose_match(kin,q,ref,check_branch=False)
    assert not pose_match(kin,q,ref)
    ref[0]=20.
    assert not pose_match(kin,q,ref,check_branch=False)

def test_all_entrypoint_config(monkeypatch):
    from r1_control import protection
    from r1_control.config import load_config
    cfg=load_config("config/profile.yaml").get_arm("arm3")
    monkeypatch.setattr(protection,'read',lambda:dict(speed=.75,temp=62,grip=50))
    a=protection.configured_arm(cfg)
    assert (a.max_joint_speed_rad_s,a.max_temperature_c,a.gripper.max_temperature_c)==(1.5,62,50)
    assert cfg.max_joint_speed_rad_s==1.5
