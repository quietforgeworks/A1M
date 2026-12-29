from r1_control import arrival,protection as p
import pytest
def test_panel(tmp_path,monkeypatch):
    monkeypatch.setattr(p,"file",tmp_path/"new.json")
    monkeypatch.setattr(p,"limits",p.defaults.copy())
    data=dict(mm=10,deg=3,branch=2.5,path=2.2)
    p.save_panel(data)
    assert arrival.load()==arrival.Tolerance(10,3)
    assert p.limits["path"]==2.2 and p.read(p.file)["branch"]==2.5
    for bad in (0,6,float("nan")):
        with pytest.raises(ValueError):p.save_panel(dict(data,branch=bad))
    assert p.read(p.file)["branch"]==2.5

def test_stall_jitter(monkeypatch):
    from r1_control import cartesian_pacing as cp
    clock=[0.]
    monkeypatch.setattr(cp.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(cp.time,'sleep',lambda dt:clock.__setitem__(0,clock[0]+dt))
    def match(k,q,g,t,r,check_branch):
        assert not check_branch
        r.update(position_mm=138.58,rotation_deg=21.66,branch_max_deg=34.45,branch_axis=4)
        return False
    monkeypatch.setattr(cp,'pose_match',match)
    def read():
        return dict(j2_blocked=True,mode='cartesian',fault=None,stale_channels=[],joints=[dict(q_rad=0.,q_cmd_deg=round(clock[0],2)%0.02,dq_rad_s=0.,stamp_ns=int(clock[0]*1000)+1)]*7)
    reports=[]
    with pytest.raises(TimeoutError,match='J2 跟随等待'):
        cp.arrived(None,read,None,since=[0]*7,timeout=60,observe=reports.append)
    assert 4<=clock[0]<4.1 and len(reports)>=7
