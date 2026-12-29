from types import SimpleNamespace as S
import numpy as np, pytest
from r1_control.auto_pick_native import legacy
legacy()
from r1_control import cartesian_pacing as cp,arrival
from workflow import JobFlow

@pytest.mark.parametrize('fault',['recover','cancel','second','load','lost','budget','approach'])
def test_replan(fault,monkeypatch):
    calls=[]; notices=[]
    q=np.ones(7)
    def move(label,path,**kw):
        calls.append((path(0),path(1),kw['load']))
        m.write_budget-=3 if fault=='budget' else 1
        if fault=='cancel':raise RuntimeError("cancel")
        if len(calls)==1 or fault=='second':raise cp.SettledMiss("miss")
        return "arrived"
    m=S(segment=move,poll=lambda:None,stable=lambda *a,**k:dict(joints=[dict(q_rad=np.radians(1),q_cmd_deg=1)]*7,gripper={}),
        log=S(note=lambda *a,**k:None),set_task_geometry=lambda t:None)
    flow=JobFlow(m,lambda *a:None);flow.task=S(kind="battery",opened=.48)
    def confirm():
        if fault=='lost':raise RuntimeError('lost')
        notices.append('held')
    flow.confirm_load=confirm;flow.fresh=lambda:notices.append('frame')
    def prep(restart):
        notices.append('locate')
        flow.task.approach=lambda u:restart+(4-restart)*u
    flow.prepare=prep
    monkeypatch.setattr('workflow.empty_evidence',lambda *a:None)
    loaded=fault in ('load','lost')
    run=lambda:flow.move('approach' if fault=='approach' else 'lift' if loaded else 'lower',lambda u:q*3*u,'step',loaded=loaded)
    if fault=='budget':flow.replan_count=5
    if fault in ('cancel','second','lost','budget'):
        with pytest.raises((RuntimeError,cp.SettledMiss)):run()
        assert len(calls)==(2 if fault=='second' else 1)
    else:
        assert run()=='arrived' and len(calls)==2
        assert np.allclose(calls[1][0],q)
        assert np.allclose(calls[1][1],4 if fault=='approach' else 3)
        assert notices==(['held','frame'] if loaded else ['locate'] if fault=='approach' else ['frame'])
        if loaded:assert calls[1][2] is flow.task

@pytest.mark.parametrize('blocked,frozen',[(False,False),(True,False),(False,True)])
def test_rest(monkeypatch,blocked,frozen):
    clock=[0.]
    monkeypatch.setattr(cp.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(cp.time,'sleep',lambda dt:clock.__setitem__(0,clock[0]+dt))
    kin=S(fk=lambda q:S(position=q[:3],rotation=None),orientation_error_rad=lambda *_:0.)
    def read():
        return dict(mode='cartesian',fault=None,j2_blocked=blocked,stale_channels=[],joints=[dict(q_rad=.01,q_cmd_deg=0.,dq_rad_s=0.,stamp_ns=1 if frozen else 1+int(clock[0]*1000))]*7)
    with pytest.raises(TimeoutError) as exc:cp.arrived(kin,read,np.zeros(7),since=[0]*7,tolerance=arrival.Tolerance(),timeout=.7)
    assert isinstance(exc.value,cp.SettledMiss)==(not blocked and not frozen)

def test_fifth_succeeds_shared_budget():
    calls=[];attempts=[]
    def move(label,path,**kw):
        calls.append(label)
        if len(calls)!=6:raise cp.SettledMiss('miss')
        return 'ok'
    m=S(segment=move,poll=lambda:None,stable=lambda *a,**k:dict(joints=[dict(q_rad=0.,q_cmd_deg=0.)]*7),
        log=S(note=lambda name,**kw:attempts.append(kw['attempt']) if name=='replan_measured' else None))
    flow=JobFlow(m,lambda *a:None);flow.fresh=lambda:None
    path=lambda u:np.ones(7)*u
    assert flow.move('lower',path,'lower')=='ok'
    assert attempts==[1,2,3,4,5]
    with pytest.raises(cp.SettledMiss,match='5 次'):flow.move('return',path,'return')
    assert len(calls)==7
