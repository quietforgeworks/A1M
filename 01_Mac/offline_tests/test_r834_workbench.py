"""R10 workbench dispatch, reference continuity and display isolation, no device access."""
import time
from types import SimpleNamespace as NS
from threading import Event
import numpy as np
import pytest
from r1_control.usbc import line_approach
from r1_control.usbc.geometry_usb import profile,tip_pose
from r1_control.usbc.cartesian import plan
from r1_control.r1line_service import LineService
from r1_control.r1line.simulation import VIRTUAL_Q
from r1_control.line_actions import LineActions

def fixture(tmp_path,backend):
    service=LineService(simulate=True,directory=tmp_path,backend=backend)
    cfg=profile()
    cfg.update(tip_mm=154.2969,tip_side_mm=-2.4644,tip_cross_mm=4.7861,_single_stroke=True)
    job=NS(cfg=cfg,d=NS(lines=NS(live=service)))
    line_approach.sync_tool(job)
    q=VIRTUAL_Q.copy()
    p,r=tip_pose(np.degrees(q),cfg)
    np.testing.assert_allclose(service.model.fk(q)[0],p,atol=1.e-6)
    np.testing.assert_allclose(service.model.fk(q)[1],r,atol=1.e-6)
    n=np.array([0.,0.,1.])
    return job,service,q,p,r,n

@pytest.mark.parametrize('backend',['legacy','robotune_rev488'])
@pytest.mark.parametrize('delta',[[1.,0.,0.],[0.,0.,-2.7]])
def test_workbench_tool_and_real_line_planner_with_virtual_feedback(tmp_path,backend,delta):
    job,service,q,p,r,n=fixture(tmp_path,backend)
    view=(service,p-15*n,n)
    route=plan(np.degrees(q),np.degrees(q),p+delta,r,job.cfg,.28)
    plant=service._host()
    reads=[];logs=[]
    def feedback():
        f=plant.read()
        return {'joints':[dict(q_rad=a,q_cmd_deg=np.degrees(b)) for a,b in zip(f['q'],f['command'])]}
    arm=NS(cfg=job.cfg,watch=lambda:reads.append(1),poll=lambda:None,read=feedback,
           io=NS(arm=NS(config=NS(cartesian_backend=backend))),dispatched=False,
           log=lambda e,**d:logs.append((e,d)))
    result=line_approach.execute(arm,view,route,np.degrees(q),np.degrees(q),.28,1.,time.monotonic(),None)
    assert result['planner']=='R1Line' and len(reads)>3 and arm.dispatched
    assert result['tip_error_mm']<.5
    assert [e for e,d in logs]==['dispatch','receipt']
    assert logs[0][1]['axial_reference'] is False
    assert service.series is None
    line_approach.sync_tool(job,released=True)
    assert service.model.tip[0]==pytest.approx(profile()['tip_mm'])

@pytest.mark.parametrize('reason',['press','contact','attitude','near','joint','compliance','low'])
def test_no_line_takeover_of_contact_or_orientation(tmp_path,reason):
    job,service,q,p,r,n=fixture(tmp_path,'legacy')
    goal=q.copy()
    target=p-10*n
    if reason=='attitude':goal[5]+=.015
    if reason=='near':target=p-1*n
    route=NS(kind='MoveJ' if reason=='joint' else 'MoveL',goal=goal,
             axis=n if reason=='press' else None,departing=reason=='contact',
             compliance=True if reason=='compliance' else None,micro_step=np.array([0.,0.,-7. if reason=='low' else -1.]))
    assert line_approach.free_translation(job.cfg,route,np.degrees(q),np.degrees(q),target,n) is None

@pytest.mark.parametrize('bad',[None,0,'false',False])
def test_offline_requests_do_not_open_a_connection(bad):
    actions=LineActions(factory=lambda **kw:pytest.fail('unexpected initialization'))
    d=NS(arm=None)
    with pytest.raises((ValueError,RuntimeError)):
        actions.run(d,dict(action='lineVerify',simulation=bad),lambda **k:None)

def test_cannot_send_simulation_to_attached_device():
    actions=LineActions(factory=lambda **kw:pytest.fail('unexpected initialization'))
    with pytest.raises(RuntimeError):
        actions.run(NS(arm=object()),dict(action='lineCalibrate',simulation=True),lambda **k:None)

def test_request_cancelled_before_worker_cannot_be_lost(tmp_path):
    actions=LineActions(lambda **kw:LineService(directory=tmp_path,**kw))
    d=NS(arm=None,cancel=Event(),stop=Event())
    d.cancel.set()
    assert actions.run(d,dict(action='lineCalibrate',simulation=True),lambda **kw:None)['state']=='cancelled'
    assert actions.virtual._virtual is None
