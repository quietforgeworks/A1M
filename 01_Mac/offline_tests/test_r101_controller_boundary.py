"""The USB-C task delegates geometry. One free-space trim never becomes a stroke.

Real LineService, numerical IK, reference generator and endpoint evaluator. The
synthetic host injects a measured physical displacement not present in the
command, using different feedback and command frames at the trim handoff.
"""
import ast
from collections import Counter
import inspect
from types import SimpleNamespace as NS

import numpy as np
import pytest

from r1_control.r1line import Line, orthogonal
from r1_control.r1line.host import LineCancelled
from r1_control.r1line.simulation import VIRTUAL_Q
from r1_control.r1line_service import LineService
from r1_control.usbc import cartesian_guidance as guidance, tasks
from r1_control.usbc.cartesian import Replan, axial_reference


class FeedbackPlant:
    """Exact position actuator, plus one requested *measurement* disturbance."""
    def __init__(self,model,offset,*,obstruction=None,freeze_trim=False,start_q=None):
        self.model=model
        self.start=VIRTUAL_Q.copy() if start_q is None else start_q.copy()
        self.q=self.command=self.start.copy()
        self.offset=np.array(offset,dtype=float)
        self.obstruction=obstruction
        self.freeze_trim=freeze_trim
        self.cycle=0
        self.sent=Counter()
        self.abort_count=0
        self.finishes=0
        self.previews=[]
        self.samples=[]
        self.dq=np.zeros(7)
        self.phase=None

    def read(self):
        return dict(q=self.q.copy(),command=self.command.copy(),dq=self.dq.copy(),
                    stamp=self.cycle*.01,**{self.obstruction:True} if self.obstruction else {})

    def preview(self,nodes,phase):
        np.testing.assert_allclose(nodes[0],self.command,atol=1.e-9)
        self.phase=phase
        self.measured_start=self.q.copy()
        self.hold_start=self.command.copy()
        self.hold_end=nodes[-1].copy()
        self.previews.append((phase,nodes.copy(),self.q.copy()))
        target=self.model.fk(nodes[-1])[0]
        origin=self.model.fk(nodes[0])[0]
        travel=target-origin
        if phase=='line':
            travel=travel+self.offset
        elif self.freeze_trim:travel=np.zeros(3)
        self.physical_end=Line(self.q,travel,model=self.model,fixed=True).nodes[-1]
        return self.read()

    def tick(self,reference,load,dt,phase):
        assert phase==self.phase and dt==pytest.approx(.01)
        previous=self.q
        self.command=reference[0].copy()
        change=self.hold_end-self.hold_start
        u=float(np.clip((self.command-self.hold_start)@change/max(change@change,1.e-16),0.,1.))
        self.q=self.measured_start+u*(self.physical_end-self.measured_start)
        self.dq=(self.q-previous)/dt
        self.cycle+=1
        self.sent[phase]+=1
        self.samples.append(self.model.fk(self.q)[0])
        return self.read()

    def finish(self):self.finishes+=1
    def abort(self,profile):self.abort_count+=1


def arrange(tmp_path,monkeypatch,offset,**data):
    app=LineService(directory=tmp_path,simulate=True,backend='legacy')
    app.model.native_follow=True
    plant=FeedbackPlant(app.model,offset,**data)
    monkeypatch.setattr(app,'_host',lambda watch=None:plant)
    calls=[]
    original=orthogonal.proposal
    def record(main,fb,**options):
        calls.append((main,fb,plant.cycle,plant.phase))
        return original(main,fb,**options)
    monkeypatch.setattr(orthogonal,'proposal',record)
    return app,plant,calls


@pytest.mark.parametrize('primary,error',[
    ([2.,0.,0.],[.035,.3,-.1]),
    ([0.,-2.,0.],[.2,.04,.25]),
    ([0.,0.,-2.7],[.28,-.14,.07]),
    ([1.,1.,0.],[.2,-.2,.1]),
])
def test_service_replans_once_after_settled_feedback(tmp_path,monkeypatch,primary,error):
    app,plant,calls=arrange(tmp_path,monkeypatch,error)
    previewed=[];started=[];committed=[]
    d=np.array(primary)
    result=app.move(d,preview=lambda n,s:previewed.append(s) is None,
                    start=lambda:started.append(plant.cycle),first_sent=lambda:committed.append(plant.cycle))
    assert previewed==['line','line_trim'] and len(calls)==1
    assert started==[0] and committed==[1] and plant.finishes==1 and not plant.abort_count
    main,fb,count,phase=calls[0]
    assert phase=='line' and count==plant.sent['line'] and plant.sent['line_trim']>0
    assert np.max(abs(fb['dq']))<.025 and fb['stamp']==pytest.approx(count*.01)
    trim=np.array(result['trim_mm'])
    assert abs(trim@d)<1.e-8 and np.linalg.norm(trim)<=.32+1.e-9
    np.testing.assert_allclose(result['before_trim_mm'],d+error,atol=1.e-5)
    np.testing.assert_allclose(result['measured_mm'],d+error+trim,atol=1.e-5)
    assert result['arrived'] and result['responsive']
    p0=app.model.fk(plant.start)[0]
    np.testing.assert_allclose(result['goal'],p0+d,atol=1.e-8)
    np.testing.assert_allclose(result['tip'],plant.samples[-1],atol=1.e-8)
    # A command retains its own datum. A sensor offset must not be added twice.
    measured_at_trim=app.model.fk(plant.previews[1][2])[0]
    command_at_trim=app.model.fk(plant.previews[1][1][0])[0]
    np.testing.assert_allclose(measured_at_trim-command_at_trim,error,atol=1.e-5)
    np.testing.assert_allclose(app.model.fk(plant.command)[0],p0+d+trim,atol=1.e-5)
    assert result['remaining_mm']==pytest.approx(np.linalg.norm(np.array(error)+trim),abs=1.e-5)
    assert result['primary_error_mm']==pytest.approx(np.array(error)@main.d,abs=1.e-5)
    points=np.array(plant.samples)-p0
    axis=d/np.linalg.norm(d)
    progress=points@axis
    distances=np.linalg.norm(points-np.outer(np.clip(progress,0,np.linalg.norm(d)),axis),axis=1)
    assert result['segment_error_mm']==pytest.approx(max(distances),abs=1.e-7)
    assert result['reverse_mm']==pytest.approx(max(np.maximum.accumulate(progress)-progress),abs=1.e-7)
    assert result['ticks']==sum(plant.sent.values())


def test_trim_rejected_before_second_dispatch(tmp_path,monkeypatch):
    app,plant,calls=arrange(tmp_path,monkeypatch,[0.,.35,0.])
    with pytest.raises(ValueError,match='回正路径'):
        app.move([2.,0.,0.],preview=lambda n,phase:phase=='line')
    assert len(calls)==1 and [x[0] for x in plant.previews]==['line','line_trim']
    assert plant.abort_count==1 and not plant.sent['line_trim'] and not plant.finishes
    assert not app.work.locked() and app.series is None


def test_interrupted_trim_never_replays_primary(tmp_path,monkeypatch):
    app,plant,calls=arrange(tmp_path,monkeypatch,[0.,.35,0.])
    def preview(nodes,phase):
        if phase=='line_trim':app.stop()
        return True
    with pytest.raises(LineCancelled):app.move([2.,0.,0.],preview=preview)
    assert len(calls)==1 and plant.abort_count==1 and not plant.sent['line_trim']
    assert [p[0] for p in plant.previews]==['line','line_trim']


def test_failed_correction_preserves_error_and_does_not_try_again(tmp_path,monkeypatch):
    app,plant,calls=arrange(tmp_path,monkeypatch,[.2,.63,0.],freeze_trim=True)
    result=app.move([2.,0.,0.])
    assert len(calls)==1 and len(plant.previews)==2 and plant.sent['line_trim']>0
    assert result['remaining_mm']==pytest.approx(np.hypot(.2,.63),abs=1.e-5)
    assert result['primary_error_mm']==pytest.approx(.2,abs=1.e-5)
    assert result['cross_mm']==pytest.approx(.63,abs=1.e-5)
    assert result['peak_mm']>=.629 and not result['arrived'] and not result['within_target']


@pytest.mark.parametrize('obstruction',['fault','stop','contact'])
def test_guarded_sample_cannot_add_an_orthogonal_leg(tmp_path,monkeypatch,obstruction):
    app,plant,calls=arrange(tmp_path,monkeypatch,[0.,.35,0.],obstruction=obstruction)
    result=app.move([2.,0.,0.])
    assert len(calls)==1 and result['trim_mm'] is None and len(plant.previews)==1
    assert not plant.sent['line_trim'] and not result['arrived']


@pytest.mark.parametrize('error',[[0.,.05,0.],[0.,.89,0.],[.6,.15,0.],[-2.,.2,0.]])
def test_insufficient_or_excessive_response_cannot_be_retried(tmp_path,monkeypatch,error):
    app,plant,calls=arrange(tmp_path,monkeypatch,error)
    r=app.move([2.,0.,0.])
    assert r['trim_mm'] is None and len(calls)==1 and not plant.sent['line_trim']
    if error[0]==-2.:assert not r['responsive'] and not r['arrived']


def test_workpiece_normal_disallows_extra_depth(tmp_path,monkeypatch):
    app,plant,calls=arrange(tmp_path,monkeypatch,[0.,.3,.2])
    result=app.move([2.,0.,0.],clear_normal=np.array([0.,0.,1.]),preview=lambda n,s:True)
    assert len(calls)==1 and result['trim_mm'][1]<0 and abs(result['trim_mm'][2])<1.e-8
    assert result['dz_mm']==pytest.approx(.2,abs=1.e-5)


def test_manual_jog_close_to_rim_does_not_trigger_automatic_trim(tmp_path,monkeypatch):
    from test_r101_motion_local import low_pose
    app,plant,calls=arrange(tmp_path,monkeypatch,[0.,.35,0.],start_q=low_pose())
    app.set_tool(dict(tip_mm=154.2969,tip_side_mm=-2.4644,tip_cross_mm=4.7861))
    # Keep the numerical fixture on the same fixed tool as the service.
    app.model.native_follow=True
    plant.model=app.model
    r=app.move([2.,0.,0.])
    assert not calls and r['trim_mm'] is None and not plant.sent['line_trim']


@pytest.mark.parametrize('normal',[[0.,0.,1.],[.3,-.4,np.sqrt(.75)]])
def test_axial_reference_projects_once_even_from_commanded_goal(normal):
    n=np.array(normal)
    actual=np.array([42.,-288.,91.])
    command=actual+[.43,-.56,1.25]
    goal=actual-5.5*n
    once=axial_reference(actual,command,goal,n)
    twice=axial_reference(actual,command,once,n)
    np.testing.assert_allclose(once,twice,atol=1.e-10)
    np.testing.assert_allclose((np.eye(3)-np.outer(n,n))@(once-command),0.,atol=1.e-10)
    assert (once-goal)@n==pytest.approx(0.,abs=1.e-9)
    with pytest.raises(Replan):axial_reference(actual,command+[12.,0.,0.],goal,n)


def test_contact_handoff_ends_series_and_preserves_original_request(monkeypatch):
    log=[]
    line=NS(end_series=lambda:log.append('ended'),move=lambda *a,**k:pytest.fail('R1Line in contact'))
    job=NS(d=NS(lines=NS(live=line)),arm=NS())
    unit=guidance.controller(job)
    target=np.array([1.,-3.,7.]);r=np.eye(3);n=r[:,2]
    def watch(current,p,rot,normal,rate):
        assert current is job and p is target and rot is r and normal is n
        log.append('axis')
        return rate
    monkeypatch.setattr(guidance,'watch_axis',watch)
    assert unit.axial(job,target,r,n,.16)==.16
    assert log==['ended','axis'] and guidance.controller(job) is unit


def test_task_delegates_motion_instead_of_dispatching_compensators():
    source=ast.parse(inspect.getsource(tasks))
    forbidden={'MicroMove','approach_reference','planar_increment','axial_reference','trim_at_rim',
               'select_correction','line_window','proposal','line_approach','sync_tool'}
    used={n.id for n in ast.walk(source) if isinstance(n,ast.Name)}
    used.update(n.attr for n in ast.walk(source) if isinstance(n,ast.Attribute))
    assert not used.intersection(forbidden)
    job=tasks.Insert.__new__(tasks.Insert)
    job.arm=NS()
    assert job.motion is guidance.controller(job)
