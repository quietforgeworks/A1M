"""Regression of non-ideal image/servo observations without a device."""
from dataclasses import replace
from types import SimpleNamespace as NS
from collections import deque
import pytest
import numpy as np
from r1_control.usbc import registered_terminal as reg, scene_guidance as guidance
from r1_control.usbc.approach_tracking import grasp_offset

def test_recenter_only_does_not_resume_a_frozen_scene_sample(monkeypatch):
    hint=guidance.SceneHint(np.array([350.,330.]),np.array([120.,-260.,75.]),True,.04,.06,.5,
                            2_000_000_000,'measured',1.2)
    shot=NS(face=None,contact_occluded=False,forecast=NS(axis_confidence=.90))
    job=NS(search=2,observing=True,occupied=False,cfg={},log=lambda *a,**kw:None,
           _previous_scene_angle=(1_800_000_000,.51))
    p=np.array([120.,-260.,113.])
    raw=np.array([110.,-232.,75.])
    monkeypatch.setattr(guidance,'top',lambda point,cfg:raw)
    def choose(current=hint,prior=hint.pixel,pos=p,at=2_040_000_000):
        return guidance.coverage_view(job,shot,current,prior,pos,at)
    for h in [replace(hint,age=.30),replace(hint,measured=False),replace(hint,uncertainty=8.)]:
        assert choose(h)[0] is h
    assert choose(at=2_300_000_000)[0] is hint
    assert choose(pos=p-[0,0,12])[0] is hint
    assert choose(prior=None)[0] is hint
    assert choose(prior=hint.pixel+4)[0] is hint
    for obj,key,value in [(shot,'face',object()),(shot,'contact_occluded',True),
            (job,'target',object()),(job,'search',1),(job,'observing',False),
            (job,'air_break_kind','static'),(job,'recheck_before_rim',True)]:
        monkeypatch.setattr(obj,key,value,raising=False)
        assert choose()[0] is hint
        monkeypatch.undo()
        monkeypatch.setattr(guidance,'top',lambda point,cfg:raw)
    probe,idx=choose()
    assert idx==0 and np.allclose(probe.world,raw) and probe.heading_confirmed
    assert np.allclose(hint.world,[120.,-260.,75.])
    assert choose()[0] is hint
    job.search=4
    nextframe=replace(hint,stamp=2_030_000_000)
    assert np.allclose(choose(nextframe)[0].world,(raw+hint.world)*.5)

def test_correct_open_grasp_only_in_command_frame():
    f=np.eye(3);center=np.array([78.,-300.,80.]);goal=center+[0.,0.,12.]
    offset=grasp_offset(f,goal+[.17,-.32,1.11],goal,goal,center,12.)
    assert np.allclose(offset-goal,[0.,0.,-.888])
    offset=grasp_offset(f,goal+[.22,.91,1.29],goal,goal,center,12.)
    assert np.allclose(offset-goal,[0.,-.6,-.95])
    # Recovery of full tracking cannot take the fingers below the safe band.
    assert 10.75<=offset[2]-center[2]<=13.
    assert grasp_offset(f,goal+[.2,-.23,.82],goal,goal,center,12.) is None
    assert grasp_offset(f,goal+[0.,0.,.55],goal+[0.,0.,1.],goal,center,12.) is None

@pytest.mark.parametrize('drift',[(.03,0.,3.),(0.,0.,-2.),(1.9,1.,.8),(np.nan,0.,1.2)])
def test_unmeasured_approach_has_no_bias(drift):
    goal=np.array([0.,0.,12.])
    assert grasp_offset(np.eye(3),goal+drift,goal,goal,np.zeros(3),12.) is None

def shoulder():
    start=np.array([[124.,-.3],[142.,-.4]])
    s=NS(source='sleeve',status='stable',stamp_ns=3,opening_delta=.001,rotation_deg=.03,
         axial_mm=-.156,lateral_mm=.01)
    x=start+np.array([[.0,.01],[-.24,.01]])
    samples=[NS(stamp=i+1) for i in range(3)]
    tr=NS(reference=(start,34.,.05,.04),allow_reference=False,jaw_offset_px=.08,prev=s,
          window=deque([(i+1,x.copy(),34.1,.06,.041,.92) for i in range(3)]))
    return tr,s,samples

def test_two_independent_ends_blurred_seam_is_not_physical_slip():
    tr,s,samples=shoulder()
    assert reg.shoulder_offset(tr,s,samples)==pytest.approx(-.0336)
    assert s.axial_mm==-.156

@pytest.mark.parametrize('bad',('jaw','frozen','late','shift','rotate','opening','roll','rigid','bad_width','nan','quality','missing'))
def test_candidate_cannot_hide_coherent_slip_or_invalid_frames(bad):
    tr,s,samples=shoulder()
    if bad=='jaw':tr.jaw_offset_px=1.
    if bad=='frozen':tr.window[1]=tr.window[0]
    if bad=='late':s.stamp_ns=0
    if bad=='shift':s.status='shift'
    if bad=='rotate':s.rotation_deg=.4
    if bad=='opening':s.opening_delta=.004
    if bad=='roll':tr.window[-1][1][1,1]+=.12
    if bad=='rigid':
        for row in tr.window:row[1][0,0]-=.24
    if bad=='bad_width':tr.window[0]=(*tr.window[0][:2],35.,*tr.window[0][3:])
    if bad=='nan':tr.window[0][1][0,0]=np.nan
    if bad=='quality':tr.window[0]=(*tr.window[0][:-1],.83)
    if bad=='missing':tr.window.popleft()
    assert reg.shoulder_offset(tr,s,samples) is None

def history():
    t=np.arange(24)*50_000_000+1_600_000_000
    z=np.linspace(.65,4.32,len(t));l=np.rint(np.linspace(32.,14.,len(t)))
    shaft=np.column_stack((t,z,l,np.full(len(t),35.)))
    exposed=[NS(stamp=u,visible_metal_px=v,source='marks',hidden=False,obstructed=False) for u,v in zip(t,l)]
    return NS(immersion=NS(shaft=shaft,lip_transition=[]),after_stroke_ns=3_500_000_000,
              seats=NS(shaft_history=exposed))

@pytest.mark.parametrize('bad',('stale','missing','reversed','frozen','occluded','printed','shift','shallow','before','incomplete','different','step'))
def test_shaft_progress_requires_current_measured_evidence(bad):
    job=history()
    assert reg.contact_series(job,1.,.08)
    assert not reg.contact_series(job,1.,.60)
    assert not reg.contact_series(job,1.,-.9)
    s=job.immersion.shaft;v=job.seats.shaft_history
    if bad=='stale':job.after_stroke_ns+=2_000_000_000
    if bad=='missing':v.clear()
    if bad=='reversed':s[10,1]-=.75
    if bad=='frozen':s[11,0]=s[10,0]
    if bad=='occluded':
        for row in v:row.obstructed=True
    if bad=='printed':s[:,2]=35.
    if bad=='shift':s[3,3]=31.
    if bad=='shallow':s[:,1]*=.65
    if bad=='before':job.after_stroke_ns=2_000_000_000
    if bad=='incomplete':job.immersion.shaft=s[:8]
    if bad=='different':
        for row in v:row.stamp+=1
    if bad=='step':s[9,2]+=5.
    assert not reg.contact_series(job,1.,.08)


def test_history_reconstruction_is_identical_to_stepwise_play():
    from r1_control.usbc.return_posture import history
    from r1_control.usbc.stroke_posture import _PLAY
    rng=np.random.default_rng(488)
    for length in (1,5,40,255,800,1100):
        for gain in (.00001,.0002,.001,.01):
            angles=np.cumsum(rng.normal(size=(length,7))*gain,axis=0)
            window=np.zeros((5,7))
            for delta in np.diff(angles,axis=0):
                window=np.clip(window+delta*1000.,-_PLAY,_PLAY)
            np.testing.assert_allclose(history(angles),window,atol=1.e-10)


def test_drive_fit_freezes_parameters_and_does_not_read_target():
    from r1_control.usbc.stroke_posture import _coefficients
    import hashlib
    from pathlib import Path
    files=Path(__file__).resolve().parents[1]
    installed=files/'src/r1_control/usbc/servo_response.json'
    replay=files.parent/'验证/本轮/非理想闭环/servo_response.json'
    assert hashlib.sha256(installed.read_bytes()).digest()==hashlib.sha256(replay.read_bytes()).digest()
    a,b=_coefficients()
    assert (a.shape,b.shape)==((35,7),(15,7))
    assert np.isfinite(a).all() and np.isfinite(b).all()


def test_handoff_is_visible_even_if_same_capture_keeps_arriving(monkeypatch):
    from r1_control.usbc import tasks
    job=tasks.Insert.__new__(tasks.Insert)
    job.last=None;job.finishing=False;job.occupied=False;job.engaged=True
    job.contact_sent=False;job._stationary_review=(1000000000,'observations')
    events=[];titles=[]
    job.log=lambda *args,**kw:events.append(args[0])
    job.phase=lambda *args:titles.append(args[1])
    monkeypatch.setattr(tasks,'time',NS(monotonic_ns=lambda:3100000000))
    for title in ('确认已啮合','复核啮合','等待腕部新帧','复核夹持'):
        job.status(title,'重复的提示',.9)
    assert titles==['可接管']
    assert events.count('takeover_available')==1
    job.finishing=True
    job.status('就位','',.94)
    assert titles[-1]=='就位'


def test_no_return_planning_for_predicted_payload_or_contact():
    from r1_control.usbc.return_approach import observation
    from r1_control.usbc.stroke_posture import select_stroke,select_pull
    opts=[(0.,np.zeros(3),np.eye(3),True)]
    job=NS(occupied=False,edge_mode=True,free_observation=lambda:True,grip_ready=lambda:True,
           cfg={'_depth_recovery':dict(source='predicted')},effort=NS(error=None))
    assert observation(job,NS(slot=False),None,None,opts,1_000_000_000) is opts
    job.free_observation=lambda:False
    job.cfg['_depth_recovery']['source']='verified_extraction'
    assert observation(job,NS(slot=False),None,None,opts,1_000_000_000) is opts
    dummy=NS(compliance=None)
    assert select_stroke(dummy,{},0.,lambda:None,None) is dummy
    assert select_pull(dummy,{},None,0.,lambda:None,None) is dummy
    with pytest.raises(RuntimeError,match='operator'):
        def stop():
            raise RuntimeError('operator')
        select_stroke(dummy,{},0.,stop,None)


@pytest.mark.parametrize('candidate,keep',[
    ((.28,.29,.32,.28,.84),True),
    ((.35,.36,.43,.35,.31),True),
    ((.15,.17,.19,.18,.17),False),
    ((.17,.18,.22,.13,.42),False),
    ((.18,.20,.20,.13,float("nan")),True)])
def test_preserve_line_compares_the_actual_rim_window(monkeypatch,candidate,keep):
    from r1_control.usbc import aperture_drift as prediction
    horizon=NS(base=(None,None,np.array([0.,0.,75.])))
    path=NS(compliance=NS(carrier=horizon),samples=np.zeros((10,3,7)),
            calibrated_tool=np.eye(4),axis=np.array([0.,0.,1.]))
    inputs=iter([np.array([.18,.20,.24,.16,.93]),np.array(candidate)])
    monkeypatch.setattr(prediction,'expected',lambda *args:next(inputs))
    assert prediction.preserve_line(path,path,np.zeros((5,7))) is keep

def test_cold_start_does_not_grant_directional_hysteresis():
    from r1_control.usbc.stroke_posture import _history
    from threading import Lock
    ticks=[(k*.01,np.ones(7)*k*.00004,np.ones(7)*.004) for k in range(95)]
    n=np.array([0.,0.,1.]);x=ticks[-1][1]
    monitor=NS(trace=NS(references=ticks,lock=Lock(),stage='press',error=None),
               carrier=NS(base=(n*6.,None,n,None,n)))
    route=NS(compliance=monitor,measured_start=x+.0008,start=x,axis=n,kind='MoveL',
             protect=True,done=False,elapsed=0.,departing=False,free_alignment=False,
             micro_step=None,entry_rejected=None,entry_gate=None)
    cfg={'seat_depth_mm':5.5,'_lateral_monitor':monitor}
    assert _history(route,cfg,.95) is None
    monitor.trace.references=[(k*.01,x+(94-k)*.00035,np.zeros(7)) for k in range(95)]
    assert _history(route,cfg,.95).shape==(5,7)
    assert _history(route,cfg,1.25) is None


@pytest.mark.parametrize('field,value',[
    ('side',-.061),('side',.048),('separation',.54),('separation',.82),
    ('hidden',True),('obstructed',True),('seated',True),('stamp',1)])
def test_continuation_has_no_planning_commit_disagreement(field,value):
    from r1_control.usbc.insertion_guard import continuation_frames
    rows=[NS(stamp=1_000_000_000+i*40_000_000,obstructed=False,hidden=False,seated=False,
             span=165.,side=.025,separation=.61,shadow=.10) for i in range(3)]
    assert continuation_frames(rows,1_100_000_000)
    setattr(rows[1],field,value)
    assert not continuation_frames(rows,1_100_000_000)

def test_entry_review_exposes_takeover_and_releases_the_label(monkeypatch):
    from r1_control.usbc import tasks
    job=tasks.Insert.__new__(tasks.Insert)
    job.last=None;job.finishing=False;job.occupied=False;job.engaged=True
    job.recheck_before_rim=True
    messages=[];events=[]
    job.phase=lambda *args:messages.append(args[1])
    job.log=lambda e,**k:events.append(e)
    t=NS(ns=1_000_000_000)
    monkeypatch.setattr(tasks,'time',NS(monotonic_ns=lambda:t.ns))
    job.status('复核入口','等待外露',.8)
    t.ns+=2_100_000_000
    job.status('复核入口','等待外露',.8)
    job.status('复核入口','等待外露',.8)
    job.recheck_before_rim=False
    job.status('重新对中','已确认外露',.8)
    assert messages==['复核入口','可接管','重新对中']
    assert events.count('takeover_available')==1

