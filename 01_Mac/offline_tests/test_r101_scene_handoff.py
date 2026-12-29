"""No hardware. Recheck after a moved target cannot authorize a contact chase."""
from types import SimpleNamespace as NS
from unittest.mock import Mock
from threading import Lock
import numpy as np
import pytest
from r1_control.usbc import scene_transfer as transfer,free_entry
from test_r832_transfer import setup_job,packet

def stopped():
    j=setup_job()
    j.engaged=j.single_stroke=True
    j.free_observation=lambda:False
    j.corrected_tip=lambda p,r:p
    j.baseline=(j.pose()[1],np.eye(3),j.target.xyz,0.,np.array([0.,0.,1.]))
    j.contact_sent=j.hold_for_contact=j.axial_latched=j.crossed_rim=False
    j.stroke_stage=0;j.contact_start=None
    j.recheck_before_rim=True;j._scene_recheck_ns=1_100_000_000
    j.free_bias=np.zeros(7)
    j.air_break_kind='lateral'
    shots=[packet(j.d.cam,1_200_000_000+i*40_000_000,(452,342)) for i in range(3)]
    for shot in shots:
        shot.seat=None;shot.held=None;shot.sleeve=None
    return j,shots

@pytest.mark.parametrize("case",['crossed_rim','contact_sent','hold_for_contact','axial_latched','entry',
                                 'command','stale','camera','feedback','vision','hand','prior','shortened','grip'])
def test_recheck_stays_on_hold_without_new_free_views(monkeypatch,case):
    j,shots=stopped()
    if case in ('crossed_rim','contact_sent','hold_for_contact','axial_latched'):setattr(j,case,True)
    if case=='entry':j.stroke_stage=1
    if case=='command':j.arm.commanded_tip.return_value=j.target.xyz.copy()
    if case=='stale':shots[-1].forecast.observed=False
    if case=='camera':shots[-1].cam=object()
    if case=='prior':j._scene_recheck_ns=shots[1].wrist.ns
    if case=='feedback':j.effort.error='fault'
    if case=='grip':j.grip_ready=lambda:False
    class Metal:
        confidence=.95
        def __getitem__(self,i):return np.array([915.,520.])
    for s in shots:
        s.held=Metal()
        s.sleeve=NS(shoulder_observed=True,shoulder=np.array([915.,488.]),confidence=.92)
        s.wrist.image=np.zeros((1080,1920,3),dtype=np.uint8)
    if case=='vision':shots[-1].held=None
    if case=='shortened':shots[-1].sleeve.shoulder[1]=510.
    if case=='hand':shots[0].contact_occluded=True
    j.exposure_pose=lambda stamp:np.zeros(7)
    j.tr.prediction=object()
    old=j.target
    assert transfer.relocated(j,shots,1_300_000_000)
    assert j.target is old and j._scene_recheck_ns and j.tr.prediction is None
    j.arm.go.assert_not_called()
    j.reacquire.assert_not_called()

def test_load_after_stop_still_prevents_lift(monkeypatch):
    from r1_control.usbc import torque
    j,shots=stopped()
    j.arm.read.return_value=dict(motion_active=False,cartesian_trajectory_active=False,
        j2_blocked=False,joints=[dict(dq_rad_s=0.) for _ in range(7)])
    j.effort=NS(error=None,lock=Lock(),kin=NS(gravity_torque=lambda q:np.zeros(7)),
        samples=[(1.17+i*.01,np.zeros(7),np.r_[.8,np.zeros(7)]) for i in range(14)])
    monkeypatch.setattr(torque,'tool_projection',lambda q,n,c:(np.zeros(3),np.r_[1.,np.zeros(6)]))
    monkeypatch.setattr(transfer,'_free',lambda *a,**kw: True)
    assert not free_entry.unloaded(j,1.3,force=True)
    assert transfer.relocated(j,shots,1_300_000_000)
    j.reacquire.assert_not_called()
    j.arm.go.assert_not_called()

@pytest.mark.parametrize('block',['normal','hand','short','crossed','tip','jam','entered','unpaired','hold'])
def test_only_an_exposed_tip_has_air_classification(block):
    j,shots=stopped()
    j.recheck_before_rim=False
    s=shots[-1]
    s.seat=NS(obstructed=False,entering=False,hidden=False,seated=False,visible_metal_px=32.,sleeve_quality=.96)
    face=NS(xyz=j.target.xyz+[35.,0.,0.])
    p=j.pose()[1].copy()
    if block=='hand':s.contact_occluded=True
    if block=='short':s.seat.visible_metal_px=15.
    if block=='crossed':j.crossed_rim=True
    if block=='tip':p[2]=j.target.xyz[2]+2.2
    if block=='jam':j.effort.error='fault'
    if block=='entered':s.seat.entering=True
    if block=='unpaired':j.free_bias=None
    if block=='hold':j.hold_for_contact=True
    assert transfer.outside_shift(j,s,p,p,face,j.target.xyz,j.baseline[-1])==(block=='normal')

