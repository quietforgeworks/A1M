"""Counterfactual seat tests. Reuse an actual synthetic closed-loop observation.
One independent piece of evidence is corrupted at a time for direction testing.
No I/O, no release or changes to the real workbench configuration.
"""
from copy import copy,deepcopy
from dataclasses import replace
from collections import deque
from types import SimpleNamespace as NS
import numpy as np
import pytest
from test_rt123_removal_cycle import Extraction, tasks


@pytest.fixture(scope="module")
def captured():
    class AtRim(Exception):pass
    state=[]
    with pytest.MonkeyPatch.context() as mp:
        sim=Extraction(mp,'cycle_conflict',501)
        def at_rim(job,tip,face,stamp):
            state.append((job,tip,face,stamp,sim.monotonic_ns()))
            raise AtRim
        sim.click('remove')
        sim.sleep(.40)
        with pytest.MonkeyPatch.context() as hook:
            hook.setattr(tasks.Insert,"verify_seat",at_rim)
            with pytest.raises(AtRim):sim.click('insert')
        assert len(state)==1
        yield state[0]


def replica(captured):
    base,tip,face,stamp,now=captured
    j=copy(base)
    j.seats=deepcopy(base.seats)
    j.last_effort=deepcopy(base.last_effort)
    j.slip_mm=base.slip_mm.copy()
    j.tr=NS(latest=copy(base.tr.latest))
    j.tr.latest.seat=j.seats.samples[-1]
    j.tr.latest.face=deepcopy(base.tr.latest.face)
    return j,tip.copy(),deepcopy(face),stamp,now


def test_projection_requires_the_same_window_and_expires(captured):
    j,tip,face,stamp,now=replica(captured)
    assert not j.seats.seated_frames(now)
    assert not any(s.flush for s in j.seats.samples)
    before=list(j.seats.samples)
    assert j.verify_seat(tip,face,stamp)
    assert j.seats.seated_frames(now)
    assert list(j.seats.samples)==before
    assert not j.seats.seated_frames(now+100_000_001)
    j.seats.add(None)
    assert not j.seats.seated_frames(now)


@pytest.mark.parametrize("case",["outside","partial","deep","almost","too_deep","plate_lateral",
    "plate_rise","tilted","tip_lateral","coupled","slip","lateral_slip","missing_grip",
    "overload","high_tail","stale_motor","occlusion","metal","fake_seam",
    "static_metal","reverse_trend","missing_pair","bad_pair","bad_shoulder",
    "shifted_pixel","edge_as_hint","missing_pose","wrong_pose","post_stale","low_quality",
    "no_travel","untrusted_sleeve","moving","wrong_cam","contact_recovery"])
def test_no_new_release_if_any_independent_evidence_conflicts(captured,case):
    j,tip,face,stamp,now=replica(captured)
    normal=j.baseline[-1]
    def change(**updates):
        j.seats.samples[-1]=replace(j.seats.samples[-1],**updates)
        j.tr.latest.seat=j.seats.samples[-1]
    if case in ('outside','partial','deep','almost','too_deep'):
        depth=dict(outside=-.30,partial=2.7,deep=4.75,almost=5.23,too_deep=5.8)[case]
        tip[:]=j.baseline[2]-normal*depth
        j.last_effort["axial_travel_mm"]=depth+float((j.baseline[0]-j.baseline[2])@normal)
    elif case=='plate_lateral':face.xyz[0]+=.35
    elif case=='plate_rise':face.xyz[2]+=.28
    elif case=='tilted':face.angle+=np.deg2rad(1.)
    elif case=='tip_lateral':tip[0]+=.35
    elif case=='coupled':j.coupled_shift=np.array([1.,0.,0.])
    elif case=='slip':j.slip_mm[0]+=.33
    elif case=='lateral_slip':j.slip_mm[1]+=.12
    elif case=='missing_grip':j.grip_slip=replace(j.grip_slip,status='unknown')
    elif case=='overload':j.last_effort.update(peak_nm=.88)
    elif case=='high_tail':j.last_effort.update(tail_nm=.48)
    elif case=='stale_motor':j.last_effort.update(max_gap_ms=50.)
    elif case=='occlusion':change(obstructed=True)
    elif case=='metal':change(visible_metal_px=4.)
    elif case=='fake_seam':j.seats.exposures=deque(s for s in j.seats.exposures if s.stamp*1.e-9<j.effort.onset)
    elif case=='static_metal':
        j.seats.exposures=deque(replace(s,visible_metal_px=33.) for s in j.seats.exposures)
    elif case=='reverse_trend':j.seats.exposures.reverse()
    elif case=='missing_pair':j.tr.latest.face.edge=None
    elif case=='bad_pair':j.tr.latest.face.edge[0]+=[5.,3.]
    elif case=='bad_shoulder':change(center=j.seats.samples[-1].center+3.)
    elif case=='shifted_pixel':change(side=j.seats.samples[-1].side+.02)
    elif case=='edge_as_hint':j.tr.latest.face.recenter_only=True
    elif case=='missing_pose':j.exposure_pose=lambda s:None
    elif case=='wrong_pose':j.exposure_pose=lambda s:np.zeros(7)
    elif case=='post_stale':j.after_stroke_ns=stamp+1
    elif case=='low_quality':change(sleeve_quality=.52)
    elif case=='no_travel':j.last_effort.update(axial_travel_mm=.1)
    elif case=='untrusted_sleeve':j.grip_slip=replace(j.grip_slip,confidence=.42)
    elif case=='moving':j.arm=NS(read=lambda:dict(captured[0].arm.read(),motion_active=True))
    elif case=='wrong_cam':j.tr.latest.cam=object()
    elif case=='contact_recovery':j.recovering=True
    else:raise AssertionError(case)
    assert not j.verify_seat(tip,face,stamp)
    assert j.seats._verified_window is None
