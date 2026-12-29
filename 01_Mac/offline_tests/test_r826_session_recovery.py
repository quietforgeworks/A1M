from types import SimpleNamespace

import numpy as np

from r1_control import initial_pose as wp
from r1_control.usbc import mating
from r1_control.usbc.face_datum import FaceDatum
from r1_control.usbc.geometry_usb import Target
from test_r816_initial_pose import desktop, send


def test_axial_watch_uses_the_committed_outline_datum():
    target = Target(np.array([[0.,0.,74.], [0.,20.,74.], [40.,0.,74.],
                              [40.,20.,74.], [20.,10.,74.]]), False)
    datum = FaceDatum()
    datum.corrections.extend(((10,.40,target.xyz), (20,.44,target.xyz)))
    job = SimpleNamespace(face_datum=datum,cfg={'_outline_datum': True},
                          engaged=False,contact_sent=False)
    committed = mating.final_target(job,target,25)
    job.engaged = True
    job.stroke_outline_shift = committed.outline_shift_mm
    datum.corrections.clear()
    np.testing.assert_allclose(mating.final_target(job,target,1_000_000_000).xyz,committed.xyz)
    assert mating.final_target(job,committed,1_000_000_000) is committed


def test_stow_replans_on_rejected_start_without_disconnecting_early(monkeypatch,tmp_path):
    desk,bus,_,output = desktop(monkeypatch,tmp_path,wp.INITIAL_DEG)
    try:
        send(desk,'enable',recoverOnly=True,confirmed=True)
        original = wp._follow
        receipts = []
        calls = 0

        def reject_once(*args,**kwargs):
            nonlocal calls
            calls += 1
            return False if calls==1 else original(*args,**kwargs)

        monkeypatch.setattr(wp,'_follow',reject_once)
        monkeypatch.setattr(desk,'disconnect',lambda:receipts.append(bus.q.copy()))
        send(desk,'stowDisconnect',confirmed=True)
        assert calls>=2
        assert len(receipts)==1,output
        np.testing.assert_allclose(np.degrees(receipts[0]),wp.STOW_DEG,atol=.01)
    finally:
        desk.usb.close()
