"""Offline-only contract between the macOS inspector, settings and controller."""
import pytest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from dataclasses import asdict
from r1_control.usbc.preferences import RunOptions,PreviewOptions,run_settings
from r1_control.usbc.geometry_usb import profile
from r1_control import desktop_bridge as db,arrival

@pytest.mark.parametrize('bad',[0,-1,False,'2.0',True,5.01,.199,float('nan'),float('inf'),10**200])
def test_run_speed_is_finite_and_in_range(bad):
    with pytest.raises(ValueError):run_settings({'feed':bad})

@pytest.mark.parametrize(('name','value'),[
    ('trial_entry_mm',.501),('trial_entry_mm',0.),('trial_entry_mm',True),
    ('converge_mm',.81),('converge_mm',float('nan')),('converge_mm',.5),
    ('use_symmetry',1),('insert_cap_mm_s',6.05),('insert_cap_mm_s',None),
    ('insert_cap_mm_s',2.9),('tip_mm',800),('_rolling_gate',{}),('force',150)])
def test_no_unrecognized_or_unsafe_overrides(name,value):
    values=asdict(RunOptions())
    values[name]=value
    with pytest.raises(ValueError):run_settings(dict(feed=2,usbOptions=values))

def test_job_snapshot_is_private_and_keeps_controller_and_dimensions():
    values=asdict(RunOptions(.3,.7,4.,False))
    v,opt=run_settings(dict(feed=1.25,usbOptions=values))
    cfg=profile()
    original=profile()
    saved=opt.apply(cfg)
    values['use_symmetry']=True
    assert v==1.25 and cfg['insert_cap_mm_s']==4. and saved['use_symmetry'] is False
    assert cfg==original|saved and profile()==original
    assert run_settings({'feed':2})[1]==RunOptions()
    assert original['trial_entry_mm']==.5 and original['converge_mm']==.8

def test_preview_only_updates_renderer_and_has_no_control_path(monkeypatch):
    d=object.__new__(db.Desktop);d.usb=NS(preview_options=PreviewOptions())
    original=asdict(d.usb.preview_options)
    d.submit(dict(action='previewOptions',preview=original|dict(detail=False)))
    assert not d.usb.preview_options.detail and d.usb.preview_options.forecast
    errors=[];monkeypatch.setattr(db,'emit',lambda **x:errors.append(x))
    d.submit(dict(action='previewOptions',preview={'control':1}))
    assert 'previewError' in errors[0] and not d.usb.preview_options.detail

def test_protection_sync_includes_existing_arrival_and_caps(monkeypatch):
    monkeypatch.setattr(db.protection,'read_values',lambda p:db.protection.defaults|{'temp':63})
    v=db.panel_state(arrival.Tolerance(.85,1.25))
    assert (v['panel']['temp'],v['panelMaximum']['temp'],v['mm'],v['deg'])==(63,70,.85,1.25)

@pytest.mark.parametrize('current',['usbInsert','usbRemove','enable','ai','disconnect','move','beginGuide'])
def test_jaw_changes_rejected_during_motion(monkeypatch,current):
    from threading import Lock
    d=object.__new__(db.Desktop)
    d.active_action=current;d.switch=Lock()
    written=MagicMock();errors=[]
    monkeypatch.setattr(db.protection,'save_jaw_speed',written)
    monkeypatch.setattr(db,'emit',lambda **x:errors.append(x))
    d.submit(dict(action='jawSpeed',percent=70))
    assert not written.called and errors[0]['jawSpeedError']

@pytest.mark.parametrize('outcome',['STOP_NOT_CONFIRMED','FEEDBACK_SHOWS_MODE_0_AND_STILL','FEEDBACK_STALE'])
def test_disconnect_requires_exact_fresh_feedback(monkeypatch,outcome):
    d=object.__new__(db.Desktop)
    d.arm=object();d.op=MagicMock()
    d.op.stop_receipt.return_value={'outcome':outcome}
    d.release_closed=lambda:setattr(d,'arm',None)
    events=[];monkeypatch.setattr(db,'emit',lambda **x:events.append(x))
    d.disconnect()
    assert events[0]==dict(stopConfirmed=outcome=='FEEDBACK_SHOWS_MODE_0_AND_STILL',controlReleased=True)
    d.op.stop.assert_called_once()
    d.op.stop_receipt.assert_called_once()
