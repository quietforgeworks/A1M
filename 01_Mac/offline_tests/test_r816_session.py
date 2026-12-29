"""Race tests. Real lock ordering and local queues, no devices or live user settings."""
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from threading import Event,Lock,RLock
import pytest
from r1_control import desktop_bridge as db,manual_session,operator_native as op
from r1_control.recording_session import RecordingSession

class Tape:
    def __init__(self,dest,callback,*,autostart):
        assert not autostart
        self.done=callback;self.stops=0
    def start(self):pass
    def stop(self):self.stops+=1

def test_recorder_start_failure_does_not_resurrect_session():
    class Error(Tape):
        def start(self):self.done('error','bad codec')
    session=RecordingSession();log=[]
    session.start(Error,None,lambda **r:log.append(r),ready=True)
    assert session.current is None
    assert [v['recordingStatus'] for v in log]==['recording','error']
    session.stop(lambda **r:log.append(r))
    assert log[-1]['recordingStatus']=='error'
    session.start(lambda *a,**k:(_ for _ in ()).throw(OSError('disk')),None,lambda **r:log.append(r),ready=True)
    assert log[-1]['recordingStatus']=='error' and session.current is None

def test_record_stop_callback_can_finish_during_emit():
    session=RecordingSession();log=[]
    def send(**r):
        log.append(r)
        if r['recordingStatus']=='saving':session.current.done('done','verified')
    session.start(Tape,None,send,ready=True)
    a=session.current
    session.stop(send)
    assert a.stops==0 and session.current is None
    assert log[-1]['recordingMessage']=='verified'

def test_recorder_stop_idempotence_and_late_callback_from_older_writer():
    session=RecordingSession();log=[]
    def send(**r):log.append(r)
    session.start(Tape,None,send,ready=False)
    assert log[-1]['recordingStatus']=='error'
    session.start(Tape,None,send,ready=True)
    a=session.current
    session.stop(send);session.stop(send)
    assert a.stops==1
    a.done('done','file.zip')
    session.start(Tape,None,send,ready=True)
    b=session.current
    a.done('error','late')
    assert session.current is b and b is not a and log[-1]['recordingStatus']=='recording'

def state(mode='cartesian',opening=.4):
    return dict(mode=mode,gripper=dict(opening=opening,speed_percent=100,active=True,
             mode=1,stamp_ns=2,fault=False,dq_rad_s=0.),joints=[dict(mode=1,stamp_ns=2,dq_rad_s=0.) for _ in range(7)],
             gravity_comp=True,gravity_scale=1.,fault='',stop_unconfirmed=False,stream_blocked=False,
             motion_active=False,stale_channels=[])

def desktop(monkeypatch):
    monkeypatch.setattr(db,'Tracker',NS)
    monkeypatch.setattr(db.hw,'LeaseLock',lambda:None)
    d=db.Desktop()
    d.kind='manual';d.arm=MagicMock();d.arm._lock=RLock();d.arm._stop_unconfirmed=None
    d.arm.config.soft_start_s=0.
    d.calibration_ok=True
    d.op=MagicMock();d.op.sealed=False;d.op.last_move=None
    d.op.feedback.side_effect=lambda **kw:(state('guide' if d.kind=='guide' else 'cartesian'),(1,)*7)
    d.out=[];d.done=Event()
    def record(**r):
        d.out.append(r)
        if r.get('done'):d.done.set()
    monkeypatch.setattr(db,'emit',record)
    monkeypatch.setattr(db.protection,'inspect_panel',lambda:dict(panelRepairRequired=False))
    return d

@pytest.mark.parametrize('barrier',['switch','after'])
def test_pause_at_guide_entry_reaches_verified_hold_once(monkeypatch,barrier):
    d=desktop(monkeypatch)
    reached=Event();resume=Event()
    def mode(m):
        if m==db.ControlMode.GUIDE and barrier=='switch':reached.set();assert resume.wait(2)
    d.arm.set_mode.side_effect=mode
    def phase(code,*args):
        if code=='guide' and barrier=='after':reached.set();assert resume.wait(2)
    monkeypatch.setattr(db,'phase',phase)
    def receipt(read,pred,**k):
        s,_=read();assert pred(s);return s
    monkeypatch.setattr(op,'settling_receipt',receipt)
    d.submit(dict(action='beginGuide',confirmed=True))
    assert reached.wait(2)
    d.submit(dict(action='stop'));resume.set()
    assert d.done.wait(3)
    assert d.kind=='manual' and d.block is False and d.gate.locked() is False
    assert d.arm.set_mode.call_count==2 and d.out[-1]['completedAction']=='endGuide'
    assert sum(bool(r.get('done')) for r in d.out)==1

def test_failed_guide_receipt_requires_explicit_new_feedback(monkeypatch):
    d=desktop(monkeypatch);d.kind='guide'
    monkeypatch.setattr(op,'settling_receipt',MagicMock(side_effect=TimeoutError()))
    d.submit(dict(action='endGuide'))
    assert d.done.wait(2)
    assert d.kind=='manual' and d.block and d.hold_review=='guide'
    assert d.out[-1]['blocked'] and d.out[-1]['revision']==1
    d.done.clear();d.submit(dict(action='move',xyz=[0]*3,angles=[0]*3))
    assert d.done.wait(2)
    d.op.move.assert_not_called()
    d.done.clear();d.submit(dict(action='resume'))
    assert d.done.wait(2) and d.block
    monkeypatch.setattr(op,'settling_receipt',lambda fn,pred,**kw:state())
    d.done.clear();d.submit(dict(action='resume'))
    assert d.done.wait(2) and not d.block and d.hold_review==''

@pytest.mark.parametrize('direction',[20.,90.])
@pytest.mark.parametrize('ready',[True,False])
def test_manual_cancel_freezes_in_correct_direction(monkeypatch,direction,ready):
    d=desktop(monkeypatch)
    d.op.feedback.side_effect=lambda **kw:(state(),(1,)*8)
    monkeypatch.setattr(manual_session,'AISession',lambda *a:NS(jaw=MagicMock(side_effect=RuntimeError("现场已取消"))))
    if ready:
        def check(read,quiet,**kw):
            q,_=read();assert quiet(q);return q
    else:check=MagicMock(side_effect=TimeoutError())
    monkeypatch.setattr(manual_session,'settling_receipt',check)
    with pytest.raises(RuntimeError):manual_session.manual_jaw(d,direction)
    assert d.block== (not ready)
    assert d.hold_review==('' if ready else 'jaw')
    assert d.arm.freeze_opening.called==(direction>40)
    assert d.arm.freeze_closing.called==(direction<40)
    d.arm.stop_gripper.assert_not_called()

def test_second_remove_after_high_hold_rejected_before_dispatch(monkeypatch):
    d=desktop(monkeypatch);d.next_action='usbInsert'
    with pytest.raises(RuntimeError,match='高位'):d.usb_task({'action':'usbRemove'})
    assert d.next_action=='usbInsert'

def test_no_unreviewed_reconnect(monkeypatch):
    d=desktop(monkeypatch);d.reconnect_review=True;d.arm=None;d.connect=MagicMock()
    d.submit(dict(action='connect'))
    assert d.done.wait(2);d.connect.assert_not_called()
    d.done.clear();d.submit(dict(action='connect',reviewed=True))
    assert d.done.wait(2);d.connect.assert_called_once()
    assert not d.reconnect_review

