"""No USB. Use the same rev488 enable, SDK recovery and first working pose."""
import numpy as np
import pytest
from test_rt123_native import host,Clock,Operator,rev123_startup
from r1_control import startup_motion as motion
from r1_control.usbc.geometry_usb import tip_pose,profile
from r1_control.usbc.departure import needs_departure

# Seven positions from the 24 Dec tuning IDLE log. Only the angle vector
# is reused. Mode-zero feedback and all timings are provided by the mock bus.
PARK=np.degrees([.5236,-.0409,.0438,-.0127,.2276,-.6127,.1123])
CASES=[PARK,np.zeros(7),[30,-2.34,2.5,-.73,13.,-41.1,6.4],[0,-2.3,0,-.7,0.,-41.,0.]]

def start(angles,monkeypatch):
    arm,bus=host(np.asarray(angles))
    clock=Clock(arm,bus)
    monkeypatch.setattr(rev123_startup,'time',clock)
    monkeypatch.setattr(motion,'time',clock)
    op=Operator(arm)
    op.activate(recover=True)
    return arm,bus,clock,op

@pytest.mark.parametrize('pose',CASES)
def test_idle_and_native_recovery_are_distinct_from_operator_unfold(pose,monkeypatch):
    arm,bus,clock,op=start(pose,monkeypatch)
    assert motion.folded(np.radians(pose))
    assert op.startup_receipt['sdk_axes']==(2,4)
    expected=np.around(np.radians(pose),12)
    expected[1]=expected[3]=.02
    np.testing.assert_allclose(bus.q,expected,atol=1e-9)
    assert arm.mode.value=='cartesian' and arm._rt.allow_departure
    prior=bus.q.copy()
    clock.sleep(.16)
    np.testing.assert_allclose(bus.q,prior,atol=1.e-8)
    first=len(bus.log)
    motion.unfold(op,lambda:False,lambda *a:None)
    assert not needs_departure(np.degrees(bus.q))
    assert not arm._rt.allow_departure
    assert arm._cartesian_trajectory is None
    assert tip_pose(np.degrees(bus.q),profile())[0][2]>=108.
    np.testing.assert_allclose(op.park,bus.q)
    q=np.array([[v.q for v in frame] for frame in bus.log[first:]])
    dq=np.array([[v.dq for v in frame] for frame in bus.log[first:]])
    assert np.min(np.diff(q[:,[1,3]],axis=0))>=-1.e-8
    assert np.max(abs(dq))<=.16+1.e-6
    assert np.all(q>arm.kin.lower_limits) and np.all(q<arm.kin.upper_limits)
    with pytest.raises(RuntimeError):motion.unfold(op,lambda:False,lambda *a:None)

def test_cancel_unfold_does_not_release_or_replay(monkeypatch):
    a,b,c,op=start(PARK,monkeypatch)
    t=c.monotonic()
    with pytest.raises(RuntimeError,match='已取消'):
        motion.unfold(op,lambda:c.monotonic()-t>.25,lambda *a:None)
    assert a._cartesian_trajectory is None
    # The mock bus command can be one tick ahead of its last measured
    # snapshot. A requested hold must latch that measurement, never move
    # onward to the pending goal or replay the former reference.
    latched=np.array([j.q for j in a._snapshot.arm])
    sent=b.q.copy()
    assert np.max(abs(latched-sent))<=.16*.01+1e-8
    count=len(b.log);c.sleep(.25)
    assert a.mode.value=='cartesian'
    for frame in b.log[count:]:
        np.testing.assert_allclose([v.q for v in frame],latched,atol=1.e-7)
    np.testing.assert_allclose(b.q,latched,atol=1.e-7)
    assert 'unfold' not in op.startup_receipt

def test_no_motion_skips_geometry_and_fake_sensors_rejected(monkeypatch):
    from r1_control.rev123_startup import actual_plan
    monkeypatch.setattr(motion,'validate',lambda *a,**kw:pytest.fail('no startup motion'))
    motion.check_native(actual_plan(PARK,PARK,.42))
    assert not motion.folded(np.array([np.nan]*7))

def test_folded_reverse_or_new_intersection_rejected():
    a=np.deg2rad(PARK)
    b=a.copy();b[1]=.02;b[3]=.02
    with pytest.raises(ValueError):motion.validate(np.linspace(b,a,32),.5,launch=True)
    goal=np.array([-151.66041,-2.47889,-10.40718,180.08141,94.68596,-2.41875,-4.80578])
    with pytest.raises(ValueError):
        motion.validate(np.linspace(np.radians(goal),np.radians(goal+[0.,1.,0.,-.2,0.,0.,0.]),35),.4,launch=True)
    with pytest.raises(ValueError):motion.validate(np.array([a,a*2]),.5,launch=False)
    with pytest.raises(ValueError):motion.validate(np.full((32,7),np.nan),.5,launch=False)

