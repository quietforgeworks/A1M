"""Post-pull optical gating checks. Fake clocks and read-only observations only."""
from dataclasses import replace
from types import SimpleNamespace as Obj

import numpy as np
import pytest

from r1_control.usbc import removal
from r1_control.usbc.insertion_guard import Blocked
from r1_control.usbc.pull_evidence import refresh_exposure, refresh_grip
from r1_control.usbc.slip import Slip

MS = 1_000_000


def row(ms, metal=True, *, initial=False):
    z = -5.5 if initial else 6.5
    stamp = ms * MS
    return removal.PullReading(stamp, np.array([0., 0., z]), np.zeros(3),
                               170. if initial else 150.,
                               Slip('stable', stamp_ns=stamp, confidence=.9), metal, z)


class Job:
    """No motion API. Any unanticipated write makes the test fail."""
    def __init__(self, monkeypatch):
        self.now = 1080
        monkeypatch.setattr(removal, 'time', self)
        self.cam = object()
        self.d = Obj(cam=self.cam)
        self.tr = Obj(latest=self.shot(1000))
        self.start = row(100, False, initial=True)
        self.n = np.array([0., 0., 1.])
        self.clear = False
        self.effort = Obj(error=None)
        self.monitor = Obj(check=lambda t: None, buffer=[(0, .09, 6.5)] * 6)
        self.state = dict(joints=[dict(dq_rad_s=0.) for _ in range(7)],
                          motion_active=False, cartesian_trajectory_active=False,
                          gripper=dict(active=True, mode=1, opening=.03, goal_opening=0.,
                                       grasping=True, tau_nm=-.55))
        self.arm = Obj(poll=lambda: None, read=lambda: self.state)
        self.readings = [row(1040 + 40 * i) for i in range(12)]
        self.events = []
        self.requests = 0
        self.mutate = lambda shot: None

    def monotonic_ns(self):
        return self.now * MS

    def monotonic(self):
        return self.now / 1000.

    def shot(self, ms):
        return Obj(cam=self.cam, wrist=Obj(ns=ms * MS, generation=1),
                   seat=Obj(stamp=ms * MS, obstructed=False, entering=False, hidden=False,
                            seated=False, separation=.94), live=lambda: True)

    def next_pull_frame(self, stamp, deadline):
        assert self.monotonic() < deadline
        self.requests += 1
        self.now += 40
        out = self.shot(self.now - 80)
        self.mutate(out)
        return out

    def reading(self, shot, wait):
        assert wait
        return self.readings[self.requests - 1]

    def log(self, event, **values):
        self.events.append((event, values))


@pytest.fixture
def job(monkeypatch):
    return Job(monkeypatch)


def window(pattern='011'):
    return tuple(row(ms, flag == '1') for ms, flag in zip((920, 960, 1000), pattern))


@pytest.mark.parametrize(('pattern', 'count'), [('011', 1), ('001', 2), ('101', 2), ('110', 3)])
def test_overlapping_windows_need_three_consecutive_current_metal_readings(job, pattern, count):
    out = refresh_exposure(job, window(pattern))
    assert len(out) == 3 and all(r.metal for r in out)
    assert job.requests == count
    assert [s.stamp // MS for s in out] == [920 + count * 40, 960 + count * 40, 1000 + count * 40]
    assert len(job.events) == 1 and job.events[0][0] == 'pull_optical_refresh'


@pytest.mark.parametrize('pattern', ('111', '000', '01'))
def test_no_poll_on_already_confirmed_or_missing_exposure(pattern):
    old = window(pattern)
    assert refresh_exposure(None, old) is old


def test_nonconsecutive_positive_detections_do_not_count(job):
    job.readings = [replace(v, metal=bool(i % 2)) for i, v in enumerate(job.readings)]
    old = window()
    assert refresh_exposure(job, old) is old
    assert job.requests <= 12 and job.now <= 1580 and not job.events


@pytest.mark.parametrize('kind', (
    'loaded', 'rising', 'sideways', 'tool_drift', 'slip', 'lost', 'rotation',
    'unknown', 'wrong_stamp', 'bad_gap', 'axial', 'too_short', 'span', 'nan',
    'positive_shock', 'negative_shock', 'dropped', 'camera', 'generation',
    'future', 'stale', 'replayed', 'old_seat', 'entering', 'obstructed',
    'hidden', 'seated', 'blocked_face', 'missing_seat', 'missing_reading',
    'slip_lateral', 'jitter', 'overshoot', 'no_motion', 'stalled', 'outage'))
def test_never_promote_an_unsafe_or_incomplete_window(job, kind):
    old = window()
    first = job.readings[0]
    if kind == 'loaded':
        job.state['gripper']['active'] = False
    elif kind == 'rising':
        job.readings[0] = replace(first, face=np.array([0., 0., .81]))
    elif kind == 'sideways':
        job.readings[0] = replace(first, face=np.array([2.51, 0., 0.]))
    elif kind == 'tool_drift':
        job.readings[0] = replace(first, tool=np.array([.86, 0., 6.5]))
    elif kind in ('slip', 'lost', 'unknown'):
        job.readings[0] = replace(first, slip=replace(first.slip, status=kind))
    elif kind == 'rotation':
        job.readings[0] = replace(first, slip=replace(first.slip, rotation_deg=1.11))
    elif kind == 'wrong_stamp':
        job.readings[0] = replace(first, stamp=0)
    elif kind == 'bad_gap':
        job.readings[0] = replace(first, gap=3.99)
    elif kind == 'axial':
        job.readings[0] = replace(first, slip=replace(first.slip, axial_mm=.81))
    elif kind == 'too_short':
        job.start = replace(job.start, tool=np.array([0., 0., 1.]))
    elif kind == 'span':
        job.readings[0] = replace(first, span=169.)
    elif kind == 'nan':
        job.readings[0] = replace(first, span=np.nan)
    elif kind in ('positive_shock', 'negative_shock'):
        job.monitor.buffer[-1] = (0., .48 if kind.startswith('positive') else -.48, 6.5)
    elif kind == 'dropped':
        job.mutate = lambda _: job.state['gripper'].update(opening=.006)
    elif kind == 'camera':
        job.mutate = lambda s: setattr(s, 'cam', object())
    elif kind == 'generation':
        job.mutate = lambda s: setattr(s.wrist, 'generation', 2)
    elif kind in ('future', 'stale', 'replayed'):
        stamp = {'future': 1300, 'stale': 200, 'replayed': 1000}[kind] * MS
        job.mutate = lambda s: setattr(s.wrist, 'ns', stamp)
    elif kind == 'old_seat':
        job.mutate = lambda s: setattr(s.seat, 'stamp', 950 * MS)
    elif kind in ('entering', 'obstructed', 'hidden', 'seated'):
        job.mutate = lambda s: setattr(s.seat, kind, True)
    elif kind == 'blocked_face':
        job.mutate = lambda s: setattr(s, 'contact_occluded', True)
    elif kind == 'missing_seat':
        job.mutate = lambda s: setattr(s, 'seat', None)
    elif kind == 'missing_reading':
        job.readings[0] = None
    elif kind == 'slip_lateral':
        job.readings[0] = replace(first, slip=replace(first.slip, lateral_mm=.36))
    elif kind == 'jitter':
        job.readings[0] = replace(first, span=147.)
    elif kind == 'overshoot':
        job.start = replace(job.start, tool=np.array([0., 0., -9.]))
    elif kind == 'no_motion':
        job.state['motion_active'] = True
    elif kind == 'stalled':
        job.effort.error = 'stale'
    elif kind == 'outage':
        job.mutate = lambda s: setattr(job, 'now', job.now + 520)
    if kind in ('loaded', 'positive_shock', 'negative_shock', 'dropped', 'no_motion', 'stalled'):
        with pytest.raises(removal.PullFault):
            refresh_exposure(job, old)
    else:
        assert refresh_exposure(job, old) is old
    assert not job.events


def test_monitor_fault_is_never_reclassified_as_an_optical_dropout(job):
    def jam(t):
        raise Blocked('stuck')

    job.monitor.check = jam
    with pytest.raises(Blocked, match='stuck'):
        refresh_exposure(job, window())
    assert job.requests == 0


def test_cancellation_propagates_before_any_new_image(job):
    def cancelled():
        raise InterruptedError('manual')

    job.arm.poll = cancelled
    with pytest.raises(InterruptedError, match='manual'):
        refresh_exposure(job, window())
    assert job.requests == 0


@pytest.fixture
def grip(job):
    from r1_control.usbc.geometry_usb import grip_sample, profile
    job.cfg = profile()
    shape = (1080, 1920, 3)

    def observed(s):
        s.wrist.image = Obj(shape=shape)
        s.held = (None, np.array([927.04, 516.82]))
        return s

    job.now = 1200
    latest = observed(job.shot(1120))
    job.tr.latest = latest
    job.mutate = observed
    job.reading = lambda s, wait: row(s.wrist.ns // MS, metal=s.held is not None)
    return [grip_sample(latest.held[1], shape, job.cfg)]


@pytest.mark.parametrize('first_miss', (True, False))
def test_recover_single_post_separation_grip_sample(job, grip, first_miss):
    observed = job.mutate

    def read(s):
        observed(s)
        if first_miss and job.requests == 1:
            s.held = None

    job.mutate = read
    output = refresh_grip(job, window('111'), grip, 1120 * MS)
    assert len(output) == 2 and np.max(np.ptp(output, axis=0)) < .9
    assert job.requests == 1 + first_miss and job.events[0][0] == 'pull_grip_refresh'


@pytest.mark.parametrize('case', (
    'all_missing', 'already_ok', 'contradiction', 'wrong_value', 'wrong_stamp',
    'missing_middle', 'time_limit', 'last_occluded', 'not_separated', 'no_hold',
    'changing_camera', 'new_occlusion', 'face_moved', 'far_lip', 'bad_lip'))
def test_grip_refresh_never_invents_or_replaces_a_tip(job, grip, case):
    samples = window('111')
    stamp = 1120 * MS
    if case == 'all_missing':
        grip.clear()
    elif case == 'already_ok':
        grip.append(grip[0].copy())
    elif case == 'contradiction':
        grip.append(grip[0] + 1.)
    elif case == 'wrong_value':
        grip[0] += .01
    elif case == 'wrong_stamp':
        stamp -= MS
    elif case == 'missing_middle':
        job.mutate = lambda s: setattr(s, 'held', None)
    elif case == 'time_limit':
        job.now += 250
    elif case == 'last_occluded':
        job.tr.latest.seat.hidden = True
    elif case == 'not_separated':
        samples = window('110')
    elif case == 'no_hold':
        job.state['gripper']['opening'] = 0.
    elif case == 'changing_camera':
        job.mutate = lambda s: setattr(s, 'cam', object())
    elif case == 'new_occlusion':
        job.mutate = lambda s: setattr(s.seat, 'obstructed', True)
    elif case == 'face_moved':
        job.reading = lambda s, wait: replace(row(s.wrist.ns // MS), face=np.array([0., 0., .9]))
    elif case in ('far_lip', 'bad_lip'):
        observed = job.mutate

        def shift(shot):
            observed(shot)
            shot.held[1][1] += 20. if case == 'far_lip' else np.nan

        job.mutate = shift
    if case == 'no_hold':
        with pytest.raises(removal.PullFault):
            refresh_grip(job, samples, grip, stamp)
    else:
        assert refresh_grip(job, samples, grip, stamp) is grip
    assert not job.events and job.requests <= 2
    if case in ('already_ok', 'all_missing', 'contradiction'):
        assert not job.requests
