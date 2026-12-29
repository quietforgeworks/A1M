"""R10.3 response isolation. Memory-only bus, actual ArmController._step_once."""
from dataclasses import asdict, replace
import json
import numpy as np
import pytest

from r1_control.r1line.calibrate import Profile
from r1_control.r1line.core import Model, Line, Tune
from r1_control.r1line.qualify import qualify
from r1_control.r1line.response import Feed
from test_r101_motion_handoff import actual, MemorySink
from test_r101_motion_local import low_pose, window


class OpenSink(MemorySink):
    def snapshot(self):
        snap = super().snapshot()
        g = self.cfg.gripper
        jaw = replace(snap.gripper, q=g.closed_rad+.30*(g.open_rad-g.closed_rad))
        return replace(snap, gripper=jaw)


def isolated_profile(q):
    # Synthetic fixture with seven valid curves, not a hardware parameter file.
    curve = [[.15, .12, .04, .020, .008], [.15, .12, .04, .020, .008]]
    data = dict(curves=[curve]*7, delay=[.03]*7, dead=[[.001, .001]]*7,
                confidence=[.3]*7, armature=[0.]*7, center=q.tolist(), span=[.12]*7)
    return Profile(tune=Tune(response=data))


def torque_increment(x):
    # Compare submitted torque with gravity at the same pre-send observation.
    sent = np.stack(x.bus.sent)
    history = [x.q, *x.bus.samples[:-1]]
    base = np.stack([x.arm.kin.gravity_torque(q) for q in history])
    assert len(x.bus.threads) == 1
    assert not x.bus.fault
    np.testing.assert_allclose(sent[:, :, 3], np.tile(x.arm.config.arm_kp, (len(sent), 1)))
    np.testing.assert_allclose(sent[:, :, 4], np.tile(x.arm.config.arm_kd, (len(sent), 1)))
    return sent[:, :, 2]-base


def exercise_host(x, phase, *, near=False, watch=lambda:True):
    h = x.svc._host(calibration=True)
    if near:
        h.local_window = window(x, watch)
    fb = h.read()
    profile = isolated_profile(x.q)
    line = Line(fb['q'], [.5, 0., 0.], 2., model=x.svc.model,
                command=fb['command'], tune=profile.tune)
    confirmed = []
    requested = []
    try:
        fb = h.preview(line.nodes+line.bias, phase)
        for _ in range(500):
            state, ref, _ = line.step(fb['q'], fb['dq'], dt=.01)
            assert ref is not None
            requested.append(line.drive_nm.copy())
            fb = h.tick(ref, profile.load, .01, phase, drive=line.drive_nm)
            confirmed.append(fb.get('drive_nm', np.zeros(7)))
            if state == 'done':
                break
        else:
            pytest.fail('reference did not return to rest')
    finally:
        h.finish()
    assert np.max(np.abs(requested)) > 1.e-4
    return np.stack(confirmed)


@pytest.mark.parametrize('phase,enabled', [
    ('response', True), ('check_new', True), ('test 1 X+ 0.5mm', True),
    ('baseline', False), ('check_old', False), ('follow', False),
    ('line_trim', False), ('local', False), ('contact', False),
])
def test_actual_native_writer_only_accepts_explicit_high_stages(tmp_path, phase, enabled):
    with actual(tmp_path, 'legacy', near=False, factory=OpenSink) as x:
        values = exercise_host(x, phase)
        true_increment = torque_increment(x)
        np.testing.assert_allclose(true_increment, values, atol=1.e-10)
        assert bool(np.max(abs(true_increment)) > 1.e-4) == enabled
        assert np.max(abs(true_increment)) <= .120000001
        np.testing.assert_allclose(true_increment[-5:], 0., atol=1.e-10)


@pytest.mark.parametrize('phase', ['local', 'test 1 X+ 0.5mm', 'response'])
def test_local_envelope_blocks_drive_even_if_phase_looks_high(tmp_path, phase):
    with actual(tmp_path, 'legacy', q0=low_pose()) as x:
        values = exercise_host(x, phase, near=True)
        np.testing.assert_allclose(values, 0.)
        np.testing.assert_allclose(torque_increment(x), 0., atol=1.e-10)


def test_lost_contact_clearance_aborts_before_next_reference(tmp_path):
    with actual(tmp_path, 'legacy', q0=low_pose()) as x:
        with pytest.raises(RuntimeError, match='负载'):
            exercise_host(x, 'local', near=True, watch=lambda:len(x.bus.sent)<13)
        assert len(x.bus.sent) == 13
        np.testing.assert_allclose(torque_increment(x), 0., atol=1.e-10)
        assert x.arm._cartesian_trajectory is None


@pytest.mark.parametrize('scenario', ['commissioned', 'reconnect', 'tool', 'unqualified',
                                       'downward', 'approach', 'closed', 'series'])
def test_manual_qualification_is_bound_to_the_session_and_free_horizontal_jog(tmp_path, scenario):
    factory = MemorySink if scenario == 'closed' else OpenSink
    with actual(tmp_path, 'legacy', near=False, factory=factory) as x:
        svc = x.svc
        svc.profile = isolated_profile(x.q)
        # Issue a test-only token in the in-memory session. No control file
        # or operator state can be written outside the pytest scratch space.
        if scenario != 'unqualified':
            svc._qualification = svc._binding(svc.profile)
        if scenario == 'reconnect':
            assert svc.path.is_relative_to(tmp_path)
            svc.path.parent.mkdir(parents=True, exist_ok=True)
            svc.path.write_text(json.dumps(dict(schema=1, simulation=True, backend='legacy',
                                                profile=asdict(svc.profile), version='memory')))
            svc.detach()
            svc.attach(x.arm, simulate=True)
            assert svc.profile.tune.response is not None
            assert svc._qualification is None
        if scenario == 'tool':
            svc.reset_tool()
            assert svc._qualification is None
        if scenario == 'series':
            svc.begin_series()
        opts = {'preview':lambda *_:True} if scenario=='approach' else {}
        delta = [0., 0., -.5] if scenario=='downward' else [.5, 0., 0.]
        svc.move(delta, speed=2., **opts)
        increments = torque_increment(x)
        assert bool(np.max(abs(increments)) > 1.e-4) == (scenario == 'commissioned')
        np.testing.assert_allclose(increments[-1], 0., atol=1.e-10)


def test_rev488_is_not_a_native_drive_candidate(tmp_path):
    with actual(tmp_path, 'robotune_rev488', near=False, factory=OpenSink) as x:
        profile = isolated_profile(x.q)
        assert not x.svc.model.native_follow
        line = Line(x.q, [.5, 0., 0.], 2., model=x.svc.model, command=x.q, tune=profile.tune)
        assert line.drive is None
        host = x.svc._host(calibration=True)
        try:
            host.preview(line.nodes+line.bias, 'response')
            ref = np.stack([x.q, np.ones(7)*.001, np.zeros(7)])
            with pytest.raises(ValueError, match='关节响应'):
                host.tick(ref, profile.load, .01, 'response', drive=np.ones(7)*.01)
            assert not x.bus.sent
        finally:
            host.finish()


@pytest.mark.parametrize('q,hold', [
    ([-.122442484,1.666944027,.086756647,2.064523935,.355257988,-.390452772,.185241103],
     [-.120776653,1.650693417,.083880424,2.061662912,.352926731,-.381955951,.181514025]),
    ([-.583949089,1.806674123,.190966427,1.825798273,1.346098423,.057960987,.073691964],
     [-.580797195,1.804738641,.189437449,1.825404763,1.344448566,.06626606,.071163297]),
])
def test_real_high_starts_never_shift_downward_before_qualification(q, hold):
    # Initial joint coordinates from 195841 / 201044. Neither journal is
    # opened by this test. A zero velocity is the most permissive precondition.
    model = Model()
    model.native_follow = True
    q = np.asarray(q)
    hold = np.asarray(hold)
    profile = isolated_profile(q)
    assert model.fk(q)[0][2]-model.fk(hold)[0][2] < -1.
    gen = qualify(dict(q=q, command=hold, dq=np.zeros(7)), model=model, profile=profile)
    event = next(gen)
    gen.close()
    assert event['phase'] == 'test 1 X+ 0.5mm'
    shift = model.fk(event['nodes'][-1])[0]-model.fk(event['nodes'][0])[0]
    np.testing.assert_allclose(shift, [.5, 0., 0.], atol=1.e-6)


def test_reverse_measured_velocity_and_neutral_hold_drop_candidate():
    q = np.zeros(7)
    profile = isolated_profile(q)
    feed = Feed(profile.tune.response, q, q, q+.01, np.zeros(3))
    ref = np.stack((q+.001, q+.015, q))
    assert np.max(feed.update(ref, q, q, .01)) > 0.
    np.testing.assert_array_equal(feed.update(ref, q, q-.04, .01), q)
    np.testing.assert_array_equal(feed.update(np.stack((q,q,q)),q,q,.01), q)

