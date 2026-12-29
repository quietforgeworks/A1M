import numpy as np

import paper_ring_flow as paper


def test_recorded_release_heights_and_small_ring_learning():
    for height in (.25, 1.5, 2.55, 3.4):
        assert paper.release_geometry(height, .999)
    for height in (-1., .0, 3.51, 5.63, 11.3):
        assert not paper.release_geometry(height, 1.)
    assert not paper.release_geometry(4., .97)
    cycle=paper.RingCycle()
    for ring,residual in enumerate(([6.09,-35.62],[3.18,-26.46])):
        initial=np.linalg.norm(residual-cycle.landing_bias(ring))
        cycle.learn_bias(residual,ring)
        assert np.linalg.norm(residual-cycle.landing_bias(ring)) < initial*.36
    assert paper.landing_tolerance(6.)==3.
    previous=cycle.landing_bias(0).copy()
    cycle.learn_bias([90.,0.],0)
    np.testing.assert_array_equal(cycle.landing_bias(0),previous)


def test_synthetic_low_position_correction():
    rng=np.random.default_rng(610)
    passed=0
    count=800
    for n in range(count):
        radius=(6.,10.,18.,28.)[n%4]
        goal=rng.uniform(-300.,150.,size=2)
        bias=np.array([4.6,-31.])+rng.normal(0,3,size=2)
        bottom=np.r_[goal-bias+rng.uniform(-23.,23.,size=2),rng.uniform(.0,17.)]
        for _ in range(2):
            adjustment=paper.release_adjustment(bottom,goal,bias,bottom[2],radius)
            if not np.any(adjustment):
                break
            bottom+=adjustment*rng.uniform(.76,1.04)+rng.normal(0,.20,size=3)
        xy=np.linalg.norm(paper.landing_error(bottom,goal,bias))
        passed+=paper.release_geometry(bottom[2],.998) and xy<=paper.landing_tolerance(radius)
    assert passed>=.98*count
    print(f"Simulated landing correction accepted {passed}/{count}")


def test_round_advances_after_one_release_and_wraps_after_ring_four():
    cycle=paper.RingCycle()
    assert [cycle.ring]==[0]
    for index in range(3):
        assert not cycle.advance(index)
        assert cycle.ring==index+1
    assert cycle.advance(3)
    assert cycle.ring==0
    assert cycle.ring==0


def test_battery_force_setting_is_global_and_defaults_to_previous_value(tmp_path,monkeypatch):
    from r1_control import protection
    monkeypatch.setattr(protection,"battery_force_file",tmp_path/"battery-force.json")
    assert protection.read_battery_force_percent()==37.5
    assert protection.battery_force_scale(37.5)==.375
    assert protection.battery_force_scale(100)==1.
    assert protection.battery_force_scale(0)==0.
    assert protection.battery_force_scale(5)==.25
    protection.save_battery_force_percent(62.5)
    assert protection.read_battery_force_percent()==62.5
    assert protection.battery_force_scale(protection.read_battery_force_percent())==.625


def test_fourth_ring_compensated_destination_from_recorded_lift():
    from types import SimpleNamespace
    from geometry import Task, battery_transfer_candidates
    from r1_control.config import load_config
    from r1_control.kinematics import ArmKinematics
    from r1_control.legacy_cart_motion import CartesianMotion
    from wrist import tool

    start=np.array([21.764,85.514,41.914,77.659,-72.040,-30.955,-70.241])
    observed=np.array([[-82.224,-274.483],[-67.651,-364.967],[78.932,-279.501]])
    ring4=observed[1]+observed[2]-observed[0]
    box=dict(center=ring4,half=np.full(2,18.),radius=9.,angle=0.,z=0.,paper_ring=True)
    battery=dict(kind="battery",center=np.array([68.68,-280.58]),size=[14.5,14.5],z=50.5)
    task=Task("battery",battery,box,None,start,130.6,.8,.1415,12.,
              np.r_[battery["center"],37.5],None,{},None,None,None,None,None,{},
              tool(start)[:3,:3],np.zeros(2))
    cfg=load_config("config/profile.yaml").get_arm("arm3")
    motion=CartesianMotion.__new__(CartesianMotion)
    motion.kind="battery"
    motion.feed=2.
    motion.hints={}
    motion.arm=SimpleNamespace(config=cfg)
    motion.kin=ArmKinematics.from_config(cfg)
    motion.poll=lambda:None
    motion.log=SimpleNamespace(note=lambda *args,**kwargs:None)
    motion.state=lambda **kwargs:dict(buffered_rate_hz=100.,stream_cap=.36)
    destination=ring4-np.array([1.52,-30.3])
    candidate=next(battery_transfer_candidates(task,box,start,destination_xy=destination))
    np.testing.assert_allclose(candidate.put[:2],destination,atol=.8)
    motion.preview(candidate,start,None,"delivery")
