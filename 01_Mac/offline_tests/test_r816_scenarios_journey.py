"""The real JOBS and rev488 native core run against a private synthetic bus."""
from pathlib import Path
import sys
import numpy as np
import pytest

DIR=Path(__file__).resolve().parents[2]/'验证/本轮/全流程仿真'
if not (DIR/'scenario.py').exists():
    pytest.skip('全流程仿真脚本随验证目录交付',allow_module_level=True)

original_path=list(sys.path)
try:
    sys.path.insert(0,str(DIR))
    from scenario import INPUTS,LOADS,conditions,run
finally:
    sys.path[:]=original_path


@pytest.fixture(autouse=True)
def private_paths(tmp_path,monkeypatch):
    from r1_control import arrival,protection
    monkeypatch.setenv('HOME',str(tmp_path))
    monkeypatch.setattr(protection,'file',tmp_path/'protection541.json')
    monkeypatch.setattr(protection,'jaw_speed_file',tmp_path/'jaw-speeds551.json')
    monkeypatch.setattr(arrival,'FILE',tmp_path/'arrival.json')


def test_all_four_clips_contribute_pose_timing_and_torque():
    assert set(INPUTS)==set(LOADS) and len(INPUTS)==29
    assert {x['clip'] for x in INPUTS.values()}=={1,2,3,4}
    assert sum(x['origin']=='axis' for x in INPUTS.values())==21
    assert sum(x['origin']=='unobserved' for x in INPUTS.values())==2
    for key,item in INPUTS.items():
        assert len(item['q_start'])==7
        assert item['ages_ms'] and item['scene_ms'] and item['wrist_ms']
        assert np.isfinite(LOADS[key]).all() and LOADS[key].shape==(item['samples'],17)
        assert not item['released'] and not item['lifted']
        keep=[x['global_delta'] for x in INPUTS.values() if x['clip']!=item['clip']
              and x['global_delta'] is not None and x['global_scatter']<=2.]
        np.testing.assert_allclose(conditions(key,registered=True).global_bias_px,np.median(keep,axis=0))


def check_insert(row):
    assert row['finished'] and row['op']=='insert' and not row['held']
    assert row['stroke'] and row['crossings'] and row['stopped']
    assert row['seat_events']==row['released']==row['lifted']==row['release_command']==1
    assert row['seat_s']<row['release_s']<row['lift_s']
    assert row['release_evidence']['captured'] and row['release_evidence']['held']
    assert 4.85<=-row['release_gap']<=5.62 and not row['false_release']
    assert row['lift_height']==pytest.approx(45.,abs=.4)


def check_remove(row):
    assert row['finished'] and row['op']=='remove' and row['held']
    assert not row['metal_before_pull'] and not row['release_command']
    assert row['grip_confirmed']==row['pull_start']==row['unplugged']==row['wait_ready']==1
    assert row['first_clamp']<=row['grasped_s']<=row['pull_started_s']<row['pulled_s']<=row['wait_s']
    assert row['min_force']==1. and row['final_gap']==pytest.approx(55.,abs=.35)
    assert row['await_click'] and row['idle_s']>=.50 and row['stopped']


def test_single_controller_unbroken_insert_release_lift_regrasp_pull_wait_insert():
    rows=run(conditions(seed=511,cycle=True))['rows']
    assert len(rows)==3
    check_insert(rows[0]);check_remove(rows[1]);check_insert(rows[2])
    assert rows[0]['await_click']
    for a,b in zip(rows,rows[1:]):
        assert a['final_gap']==pytest.approx(b['initial_gap'],abs=.1)
        assert a['final_open']==pytest.approx(b['initial_open'],abs=.002)


def test_limited_pull_slip_recovers_after_three_masked_exposures():
    result=run(conditions(case='pull_gradual',mode='pull',pose_height=39.5,
                          seed=511,cycle=True,blind_s=.12))
    pulled,inserted=result['rows']
    assert pulled['masked']==3 and .45<pulled['slip_x']<.65
    check_remove(pulled)
    check_insert(inserted)


@pytest.mark.parametrize('case',['pull_rapid','pull_twist','pull_drop','charger_rise','charger_drag',
                                  'empty_clamp','stuck','pull_stop'])
def test_unverified_separation_cannot_complete_or_start_the_next_job(case):
    result=run(conditions(case=case,mode='pull',pose_height=39.5,seed=511,
                          cycle=True,budget_s=10.))
    assert len(result['rows'])==1
    row=result['rows'][0]
    assert not row['finished'] and row['stopped'] and not row['release_command']
    assert not row['wait_ready'] and not row['unplugged']
    if case=='pull_stop':assert row['status']=='manual_stop'
    if case=='empty_clamp':assert not row['grip_confirmed'] and not row['pull_start']
    if case in ('charger_rise','charger_drag'):assert row['moved_charger']>.2


@pytest.mark.parametrize('case',['blocked','terminal_blackout','false_seam','exposed','user_stop'])
def test_obstruction_or_absent_immersion_evidence_never_opens_the_jaw(case):
    row=run(conditions(case=case,budget_s=10.))['rows'][0]
    assert row['held'] and row['stopped'] and not row['release_command']
    assert not row['released'] and not row['lifted']
    if case=='blocked':
        assert row['collisions']>0 and row['withdraw']>0 and not row['crossings']
    elif case=='user_stop':
        assert row['status']=='manual_stop' and not row['crossings']


@pytest.mark.parametrize('case',['air_load','rim_obstacle'])
def test_retry_has_to_finish_on_an_independently_admitted_later_crossing(case):
    row=run(conditions(case=case))['rows'][0]
    check_insert(row)
    assert row['stroke']>=2 and row['retries'] and row['withdraw']
    if case=='air_load':assert row['air_disturbance_ticks'] and row['release_gap']< -4.85
    if case=='rim_obstacle':assert row['collisions'] and row['crossings']==1
