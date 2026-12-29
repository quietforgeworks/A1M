"""Synthetic startup evidence. No device, desktop or file writer."""
from types import SimpleNamespace as NS
import json
import numpy as np
import pytest
from r1_control.rev123_startup import EnableTrace
from test_rt123_native import host,Clock,Operator,rev123_startup,Q,EXT


@pytest.mark.parametrize("pose",[Q,EXT])
def test_enable_receipt_is_serializable_and_tracks_the_response(monkeypatch,pose):
    arm,bus=host(pose)
    monkeypatch.setattr(rev123_startup,'time',Clock(arm,bus))
    operator=Operator(arm)
    operator.activate(recover=True)
    receipt=json.loads(json.dumps(operator.startup_receipt,allow_nan=False))
    trace=receipt['enable_trace']
    assert trace['error'] is None and trace['dropped']==0
    assert trace['captured']==receipt['samples']>50
    assert arm._rt.enable_trace is None and not arm._rt.record_enable
    assert receipt['gravity_ramp_s']==.02 and receipt['stiffness_ramp_s']==.5
    assert receipt['z_max_mm']==max(0.,trace['peak_delta_z_mm'])
    assert receipt['z_min_mm']==min(0.,trace['trough_delta_z_mm'])
    assert len(trace['initial_delta_z_mm'])==min(receipt['samples'],80)
    indices=[s['index'] for s in trace['frames']]
    assert 0 in indices and receipt['samples']-1 in indices
    for center in (trace['peak_index'],trace['trough_index']):
        assert all(i in indices for i in range(max(0,center-3),min(receipt['samples'],center+4)))
    for s in trace['frames']:
        assert abs(s['raw_z_mm']-s['recomputed_z_mm'])<1.e-8
        assert len(s['joint_stamp_ns'])==len(s['q_rad'])==len(s['cmd_q_rad'])==7


def _sample():
    feedback=np.zeros((7,10))
    feedback[:,3]=np.arange(7)*.001
    joints=[NS(stamp_ns=9_876_000_000+i*1_000_000) for i in range(7)]
    packet=np.zeros((7,5))
    return feedback,joints,packet


def test_isolated_peak_and_real_dip_keep_neighbours_and_original_clock():
    feedback,joints,packet=_sample()
    trace=EnableTrace(.15,[j.stamp_ns for j in joints])
    planner=NS(fk=lambda q:NS(position=np.array([0.,0.,.15+q[0]])))
    for i in range(25):
        dz=26.05 if i==7 else -1.86 if i in (15,16,17) else 0.
        feedback[:,0]=min(dz,0.)*.001
        packet[:,2]=i*.125
        for j in joints:j.stamp_ns+=10_000_000
        trace.add(100.+.01*i,dz,feedback,joints,packet)
    feedback.fill(0.);packet.fill(0.)
    result=json.loads(json.dumps(trace.report(planner),allow_nan=False))
    assert result['peak_index']==7 and result['trough_index']==15
    assert result['peak_median3_mm']==0. and result['trough_median3_mm']==-1.86
    peak=next(x for x in result['frames'] if x['index']==7)
    assert peak['delta_z_mm']==26.05 and peak['recomputed_z_mm']==150.
    assert peak['raw_z_mm']==pytest.approx(176.05)
    assert peak['monotonic_ns']==100_070_000_000 and peak['joint_stamp_ns'][0]==9_956_000_000
    assert peak['stamp_skew_ms']==pytest.approx(6.)
    assert peak['tau_ff_nm']==[.875]*7
    assert result['max_age_ms']==pytest.approx(6.)


def test_capture_capacity_and_duplicate_receive_stamps(monkeypatch):
    monkeypatch.setattr(EnableTrace,'CAPACITY',8)
    feedback,joints,packet=_sample()
    trace=EnableTrace(.1,[j.stamp_ns for j in joints])
    for i in range(25):trace.add(1.+i*.01,i,feedback,joints,packet)
    seen=trace.report(NS(fk=lambda q:NS(position=np.array([0.,0.,.1]))))
    assert seen['captured']==8 and seen['dropped']==17
    assert seen['nonadvancing_stamp_count']==[7]*7
    assert len(seen['frames'])<=8


def test_diagnostics_failure_never_changes_motion_or_activation(monkeypatch):
    def simulate():
        arm,bus=host(Q)
        monkeypatch.setattr(rev123_startup,'time',Clock(arm,bus))
        op=Operator(arm)
        op.activate(recover=True)
        assert arm.state_dict()['mode']=='cartesian'
        data=np.array([[(m.q,m.dq,m.tau,m.kp,m.kd,m.mode) for m in commands] for commands in bus.log])
        return op.startup_receipt,data
    def failed(*args,**kwargs):raise RuntimeError('diagnostic unavailable')
    normal,packet=simulate()
    monkeypatch.setattr(EnableTrace,'report',failed)
    failed_receipt,other=simulate()
    np.testing.assert_array_equal(packet,other)
    assert normal['enable_trace']['error'] is None
    assert failed_receipt['enable_trace']=={'error':'RuntimeError'}
    monkeypatch.setattr(EnableTrace,'__init__',failed)
    missing,other=simulate()
    np.testing.assert_array_equal(packet,other)
    assert missing['enable_trace']['error']=='unavailable'
