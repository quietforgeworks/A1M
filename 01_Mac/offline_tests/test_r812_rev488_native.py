"""Offline coverage of the exact rev488 configuration, native hold and contact."""
from pathlib import Path
from hashlib import sha256
import plistlib
import numpy as np
import pytest
import yaml

from r1_control.config import load_config,repo_root
from r1_control.rev123 import (BACKEND,DT,EMPTY,REVISION,SHA,VERSION,configuration,
                              make_core)
from r1_control.usbc.cartesian import tool_frame
from r1_control.usbc.geometry_usb import profile
from r1_control.rev123_path import RobotunePath
from transfer import OBS

Q=np.deg2rad([5.80,112.,11.87,89.27,-94.66,27.59,-66.09])
EXPECTED_SHA='281bd59c578afaf33e94e1b2fa367325bdf5f9322186e6a62f2dbcd11388bd51'


def feedback(q,mode=1):
    f=np.zeros((7,10));f[:,0]=q;f[:,4]=mode
    f[:,7:9]=25.;f[:,9]=48.
    return f


def test_exact_original_file_all_21_fields_and_81_scalars():
    root=repo_root()
    raw=(root/'config/best-params-rev488.yaml').read_bytes()
    assert SHA==EXPECTED_SHA==sha256(raw).hexdigest()
    assert (BACKEND,REVISION)==('robotune_rev488','round4-best / 488')
    with (root/'native/Workbench.Info.plist').open('rb') as file:
        assert VERSION=='R'+plistlib.load(file)['CFBundleVersion']
    arm=load_config(root/'config/profile.yaml').get_arm('arm3')
    assert arm.cartesian_backend==BACKEND
    args,embedded=configuration(arm)
    expected=yaml.safe_load(raw)['robots']['unitree_r1_7a']
    assert expected==embedded
    runtime=make_core(arm).params()
    requested=yaml.safe_load(args[0])
    fields=elements=0
    for s,section in expected.items():
        for k,x in section.items():
            fields+=1;elements+=np.size(x)
            np.testing.assert_array_equal(requested[s][k],x)
            np.testing.assert_array_equal(runtime[k],x)
    assert (fields,elements)==(21,81)
    assert runtime['rate_hz']==100. and runtime['mass']==.67
    assert (runtime['lo'][5],runtime['hi'][5])==(-.785,.785)


def test_ki_is_live_on_fifth_free_hold_tick_then_resets_in_contact():
    c=make_core();c.reset(Q,False,False,False)
    f=feedback(Q-.001)
    ref=np.stack([Q,Q*0,Q*0]);g=c.gravity(Q)*1.06471
    p=c.params()
    assert p['ki']==4.0 and p['integral_settle_s']==.05
    for i in range(1,31):
        packet=c.step(f,ref,10.+i*DT,DT,False,False,EMPTY)
        expected=np.maximum(0,i-4)*4.*p['kp']*.001*DT
        np.testing.assert_allclose(c.state()[3],expected,rtol=0,atol=1.e-11)
        np.testing.assert_allclose(packet[:,2],np.clip(g+expected,-p['tau_ff_max'],p['tau_ff_max']),atol=1.e-10)
    for i in range(31,131):
        packet=c.step(f,ref,10.+i*DT,DT,False,True,EMPTY)
        np.testing.assert_array_equal(c.state()[3],np.zeros(7))
        np.testing.assert_array_equal(packet[:,3],p['kp'])
        np.testing.assert_array_equal(packet[:,4],p['kd'])
        np.testing.assert_allclose(packet[:,2],np.clip(g,-p['tau_ff_max'],p['tau_ff_max']),atol=1.e-10)
    for i in range(131,136):
        c.step(f,ref,10.+i*DT,DT,False,False,EMPTY)
    np.testing.assert_allclose(c.state()[3],4.*p['kp']*.001*DT,atol=1.e-11)


def test_hold_contact_block_and_integrator_clamping():
    c=make_core();c.reset(Q,False,False,False)
    p=c.params();f=feedback(Q-.005);ref=np.stack([Q,Q*0,Q*0])
    for i in range(600):
        packet=c.step(f,ref,10.+i*DT,DT,False,False,EMPTY)
        assert np.all(abs(packet[:,2])<=p['tau_ff_max'])
    np.testing.assert_allclose(c.state()[3],np.full(7,7.23276),atol=1.e-8)
    c.step(f,ref,17.,DT,False,True,EMPTY)
    np.testing.assert_array_equal(c.state()[3],np.zeros(7))


@pytest.mark.parametrize('axis',[(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)])
def test_exact_one_mm_horizontal_paths_and_gain_packets(axis):
    c=make_core();c.reset(Q,False,False,False)
    tool=tool_frame(profile());goal=c.fk(Q+OBS,tool)
    goal[:3,3]+=np.array(axis)*.001
    nodes=c.line(Q,OBS,tool,goal,np.deg2rad(2.65),.336,.015,.50,.16)
    path=RobotunePath(nodes,Q,.336,'MoveL',minimum=.16)
    f=feedback(Q);params=c.params()
    assert (path.peaks<=path.limits+1.e-7).all()
    for i,sample in enumerate(path.samples):
        packet=c.step(f,sample,10.+i*DT,DT,i+1<len(path.samples),False,EMPTY)
        np.testing.assert_array_equal(packet[:,3],params['kp'])
        np.testing.assert_array_equal(packet[:,4],params['kd'])
        f[:,0]=packet[:,0];f[:,1]=packet[:,1]
    np.testing.assert_allclose(c.fk(f[:,0]+OBS,tool)[:3,3],goal[:3,3],atol=1.e-6,rtol=0.)


def test_startup_gravity_and_stiffness_ramps_preserve_protection():
    c=make_core();f=feedback(Q,0);seconds,goal=c.enable_native(f)
    assert c.recovering() and seconds==0.
    ref=np.stack([goal,Q*0,Q*0]);p=c.params()
    packets=[]
    for i in range(60):
        packets.append(c.step(f,ref,20.+i*DT,DT,False,True,EMPTY));f[:,4]=1
        np.testing.assert_array_equal(c.state()[3],np.zeros(7))
    assert not c.recovering()
    assert np.all(np.diff(np.array(packets)[:,:,3],axis=0)>=-1.e-10)
    assert np.all(packets[0][:,3]<p['kp']*.01)
    np.testing.assert_array_equal(packets[-1][:,3],p['kp'])
    np.testing.assert_allclose(packets[-1][:,2],p['gravity_ratio']*c.gravity(Q),atol=1.e-10)
