import numpy as np
from r1_control.rev123 import GuideEntry,make_core,EMPTY
from r1_control.usbc.insertion_guard import advancing_under_load,resistance

def test_recorded_guide_entry():
    q=np.radians([152.75,176.61,166.36,13.81,17.83,-41.1,-3.77])
    core=make_core();core.reset(q,False,False,True)
    fb=np.zeros((7,10));fb[:,0]=q;fb[:,4]=1;fb[:,9]=48
    out=core.step(fb,np.array([q,q*0,q*0]),0.,.01,False,False,EMPTY)
    assert np.count_nonzero(out[:,3])==3
    p=core.params()
    entry=GuideEntry(q,p)
    new=entry.apply(q,out.copy())
    np.testing.assert_allclose(new[:,0],q)
    np.testing.assert_equal(new[:,1:4],out[:,1:4])
    assert (new[:,4]>=out[:,4]).all()
    inward=q.copy();inward[1]-=.005
    entry.apply(inward,out.copy())
    assert out[1,0]<=entry.apply(q,out.copy())[1,0]<q[1]
    edge=q.copy();edge[1]=p['hi'][1]-.035
    assert entry.apply(edge,out.copy())[1,0]==out[1,0]
    no_wall=out.copy();no_wall[:,3]=0
    entry.apply(q,no_wall)
    inside=q.copy();inside[1]-=.1
    entry.apply(inside,no_wall)
    assert entry.apply(q,out.copy())[1,0]==out[1,0]

def test_staged_force():
    t=np.arange(22)*.01;load=np.full_like(t,.55);p=t*.54
    assert resistance(t,load,p)=='受力但轴向无进展'
    assert advancing_under_load(t,load,p,.15)
    for y in [p*0,-p,np.minimum(p,.055),np.r_[p[:15],p[14:7:-1]]]:
        assert not advancing_under_load(t,load,y,.15)
    assert not advancing_under_load(t,load,p,.01)
    assert not advancing_under_load(t,load+1,p,.15)
    assert resistance(t,load+1,p)=='持续高阻力'
