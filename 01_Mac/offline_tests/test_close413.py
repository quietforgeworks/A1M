from r1_control.auto_pick_native import legacy
legacy()
from motion import battery_close_pending as pending
import pytest
high=dict(opening=.29,tau_nm=-.41)
normal=dict(opening=.215,tau_nm=-.1)
def test_transient():
    assert pending([high]) and pending([high,high])
    assert not pending([high,high,normal])
    assert pending([high,normal,high])
def test_sustained():
    with pytest.raises(RuntimeError,match='连续三次'):pending([high]*3)
def test_small():
    with pytest.raises(RuntimeError,match='开度过小'):pending([dict(opening=.125,tau_nm=0)])
def test_grip():
    assert not pending([dict(opening=.158,tau_nm=-.42)])

@pytest.mark.parametrize("percent,expected",[(100,[.60,.45,.30,.215,.173,.1415]),(200,[.30,.215,.173,.1415])])
def test_speed_changes_far_stages_and_preserves_contact_checks(monkeypatch,percent,expected):
    import motion
    from types import SimpleNamespace as S
    writes=[];assisted=[];tick=[0]
    monkeypatch.setattr(motion,'clock',lambda:tick[0]*.05)
    def grip(goal,force):
        writes.append(goal)
    def free(goal,force):
        assisted.append(goal)
        grip(goal,force)
    def read(**kwargs):
        goal=writes[-1] if writes else .80
        g=dict(opening=goal,tau_nm=0.,active=True,goal_opening=goal,force_scale=.25,
               mode=1,stamp_ns=tick[0],grasping=False,torque_limited=False,fault=False,
               speed_percent=percent)
        return dict(gripper=g,joints=[dict(q_rad=0.,q_cmd_deg=0.)]*7)
    m=S(kind="battery",stable=lambda *a,**kw:read(),gate=lambda *a:None,poll=lambda:None,state=read,
        ctrl=S(grip=grip,grip_free_travel=free),stop=S(wait=lambda dt:tick.__setitem__(0,tick[0]+1)),
        log=S(note=lambda *a,**kw:None,snap=lambda *a:None))
    motion.Motion.jaw(m,.1415,.25,purpose="close")
    assert writes==expected
    assert assisted==[.30]

@pytest.mark.parametrize('pulses,reason', [([.42],None),([.42]*3,'连续三次'),([.66],'夹爪力矩异常')])
def test_second_step(monkeypatch,pulses,reason):
    import motion
    from types import SimpleNamespace as S
    writes=[];tick=[0];seen=[]
    monkeypatch.setattr(motion,'clock',lambda:tick[0]*.05)
    def read(**kw):
        goal=writes[-1] if writes else .48
        tau=0
        if goal==.215 and pulses:tau=pulses.pop(0)
        g=dict(opening=.29 if tau else goal,tau_nm=tau,active=True,goal_opening=goal,force_scale=.25,
               mode=1,stamp_ns=tick[0],grasping=False,torque_limited=False,fault=False)
        return dict(gripper=g,joints=[dict(q_rad=0,q_cmd_deg=0)]*7)
    m=S(kind='battery',stable=lambda *a,**kw:read(),gate=lambda *a:None,poll=lambda:None,state=read,
        ctrl=S(grip=lambda x,f:writes.append(x)),stop=S(wait=lambda dt:tick.__setitem__(0,tick[0]+1)),
        log=S(note=lambda *a,**kw:seen.append(kw),snap=lambda *a:None))
    if reason:
        with pytest.raises(RuntimeError,match=reason):motion.Motion.jaw(m,.1415,.25,purpose='close')
        assert writes==[.30,.215]
    else:
        motion.Motion.jaw(m,.1415,.25,purpose='close')
        assert writes==[.30,.215,.173,.1415]
