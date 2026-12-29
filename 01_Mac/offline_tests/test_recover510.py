from types import SimpleNamespace as S
import pytest
from r1_control.auto_pick_native import legacy
legacy()
from workflow import JobFlow,Returned,StopRequest
@pytest.mark.parametrize('case',['ready','stopped','held','low','no_return','again','budget'])
def test_empty_retry(case):
    calls=[]
    def poll():
        if case=='stopped':raise StopRequest('stop')
    m=S(stable=lambda **kw:None,poll=poll,log=S(note=lambda *a,**k:None))
    f=JobFlow(m,lambda *a:None);f.task=S(kind="battery",opened=.48)
    def once():
        calls.append('run')
        if len(calls)==3 and case!='again':return True
        f.empty_return_verified=case!='no_return'
        f.position='at_pick' if case=='low' else 'park'
        f.contact=case=='held'
        if case=='budget':f.replan_count=5
        raise Returned('empty')
    f._grasp_once=once;f.prepare=lambda:calls.append('prepare')
    if case=='ready':assert f.grasp()
    else:
        with pytest.raises((Returned,StopRequest)):f.grasp()
    assert calls==(['run','prepare','run'] if case in ('ready','again') else ['run'])
