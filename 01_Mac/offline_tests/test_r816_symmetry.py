import numpy as np
from types import SimpleNamespace as NS
import pytest
from r1_control.usbc import symmetry as sy
from r1_control.usbc.geometry_usb import Target
from r1_control.usbc.axis_vision import AxisObservation,AxisEvidence
from r1_control.usbc.seat_proof import metal_trend

T=2_000_000_000
STEP=40_000_000

def fixture(monkeypatch):
    face=NS(edge=np.array([[800.,516.],[960.,516.]]),measured_marks=2)
    sleeve=NS(shoulder_observed=True,bright_transition=False,confidence=.83,top=np.zeros(2),shoulder=np.ones(2))
    seat=NS(hidden=False,entering=False,seated=False,obstructed=False)
    s=NS(cam=object(),wrist=NS(age=.035,image=np.zeros((1080,1920,3),'u1'),generation=1),
         face=face,seat=seat,sleeve=sleeve)
    t=Target(np.array([[-16.,-10,0],[-16.,10,0],[16.,-10,0],[16.,10,0],[0.,0.,0.]]),False)
    base=np.array([.04,25.,0.,154.,.07,19.,83.,77.,.0375])
    monkeypatch.setattr(sy,'features',lambda *a:base.copy())
    def measure(s,q,t,cfg,now):
        if s.wrist.ns<T+2*STEP:
            return AxisEvidence(short=AxisObservation(.32,.83,.15,'slit',.15,0.,8))
        return AxisEvidence(reason='no_slot_termination')
    monkeypatch.setattr(sy,'measure_axes',measure)
    monkeypatch.setattr(sy,'camera',lambda *a:(None,None))
    obs=sy.Symmetry()
    def tick(i):
        ns=s.wrist.ns=seat.stamp=T+STEP*i
        obs.observe(s,None,t,{},ns+30_000_000)
        return obs.alternate(t,np.array([0.,.64,5.]),ns,ns+35_000_000)
    return s,t,base,obs,tick

def test_relative_not_absolute_and_cannot_chain(monkeypatch):
    s,t,x,obs,tick=fixture(monkeypatch)
    assert tick(0) is None and tick(1) is None
    x[0]+=.10
    value=tick(2)
    assert value.source=='sleeve+symmetry' and value.rim_offset_mm==pytest.approx(.15+.1*obs.coef[0])
    assert tick(3).error_mm==pytest.approx(value.error_mm)
    assert obs.anchor.ns==T+STEP
    assert tick(28) is None

@pytest.mark.parametrize('kind',['cam','generation','old','shape','no_pair','cover','occupied','bright','hidden','enter','seated','other','missing_model','unstable'])
def test_symmetry_loses_authority_when_anchor_or_support_disappears(monkeypatch,kind):
    s,t,x,obs,tick=fixture(monkeypatch)
    tick(0);tick(1);assert tick(2) is not None
    if kind=='cam':s.cam=object()
    if kind=='generation':s.wrist.generation=2
    if kind=='old':s.wrist.age=.43
    if kind=='shape':x[1]+=.6
    if kind=='no_pair':s.face.measured_marks=1
    if kind=='cover':s.seat.obstructed=True
    if kind=='occupied':s.occupied=True
    if kind=='bright':s.sleeve.bright_transition=True
    if kind=='hidden':s.seat.hidden=True
    if kind=='enter':s.seat.entering=True
    if kind=='seated':s.seat.seated=True
    if kind=='other':t.registration_mm=(.2,0)
    if kind=='missing_model':obs.coef=None
    if kind=='unstable':x[8]+=.09
    assert tick(3) is None

def test_shaft_bias_detected_independently_of_projection_rate():
    for initial,scale in ((.82,.85),(.15,.72),(-1.1,.91)):
        rows=[(i*STEP,d,33*(1.-(d-initial)*scale/5.5),33.) for i,d in enumerate(np.linspace(1.,3.8,18))]
        assert metal_trend(NS(shaft=rows),5.5)==pytest.approx(initial)
        assert metal_trend(NS(shaft=rows[::-1]),5.5) is None
        assert metal_trend(NS(shaft=rows[:3]),5.5) is None
