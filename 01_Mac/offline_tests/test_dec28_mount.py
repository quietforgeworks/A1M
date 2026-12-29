import numpy as np
from hardware import Frame
from r1_control.usbc.wrist_mount import Registration

def test_measured_pad_alignment_and_reset():
    m=Registration();cam=object()
    blank=np.full((1080,1920,3),180,np.uint8)
    x=blank.copy()
    for u,y in zip([850,865,875,889,897,955,970,980,990,1000],
                   [456,470,479,484,484,481,478,475,463,452]):
        x[:y,u]=0
    for i in (1,1,2):
        f=Frame(i,i*33000000,x)
        assert m.frame(cam,f) is f
    f=Frame(3,99000000,x)
    frame=m.frame(cam,f)
    assert m.active and frame.ns==f.ns and frame.image is not x
    assert m.frame(cam,Frame(4,132000000,blank)).image is not blank
    assert m.frame(object(),Frame(1,165000000,blank)).image is blank
    assert not m.active
