"""Do not accept a projected seam after the plug direction has changed."""
import pytest
from test_rt123_state_projection import captured,replica


@pytest.mark.parametrize('dimension',['_plug_tilt_deg','_plug_depth_deg'])
@pytest.mark.parametrize('angle',[-2.5,2.5])
def test_projection_rejects_a_different_connector_axis(captured,dimension,angle):
    j,tip,face,stamp,now=replica(captured)
    # The original evidence describes a correctly seated connector.
    assert j.verify_seat(tip,face,stamp)
    j.cfg=dict(j.cfg)
    j.cfg[dimension]=angle
    if dimension=='_plug_depth_deg':j.cfg['_depth_axis_verified']=True
    # Neither a cached permit nor a previous software lock can override the
    # new physical discrepancy. A fresh projection must reject it.
    j.axis_lock=('along',face.xyz,face.angle,j.baseline[-1])
    j.axis_geometric=(0.,0.)
    j.axis_fused=(0.,0.)
    assert not j.verify_seat(tip,face,stamp)
    assert not j.seats.seated_frames(now)
    assert j.seats._verified_window is None
    assert not j.opened
