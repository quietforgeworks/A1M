import pytest,numpy as np
from r1_control.auto_pick_native import legacy
legacy()
import clearance as c
from r1_control.mcp_pose import resolve_pixel
from wrist import unproject
from geometry import SEED
from transfer import CAM,xy
@pytest.mark.parametrize("source",["scene","wrist"])
def test_pixels_without_detector(monkeypatch,source):
    import perception,wrist,geometry
    def no(*args,**kwargs):pytest.fail("unexpected detection or route")
    for mod,name in [(perception,"inspect_color"),(wrist,"cap"),(geometry,"plan_battery"),(geometry,"_battery_nodes")]:
        monkeypatch.setattr(mod,name,no)
    state=dict(connected=True,joints=[dict(q_rad=q) for q in np.radians(SEED)])
    u,v=(254.,313.) if source=="scene" else (308.5,82.)
    result=resolve_pixel(state,source,u,v,goal="point")
    expect=xy(CAM,[[u,v]],50.5)[0] if source=="scene" else unproject(SEED,[u,v])[0][:2]
    assert np.allclose(result['legacy_plane_xyz_mm'][:2],expect)
    assert not result['image_detection'] and not result['motion_writes']
    with pytest.raises(ValueError):resolve_pixel(state,source,640,0)
    if source=="scene":assert len(resolve_pixel(state,source,u,v)["native_tcp_candidate"])==6
@pytest.mark.parametrize("stride",[1,2,5])
def test_sweep(stride):
    rng=np.random.default_rng(45)
    for i in range(3):
        path=np.radians(np.linspace(rng.uniform(c.LOW,c.HIGH),rng.uniform(c.LOW,c.HIGH),41))
        a=c.sweep(path,52.,stride);b=c._reference_sweep(path,52.,stride)
        assert set(a)==set(b)
        for k in a:
            assert abs(a[k][0]-b[k][0])<1e-6
