import numpy as np, pytest, base64, cv2
from r1_control.mcp_pose import resolve, native_pose, ArmKinematics, load_config,root
from r1_control.auto_pick_native import legacy
legacy()
import wrist
from geometry import SEED,grip
def test_project_wrist(monkeypatch):
    q=SEED.copy()
    state=dict(connected=True,joints=[dict(q_rad=x) for x in np.radians(q)])
    frame=base64.b64encode(cv2.imencode('.jpg',np.full((360,640,3),100,np.uint8))[1]).decode()
    monkeypatch.setattr(wrist,"cap",lambda *a,**kw:dict(dia=30,dx=0,uv=np.array([308.5,82.])))
    result=resolve(state,{"wrist":frame},"wrist")
    assert result["motion_writes"]==0 and len(result["native_tcp_candidate"])==6
    assert np.isfinite(list(result["native_tcp_candidate"].values())).all()
    with pytest.raises(ValueError):resolve(dict(state,stale_channels=[2]),{"wrist":frame},"wrist")
