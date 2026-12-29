"""An occluder cannot supply the missing slot itself."""
from pathlib import Path
import numpy as np
import pytest
from r1_control.usbc.global_motion import GlobalMotion,detect_candidates


def test_exposed_side_still_requires_three_current_images():
    path=Path(__file__).resolve().parents[2]/'验证/本轮/全局复测/test_tiles.npz'
    if not path.exists():pytest.skip('本轮局部图在独立验证目录')
    with np.load(path,allow_pickle=False) as z:tiles=z['images'][:5]
    for x,y in [(220,315),(394,361)]:
        tr=GlobalMotion()
        for k,tile in enumerate(tiles):
            image=np.full((480,640,3),230,np.uint8)
            image[y-19:y+21,x-20:x+21]=tile
            image.flags.writeable=False
            cues=detect_candidates(image)
            assert any(o.source=='visible_side' and np.linalg.norm(o.xy-[x,y])<2 for o in cues)
            p,f=tr.update(1000000000+k*40000000,cues,image)
            if k<2:assert p is None and f is None
            else:assert p is not None and np.linalg.norm(p-[x,y])<2.
        blank=np.full_like(image,230)
        p,f=tr.update(1300000000,detect_candidates(blank),blank)
        assert p is None and (f is None or not f.observed)
        p,f=tr.update(1900000000,[],blank)
        assert p is None and f is None
