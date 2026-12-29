"""Compute lateral tracking likelihood using only the current reference and measured grip."""
import numpy as np
from r1_control.usbc import stroke_posture as sp
from transfer import OBS
def expected(q,mem,tool,axis,origin):
    """Estimate aperture drift in mm. No contact-state inference."""
    frame=sp.geometry_core()
    pos=frame.batch_fk(q,OBS,tool)[:,:3]*1000.+[0.,0.,26.]
    # Evaluate the directional terms at physical intervals, not at a fixed time.
    gap=(pos-origin)@axis
    span=gap[0]-gap[-1]
    if not 6.5<span<12.:return None
    idx=np.unique(np.clip(np.searchsorted(-gap,np.linspace(-gap[0],-gap[-1],41)),0,len(q)-1))
    samples=q[idx];rows=[mem]
    for dx in np.diff(samples,axis=0):rows.append(np.clip(rows[-1]+dx*1000.,-sp._PLAY,sp._PLAY))
    part=sp._error(samples,np.stack(rows))
    observed=frame.batch_fk(samples-part*.001,OBS,tool)[:,:3]*1000.+[0.,0.,26.]
    rel=observed-origin
    d=rel@axis
    cross=rel-np.outer(d,axis)
    shift=np.linalg.norm(cross,axis=1)
    if np.min(d)>-.6:return None
    gate=(d<1.5)&(d>-.5)
    if not gate.any():return None
    return np.array([shift[np.argmin(abs(d))],max(shift[gate]),max(shift),np.linalg.norm(cross[-1]-cross[0]),
                 d[-1]-gap[-1],gap[0],np.linalg.norm(cross[0])])

def preserve_line(route,candidate,memory):
    """Keep the original line if the forecast trades a lateral miss for
    a smaller but still significant axial shortfall. This rejection cannot
    authorize a motion, a camera hand-off or a release."""
    reference=route.compliance.carrier.base[2]
    args=memory,route.calibrated_tool,route.axis,reference
    a=expected(route.samples[:,0],*args)
    b=expected(candidate.samples[:,0],*args)
    if a is None or b is None or not np.isfinite([a,b]).all():return True
    return bool(b[4]>.25 and (b[0]>.20 or b[1]>.28) and
                (b[0]>a[0] or b[1]>a[1] or b[3]>.24))
