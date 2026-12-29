"""Choose a feasible excitation before the first reference reaches the writer."""
import numpy as np
from .host import SweepClearance


def checked_sweep(nodes,offset,model,check,cancel):
    """Check both origins for the same actual curve. Adapt excursions only.

    The first and last commands must be identical. A bad *starting*
    configuration cannot be made valid by shrinking an excursion.
    """
    from .host import LineCancelled
    a=np.asarray(nodes,float)
    o=np.asarray(offset,float)
    if (a.ndim!=2 or a.shape[1]!=7 or len(a)<2 or o.shape!=(7,)
            or not np.isfinite(a).all() or not np.isfinite(o).all()
            or np.max(abs(a[-1]-a[0]))>1.e-8):
        raise ValueError("标定摆动基准无效")
    def validate(points):
        if cancel():raise LineCancelled("已停止")
        check(points)
        if np.max(abs(o))>1.e-6:check(points+o)

    # Preserve the selected routine on a free pose. Only a geometric
    # rejection before dispatch can cause the planner to try another span.
    try:
        validate(a)
        return a,np.ones(7)
    except (ValueError,RuntimeError) as exc:
        if isinstance(exc,LineCancelled):raise
        original=exc
    try:validate(a[[0,0]])
    except (ValueError,RuntimeError) as exc:
        if isinstance(exc,(LineCancelled,SweepClearance)):raise
        raise ValueError('当前保持姿态不适合摆动，未发指令 · '+str(exc)) from exc
    q0=a[0]
    margin=np.deg2rad(2.12)
    lo=model.lo+margin-np.minimum(0.,model.obs)-np.minimum(0.,o)
    hi=model.hi-margin-np.maximum(0.,model.obs)-np.maximum(0.,o)
    excursion=a-q0
    up=np.maximum(np.max(excursion,axis=0),1.e-9)
    down=np.maximum(-np.min(excursion,axis=0),1.e-9)
    scale=np.clip(np.minimum((hi-q0)/up,(q0-lo)/down),0.,1.)
    for factor in (1.,.82,.65,.5,.38,.28):
        chosen=scale*factor
        if (chosen.min()>=.99999 or np.count_nonzero(chosen>.21)<5):continue
        points=q0+excursion*chosen
        try:validate(points)
        except (ValueError,RuntimeError) as exc:
            if isinstance(exc,LineCancelled):raise
            continue
        return points,chosen
    raise original
