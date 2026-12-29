"""Resolve the remaining two coordinates after a free-space translation."""
import numpy as np
from .core import norm,rotation_error


def error_components(delta,travel):
    """Error along the requested vector, and perpendicular to the same line."""
    d=np.asarray(delta,float)
    e=np.asarray(travel,float)-d
    if d.shape!=(3,) or e.shape!=(3,) or not np.isfinite([d,e]).all() or norm(d)<1.e-9:
        raise ValueError('无有效的定姿方向')
    u=d/norm(d)
    along=float(e@u)
    return along,e-u*along


def proposal(plan,feedback,*,normal=None):
    """One bounded, orthogonal leg. No integral, axial extension or retry."""
    if (not plan.fixed or norm(plan.turn)>1.e-8 or not .5-1.e-5<=plan.length<=42.00001
            or max(abs(feedback['dq']))>=.025
            or any(feedback.get(k) for k in ('stop','fault','contact'))):
        return None
    tip,r,_=plan.model.fk(feedback['q'])
    if norm(rotation_error(plan.R0,r))>np.deg2rad(.5):return None
    along,cross=error_components(plan.delta,tip-plan.p0)
    distance=norm(cross)
    if (not .08<distance<=.85 or abs(along)>min(.50,.35*plan.length)
            or plan.reverse>min(.5,.5*plan.length)):
        return None
    # A correction may not go through the workpiece. For a direction
    # oblique to a protected plane, correct their common tangent only.
    if normal is not None:
        n=np.asarray(normal,float)
        if not np.isfinite(n).all() or abs(n@n-1.)>1.e-5:return None
        tangent_normal=n-plan.d*float(n@plan.d)
        l2=float(tangent_normal@tangent_normal)
        if l2>1.e-9 and cross@n>0.:
            cross=cross-tangent_normal*float(cross@tangent_normal)/l2
    distance=norm(cross)
    if distance<=.08:return None
    # A measured response, rather than an assumed amplification, determines
    # whether another axis needs attention. There is never a third leg.
    amount=min(.32,.35*plan.length,.75*distance)
    return -cross*(amount/distance)
