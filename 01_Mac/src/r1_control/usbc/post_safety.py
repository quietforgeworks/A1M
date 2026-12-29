"""Independent, per-exposure vetoes before gripping the seated USB-C cable.

A passing result is not a grasp authorization: the task must still verify
marker count, temporal agreement, freshness, position, angle and jaw state.
The function never updates a target or issues an actuator command.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np
import wrist
from .wrist_lens import pixels

# Physical face and finger sweep, in mm. A large region anywhere else
# in the image cannot make a small local patch fail the hand check.
_X,_Y=np.meshgrid(np.arange(-16.8,16.9,.8),np.arange(-20.8,20.9,.8))
_PLANE=np.c_[_X.ravel(),_Y.ravel()]
_U,_V=np.abs(_PLANE).T
_BODY=np.maximum(_U-8.55,0.)**2+np.maximum(_V-16.125,0.)**2<=5.**2
_PADS=(_U<=16.5)&(_V<=8.5)
_FOOTPRINT=np.concatenate((_BODY,_PADS,_PADS))
# White-point probes stay inside the observed face, away from the slot,
# the four printed marks and any possible background activity.
_WHITE_REF=tuple(np.flatnonzero(
    (_PLANE[:,0]*sx>=4.8)&(_PLANE[:,0]*sx<=10.4)&
    (_PLANE[:,1]*sy>=3.)&(_PLANE[:,1]*sy<=12.8))
    for sx in (-1.,1.) for sy in (-1.,1.))
# Short-axis transects through the projected USB-C opening. The inner
# samples belong to the slot only if a sleeve does not cover its root.
_SLOT_X=np.array([-5.8,-4.8,-3.8,-2.5,-2.1,-1.8,-.7,0.,.7,1.8,2.1,2.5,3.8,4.8,5.8])
_SLOT_Y=np.linspace(-3.2,3.2,9)
_SLOT=np.stack(np.meshgrid(_SLOT_X,_SLOT_Y),axis=-1).reshape(-1,2)
_K=wrist.K.copy()
_K[:2]*=3.


def _basis(face):
    if (not getattr(face,'plugged',False) or getattr(face,'slot',False)
        or getattr(face,'measured_marks',0) not in (3,4)):return None
    if face.measured_marks==3:
        from .three_marks import supported
        if not supported(face):return None
    pts=np.asarray(getattr(face,'post_points',None),float)
    n=np.asarray(getattr(face,'post_axis',None),float)
    if (pts.shape!=(5,3) or n.shape!=(3,) or not np.isfinite(pts).all()
        or not np.isfinite(n).all() or np.min(pts[:,2])<20.):return None
    c=pts[4]
    basis=np.column_stack(((pts[1]-pts[0])/19.5,(pts[2]-pts[0])/33.))
    axes=np.column_stack((basis,n))
    if (np.max(abs(axes.T@axes-np.eye(3)))>.04 or
        np.linalg.norm(pts[:4].mean(axis=0)-c)>.4 or c@n>=0.):return None
    return c,basis,n


def _hand_patch(rgb,valid):
    b,g,r=rgb.astype(np.int16).T
    valid=valid&_FOOTPRINT
    skin=(r-b>32)&(r-g>13)&(r>65)&valid
    count=int(np.count_nonzero(skin))
    if count>=25:
        # A colour cast is removable only if four disjoint body
        # regions agree. A patch of skin alone cannot set the white point.
        ratios=[]
        for region in _WHITE_REF:
            idx=region[valid[region]&(g[region]>42)&(g[region]<=241)]
            if len(idx)<36:break
            ratios.append(np.median(np.column_stack((b[idx],r[idx]))/g[idx,None],axis=0))
        if len(ratios)==4:
            blue,red=np.mean(ratios,axis=0)
            # For low coverage a local obstruction is more likely than
            # illumination. Correct only a markedly uniform colour cast.
            spread=.090 if count>.28*np.count_nonzero(valid) else .035
            if (.78<=blue<=1. and 1.<=red<=1.24 and np.ptp(ratios,axis=0).max()<spread):
                skin&=(r-b-(red-blue)*g>26.)&(r-red*g>10.)
    # Count connected local evidence only on the projected target and
    # finger surfaces. An amber base or passer-by outside them has no vote.
    patches=skin.reshape(3,*_X.shape).astype(np.uint8)
    solid=max(int(cv.boxFilter(a,cv.CV_16U,(5,5),normalize=False,
                               borderType=cv.BORDER_CONSTANT).max()) for a in patches)
    return int(skin.sum()),solid


def _project(xyz,extended):
    # Avoid allocating a large per-point Jacobian for the dense guard grid.
    d=np.asarray(wrist.D).ravel()
    if extended or len(d)!=5 or np.any(d[2:]):return pixels(xyz,_K,d,extended)
    x=xyz[:,0]/xyz[:,2];y=xyz[:,1]/xyz[:,2]
    rr=x*x+y*y
    scale=1.+rr*(d[0]+rr*d[1])
    return np.column_stack((x*scale*_K[0,0]+_K[0,2],y*scale*_K[1,1]+_K[1,2]))


def _evaluate(image,face,*,verify=True):
    if (not isinstance(image,np.ndarray) or image.dtype!=np.uint8
        or image.shape!=(1080,1920,3)):return None
    pose=_basis(face)
    if pose is None:return None
    c,basis,n=pose
    extended=bool(getattr(face,'recenter_only',False))
    plane=_PLANE@basis.T+c
    xyz=np.vstack((plane,plane+8.*n,plane+16.*n,_SLOT@basis.T+c))
    if np.min(xyz[:,2])<2.:return None
    uv=_project(xyz,extended)
    if not np.isfinite(uv).all():return None
    valid=((uv>=1.).all(1)&(uv<np.array([1918.,1078.])).all(1))
    if not np.all(valid[-len(_SLOT):]):return None
    count=len(_FOOTPRINT)
    if np.count_nonzero(valid[:count]&_FOOTPRINT)<np.count_nonzero(_FOOTPRINT)*.5:return None
    rgb=cv.remap(image,uv.astype(np.float32).reshape(-1,1,2),None,cv.INTER_LINEAR)[:,0]
    skin,solid=_hand_patch(rgb[:count],valid[:count])
    # A real open aperture exhibits a narrow dark valley across a substantial
    # proportion of its known long axis. A sleeve instead masks the root or
    # spans the wider moulded section.
    tile=rgb[-len(_SLOT):].reshape(len(_SLOT_Y),len(_SLOT_X),3)
    gray=cv.cvtColor(tile,cv.COLOR_BGR2GRAY).astype(np.float32)
    inside=np.median(gray[:,6:9],axis=1)
    margin=np.minimum(np.median(gray[:,3:6],axis=1),np.median(gray[:,9:12],axis=1))
    outer=np.minimum(np.median(gray[:,:3],axis=1),np.median(gray[:,-3:],axis=1))
    slit=(inside<.71*margin)&(margin-inside>18.)&(margin>.65*outer)
    axis=float(-(wrist.A[:3,:3]@n)[0])
    if verify:
        # A stale candidate must not survive a new empty, flat or occluded
        # image. Recompute both projected flanks on the actual source pixels.
        from .occupied import _post
        from .wrist_outline import _edges
        R=np.column_stack((basis,n))
        native=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
        post=_post(native,c,n,R,_K,wrist.D,extended)
        if post is None or post[2]<.46:return None
        # Oblique or imprecise four-point fits can put two dark marks on
        # the fingers or the USB-C slot. Such a pose needs corroboration
        # from the physical perimeter. Three-mark candidates already have
        # that prerequisite, and retain their separate temporal safeguards.
        if axis<.93 or getattr(face,'post_error_px',np.inf)>1.35:
            if _edges(native,c,R,extended) is None:return None
    return dict(skin=skin,solid=solid,slit=int(slit.sum()),axis=axis,
                margin=float(np.median(margin)),inside=float(np.median(inside)))


def _hand(v):
    # A hand supporting a charger may show as a long, narrow strip at
    # the pad boundary. Both checks use only the physical footprint.
    return bool(v and ((v['solid']>=16 and v['skin']>=25) or
                       (v['solid']>=9 and v['skin']>=50)))


def hand_on_post(image,face):
    """Identify a local hand veto separately from loss of the optical target."""
    try:return _hand(_evaluate(image,face,verify=False))
    except (AttributeError,TypeError,ValueError,IndexError,cv.error):return False


def inspect_post(image,face):
    """True only if the current candidate survives the optical vetoes."""
    try:
        v=_evaluate(image,face)
    except (AttributeError,TypeError,ValueError,IndexError,cv.error):
        return False
    if v is None or v['slit']>=5 or _hand(v):return False
    return True


def hand_at_contact(image,sleeve,left,right):
    """Test the held cable and the measured near edge of the charger.

    The face may be partly hidden. Only the observed near span and sleeve
    itself set the image scale; no fixed camera rectangle is searched.
    """
    across=np.asarray(right,float)-left
    span=float(np.linalg.norm(across))
    if not np.isfinite(span) or span<1.:return True
    across/=span
    upward=np.array([across[1],-across[0]])
    centre=.5*(np.asarray(left)+right)
    neck=np.asarray(sleeve.shoulder,float)
    width=float(getattr(sleeve,'width_px',37.))
    top=np.asarray(getattr(sleeve,'top',neck-[0.,2.7*width]),float)
    if (neck.shape!=(2,) or top.shape!=(2,) or not np.isfinite([neck,top]).all()
        or not 12.<width<70.):return True
    axis=neck-top
    length=float(np.linalg.norm(axis))
    if not 2.<length<260.:return True
    axis/=length
    lateral=np.array([axis[1],-axis[0]])
    half=1.55*width
    l=getattr(sleeve,'jaw_left_px',None)
    r=getattr(sleeve,'jaw_right_px',None)
    if (l is not None and r is not None and getattr(sleeve,'jaw_confidence',0.)>=.67
        and np.isfinite([l,r]).all()):
        half=max(half,.5*float(np.linalg.norm(np.asarray(r)-l))+.25*width)
    heel=top
    palm=half
    if getattr(sleeve,'top',None) is None or getattr(sleeve,'width_px',None) is None:
        # Older shoulder-only streams have no measured pad width or top.
        # Their upper finger backs flare outward. Use the local measured
        # scale rather than certifying an invented narrow grip as clear.
        heel=top-1.6*width*axis
        palm=max(half,.82*span)
    jaw=np.asarray([heel-palm*lateral,heel+palm*lateral,neck+half*lateral+.4*width*axis,
                    neck-half*lateral+.4*width*axis])
    # The printed pair is 19.5 mm apart, with an approximately 3.8 mm
    # face margin on each side. Perspective shrinks the far cross section.
    rim=centre-upward*(.18*span)
    crest=centre+upward*np.clip((neck-centre)@upward+.20*span,.55*span,1.24*span)
    face=np.asarray([rim-.695*span*across,rim+.695*span*across,
                     crest+.58*span*across,crest-.58*span*across])
    polygons=np.rint([face,jaw]).astype(np.int32)
    x,y,w,h=cv.boundingRect(polygons.reshape(-1,2))
    x0,y0=max(0,x),max(0,y)
    area=image[y0:min(y+h,image.shape[0]),x0:min(x+w,image.shape[1])]
    if not area.size:return True
    # Use the existing colour limits, now only within the measured work area.
    b,g,r=cv.split(area)
    skin=(cv.subtract(r,b)>39)&(cv.subtract(r,g)>15)
    if not skin.any():return False
    from .fixed_grip import paint_component
    stripe=paint_component(image,sleeve)
    if stripe is not None:
        rows,cols=stripe
        rows=rows-y0
        cols=cols-x0
        valid=(rows>=0)&(rows<skin.shape[0])&(cols>=0)&(cols<skin.shape[1])
        skin[rows[valid],cols[valid]]=False
    mask=np.zeros(skin.shape,np.uint8)
    for vertices in polygons-[x0,y0]:
        cv.fillConvexPoly(mask,vertices.astype(np.int32),1)
    count=int(np.count_nonzero(skin&mask))
    if count>.026*cv.countNonZero(mask):return True
    # A small but coherent finger entering the centre is significant, even
    # when there is relatively little coloured area across the whole face.
    if count<.10*width*width:return False
    window=max(7,int(round(.45*width)))
    hotspot=cv.boxFilter(skin.astype(np.uint8)&mask,cv.CV_16U,(window,window),
                         normalize=False,borderType=cv.BORDER_CONSTANT)
    return bool(hotspot.max()>.55*window*window)
