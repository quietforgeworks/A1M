"""Wrist localisation before gripping a seated cable. The metal tip may be fully hidden."""
from __future__ import annotations
import cv2 as cv
import numpy as np
from .vision import Face, classify_face, wrist_calibration
from .edge import marks, refine_marks

MARKS=np.array([[-9.75,-16.5,0.],[9.75,-16.5,0.],[-9.75,16.5,0.],[9.75,16.5,0.]])
ZERO=np.zeros(3)

def _additional_marks(gray,measured):
    """Recover small or dim dots from local contrast without hallucinating locations."""
    dark=cv.morphologyEx(gray,cv.MORPH_BLACKHAT,cv.getStructuringElement(cv.MORPH_RECT,(25,25)))
    _,mask=cv.threshold(dark,18,255,cv.THRESH_BINARY)
    extra=[]
    for c in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv.boundingRect(c)
        if (max(w,h)>28 or min(w,h)<2 or w*h<6 or
            max(w,h)>3.9*min(w,h) or cv.contourArea(c)<.20*w*h):continue
        if x<3 or y<3 or x+w>gray.shape[1]-3 or y+h>gray.shape[0]-3:continue
        tile=dark[y:y+h,x:x+w]
        peak=float(tile.max())
        if peak<23.:continue
        # OpenCV interprets an Nx2 floating array as a contour. A 2 px
        # wide speck near the boundary could yield an off-sensor centroid.
        weights=np.maximum(tile.astype(float)-.25*peak,0.)
        mass=float(weights.sum())
        if not mass>0:continue
        du,dv=np.arange(w)@weights.sum(0)/mass,np.arange(h)@weights.sum(1)/mass
        if not (0<=du<w and 0<=dv<h):continue
        pt=np.array([x+du,y+dv])
        if len(measured) and np.min(np.linalg.norm(measured-pt,axis=1))<4.:continue
        level=float(gray[int(round(pt[1])),int(round(pt[0]))])
        if level<8 or peak<.15*level:continue
        extra.append((peak,pt))
    if not extra:return measured
    return np.vstack((measured,[p for _,p in sorted(extra,key=lambda v:-v[0])[:16]]))

def rectangles(dots):
    """Enumerate four distinct observed marks. No invented corner authorises a grasp."""
    if len(dots)<4:return
    n=len(dots)
    visited=set()
    for i,a in enumerate(dots):
        vec=dots-a
        lengths=np.linalg.norm(vec,axis=1)
        near=np.flatnonzero((lengths>=32)&(lengths<=240))
        for j in near:
            if i>=j:continue
            w=vec[j];span=lengths[j]
            others=np.flatnonzero((lengths>=.82*span)&(lengths<=3.60*span)&
                (np.abs(vec@w)<.73*lengths*span))
            for k in others:
                d=dots[k]+w
                ridges=np.linalg.norm(dots-d,axis=1)
                l=int(np.argmin(ridges))
                if ridges[l]>span*.48 or len({i,j,k,l})<4:continue
                key=tuple(sorted(((i,j),tuple(sorted((k,l))))))
                if key in visited:continue
                visited.add(key)
                pts=dots[[i,j,k,l]]
                if not cv.isContourConvex(pts[[0,1,3,2]].astype('float32')):continue
                # Put the edge with greater image y first, from left to right.
                if pts[:2,1].sum()<pts[2:,1].sum():pts=pts[[2,3,0,1]]
                if pts[1,0]<pts[0,0]:pts=pts[[1,0,3,2]]
                yield pts

def _radii(pts,K):
    xy=(pts-K[:2,2])/K.diagonal()[:2]
    return xy,np.linalg.norm(xy,axis=1)

def _lens(r,D,peripheral):
    a,b=D[:2]
    rd=r*(1+r*r*(a+b*r*r))
    if peripheral:
        # The calibrated polynomial folds at r~1.406. For an image-only
        # bearing, extend its local tangent, never its folded branch.
        r0=1.05
        d0=r0*(1+a*r0**2+b*r0**4)
        slope=1+3*a*r0**2+5*b*r0**4
        rd=np.where(r>r0,d0+slope*(r-r0),rd)
    return rd

def _pixels(xyz,K,D,peripheral):
    if not peripheral:return cv.projectPoints(xyz,ZERO,ZERO,K,D)[0].reshape(-1,2)
    ray=xyz[:,:2]/xyz[:,2:]
    r=np.linalg.norm(ray,axis=1)
    return ray*(_lens(r,D,True)/np.maximum(1e-10,r))[:,None]*K.diagonal()[:2]+K[:2,2]

def _projection(pts,K,D):
    xy,rd=_radii(pts,K)
    peripheral=bool(np.max(rd)>1.07)
    variants=(False,True) if peripheral and float(np.max(rd))<1.172 else (peripheral,)
    for extended in variants:
        if float(np.max(rd))<.80:
            sensor=np.ascontiguousarray(pts);k=K;d=D
        else:
            lo=np.zeros(4);hi=np.full(4,2.7 if extended else 1.406)
            for _ in range(22):
                mid=(lo+hi)*.5
                above=_lens(mid,D,extended)>=rd
                hi=np.where(above,mid,hi);lo=np.where(above,lo,mid)
            sensor=xy*((lo+hi)*.5/np.maximum(rd,1e-10))[:,None]
            k=np.eye(3);d=None
        try:ok,rs,ts,_=cv.solvePnPGeneric(MARKS,np.ascontiguousarray(sensor),k,d,flags=cv.SOLVEPNP_IPPE)
        except cv.error:continue
        if not ok:continue
        for rv,tv in zip(rs,ts):
            R=cv.Rodrigues(rv)[0];center=tv.ravel()
            if not np.isfinite(center).all() or not 46.<center[2]<380.:continue
            n=R[:,2].copy()
            if center@n>0:n*=-1
            if -(center@n)<.27*np.linalg.norm(center):continue
            dots=MARKS@R.T+center
            uv=_pixels(dots,K,D,extended)
            error=np.linalg.norm(uv-pts,axis=1)
            if not np.isfinite(error).all() or np.max(error)>4.0:continue
            yield center,n,R,dots,float(np.mean(error)),extended

def _real_dots(gray,pts):
    # Measure local contrast in four annuli at the known scale. A large
    # occluder covering the position of a mark must not count as that mark.
    across=(pts[[1,0,3,2]]-pts)/19.5
    along=(pts[[2,3,0,1]]-pts)/33.
    a=np.linspace(0,2*np.pi,24,endpoint=False)
    unit=across[:,None,:]*np.cos(a)[None,:,None]+along[:,None,:]*np.sin(a)[None,:,None]
    offsets=np.array([.26,1.86,2.33])
    xy=pts[:,None,None,:]+offsets[None,:,None,None]*unit[:,None,:,:]
    patch=cv.remap(gray,xy.reshape(4,-1,2).astype(np.float32),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).reshape(4,3,-1)
    dark=np.median(patch[:,0],axis=1)
    surround=patch[:,1:].reshape(4,-1).astype(float)
    bg=np.median(surround,axis=1)
    isolated=(surround-dark[:,None])>=np.maximum(10.,bg*.09)[:,None]
    return bool(np.all(bg-dark>=np.maximum(12.,bg*.13)) and
                np.all(isolated.sum(axis=1)>=31))

def _sleeve_flanks(patch,visible):
    """Require the measured width to persist up the projected axis.

    Search both contrasts independently: a white moulding can be lighter
    than the face but darker than the table behind the far end. Opposite
    sides must nevertheless form a solid, nearly parallel pair.
    """
    rows=np.arange(17)
    a=patch[:17]
    # Differences of short bands are more stable than a one-pixel derivative.
    derivative=a[:,6:]-a[:,:-6]
    left=np.arange(10,29);right=np.arange(44,63)
    l=abs(derivative[:,left-3]);r=abs(derivative[:,right-3])
    li=np.argmax(l-.48*abs(left-20),axis=1)
    ri=np.argmax(r-.48*abs(right-52),axis=1)
    lx=left[li];rx=right[ri]
    width=rx-lx;offset=(lx+rx)*.5-36.
    edge=np.minimum(l[rows,li],r[rows,ri])
    center=np.median(a[:,30:43],axis=1)
    outer=(np.median(a[:,3:11],axis=1)+np.median(a[:,62:70],axis=1))*.5
    # Avoid confusing an empty dark slit and the two sides of the charger
    # with a post. A small in-grip lean can move both edges the same way.
    strong=(visible[:17]&(edge>=np.maximum(5.,.042*outer))&(center>.53*outer)&
            (width>=23)&(width<=44)&(abs(offset)<7.5))
    ids=rows[strong]
    if len(ids)<7 or ids[0]>4 or ids[-1]<9 or ids[-1]-ids[0]<7:return None
    w=width[ids];c=offset[ids]
    if not 25.<=np.median(w)<=41. or np.median(abs(np.diff(w)))>3.:return None
    if np.median(abs(np.diff(c)))>1.7 or np.max(np.diff(ids))>5:return None
    if np.sum(strong[4:14])<4:return None
    score=.43+.27*min(1.,len(ids)/13)+.20*min(1.,float(np.median(edge[ids]))/22.)
    return float(score),int(len(ids))

def _post(gray,center,n,R,K,D,extended=False):
    # A sleeve has both opposing flanks rising *out* of the port. Measure
    # sections along this projected 3D normal, not along an assumed image Y.
    elevations=np.arange(1.,23.)
    spine=center+elevations[:,None]*n
    xyz=np.vstack((spine,spine+R[:,0],spine+R[:,1],center))
    uv=_pixels(xyz,K,D,extended)
    m=len(elevations);mid=uv[:m];p=uv[-1]
    up=mid[-1]-p
    size=np.linalg.norm(up)
    if size<10.:return None
    across=np.array([-up[1],up[0]])/size
    dh=(uv[m:2*m]-mid)@across
    dv=(uv[2*m:3*m]-mid)@across
    widths=np.hypot(2.55*dh,4.6*dv)
    if min(widths)<3.2:return None
    xy=mid[:,None,:]+np.linspace(-2.25,2.25,73)[None,:,None]*widths[:,None,None]*across
    visible=((xy>=0).all(axis=(1,2))&(xy[:,:,0]<gray.shape[1]-1).all(axis=1)&
             (xy[:,:,1]<gray.shape[0]-1).all(axis=1))
    if visible[:15].sum()<8:return None
    # Optimise a small centre error, never translate the port to an arbitrary edge.
    patch=cv.remap(gray,xy.astype('float32'),None,cv.INTER_LINEAR).astype(float)
    patch=cv.GaussianBlur(patch,(5,1),.90)
    measured=_sleeve_flanks(patch,visible)
    if measured is not None:return p,mid[15],*measured
    core=np.median(patch[:,29:44],axis=1)
    left=np.median(patch[:,7:15],axis=1)
    right=np.median(patch[:,58:66],axis=1)
    contour=np.minimum(core-left,core-right)
    signal=np.maximum(3.5,.026*np.minimum(left,right))
    # The opposing edges of a sleeve must persist over more than an aperture.
    bright=contour>signal
    shade=np.maximum(core-left,core-right)<-signal
    sides=visible&(bright|shade)&(core>.48*(left+right)*.5)&(np.minimum(left,right)>38.)
    coherent=max(int(np.sum(bright&sides)),int(np.sum(shade&sides)))
    contrast=np.maximum(np.minimum(core-left,core-right),np.minimum(left-core,right-core))
    support=int(np.count_nonzero(sides[:14]))
    if coherent<6 or support<4 or not np.any(sides[6:15]):return None
    # A cable laid across the face or a narrow empty slit cannot occupy
    # the full projected cross-section of the insulated connector.
    solid=np.median(patch[:,24:49],axis=1)
    broad=np.minimum(abs(solid-left),abs(solid-right))
    if np.count_nonzero((broad>signal*.70)&sides)<5:return None
    valid=np.flatnonzero(sides)
    g=np.gradient(patch,axis=1)
    pol=np.where(core>.5*(left+right),1.,-1.)
    lg=pol[:,None]*g[:,13:29]
    rg=-pol[:,None]*g[:,44:60]
    wide=(np.max(lg,axis=1)>1.1)&(np.max(rg,axis=1)>1.1)
    lx=np.argmax(lg,axis=1)+13
    rx=np.argmax(rg,axis=1)+44
    supported=wide&sides&(rx-lx>=20)&(rx-lx<=43)&(abs(lx+rx-72)<=13)
    # A real post has measurable width at the base AND further up. A
    # transverse cable can mimic the first few mm of a dark sleeve, and
    # a second cable edge near the top alone is not evidence of a post.
    heights=np.flatnonzero(supported)
    if (len(heights)<5 or heights[-1]-heights[0]<6 or heights[0]>=7 or
        np.count_nonzero(supported[6:16])<2):return None
    if len(heights)<10 and np.median((rx-lx)[supported])<24.:return None
    score=min(1.,.36*min(1.,coherent/13)+.36*min(1.,support/9)+
              .18*min(1.,np.count_nonzero(supported)/10)+.10*min(1.,np.median(contrast[valid])/18.))
    return p,mid[15],float(score),int(np.count_nonzero(supported))

def plugged_face(image,prediction=None):
    from .post_safety import inspect_post
    candidate=_plugged_proposal(image,prediction)
    return candidate if candidate is not None and inspect_post(image,candidate) else None

def _plugged_proposal(image,prediction=None):
    if image is None or image.shape[:2]!=(1080,1920):return None
    K,D=wrist_calibration(1920)
    gray=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    if prediction is not None:
        pts=np.asarray(prediction.corners,float)
        if pts.shape==(4,2) and np.isfinite(pts).all():
            base=refine_marks(gray,pts)
            if len(base)==4:
                f=_choose(gray,base,K,D,prediction)
                if f is not None:return f
    measured=marks(gray)
    if prediction is not None:
        center=np.asarray(prediction.center)
        measured=measured[np.argsort(np.linalg.norm(measured-center,axis=1))]
    result=_choose(gray,measured[:24],K,D,prediction)
    if result is not None:return result
    if len(measured)>7:
        from .plate_clutter import recover_post
        plate=recover_post(gray,measured,K,D,prediction)
        if plate is not None:return plate
    if len(measured)>12:return None
    new=_additional_marks(gray,measured)
    if len(new)>len(measured):
        if prediction is not None:new=new[np.argsort(np.linalg.norm(new-center,axis=1))]
        result=_choose(gray,new[:18],K,D,prediction)
        if result is not None:return result
    from .three_marks import recover
    return recover(gray,measured,K,D,prediction)

def _choose(gray,dots,K,D,prediction):
    best=None
    for pts in rectangles(dots):
        hypotheses=list(_projection(pts,K,D))
        if not hypotheses:continue
        best_fit=min(item[4] for item in hypotheses)
        for center,n,R,xyz,error,extended in hypotheses:
            if error>best_fit+.90:continue
            post=_post(gray,center,n,R,K,D,extended)
            if post is None:continue
            pixel,upper,evidence,support=post
            if evidence<.46 or not _real_dots(gray,pts):continue
            cost=error+.45*(1.-evidence)
            if prediction is not None:cost+=.005*np.linalg.norm(pixel-prediction.center)
            if best is not None and cost>=best[0]:continue
            edge=pts[:2].copy() if pts[1,0]-pts[0,0]>75 and np.mean(pts[:2,1])>495 else None
            face=Face(pts,pixel,False,error/10.,edge=edge,confidence=evidence,measured_marks=4)
            if extended or np.max(_radii(pts,K)[1])>1.07:
                face.recenter_only=True
            face.plugged=True
            face.post_top=upper
            face.post_axis=n
            face.post_support=support
            face.post_points=np.vstack([xyz,center])
            face.post_error_px=error
            best=cost,classify_face(face,gray.shape)
    return None if best is None else best[1]

def locked_pair(image,sleeve):
    """For the pull monitor only. Does not confer insertion or release permission."""
    from .edge import visible_edge
    if not sleeve.shoulder_observed or sleeve.confidence<.65:return None
    tile=cv.cvtColor(image[455:850,610:1250],cv.COLOR_BGR2GRAY)
    pair=visible_edge(image,marks(tile)+[610.,455.],None,Face)
    if pair is None:return None
    span=np.linalg.norm(pair.edge[1]-pair.edge[0])
    mid=pair.edge.mean(0)
    if not 112.<span<212. or abs(mid[0]-sleeve.shoulder[0])>.175*span:return None
    if not .30<(mid[1]-sleeve.shoulder[1])/span<1.40:return None
    return classify_face(pair,image.shape)
