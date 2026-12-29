"""Second wrist detector, using only socket-face marks and rectified rim."""
import numpy as np
import cv2 as cv
from .outlines import aperture

def dot_center(gray,point):
    """Intensity-centroid estimate against local background, in native pixels."""
    x,y=np.rint(point).astype(int)
    tile=gray[y-13:y+14,x-13:x+14]
    if tile.shape!=(27,27):return None
    background=float(np.median(np.r_[tile[0],tile[-1],tile[:,0],tile[:,-1]]))
    contrast=background-float(np.min(tile[10:17,10:17]))
    if contrast<40:return None
    weights=np.clip(background-tile.astype(np.float32)-contrast*.28,0,contrast)
    mask=np.uint8(weights>0)
    n,labels,stats,centers=cv.connectedComponentsWithStats(mask)
    if n<2:return None
    label=np.argmin(np.linalg.norm(centers[1:]-13,axis=1))+1
    left,top,w,h,area=stats[label]
    if min(left,top)<1 or left+w>=27 or top+h>=27 or not 10<=area<=390:return None
    if not .4<w/h<2.45 or area<.38*w*h:return None
    m=cv.moments(np.where(labels==label,weights,0).astype(np.float32))
    if m['m00']<=0:return None
    loc=np.array([x-13+m['m10']/m['m00'],y-13+m['m01']/m['m00']])
    return loc if np.linalg.norm(loc-point)<3 else None

def refine_marks(gray,points):
    result=[]
    for pt in points:
        better=dot_center(gray,pt)
        if better is not None:result.append(better)
    return np.array(result).reshape(-1,2)

def marks(gray):
    # Separate intensity islands before fitting the slit. This works when
    # the projected slot is shortened or merges with the tip or its shadow.
    result=[]
    for threshold in (74,104):
        bw=cv.threshold(gray,threshold,255,cv.THRESH_BINARY_INV)[1]
        for c in cv.findContours(bw,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv.boundingRect(c)
            if not (4<=w<=27 and 4<=h<=27 and .3<w/h<3.3):continue
            m=cv.moments(c)
            if m['m00']<w*h*.35:continue
            center=np.array([m['m10']/m['m00'],m['m01']/m['m00']])
            u,v=np.rint(center).astype(int)
            if min(u,v)<16 or u+16>=gray.shape[1] or v+16>=gray.shape[0]:continue
            patch=gray[v-15:v+16,u-15:u+16]
            contrast=np.median(patch)-float(gray[v,u])
            if contrast<45:continue
            if any(np.linalg.norm(center-d[1])<4 for d in result):continue
            result.append((contrast,center))
    return np.array([p for _,p in sorted(result,key=lambda a:-a[0])[:40]]).reshape(-1,2)

def face_from_marks(im,dots,Face):
    if len(dots)<3:return None
    # Evaluate all adjacent-corner hypotheses for one origin together.
    # A cluttered field can otherwise produce thousands of Python loops.
    valid=[]
    for i,a in enumerate(dots):
        rel=dots-a
        lengths=np.linalg.norm(rel,axis=1)
        js=np.flatnonzero((lengths>39)&(lengths<224))
        if not len(js):continue
        size=lengths[js,None]
        products=rel[js]@rel.T
        jb,k=np.where((lengths>np.maximum(65,.93*size))&
                      (lengths<np.minimum(475.,4.2*size))&
                      (abs(products)<.9*size*lengths))
        if not len(k):continue
        j=js[jb];size=lengths[j]
        pred=dots[k]+rel[j]
        d2=np.sum((pred[:,None,:]-dots[None,:,:])**2,axis=2)
        match=d2.argmin(axis=1)
        err=np.sqrt(d2[np.arange(len(j)),match])/size
        inferred=err>.42
        d=np.where(inferred[:,None],pred,dots[match])
        center=(a+dots[j]+dots[k]+d)/4.
        good=((np.linalg.norm(d-dots[j],axis=1)>=.45*size)&
            (np.linalg.norm(d-dots[k],axis=1)>=.45*size)&
            (center>=25).all(axis=1)&(center<=[1895,1055]).all(axis=1))
        score=(abs(size/lengths[k]-.59)+np.minimum(err,.85)+
            abs(products[jb,k])/(lengths[k]*size)*.3)
        for y in np.flatnonzero(good):
            valid.append((score[y],i,j[y],k[y],d[y],bool(inferred[y])))
    for _,i,j,k,d,inferred in sorted(valid,key=lambda entry:entry[0])[:48]:
        pts=np.array([dots[i],dots[j],dots[k],d])
        center=pts.mean(0)
        H=cv.getPerspectiveTransform(np.float32([[0,0],[1,0],[0,1],[1,1]]),pts.astype('float32'))
        center=cv.perspectiveTransform(np.float32([[[.5,.5]]]),H)[0,0].astype(float)
        f=Face(pts,center,True,.33 if inferred else .22,inferred=inferred)
        rim=aperture(im,f)
        if rim is None:continue
        f.rim=rim
        return f
    return None

def visible_edge(im,dots,previous,Face,*,refined=False):
    # Near-side marks remain visible after the two back marks disappear.
    # Use only in the gripper field and require visible sleeve and face.
    if len(dots)<2:return None
    near=dots[(dots[:,0]>650)&(dots[:,0]<1210)&(dots[:,1]>495)&(dots[:,1]<810)]
    if len(near)<2:return None
    if not refined:
        origin=np.array([610,455])
        crop=cv.cvtColor(im[455:850,610:1250],cv.COLOR_BGR2GRAY)
        near=refine_marks(crop,near-origin)+origin
    best=None
    # Score only the near (lower) edge when the opposite pair is visible.
    # A far edge projects a false centre into the jaw.
    for a in near:
        for b in near:
            w=b-a;size=np.linalg.norm(w)
            if not 92<size<228 or w[0]<.85*size:continue
            mid=(a+b)/2
            h=np.array([w[1],-w[0]])*1.34
            center=mid+h/2
            lower=near[near[:,1]>mid[1]+.8*size]
            if len(lower)>=2:
                scaled=(lower-mid)@w/size**2
                if np.any(abs(scaled-.55)<.25) and np.any(abs(scaled+.55)<.25):continue
            if abs(center[0]-927)>128 or not 382<center[1]<663:continue
            pts=np.array([a,b,b+h,a+h])
            inner=.8*pts+.2*center
            u,v=np.rint(inner[:2]).astype(int).T
            if im[v,u].mean(1).min()<70 or np.ptp(im[v,u].astype(float),axis=1).max()>38:continue
            region=im[int(mid[1])-44:int(mid[1])-12,int(mid[0])-30:int(mid[0])+30]
            if not region.size or np.percentile(region,20)<65 or np.std(region)>36:continue
            score=np.linalg.norm(center-[927,489])+.4*abs(size-151)
            if previous is not None:
                jump=np.linalg.norm(center-previous.center)
                score+=jump
                if jump>90:continue
                # A long edge seen sideways must not replace the lower
                # short edge. A stale prediction cannot justify this swap.
                axis=previous.axis
                if jump>.24*size and abs(w@axis)>.75*size*np.linalg.norm(axis):continue
            if best is None or score<best[0]:best=score,a,b,h,center
    if best is None:return None
    _,a,b,h,center=best
    return Face(np.array([a,b,a+h,b+h]),center,False,.51,edge=np.array([a,b]))

def tracked_edge(im, previous, Face):
    """A small search is valid only when both marks agree with the projected pair."""
    if previous is None or im.shape[:2]!=(1080,1920):return None
    corners0=np.asarray(previous.corners,float)
    if corners0.shape!=(4,2) or not np.isfinite(corners0).all():return None
    # Full-face homographies can begin at either short edge, in either
    # direction. Only use the lower edge, ordered image-left to image-right.
    if corners0[:2,1].mean()<corners0[2:,1].mean():corners0=corners0[[2,3,0,1]]
    if corners0[0,0]>corners0[1,0]:corners0=corners0[[1,0,3,2]]
    pts=corners0[:2]
    if not (92<pts[1,0]-pts[0,0]<228 and np.all((pts[:,1]>495)&(pts[:,1]<810))):return None
    # Include both search discs and the background annulus of every mark.
    x,y=np.floor(pts.min(0)).astype(int)-32
    x1,y1=np.ceil(pts.max(0)).astype(int)+33
    if x<0 or y<0 or x1>im.shape[1] or y1>im.shape[0]:return None
    gray=cv.cvtColor(im[y:y1,x:x1],cv.COLOR_BGR2GRAY)
    dots=marks(gray)
    if len(dots)<2:return None
    relative=pts-[x,y]
    dist=np.linalg.norm(dots[None,:,:]-relative[:,None,:],axis=2)
    if not np.all((dist<12).sum(axis=1)==1):return None
    ids=dist.argmin(axis=1)
    precise=refine_marks(gray,dots[ids])
    if len(precise)!=2:return None
    pair=visible_edge(im,precise+[x,y],previous,Face,refined=True)
    if pair is None or np.max(np.linalg.norm(pair.edge-pts,axis=1))>=12:return None
    if np.linalg.norm(np.diff(pair.edge,axis=0)-np.diff(pts,axis=0))>5:return None
    # Keep measured near marks for scale; rectify from all four projections
    # to outline the visible rim even when the full detector is skipped.
    from .outlines import aperture
    a,b=pair.edge
    base=pts[1]-pts[0];now=b-a
    u=(base@now)/(base@base)
    v=(base[0]*now[1]-base[1]*now[0])/(base@base)
    M=np.array([[u,-v],[v,u]])
    corners=(corners0-pts[0])@M.T+a
    center=(previous.center-pts[0])@M.T+a
    projected=Face(corners,center,True,.1,edge=pair.edge,inferred=True)
    rim=aperture(im,projected)
    if rim is not None:
        projected.rim=rim
        return projected
    return Face(corners,center,False,.51,edge=pair.edge,inferred=True)


def _rim_support(gray, origin, width, length, transform, k, d):
    """Look for a coherent housing boundary on at least two sides.

    Each profile crosses the physical shell, away from the four printed
    marks. Isolated dark spots cannot supply the required run of gradients.
    """
    u=np.linspace(-1.,1.,13)
    r=np.linspace(-3.,3.,13)
    x=np.array([np.broadcast_to((13.+r)[None,:],(13,13)),
                np.broadcast_to((-13.+r)[None,:],(13,13)),
                np.broadcast_to(8.*u[:,None],(13,13))])
    y=np.array([np.broadcast_to(12.*u[:,None],(13,13)),
                np.broadcast_to(12.*u[:,None],(13,13)),
                np.broadcast_to((-20.+r)[None,:],(13,13))])
    rays=(origin+x.ravel()[:,None]*width+y.ravel()[:,None]*length-transform[:3,3])@transform[:3,:3]
    if rays[:,2].min()<20:return 0
    uv=cv.projectPoints(rays,np.zeros(3),np.zeros(3),k,d)[0].reshape(39,13,2)
    if (np.any(uv<0) or np.any(uv[:,:,0]>=gray.shape[1]-1) or np.any(uv[:,:,1]>=gray.shape[0]-1)):return 0
    patch=cv.remap(gray,uv.astype('float32'),None,cv.INTER_LINEAR).astype(float).reshape(3,13,13)
    gradient=patch[:,:,3:]-patch[:,:,:-3]
    med=np.median(gradient,axis=1)
    idx=np.argmax(abs(med),axis=1)
    polar=med[np.arange(3),idx]
    consistent=(gradient[np.arange(3),:,idx]*np.sign(polar)[:,None]>3.5).sum(1)
    return int(np.count_nonzero((abs(polar)>5.0)&(consistent>=7)))


def occluded_face(im,gray,dots,held,Face):
    """Recover the face behind an observed plug with a calibrated planar model.

    Only at the central wrist, near the fixed gripper. At an oblique rotation
    three or four marks provide a coarse pose only, never an entry pair.
    """
    nearby=dots[(dots[:,0]>590)&(dots[:,0]<1280)&(dots[:,1]>250)&(dots[:,1]<790)]
    if not 2<=len(nearby)<=14:return None
    nearby=refine_marks(gray,nearby)
    if not 2<=len(nearby)<=12:return None
    import wrist
    K=wrist.K.copy();K[:2]*=3.
    A=wrist.A
    uv=cv.undistortPoints(nearby[:,None,:],K,wrist.D).reshape(-1,2)
    rays=np.column_stack([uv,np.ones(len(uv))])@A[:3,:3].T
    if rays[:,0].min()<=.30:return None
    rays/=rays[:,:1]
    i,j=np.triu_indices(len(nearby),k=1)
    dxy=nearby[j]-nearby[i]
    size=np.linalg.norm(dxy,axis=1)
    x=19.5/np.maximum(1e-10,np.linalg.norm(rays[j]-rays[i],axis=1))
    # Near-field pose, known marks. The absolute reconstruction in
    # geometry_usb still requires the pose paired with the exposure.
    ok=(size>76.)&(size<212.)&(x>=61.)&(x<=134.)
    if not ok.any():return None
    i,j,x=i[ok],j[ok],x[ok]
    a=A[:3,3]+x[:,None]*rays[i]
    b=A[:3,3]+x[:,None]*rays[j]
    w=(b-a)/19.50
    h=np.cross(w,[1.,0.,0.])
    a,b,w,h,i,j=map(lambda z:np.repeat(z,2,axis=0),(a,b,w,h,i,j))
    h[1::2]*=-1.
    mid=(a+b)*.5
    centers=mid+16.5*h
    candidates=np.stack([a,b,a+33.*h,b+33.*h,centers],axis=1)
    xyz=(candidates.reshape(-1,3)-A[:3,3])@A[:3,:3]
    if xyz[:,2].min()<=20.:return None
    px=cv.projectPoints(xyz,np.zeros(3),np.zeros(3),K,wrist.D)[0].reshape(-1,5,2)
    selected=np.flatnonzero((px[:,:2,1].mean(1)>=px[:,2:4,1].mean(1))&
                            (np.linalg.norm(px[:,4]-[929.,510.],axis=1)<91.))
    if not len(selected):return None
    if held is None:
        from .grip_pose import measure_sleeve
        sleeve=measure_sleeve(im)
        if not sleeve or not sleeve.shoulder_observed or sleeve.confidence<.65:return None
        nose=sleeve.shoulder+[0.,27.]
    else:nose=np.asarray(held[1])
    best=[]
    for q in selected:
        corners=px[q,:4].copy()
        p=px[q,4]
        if np.linalg.norm(p-nose)>76:continue
        dist=np.linalg.norm(corners[2:,None,:]-nearby[None,:,:],axis=2)
        ids=dist.argmin(1)
        valid=dist.min(1)<5.
        if any(idx in (i[q],j[q]) for idx in ids[valid]) or len(set(ids[valid]))!=sum(valid):continue
        count=int(2+valid.sum())
        corners[2:][valid]=nearby[ids[valid]]
        if corners[0,0]>corners[1,0]:corners=corners[[1,0,3,2]]
        width=corners[1]-corners[0]
        span=np.linalg.norm(width)
        can_pair=(width[0]>.85*span and span>92. and
                  np.all(corners[:2,1]>495) and np.all(corners[:2,1]<810))
        if not can_pair and count<3:continue
        if count==2 and (len(nearby)>5 or x[q//2]>111.):continue
        support=_rim_support(gray,centers[q],w[q],h[q],A,K,wrist.D)
        if support<2:continue
        # A measured dark opening or an observed occlusion at its position
        # is mandatory. A solid bright plate is not a positive detection.
        u,v=np.rint(p).astype(int)
        patch=gray[v-9:v+10,u-9:u+10]
        if patch.shape!=(19,19):continue
        if np.percentile(patch,10)>np.median(gray[v+14:v+31,u-25:u+26])-16:continue
        near_error=float(dist.min(1)[valid].mean()) if count>2 else 0.
        score=-count-.25*support+.009*np.linalg.norm(p-nose)+.1*near_error
        best.append((score,corners,p,can_pair,count))
    if not best:return None
    best.sort(key=lambda z:z[0])
    if len(best)>1 and best[1][0]-best[0][0]<.22 and np.linalg.norm(best[1][2]-best[0][2])>6:return None
    _,pts,center,pair,count=best[0]
    # No rim is invented. Non-upright poses have no entry evidence and
    # must re-observe a lower pair after rotating to face the connector.
    return Face(pts,center,False,.47,edge=pts[:2] if pair else None,
                inferred=True,measured_marks=count,confidence=.58 if pair else .51)


def supported_pair(pair,gray,dots):
    """Verify a crowded lower pair against all four actual marks at high viewpoints."""
    if pair is None or not 4<=len(dots)<=12:return False
    from .occupied import rectangles,_projection,_real_dots
    import wrist
    k=wrist.K.copy();k[:2]*=3.
    for corner in rectangles(dots):
        if np.max(np.linalg.norm(corner[:2]-pair,axis=1))>3.:continue
        if not _real_dots(gray,corner):continue
        if any(error<.90 and not extended for _,_,_,_,error,extended in _projection(corner,k,wrist.D)):
            return True
    return False
