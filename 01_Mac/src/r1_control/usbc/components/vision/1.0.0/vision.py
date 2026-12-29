"""Native pixels in/out. Dark end-face fiducials and socket, no network."""
from .contracts import Face
from .registry import ROOT
from functools import lru_cache
import json
import itertools
import cv2 as cv
import numpy as np

from .outlines import aperture
def slot_moments(gray,center):
    """Local contrast, elongation and centroid of a dark feature on the housing.

    The 640-pixel stream resolves some round corner marks as strongly as the
    central port. The second moment is less sensitive to antialiased edges
    than the width of the integer bounding box.
    """
    x,y=np.rint(center).astype(int)
    patch=gray[y-5:y+6,x-5:x+6]
    if patch.shape!=(11,11):return None
    level=float(np.median(np.r_[patch[0],patch[-1],patch[1:-1,0],patch[1:-1,-1]]))
    contrast=level-float(patch[3:8,3:8].min())
    if contrast<14:return None
    weights=np.maximum((level-patch.astype(np.float32))/contrast-.38,0.)
    n,labels,stats,centers=cv.connectedComponentsWithStats(np.uint8(weights>0))
    if n<2:return None
    k=1+int(np.argmin(np.linalg.norm(centers[1:]-5,axis=1)))
    a,b,w,h,size=stats[k]
    if size<3 or size>26 or min(a,b)<1 or a+w>=11 or b+h>=11:return None
    m=cv.moments(np.where(labels==k,weights,0.))
    if m['m00']<=0:return None
    point=np.array([m['m10']/m['m00']+x-5,m['m01']/m['m00']+y-5])
    if np.linalg.norm(point-center)>1.85:return None
    small,large=np.linalg.eigvalsh([[m['mu20'],m['mu11']],[m['mu11'],m['mu02']]])/m['m00']
    ratio=np.sqrt((large+.1)/(small+.1))
    return contrast/level,ratio,point

def layout(marks,g,im):
    # A pair of opposite corner dots must straddle the socket. The long
    # edge is 33 mm, the short one 19.5 mm; project at three foreshortenings.
    candidates=[]
    for a in marks:
        d=np.linalg.norm(marks-a,axis=1)
        group=marks[(d>4)&(d<25)]
        if not 2<=len(group)<=9:continue
        for b in group:
            mid=(a+b)/2
            diag=np.linalg.norm(a-b)
            if not 11<=diag<=25:continue
            x,y=np.rint(mid).astype(int)
            if np.ptp(np.median(im[y-3:y+4,x-3:x+4],axis=(0,1)))>24:continue
            inner=g[y-4:y+5,x-4:x+5]
            if np.std(inner)<2 and np.median(inner)>150:continue
            center=np.min(np.linalg.norm(marks-mid,axis=1))
            rest=group[np.linalg.norm(group-mid,axis=1)>4]
            for c in rest:
                if np.linalg.norm(b-c)<4:continue
                across=np.linalg.norm(marks-(a+b-c),axis=1).min()
                if across>2.9 and center>1.9:
                    # A three-corner hypothesis needs the actual port, even
                    # when the whole image is dark.
                    hole=slot_moments(g,mid)
                    if hole is None or hole[1]<1.35 or hole[1]>3.4:continue
                edges=np.array([c-a,b-c])
                error=10
                for k in [1.,1.14,1.53]:
                    e=edges*[1,k];u,v=sorted(np.linalg.norm(e,axis=1))
                    if not (7.4<u<15.5 and 13<v<24):continue
                    error=min(error,abs(u/v-.59)+abs(e[0]@e[1])/(u*v))
                if error>.36:continue
                costs=error+min(center,3)*.08+min(across,4)*.05
                candidates.append((costs,mid))
    return min(candidates,key=lambda v:v[0])[1] if candidates else None

def skin_on_target(patch):
    if not patch.size:return True
    b,g,r=cv.split(patch.astype(np.int16))
    return np.mean((r-b>32)&(r-g>13)&(r>65))>.18

def housing_valid(im,center,*,require_slot=False):
    x,y=np.rint(center).astype(int)
    chip=im[y-4:y+5,x-5:x+6]
    side=im[y+7:y+16,x-5:x+6]
    if chip.shape[:2]!=(9,11) or side.shape[:2]!=(9,11):return False
    if skin_on_target(chip) or skin_on_target(side):return False
    # An isolated round, high-contrast dot is not a USB-C port. Apply
    # the same veto to the template track and reacquisition detections.
    spot=slot_moments(cv.cvtColor(im[y-6:y+7,x-6:x+7],cv.COLOR_BGR2GRAY),np.array([6.,6.]))
    if spot is not None and spot[0]>.48 and spot[1]<1.22:return False
    lighting=np.percentile(im[230::12,::12,1],88)
    face_level=np.median(chip);wall_level=np.median(side)
    if wall_level<.67*lighting or np.percentile(chip,3)<.22*lighting:return False
    # A table boundary, robot base or clear storage box can each create a
    # stable template. Require the full housing footprint on every refresh.
    if wall_level>1.82*face_level:return False
    upper=im[y-16:y-6,x-12:x+13]
    if upper.shape[:2]!=(10,25):return False
    band=cv.cvtColor(upper,cv.COLOR_BGR2GRAY)
    band_std=band.std()
    if band_std>38. and np.percentile(np.ptp(upper,axis=2),80)>22:return False
    if spot is None:
        if np.median(band)<.475*face_level:return False
        core=cv.cvtColor(chip,cv.COLOR_BGR2GRAY)
        # A uniformly neutral patch can be part of a valid housing. The
        # independent port detector, not the colour gate, requires a valley.
        if require_slot and float(core[2:7,3:8].min())>.795*float(np.median(core)):return False
    # A hanging wire can look like a slot. Check end-face and wall contrast
    # inside the body footprint, independent of the stand or table position.
    patch=im[y-11:y+16,x-12:x+13]
    if patch.shape[:2]!=(27,25):return False
    g=cv.cvtColor(patch,cv.COLOR_BGR2GRAY).astype(float)
    top=g[:6,6:19];wall=g[18:].mean(0)
    if (np.ptp(wall)<24 and np.ptp(top)<34 and
            np.median(top)<np.median(g[7:15,6:19])-5):return False
    return True

def faint_port(im,exclude):
    # Small neutral slot inside a bright housing. Use both sides of the
    # local intensity valley so a single cable edge cannot become the port.
    g=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    mask=cv.morphologyEx(g[230:],cv.MORPH_BLACKHAT,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))
    cand=[]
    for c in cv.findContours(np.uint8(mask>16),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE,offset=(0,230))[0]:
        x,y,w,h=cv.boundingRect(c)
        if not (4<=w*h<=54 and max(w,h)<=9 and min(w,h)<=6):continue
        u,v=x+w//2,y+h//2
        if not(16<u<g.shape[1]-16 and 244<v<g.shape[0]-20):continue
        if exclude and exclude(u,v):continue
        patch=im[v-5:v+6,u-6:u+7]
        if np.percentile(np.ptp(patch,axis=2),85)>22:continue
        face=g[v-4:v+5,u-5:u+6].astype(float)
        outer=np.r_[face[0],face[-1],face[1:-1,0],face[1:-1,-1]]
        level=np.median(outer);lo=face[2:7,3:8].min()
        if not 110<level<240 or lo<65 or level-lo<27 or np.percentile(outer,10)<level-21:continue
        wall=g[v+7:v+16,u-5:u+6]
        if wall.std()>16 or np.median(wall)<max(155,level+4):continue
        width=g[v+7:v+16,u-13:u+14].mean(0)
        if np.ptp(width)<18 or not 5<np.max(abs(np.diff(width)))<80:continue
        if np.ptp(g[v-13:v-4,u-7:u+8])<23:continue
        if housing_valid(im,[u,v],require_slot=True):cand.append((level-lo-outer.std(),u,v))
    if cand:
        _,x,y=max(cand)
        return np.array([x,y],float)
    return None

def valley_measurement(valley,x,y):
    """Measure dark-centre extent and orientation independently of exposure."""
    crop=valley[y-3:y+4,x-3:x+4].astype(np.float32)
    if crop.shape!=(7,7):return None
    depth=float(crop[1:6,1:6].max())
    if depth<14:return None
    m=cv.moments(np.maximum(crop/depth-.25,0.))
    mass=m["m00"]
    if not 2.55<=mass<=17.5:return None
    dx=m["m10"]/mass-3.;dy=m["m01"]/mass-3.
    if dx*dx+dy*dy>3.5:return None
    a=m["mu20"]/mass;b=m["mu11"]/mass;c=m["mu02"]/mass
    spread=np.hypot(a-c,2*b)
    major=.5*(a+c+spread);minor=.5*(a+c-spread)
    if not .71<major<6.0:return None
    ratio=np.sqrt((major+.05)/(minor+.05))
    return np.array([x+dx,y+dy]),ratio,depth

def global_evidence(im,point):
    """Reject a corner mistaken for a port, including a blank four-dot face."""
    if point is None or not housing_valid(im,point,require_slot=True):return None
    x,y=np.rint(point).astype(int)
    tile=im[y-11:y+16,x-12:x+13]
    if tile.shape!=(27,25,3):return None
    g=cv.cvtColor(tile,cv.COLOR_BGR2GRAY)
    valley=cv.morphologyEx(g,cv.MORPH_BLACKHAT,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))
    signal=valley_measurement(valley,12,11)
    top=np.median(g[7:16,7:18]);wall=np.median(g[18:27,7:18])
    spot=slot_moments(g,np.array([12.,11.]))
    # Under glare or dim exposure the boundary can disappear while a
    # clear dark centre and two opposite physical marks remain visible.
    if (spot is not None and 1.18<spot[1]<3.35 and .15<spot[0]<.74
        and (signal is None or abs(wall-top)<6 or signal[1]<1.25)):
        contours=cv.findContours(np.uint8(valley>max(9,.075*top)),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        marks=[]
        for contour in contours:
            u,v,w,h=cv.boundingRect(contour)
            if not 2<=w*h<=46 or max(w,h)>8:continue
            d=np.array([u+.5*(w-1),v+.5*(h-1)])-spot[2]
            if 4.5<np.linalg.norm(d)<16.5:marks.append(d)
        if 2<=len(marks)<=8:
            d=np.asarray(marks)
            opposite=np.linalg.norm(d[:,None]+d[None,:],axis=2).min(1)<2.2
            if opposite.sum()>=(2 if spot[1]>1.39 else 4):return spot[2]+[x-12,y-11]
    if signal is None:return None
    p,ratio,depth=signal
    if depth<max(14.,(.20 if spot is None else .10)*top):return None
    # An isolated, almost isotropic feature on a featureless plane is a
    # likely mark. A merged gripper shadow may have no isolated component.
    if ratio<1.22 and (spot is None or spot[1]<1.26) and wall-top<16:return None
    if abs(wall-top)<5 and np.ptp(g[18:27].mean(axis=0))<14:return None
    if spot is None and ratio<1.30 and wall-top<24:return None
    if spot is not None and 1.22<=spot[1]<3.35:return spot[2]+[x-12,y-11]
    return p+[x-12,y-11]

def global_face(im,*,exclude=None):
    alternatives=[]
    center=global_evidence(im,_primary_face(im,exclude=exclude,alternatives=alternatives))
    if center is not None:return center
    for _,cue in sorted(alternatives,key=lambda item:-item[0])[:3]:
        center=global_evidence(im,cue)
        if center is not None:return center
    return global_evidence(im,faint_port(im,exclude))

def _primary_face(im,*,exclude=None,alternatives=None):
    center=_housing_candidate(im,exclude=exclude,alternatives=alternatives)
    if center is None:return None
    x,y=np.rint(center).astype(int)
    # Reject apparent slots on a cable or wrist crossing a bright background.
    # Require both sides of the upper face instead of testing the support.
    patch=im[y-6:y+9,x-9:x+10]
    if patch.shape[:2]!=(15,19):return None
    gray=cv.cvtColor(patch,cv.COLOR_BGR2GRAY)
    floor=min(110.,.49*float(np.percentile(im[230::10,::10,1],90)))
    if np.median(gray)<floor or (np.ptp(gray)>175 and np.median(gray)-np.median(gray[10:])>-18 and np.min(gray)<45):return None
    return center

def _housing_candidate(im,*,exclude=None,alternatives=None):
    """Detect the dark slot within the neutral face and housing, never a cluster of unrelated dots."""
    g=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    valley=cv.morphologyEx(g,cv.MORPH_BLACKHAT,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))
    mask=(valley>np.maximum(13,g*.09)).astype('uint8')
    mask[:230]=0
    candidates=[];marks=[];slots=[]
    for c in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv.boundingRect(c)
        if w*h<4 or max(w,h)>10 or min(w,h)>6:continue
        u,v=x+w//2,y+h//2
        if not 13<=u<g.shape[1]-13 or v+20>=g.shape[0]:continue
        if exclude is not None and exclude(u,v):continue
        core=g[v-4:v+5,u-6:u+7]
        outer=np.r_[core[0],core[-1],core[:,0],core[:,-1]]
        level=float(np.median(outer))
        low=float(core[2:7,3:10].min())
        depth=level-low
        # Detect the layout as a whole where the four face dots are resolved.
        # Require an isolated dark centre, not a corner along a long edge.
        if w<=8 and h<=8 and level>=48 and float(g[v,u])<level*.84:
            ring=g[v-3:v+4,u-3:u+4]
            annulus=np.r_[ring[0],ring[-1],ring[1:-1,0],ring[1:-1,-1]]
            if np.percentile(annulus,18)>float(g[v,u])+depth*.32 and np.ptp(im[v,u])<38:
                marks.append([u,v])
        # Contrast-normalised slot candidate. Recover in shadows only
        # when nearby physical fiducials support this elongated feature.
        if (level>=53 and depth>=max(16.,.18*level) and low>.15*level
                and max(w,h)>=3 and .24<=w/h<=4.1 and np.ptp(im[v,u])<21):
            spot=valley_measurement(valley,u,v)
            if spot is not None and 1.20<spot[1]<3.35:
                isolated=slot_moments(g,spot[0])
                if isolated is not None and 1.25<=isolated[1]<=3.4 and isolated[0]<.68:
                    slots.append(isolated)
        if level<105 or depth<max(22,level*.18) or low<level*.28:continue
        # Reject a dark ridge that crosses the whole patch (cable, case seam).
        dark=np.uint8(core<level-max(12,depth*.49))
        n,l,stats,_=cv.connectedComponentsWithStats(dark)
        k=l[4,6]
        if k==0:
            k=l[3+np.unravel_index(core[3:6,5:8].argmin(),(3,3))[0],5+np.unravel_index(core[3:6,5:8].argmin(),(3,3))[1]]
        if k==0:continue
        xx,yy,bw,bh,area=stats[k]
        if area<2 or bw>9 or bh>7 or sum([xx==0,yy==0,xx+bw==13,yy+bh==9])>=2:continue
        if np.percentile(outer,10)<level*.77 or np.std(outer)>level*.155:continue
        shell=im[v+6:v+16,u-5:u+6].astype(float)
        if np.median(np.ptp(shell,axis=2))>26 or np.std(shell)>30 or shell.mean()<level*.78:continue
        color=np.median(im[v-3:v+4,u-6:u+7],axis=(0,1))
        if np.ptp(color)>19 or color[2]-color[0]>7:continue
        # The visible side of the housing has a coherent vertical boundary.
        section=g[v+6:v+16,u-13:u+14].astype(float)
        gradients=np.diff(section,axis=1)
        consistency=np.max(np.abs(np.mean(gradients,axis=0)))
        if consistency<4.5 or np.ptp(section.mean(0))<10:continue
        if np.ptp(g[v-4:v+5,u-8:u+9])<28:continue
        # The end face has a boundary above the port. A loose cable or a
        # coloured tabletop mark does not have a continuous end-face edge.
        edge=np.diff(g[v-12:v-1,u-6:u+7].astype(float),axis=0)
        if np.median(np.max(abs(edge),axis=0))<4:continue
        # A translucent box has several adjacent reflections and a much
        # brighter patch below its apparent "slot". Compare only the
        # projected housing itself, independent of table location or support.
        if shell.mean()-level>24:continue
        face_patch=im[v-6:v+6,u-9:u+10].astype(float)
        if np.percentile(np.ptp(face_patch,axis=2),85)>27:continue
        if depth/level<.23 and abs(shell.mean()-level)<10:continue
        score=depth/level-.004*np.std(shell)-.004*np.std(outer)+.015*min(w*h,12)
        candidates.append((score,np.array([u,v],float)))
    if slots:
        nearby=np.asarray(marks,float).reshape(-1,2)
        supported=[]
        for depth,ratio,slot in slots:
            offset=nearby-slot
            d=np.linalg.norm(offset,axis=1)
            close=offset[(d>=4.3)&(d<16.7)]
            if len(close)>8:continue
            if len(close)>=2:
                opposite=np.linalg.norm(close[:,None]+close[None,:],axis=2).min()
                if opposite>4.5 and (ratio<1.5 or depth<.26):continue
            else:
                # An oblique or dim port may lose most of its corner dots.
                # Require stronger asymmetry plus a visible wall and no skin.
                if ratio<1.43 or depth<.255:continue
                u,v=np.rint(slot).astype(int)
                wall=g[v+6:v+15,u-5:u+6];face=g[v-4:v+5,u-5:u+6]
                if np.median(wall)<np.median(face)+5 or np.std(wall)>20:continue
                if np.ptp(g[v+5:v+16,u-12:u+13].mean(0))<10:continue
                if skin_on_target(im[v-6:v+16,u-5:u+6]):continue
                opposite=5.
            u,v=np.rint(slot).astype(int)
            wall=g[v+7:v+16,u-5:u+6]; face=g[v-4:v+5,u-5:u+6]
            if opposite>3.5 and np.median(wall)<np.median(face)+7:continue
            if np.std(wall)>27 and (opposite>3.5 or len(close)<2):continue
            score=min(2.3,ratio)*.3+depth+.07*min(4,len(close))-.10*min(opposite,5.)
            supported.append((score,slot))
        if alternatives is not None:alternatives.extend(supported)
    if len(marks)>=3:
        fitted=layout(np.asarray(marks,float),g,im)
        if fitted is not None:return fitted
    return max(candidates,key=lambda a:a[0])[1] if candidates else oblique_housing(im,g,exclude)

def features(im,*,gray=None):
    k=im.shape[1]/640
    if gray is None:gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    size=int(6*k)*2+1
    local=cv.morphologyEx(gray,cv.MORPH_BLACKHAT,cv.getStructuringElement(cv.MORPH_RECT,(size,size)))
    contours=cv.findContours(cv.threshold(local,24,255,cv.THRESH_BINARY)[1],cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    dots=[];slots=[]
    for c in contours:
        x,y,w,h=cv.boundingRect(c)
        if max(w,h)>36*k or min(w,h)<k*.55:continue
        area=cv.contourArea(c)/k**2
        if area<.45:continue
        p,(a,b),ang=cv.minAreaRect(c)
        short,long=sorted([a/k,b/k])
        if short<.45:continue
        m=cv.moments(c)
        ctr=np.array([m['m10']/m['m00'],m['m01']/m['m00']])
        if .8<=long<=8.5 and long/short<2.45 and area>.32*long*short:
            dots.append((area,ctr))
        if 4<long<33 and 1.65<long/short<11:
            theta=np.deg2rad(ang+(90 if a<b else 0))
            slots.append((ctr,np.array([np.cos(theta),np.sin(theta)]),long*k))
    return gray,np.array([p for _,p in sorted(dots,key=lambda v:-v[0])[:100]]).reshape(-1,2),slots

def _slit(im,previous=None,*,gray=None):
    gray,dots,slots=features(im,gray=gray)
    k=im.shape[1]/640
    best=None
    if len(dots)<2:return None
    # Find two short edges of the same rectangular face. Perspective can
    # shorten either edge. The central slit disambiguates other rectangles.
    for p,axis,length in slots:
        r=dots-p
        u=r@axis;v=r@np.array([-axis[1],axis[0]])
        near=(abs(u)<3.8*length)&(abs(v)<2.2*length)&(abs(u)>.65*length)
        idx=np.flatnonzero(near)
        if len(idx)<3:continue
        # Every triple has the same quality. Compare each distinct pair
        # once, then stop as soon as a three-mark solution is accepted.
        ranked=sorted(idx,key=lambda j:abs(abs(u[j])/length-1.95)+abs(abs(v[j])/length-1.1))
        if best is None or best.quality>.33:
            candidates=dots[ranked[:6]]
            distance=np.linalg.norm(candidates[:,None]-candidates[None,:],axis=2)
            for a,b,c in itertools.combinations(range(len(candidates)),3):
                i,j,m=max(((a,b,c),(a,c,b),(b,c,a)),key=lambda t:distance[t[0],t[1]])
                if distance[i,m]>distance[j,m]:i,j=j,i
                width,height=distance[i,m],distance[j,m]
                if not (2.3*length<height<5.8*length and .36<width/height<.84):continue
                x,y,z=candidates[i],candidates[j],candidates[m]
                h=y-z;w=x-z
                if (np.linalg.norm((x+y)/2-p)<length*.41 and abs(h@w)<.23*height*width
                    and abs(h@axis)>.89*height):
                    best=Face(np.array([z,x,y,x+h]),p,True,.33,inferred=True)
                    break
        if len(idx)>=4:
            pairs=[]
            for side in (-1,1):
                ids=[j for j in ranked if side*u[j]>0 and abs(v[j])>.2*length][:6]
                pairs.append([(i,j) for i in ids for j in ids if v[i]<0<v[j]])
            for (a,b),(c,d) in itertools.product(*pairs):
                pts=dots[[a,b,c,d]]
                w1,w2=pts[1]-pts[0],pts[3]-pts[2]
                h=pts[2:].mean(0)-pts[:2].mean(0)
                l=np.linalg.norm(h);w=np.linalg.norm(w1+w2)/2
                if not 12*k<l<142*k or not .30*l<w<1.13*l:continue
                score=(np.linalg.norm(pts.mean(0)-p)/l+np.linalg.norm(w1-w2)/l*.55+
                    abs(w/l-.59)*.35+abs(length/l-.255)*.6+abs((w1+w2)@h)/(w*l)*.12)
                if score<.46 and (best is None or score<best.quality):
                    best=Face(pts,p,True,score)
    if best is not None:
        best.rim=aperture(im,best)
        if best.rim is not None:return best
    if im.shape[:2]==(1080,1920) and 3<=len(dots)<=8 and slots:
        # A local black-hat can retain low-contrast dots after the absolute
        # thresholds fail. Keep the same aperture check on every candidate.
        from .edge import face_from_marks
        alternative=face_from_marks(im,dots,Face)
        if alternative is not None:return alternative
    if previous is None:return None
    # Recover the occluded socket from a matched visible edge. Match only
    # around the predicted corners; do not propagate a vanished target.
    pred=previous.corners
    span=np.linalg.norm(previous.axis)
    dist=np.linalg.norm(pred[:,None]-dots,axis=2)
    ids=dist.argmin(1)
    valid=np.flatnonzero(dist.min(1)<span*.23)
    if len(set(ids[valid]))<2:return None
    transform,inliers=cv.estimateAffinePartial2D(pred[valid],dots[ids[valid]],ransacReprojThreshold=2*k)
    if transform is None:return None
    M=transform[:,:2]
    center=previous.center@M.T+transform[:,2]
    count=len(set(ids[valid[inliers.ravel().astype(bool)]]))
    if not .55<np.linalg.det(M)<1.8 or count<2:return None
    if count==2 and np.linalg.norm(center-previous.center)>min(13.,.085*span):return None
    return Face(pred@M.T+transform[:,2],center,False,.5,inferred=True,measured_marks=count)

def occupied_face(im):
    """Four visible dots around a plugged-in cable. The central slot may be hidden."""
    gray,dots,_=features(im)
    k=im.shape[1]/640
    # A fiducial must be a local intensity minimum, not a high-contrast
    # rectangle corner produced by the black-hat filter.
    def mark(p):
        x,y=np.rint(p).astype(int);r=int(4*k)
        patch=gray[y-r:y+r+1,x-r:x+r+1]
        if patch.shape!=(2*r+1,2*r+1):return False
        edge=np.r_[patch[0],patch[-1],patch[1:-1,0],patch[1:-1,-1]]
        return float(np.percentile(edge,20))-float(gray[y,x])>16
    dots=np.array([p for p in dots if mark(p)])
    best=None
    for a in dots:
        dist=np.linalg.norm(dots-a,axis=1)
        for b in dots[(dist>9*k)&(dist<65*k)]:
            w=b-a;size=np.linalg.norm(w)
            candidates=dots[(dist>size*1.28)&(dist<size*2.35)&(abs((dots-a)@w)<size**2*.42)]
            for c in candidates:
                d=dots[np.argmin(np.linalg.norm(dots-c-w,axis=1))]
                err=np.linalg.norm(d-c-w)/size
                if err>.28:
                    if abs(np.linalg.norm(c-a)/size-1.68)>.42:continue
                    d=c+w;err=.38
                pts=np.array([a,b,c,d]);center=pts.mean(0)
                pixels=np.rint(.8*pts+.2*center).astype(int)
                if (pixels<0).any() or (pixels[:,0]>=gray.shape[1]).any() or (pixels[:,1]>=gray.shape[0]).any():continue
                if np.median(gray[pixels[:,1],pixels[:,0]])<55:continue
                x,y=np.rint(center).astype(int)
                core=gray[max(0,y-int(size*.3)):y+int(size*.3),max(0,x-int(size*.3)):x+int(size*.3)]
                if core.size==0 or float(core.std())<5 and abs(float(core.mean())-float(gray[pixels[:,1],pixels[:,0]].mean()))<18:continue
                score=err+abs(np.linalg.norm(c-a)/size-1.66)*.23+np.linalg.norm(center/k-[310,165])*.0006
                if best is None or score<best.quality:best=Face(pts,center,False,score)
    return best

class HousingTrack:
    """Carry a measured slot through contrast changes, not through disappearance."""
    def __init__(self):
        self.center=self.ref=None
        self.seen=0
    def lock(self,image,center,stamp):
        x,y=np.rint(center).astype(int)
        patch=image[y-5:y+14,x-7:x+8]
        if patch.shape[:2]==(19,15):
            self.center=center.copy()
            self.ref=cv.cvtColor(patch,cv.COLOR_BGR2GRAY)
            self.seen=stamp
    def measure(self,image,stamp):
        if self.center is None or stamp-self.seen>1200000000:return None
        x,y=np.rint(self.center).astype(int)
        g=cv.cvtColor(image[y-10:y+19,x-12:x+13],cv.COLOR_BGR2GRAY)
        if g.shape!=(29,25):return None
        response=cv.matchTemplate(g,self.ref,cv.TM_CCOEFF_NORMED)
        _,score,_,(u,v)=cv.minMaxLoc(response)
        if score<.67:return None
        sample=g[v:v+19,u:u+15]
        if np.median(sample[:10])-float(sample[3:8,5:10].min())<14:return None
        return np.array([x+u-5,y+v-5],float)

@lru_cache(maxsize=4)
def wrist_calibration(width):
    # Read the same calibration as legacy_engine/wrist.py, without importing
    # the kinematics or motor stack on the camera worker.
    path=ROOT.parents[2]/"legacy_engine/assets/wrist.json"
    profile=json.loads(path.read_text())
    K=np.array(profile["K"],float)
    K[:2]*=width/640.
    return K,np.array(profile["D"],float)

def _refine_aperture(face,im):
    """Locate the centre on the measured rim, not a four-corner midpoint.

    A single homography cannot represent the radial distortion at the image
    edges. Measure the convex rim in the native image, and check its shape
    in the fiducial rectangle before using it.
    """
    if face.rim is None or not face.slot:return face
    rim=np.float32(face.rim)
    H=cv.getPerspectiveTransform(np.float32(face.corners),np.float32([[0,0],[78,0],[0,132],[78,132]]))
    rect=cv.perspectiveTransform(rim[None],H)[0]
    if not np.isfinite(rect).all():return None
    pt,(a,b),ang=cv.minAreaRect(rect)
    width,length=sorted((a,b))
    tilt=abs(((ang+90*(a<b))%180)-90)
    ok=(5.0<=width<=21.5 and 25.<=length<=46. and length>=1.8*width and
        tilt<23 and cv.contourArea(rect)>=130 and np.linalg.norm(np.array(pt)-[39,66])<9.6)
    if not ok:
        if face.edge is None:return None
        # The independently observed near pair remains valid while the lip
        # disappears under the plug. Do not present the plug as a port.
        face.slot=False;face.rim=None
        return face
    m=cv.moments(rim)
    if m["m00"]<=0:return None
    from .plate_clutter import linear_extension
    if linear_extension(im,face.corners):
        # Preserve the measured housing for a change of view. Neither
        # a printed bar nor an occluder is an observed aperture.
        face.slot=False;face.rim=None;face.recenter_only=True
        face.center=np.asarray(face.corners).mean(0)
        face.rim_excluded=True
        return face
    center=np.array([m["m10"],m["m01"]])/m["m00"]
    if not np.isfinite(center).all():return None
    if face.edge is None:
        # Check a physical housing boundary outside the four dark marks.
        # A random group of dots on plain stock has no continuous shell rim.
        extended=np.array([[1.,0.,30.],[0.,1.,30.],[0.,0.,1.]])@H
        tile=cv.cvtColor(cv.warpPerspective(im,extended,(139,193),borderMode=cv.BORDER_REPLICATE),cv.COLOR_BGR2GRAY)
        bands=(tile[4:37,45:94],tile[156:189,45:94],tile[55:138,4:37].T,tile[55:138,102:135].T)
        levels=np.median(np.stack([bands[0],bands[1]]),axis=2)
        sides=np.median(np.stack([bands[2],bands[3]]),axis=2)
        contrast=np.ptp(np.vstack([levels,sides]),axis=1)
        if np.partition(contrast,-2)[-2]<6:
            # A white housing can merge into the table. Require compact
            # dark marks of comparable size in metric-normalised patches.
            dots=np.stack([tile[y-9:y+10,x-9:x+10] for y in (30,162) for x in (30,108)])
            ring=np.concatenate([dots[:,0],dots[:,-1],dots[:,1:-1,0],dots[:,1:-1,-1]],axis=1)
            level=np.median(ring,axis=1)
            depth=level-dots[:,7:12,7:12].min(axis=(1,2))
            areas=(dots<(level-.35*depth)[:,None,None]).sum(axis=(1,2))
            usable=areas[(depth>20)&(areas>=10)&(areas<130)]
            if len(usable)<3 or usable.max()>2.45*usable.min():return None
            if tilt>14 or length<26 or width>17:return None
    face.center=center
    return face

def classify_face(face,shape):
    """Return a scored observation. Scores are geometric, not probabilities."""
    if face is None:return None
    center=np.asarray(face.center,float)
    corners=np.asarray(face.corners,float)
    if center.shape!=(2,) or corners.shape!=(4,2) or not np.isfinite(center).all() or not np.isfinite(corners).all():
        return None
    h,w=shape[:2]
    if np.any(center<0) or center[0]>=w or center[1]>=h:return None
    K,_=wrist_calibration(w)
    radii=np.linalg.norm((np.vstack([center,corners])-K[:2,2])/K.diagonal()[:2],axis=1)
    face.radius=float(radii[0])
    actual_pair=face.edge is not None
    if not face.measured_marks:
        face.measured_marks=(2 if actual_pair and (face.inferred or not face.slot)
            else 3 if face.quality==.33 else 2 if face.inferred else 4)
    if not face.confidence:
        score={2:.47,3:.64,4:.93}.get(face.measured_marks,.35)
        if face.rim is not None:score+=.04
        face.confidence=float(np.clip(score-.22*max(0.,face.radius-.60),0.,1.))
    # At the periphery the old radial polynomial folds back on itself.
    # A real pair in the central gripper window remains independent of
    # projected, occluded corners. Never treat a peripheral cue as metric.
    if (face.radius>=.94 or (not actual_pair and
            (radii[1:].max()>1.07 or np.any(corners<4) or
             np.any(corners[:,0]>w-5) or np.any(corners[:,1]>h-5)))):
        face.recenter_only=True
    return face

def detect(im,previous=None,held=None,*,recover_sleeve=True,sleeve=None):
    # Reuse only this exposure's grayscale conversion. Local mark searches
    # still run on their original crops, with their original border rules.
    frame={}
    if getattr(previous,'crop_only',False):
        from .edge import tracked_edge
        local=tracked_edge(im,previous,Face)
        if local is not None:return classify_face(_refine_aperture(local,im),im.shape)
        previous=None
    face=_detect_raw(im,previous,held,recover_sleeve=recover_sleeve,frame=frame,sleeve=sleeve)
    if getattr(face,'terminal_only',False):
        return classify_face(face,im.shape)
    if im.shape[:2]==(1080,1920):
        if face is not None:face=_refine_aperture(face,im)
        partial=bool(face is not None and face.slot and face.edge is None and
            face.quality==.33 and np.linalg.norm(face.center-[929.,510.])<170.)
        if recover_sleeve and (face is None or partial or (face.edge is not None and previous is None)):
            from .edge import marks,occluded_face,supported_pair
            gray=frame.get('gray')
            if gray is None:gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
            origin=np.array([554,213])
            dots=marks(gray[213:828,554:1316])+origin
            if len(dots)>=2:
                # Three dots plus a dark ferrule can mimic an aperture.
                # A competing group of dark features within the same face
                # must not turn a missing fourth corner into a socket.
                if partial and len(dots)>=6:
                    dst=np.float32([[-.5,-.5],[.5,-.5],[-.5,.5],[.5,.5]])
                    H=cv.getPerspectiveTransform(np.float32(face.corners),dst)
                    local=cv.perspectiveTransform(np.float32(dots)[None],H)[0]
                    within=(np.abs(local)<[.67,.62]).all(axis=1)
                    matched=np.linalg.norm(local[:,None]-dst,axis=2).min(axis=1)<.065
                    middle=(np.abs(local)<[.095,.165]).all(axis=1)
                    competitor=within & ~matched & ~middle
                    if held is not None:competitor&=np.linalg.norm(dots-held[1],axis=1)>16.
                    if competitor.any():face=None
                observed=occluded_face(im,gray,dots,held,Face)
                if observed is not None:
                    if (face is None or not face.slot or face.edge is None or observed.edge is None or
                        np.max(np.linalg.norm(observed.edge-face.edge,axis=1))>3.):
                        face=observed
                elif face is not None and face.edge is not None:
                    # Do not bootstrap an unverified two-dot solution in
                    # clutter. A matched prior remains an independent check.
                    lower=dots[(dots[:,1]>495)&(dots[:,1]<810)&
                               (dots[:,0]>650)&(dots[:,0]<1210)]
                    # A wide horizontal long edge on a sideways charger is
                    # not a lower short pair. The rest of the measured dots
                    # must also fit a four-mark perspective pose. A pair alone
                    # is useful only without unrelated adjacent competitors.
                    if held is not None:
                        keep=np.linalg.norm(dots-held[1],axis=1)>16.
                        evidence=dots[keep]
                    else:evidence=dots
                    close=evidence[np.linalg.norm(evidence-face.center,axis=1)<244.]
                    span=float(np.linalg.norm(face.edge[0]-face.edge[1]))
                    far_first=face.corners[:2,1].mean()<face.corners[2:,1].mean()
                    short=face.corners[2:] if far_first else face.corners[:2]
                    short=short[np.argsort(short[:,0])]
                    direct=(face.slot and face.rim is not None and not face.inferred
                            and face.quality<.3 and np.max(np.linalg.norm(short-face.edge,axis=1))<2.)
                    if not direct and (len(lower)>=3 or len(close)>=4 or span>184.):
                        if len(close)>6 or not supported_pair(face.edge,gray,close):
                            face=None
        if recover_sleeve and (face is None or (face.edge is None and
                np.linalg.norm(face.center-[930.,511.])<155.)):
            from .plate_pose import reacquire
            plate=reacquire(im,frame.get('gray'),Face,previous,held)
            if plate is not None and (face is None or np.linalg.norm(plate.center-face.center)<24.):
                face=_refine_aperture(plate,im)
        if recover_sleeve and face is None and frame.get('dots') is not None:
            from .wrist_outline import observe
            face=observe(frame['gray'],frame['dots'],Face,previous)
            if face is None and len(frame['dots'])>=5:
                from .plate_clutter import recover
                face=recover(im,frame['gray'],frame['dots'],held,previous)
        if face is not None and face.rim is not None and face.edge is None:
            from .plate_clutter import ambiguous_slit
            if ambiguous_slit(frame.get('gray'),frame.get('dots'),face,held):return None
    return classify_face(face,im.shape)

def _detect_raw(im,previous=None,held=None,*,recover_sleeve=True,frame=None,sleeve=None):
    if previous is not None:
        from .edge import tracked_edge
        local=tracked_edge(im,previous,Face)
        if local is not None:return local
    from .edge import marks,face_from_marks,visible_edge
    if im.shape[:2]!=(1080,1920):return _slit(im,previous)
    if recover_sleeve and held is None:
        # The bright sleeve hides the metal when fully seated. Reacquire
        # the near pair locally before clutter elsewhere can win a slit match.
        from .seating import contact
        crop=cv.cvtColor(im[455:850,610:1250],cv.COLOR_BGR2GRAY)
        near=marks(crop)+[610,455]
        pair=visible_edge(im,near,None,Face)
        if pair is not None:
            seat=contact(im,pair.edge,0,sleeve=sleeve) if sleeve is not None else contact(im,pair.edge,0)
            close_sleeve=bool(seat is not None and seat.hidden and not seat.obstructed
                              and seat.visible_metal_px is None and abs(seat.side)<.067
                              and .475<seat.separation<.605 and seat.shadow<.11)
            if (seat is not None and 156.<seat.span<201. and (seat.seated or close_sleeve)
                and (seat.sleeve_quality or 0.)>=.56):
                # The metal is behind the end face. This is a measured
                # lower pair for relative tracking, never an open aperture.
                pair.terminal_only=True
                return pair
    gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    if frame is not None:frame['gray']=gray
    dots=marks(gray)
    if frame is not None:frame['dots']=dots
    # Search a projected, native-resolution window before a full slit pass.
    # For a full reacquisition the entire frame remains available.
    if previous is not None:
        radius=max(180.,1.65*np.linalg.norm(previous.axis))
        local=dots[np.linalg.norm(dots-previous.center,axis=1)<radius]
    else:local=dots
    tried=4<=len(local)<=12
    first=face_from_marks(im,local,Face) if tried else None
    f=first
    if f is None or f.quality==.33:
        fallback=_slit(im,previous,gray=gray)
        if fallback is not None and (f is None or (fallback.slot and fallback.quality<.33)):f=fallback
    # An inferred fourth dot is weaker evidence than a verified near pair
    # and a visible metal tip. Reject extrapolation into table clutter.
    edge_tried=f is not None and f.quality==.33 and held is not None
    if edge_tried:
        e=visible_edge(im,dots,previous,Face)
        if (e is not None and np.linalg.norm(e.center-held[1])<48
            and np.linalg.norm(f.center-e.center)>80):
            return e
    if f is not None and f.slot and (np.linalg.norm(f.center-[930,480])>100 or abs(f.axis[0])>abs(f.axis[1])):
        return f
    if f is None or not f.slot:
        # A full, order-preserving subset is the same mark array, even
        # when the first rim test failed. Do not repeat up to 48 warps.
        measured=first if tried and len(local)==len(dots) else face_from_marks(im,dots,Face)
        if measured is not None:f=measured
    if held is not None or previous is not None:
        pair=e if edge_tried else visible_edge(im,dots,previous,Face)
        if pair is not None:
            if f is None or not f.slot:return pair
            if np.linalg.norm(f.center-pair.center)<35 and abs(f.axis[0])<abs(f.axis[1]):
                f.edge=pair.edge
    if f is None and previous is not None and len(dots)>=3:
        # The tip can hide the slit and merge with one marker. Recover a
        # coarse centre only from distinct current markers, never from a
        # prediction alone. This branch cannot supply a near-side pair.
        pred=previous.corners
        dist=np.linalg.norm(pred[:,None]-dots,axis=2)
        nearest=dist.argmin(axis=1)
        match=np.flatnonzero(dist.min(axis=1)<min(12.,.065*np.linalg.norm(previous.axis)))
        if len(match)>=3 and len(set(nearest[match]))==len(match):
            M,inliers=cv.estimateAffinePartial2D(pred[match],dots[nearest[match]],ransacReprojThreshold=2.)
            if M is not None and inliers.sum()>=3 and .82<np.linalg.det(M[:,:2])<1.22:
                return Face(pred@M[:,:2].T+M[:,2],previous.center@M[:,:2].T+M[:,2],False,.5,
                            inferred=True,measured_marks=int(inliers.sum()))
    return f

def oblique_housing(im,gray,exclude):
    """Oblique, shadowed face above a light housing. No stand or absolute target coordinates."""
    best=None
    for cut in (155,170,185,200):
        mask=cv.inRange(gray[230:],75,cut)
        contours=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE,offset=(0,230))[0]
        for c in contours:
            area=cv.contourArea(c)
            if not 75<=area<=400:continue
            (x,y),(w,h),angle=cv.minAreaRect(c)
            short,long=sorted((w,h))
            if not (7<=short<=17 and 15<=long<=28 and 1.2<long/short<2.9 and area>.49*w*h):continue
            u,v=round(x),round(y)
            if not (16<u<gray.shape[1]-16 and 241<v<gray.shape[0]-22):continue
            if exclude is not None and exclude(u,v):continue
            if cv.pointPolygonTest(c,(x,y),True)<1.5:continue
            # Rotate samples to the measured face, including the casing below.
            a=np.deg2rad(angle if w>=h else angle+90)
            uv=np.mgrid[-3:4,-6:7].reshape(2,-1).T
            grid=np.rint(uv@np.array([[-np.sin(a),np.cos(a)],[np.cos(a),np.sin(a)]])+[x,y]).astype(int)
            colors=im[grid[:,1],grid[:,0]].astype(float)
            if np.percentile(np.ptp(colors,axis=1),80)>23:continue
            value=colors.mean(1)
            dark=np.median(value[np.linalg.norm(uv,axis=1)<=1.5])
            rim=np.median(value[np.linalg.norm(uv,axis=1)>3])
            if dark<78 or rim-dark<10 or np.percentile(value,5)<78:continue
            body=im[v+8:v+17,u-4:u+5].astype(float)
            if body.mean()<rim+15 or body.std()>26 or np.median(np.ptp(body,axis=2))>23:continue
            score=(rim-dark)+22*area/(w*h)-.6*abs(long-21)
            if best is None or score>best[0]:best=score,np.array([x,y])
    return None if best is None else best[1]
