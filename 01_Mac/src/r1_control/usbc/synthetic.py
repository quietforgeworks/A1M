"""Procedural charger geometry. Used by the template builder and offline benchmark only."""
import cv2 as cv
import numpy as np

def render(shape,center,scale,az,tilt,light=1.,occlusion='clear',seed=0,negative=False):
    rng=np.random.default_rng(seed)
    h,w=shape
    g=np.full((h,w),int(rng.uniform(148,253)),np.uint8)
    x,y=center
    for i in range(12):
        u,v=int(rng.uniform(0,w)),int(rng.uniform(0,h))
        if abs(u-x)<85*scale and abs(v-y)<85*scale:continue
        cv.rectangle(g,(u,v),(u+int(rng.uniform(5,w*.2)),v+int(rng.uniform(4,h*.18))),int(rng.uniform(20,250)),-1)
    a,b=np.radians([az,tilt])
    def uv(pts,z=0):
        X,Y=np.array(pts,dtype=float).T
        u=X*np.cos(a)-Y*np.sin(a);v=Y*np.cos(a)+X*np.sin(a)
        d=1+(v*np.sin(b)+z*np.cos(b))/165
        return np.column_stack([x+u*scale/d,y+(v*np.cos(b)+z*np.sin(b))*scale/d])
    corners=uv([[-9.75,-16.5],[9.75,-16.5],[-9.75,16.5],[9.75,16.5]])
    obj=[[-10,-20],[10,-20],[13,-17],[13,17],[10,20],[-10,20],[-13,17],[-13,-17]]
    top=uv(obj);bottom=uv(obj,41)
    if not negative:
        cv.fillConvexPoly(g,cv.convexHull(np.int32(np.vstack([top,bottom]))),int(rng.uniform(177,232)))
        cv.fillConvexPoly(g,np.rint(top).astype('int32'),int(rng.uniform(150,216)))
        for p in corners:
            cv.circle(g,tuple(np.rint(p).astype(int)),max(1,round(.8*scale)),28,-1,cv.LINE_AA)
        p,q=uv([[0,-3.25],[0,3.25]])
        cv.line(g,tuple(np.rint(p).astype(int)),tuple(np.rint(q).astype(int)),32,max(1,round(scale*1.75)),cv.LINE_AA)
        if occlusion=='edge':cv.rectangle(g,(x-int(35*scale),y-int(28*scale)),(x-int(7*scale),y-int(5*scale)),65,-1)
        if occlusion=='tip':cv.rectangle(g,(x-int(8*scale),y-int(33*scale)),(x+int(8*scale),y+int(4*scale)),24,-1)
        if occlusion=='full':cv.rectangle(g,(x-int(35*scale),y-int(35*scale)),(x+int(35*scale),y+int(53*scale)),71,-1)
    g=cv.GaussianBlur(g,(5,5),.8 if scale<1 else 1.25)
    if light!=1:g=cv.convertScaleAbs(g,alpha=light)
    if seed%3==0:
        ramp=np.linspace(.64,1.1,w,dtype=np.float32)
        g=np.minimum(g*ramp,255).astype('uint8')
    return cv.cvtColor(g,cv.COLOR_GRAY2BGR),corners

def patterns():
    # Only interior surface pixels. Ignore every pixel outside the housing.
    results=[]
    for az in range(0,180,15):
        a=np.deg2rad(az)
        y,x=np.indices((31,31),dtype=float)
        dx=x-15;dy=y-11
        u=(dx*np.cos(a)+dy*1.65*np.sin(a))/.55
        v=(-dx*np.sin(a)+dy*1.65*np.cos(a))/.55
        mask=(abs(u)<12)&(abs(v)<19)
        body=(abs(dx)<5)&(dy>0)&(dy<16)
        blank=np.where(mask,188.,218.)
        slot=(abs(u)<1.55)&(abs(v)<4.3)
        blank[slot]=55
        mat=cv.GaussianBlur(blank,(3,3),.72)
        results.append(np.uint8(mat*(mask|body)))
    return np.stack(results)
