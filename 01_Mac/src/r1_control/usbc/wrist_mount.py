"""Dec 28 post-impact wrist registration. Raw camera and nominal optics are immutable."""
from dataclasses import replace
from functools import lru_cache
import cv2 as cv
import numpy as np

@lru_cache(maxsize=2)
def remap(dx=.1,dy=40.6,roll=3.85):
    import wrist
    from scipy.spatial.transform import Rotation
    K=wrist.K.copy();K[:2]*=3.
    def ray(x,y):
        a=np.r_[cv.undistortPoints(np.array([[[x,y]]],float),K,wrist.D).ravel(),1.]
        return a/np.linalg.norm(a)
    a=ray(929.35,442.);b=ray(929.35+dx,442.+dy)
    axis=np.cross(a,b);R=(Rotation.from_rotvec(-np.deg2rad(roll)*b)*Rotation.from_rotvec(axis*np.arcsin(np.linalg.norm(axis))/np.linalg.norm(axis))).as_matrix()
    yy,xx=np.mgrid[0:1081:8,0:1921:8]
    grid=np.stack([xx,yy],-1).astype(float)
    from .wrist_lens import rays
    # Camera radial model is nonmonotone at the periphery. Use local approximation outside metric range.
    x,y=grid.reshape(-1,2).T;uv=(grid.reshape(-1,2)-K[:2,2])/K.diagonal()[:2];mask=np.linalg.norm(uv,axis=1)<1.02
    affine=cv.getRotationMatrix2D((929.35,442.),roll,1)
    affine[:,2]+=[dx,dy]
    pts=np.c_[x,y,np.ones(len(x))]@affine.T
    r=rays(grid.reshape(-1,2)[mask],K,wrist.D,search=True)
    g=cv.projectPoints(np.c_[r,np.ones(len(r))]@R.T,np.zeros(3),np.zeros(3),K,wrist.D)[0].reshape(-1,2)
    w=np.clip((1.02-np.linalg.norm(uv[mask],axis=1))/.12,0,1)[:,None]
    pts[mask]+=w*(g-pts[mask])
    delta=cv.resize((pts.reshape(grid.shape)-grid).astype('float32'),(1928,1088),interpolation=cv.INTER_LINEAR)[4:1084,4:1924]
    Y,X=np.indices((1080,1920),dtype='float32');delta[:,:,0]+=X;delta[:,:,1]+=Y
    return cv.convertMaps(delta,None,cv.CV_16SC2)


def shifted(image):
    # Compare the two dark pad bevels independently, never the cable or the socket.
    if not isinstance(image,np.ndarray) or image.shape!=(1080,1920,3):return False
    x=np.array([850,865,875,889,897,955,970,980,990,1000])
    a=image[350:525,x,1].astype(np.int16)
    y=np.array([456,470,479,484,484,481,478,475,463,452])-350
    j=np.arange(len(x))
    inside=a[y-8,j]<73
    outside=a[y+8,j]-a[y-8,j]>44
    supports=inside & outside & (a[y-25,j]<75)
    return bool(supports[:5].sum()>=4 and supports[5:].sum()>=4)

SIDE=(-22.,-11.,1.2)
LOW_SIDE=(-26.,0.,1.0)
def side_mount(im,profile=SIDE):
    # Search on the two rigid pad corners, never on the plug or aperture.
    if not isinstance(im,np.ndarray) or im.shape!=(1080,1920,3):return False
    from .grip_pose import _jaw_edges
    dx,dy,angle=profile
    x,y=792+int(dx),250+int(dy)
    tile=im[y:y+340,x:x+280]
    gray=cv.GaussianBlur(cv.cvtColor(tile,cv.COLOR_BGR2GRAY).astype(np.float32),(7,7),1.25)
    m=cv.getRotationMatrix2D((137.35,192.),angle,1.)
    edges=_jaw_edges(cv.warpAffine(gray,m,(280,340),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP))
    if edges is None:return False
    mid,left,right,confidence=edges
    return bool(confidence>=.70 and abs(mid[0]-929.35)<=5.5 and abs(mid[1]-442.)<4.
                and abs(right[1]-left[1])<2. and 89.<right[0]-left[0]<107.)

class Registration:
    def __init__(self):
        self.camera=None
        self.last=0
        self.last_full_scan=0
        self.hits=0
        self.active=False

    def frame(self,cam,frame):
        if frame is None:return frame
        key=(id(cam),getattr(frame,'generation',None))
        if key!=self.camera:
            self.camera=key
            self.last=0;self.last_full_scan=0;self.hits=0;self.active=False
        candidate=None
        if not self.active and frame.ns>self.last:
            if shifted(frame.image):
                candidate=1
            elif not self.last_full_scan or frame.ns-self.last_full_scan>=45_000_000:
                self.last_full_scan=frame.ns
                candidate=2 if side_mount(frame.image) else 3 if side_mount(frame.image,LOW_SIDE) else 0
        if candidate is not None:
            self.hits=(self.hits+1 if 0<frame.ns-self.last<180_000_000
                       and candidate==getattr(self,'profile',0) else 1) if candidate else 0
            self.profile=candidate
            self.last=frame.ns
            # Lock for this mounting session, including wide-open jaws and occlusion.
            self.active=self.hits>=3
        # Lateral-only pad displacement is not proof of camera rotation.
        # Keep the side-video validated rays. The translated bevel ROI in
        # grip_pose measures the fingers in these sensor coordinates.
        if not self.active or self.profile==3:return frame
        return replace(frame,image=cv.remap(frame.image,*remap(*((),SIDE,LOW_SIDE)[self.profile-1]),cv.INTER_LINEAR))
