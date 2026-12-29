"""Map measured colour optics back to the ray convention of USB-C geometry.

Neither the factory assets nor the camera buffers are mutated. The wrist
registration (if present) precedes both calibration and rectification.
"""
from dataclasses import replace
import cv2 as cv
import numpy as np
from ..camera_fit import validate_profile
from .wrist_lens import rays, METRIC_RADIUS


def source_map(name, profile):
    validate_profile(profile, name)
    w,h=profile["size"]
    if name=="wrist":
        import wrist
        reference=wrist.K.copy()
        reference[:2]*=w/640.
    else:
        from transfer import CAM
        reference=CAM.K.copy()
        reference[:2]*=w/640.
        reference[:2,2]+=.5*(w/640.-1.)
    K=np.asarray(profile["K"],float)
    dist=np.asarray(profile["D"],float)
    # Interpolate displacements rather than absolute coordinates. Grid
    # vertices are pixel centres and must not shift during upsampling.
    step=4
    y,x=np.mgrid[:h+1:step,:w+1:step]
    uv=np.c_[x.ravel(),y.ravel()].astype(float)
    xy=(uv-reference[:2,2])/reference.diagonal()[:2]
    limit=float(profile["validRadius"])
    if name=="wrist":
        limit=min(limit,METRIC_RADIUS)
        valid=np.linalg.norm(xy,axis=1)<1.02
        exact=rays(uv[valid],reference,wrist.D)
        if exact is None:raise ValueError("腕部参考射线超出标定范围")
        xy[valid]=exact
    radius=np.linalg.norm(xy,axis=1)
    mask=radius<limit
    src=cv.projectPoints(np.c_[xy[mask],np.ones(mask.sum())],np.zeros(3),np.zeros(3),K,dist)[0].reshape(-1,2)
    delta=np.zeros_like(uv)
    border=np.minimum(src,[w-1,h-1]-src).min(1)
    weight=np.clip(np.minimum((limit-radius[mask])/(.09*limit),border/14.),0.,1.)
    delta[mask]=(src-uv[mask])*(weight*weight*(3.-2.*weight))[:,None]
    if not np.isfinite(delta).all():raise ValueError("标定映射含无效坐标")
    # Source map is cached for this optics profile. Only the fixed-point
    # remap runs on the per-frame path.
    yy,xx=np.indices((h,w),np.float32)
    change=cv.remap(delta.reshape((*x.shape,2)).astype("f"),xx/step,yy/step,cv.INTER_LINEAR)
    change[:,:,0]+=xx
    change[:,:,1]+=yy
    return cv.convertMaps(change,None,cv.CV_16SC2)


class CameraMap:
    def __init__(self,profiles=None):
        self.profiles=profiles or {}
        self.maps={}
        self.status={}
        for name,p in self.profiles.items():
            try:
                self.maps[name]=source_map(name,p)
                self.status[name]="等待匹配的彩色画面"
            except (cv.error,ValueError,KeyError,TypeError,IndexError):
                self.status[name]="本机标定无效，沿用随包参数"

    def apply(self,name,frame,registration=None):
        if frame is None or name not in self.maps:return frame
        p=self.profiles[name]
        native=getattr(frame,"native_color",None) if name=="scene" else None
        image=native if native is not None else frame.image
        space="wrist_pipeline" if name=="wrist" else ("scene_native" if native is not None else "scene_pipeline")
        mount=getattr(registration,"profile",0) if getattr(registration,"active",False) else 0
        if mount not in (1,2):mount=0
        if (getattr(frame,"depth",None) is not None or p["space"]!=space
                or mount!=p["mount"] or tuple(p["size"])!=image.shape[1::-1]):
            self.status[name]="画幅或安装位置不同，沿用随包参数"
            return frame
        mapped=cv.remap(image,*self.maps[name],cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        self.status[name]="本机标定已应用"
        if native is not None:
            small=cv.resize(mapped,frame.image.shape[1::-1],interpolation=cv.INTER_AREA)
            return replace(frame,image=small,native_color=mapped)
        return replace(frame,image=mapped)
