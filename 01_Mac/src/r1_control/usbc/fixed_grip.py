"""A measured hand-to-plug transform valid for one uninterrupted grasp."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np


def paint_features(shot):
    """Same-frame stripe centroid relative to the actual sleeve shoulder."""
    s=shot.sleeve
    w=shot.wrist
    if getattr(shot,'contact_occluded',False) or getattr(shot,'occupied',False):
        return None
    stripe=paint_component(getattr(w,'image',None),s)
    if stripe is None:return None
    v,u=stripe
    return np.array([u.mean()-s.shoulder[0],v.mean()-s.shoulder[1],np.ptp(v)+1.])


def projected_lip(fit,features):
    """Short painted plug, wrist pixels, only for initial tool registration.

    A robust fit to the exposed metal lip in the marked teaching recording.
    See 验证/现场回归/marked_validation.py. The paint ends before the metal.
    There is deliberately no LipMeasurement, fresh-tip or seating evidence.
    """
    if fit.paired_group!='short' or fit.blend>.15 or not np.isfinite(features).all():
        return None
    x,y,height=features
    hx,hy,tx,ty=fit.sleeve
    if not (-.5<x<5. and 10.<y<17. and 22.<=height<=34.
            and 31.<hy<39. and 110.<hy-ty<122.):
        return None
    dx=1.364+1.169*(x-2.)
    dy=32.124+.331*(y-13.)+.065*(height-27.)
    if abs(dx-(hx-tx)*dy/(hy-ty))>2.6:return None
    return fit.jaw+fit.sleeve[:2]+[dx,dy]


def _stripe_on_bilateral_axis(image, sleeve, rows, cols):
    """Cross-check a truncated wall fit using both visible sleeve edges.

    Only the taper between the two dark finger pads supplies this secondary
    axis. A red object alone cannot move the search centre or enlarge it.
    """
    if not (30. < sleeve.width_px < 35. and
            104. < sleeve.shoulder[1]-sleeve.top[1] < 131.):
        return False
    x, y = np.rint(sleeve.shoulder).astype(int)
    top = int(round(sleeve.top[1]))
    if x < 43 or x+43 >= image.shape[1] or top < 0:
        return False
    yy = np.arange(top+13,y-40,3)
    tile = cv.cvtColor(image[yy,x-43:x+44],cv.COLOR_BGR2GRAY).astype(np.float32)
    centre = tile[:,40:47].mean(axis=1)
    walls = np.stack((tile[:,43::-1],tile[:,43:]),axis=1)
    outside = walls[:,:,-6:].mean(axis=2)
    half = .5*(centre[:,None]+outside)
    k = (walls < half[:,:,None]).argmax(axis=2)
    index = np.arange(len(yy))[:,None]
    side = np.arange(2)
    hi,lo = walls[index,side,k-1],walls[index,side,k]
    valid = ((outside < 67.) & (centre[:,None] - outside > 48.)
             & (k >= 8) & (k <= 31) & (hi-lo > 2.)).all(axis=1)
    edge = k-1+(hi-half)/np.maximum(hi-lo,1.)
    width = edge.sum(axis=1)
    valid &= (width > 26.) & (width < 46.)
    if valid.sum() < 14 or np.ptp(yy[valid]) < 42:
        return False
    mid = x + .5*(edge[valid,1] - edge[valid,0])
    du = yy[valid] - yy[valid].mean()
    slope = float(du @ mid / (du @ du))
    taper = float(du @ width[valid] / (du @ du))
    if (abs(slope) > .16 or not .04 < taper < .23 or
            np.sqrt(np.mean((mid-mid.mean()-slope*du)**2)) > .48):
        return False
    offset = cols - (mid.mean()+slope*(rows-yy[valid].mean()))
    return (abs(np.median(offset)) < .15*sleeve.width_px and
            np.max(abs(offset)) < .36*sleeve.width_px)


def paint_component(image, sleeve):
    """Return pixels of an isolated red stripe on the exposed metal, if present.

    The paint does not necessarily reach the physical lip. Its lower end
    cannot supply an insertion depth or stand in for a missing tip.
    """
    if (sleeve is None or not getattr(sleeve, 'shoulder_observed', False)
            or getattr(sleeve, 'confidence', 0.) < .62 or getattr(sleeve, 'bright_transition', False)
            or not 30. < getattr(sleeve, 'width_px', 0.) < 49.
            or getattr(image, 'shape', None) != (1080,1920,3)):
        return None
    shoulder = np.asarray(sleeve.shoulder, float)
    axis = shoulder - np.asarray(sleeve.top, float)
    if not np.isfinite([shoulder,axis]).all() or not 80. < axis[1] < 145.:
        return None
    x,y = np.rint(shoulder).astype(int)
    tile = image[y-12:y+57,x-32:x+33]
    if tile.shape != (69,65,3):
        return None
    b,g,r = cv.split(tile.astype(np.int16))
    red = ((r-g>24) & (r-b>22) & (abs(g-b)<26)).astype(np.uint8)
    if red.sum()<75:
        return None
    _, labels, boxes, _ = cv.connectedComponentsWithStats(red)
    for label,(u,v,width,height,size) in enumerate(boxes[1:],1):
        if not (5<=width<=17 and 18<=height<=39 and 75<=size<=430
                and 7<=v<=17 and height>1.55*width and size>.47*width*height):
            continue
        rows,cols = np.nonzero(labels==label)
        distance = cols-32-(rows-12)*axis[0]/axis[1]
        # Reflected skin on unpainted metal may meet the outer colour
        # limits but lacks a saturated red core. No skin pixel is cleared
        # when the candidate is only a warm reflection.
        drb = r[rows,cols]-b[rows,cols]
        drg = r[rows,cols]-g[rows,cols]
        chroma = np.median((g[rows,cols]-b[rows,cols])/drb)
        if chroma>.32 or np.count_nonzero((drb>39)&(drg>28)) < .20*size:
            continue
        if np.max(abs(distance))>.46*sleeve.width_px:
            continue
        if (abs(np.median(distance))>.25*sleeve.width_px
                and (chroma>.20 or not _stripe_on_bilateral_axis(
                    image,sleeve,rows+y-12,cols+x-32))):
            continue
        # Do not exempt a stripe connected to a hand or another warm object.
        region = (slice(v-5,v+height+5),slice(max(0,u-6),u+width+6))
        surround = (r[region]-b[region]>30) & (r[region]-g[region]>15)
        halo=cv.dilate((labels[region]==label).astype(np.uint8),np.ones((5,5),np.uint8))
        extra=surround & (halo==0)
        if np.count_nonzero(extra)>12:
            # Weak colour bleed at the very end of the stripe can occupy
            # several compressed rows. Never exempt an extra skin-coloured
            # pixel, a lateral connection, or a warm patch beyond the tip.
            rr,cc=np.nonzero(extra)
            if (chroma>.20 or np.any(r[region][extra]-b[region][extra]>39)
                    or np.any(rr+region[0].start<v+height)
                    or np.any(cc+region[1].start<u) or np.any(cc+region[1].start>=u+width)
                    or not _stripe_on_bilateral_axis(image,sleeve,rows+y-12,cols+x-32)):
                continue
        return rows+y-12,cols+x-32
    return None


@dataclass(frozen=True)
class FixedGrip:
    camera: object
    generation: int
    opening: float
    point: tuple
    angle: float
    stamp: int

    @classmethod
    def capture(cls, shot, grip, cfg):
        from .removal import loaded
        point = tuple(float(cfg[k]) for k in ('tip_mm','tip_side_mm','tip_cross_mm'))
        angle = float(cfg.get('_plug_tilt_deg',0.))
        if not loaded(grip) or not np.isfinite([*point,angle]).all():
            return None
        return cls(shot.cam,getattr(shot.wrist,'generation',0),float(grip['opening']),
                   point,angle,int(shot.wrist.ns))

    def same_hold(self, shot, grip):
        from .removal import loaded
        return (self.camera is shot.cam and self.generation==getattr(shot.wrist,'generation',0)
                and loaded(grip or {})
                and abs(float(grip['opening'])-self.opening)<.005)
