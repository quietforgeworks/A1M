"""Aim the wrist camera at the coarse target and sweep both image axes."""
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry_usb import orientation,yaw

# First crossings are shallow. Sweep in both directions and include upper
# and lower rows. Coordinates are camera-frame turn angles, in degrees.
SWEEP=((0,0),(-12,0),(12,0),(21,-9),(0,-9),(-21,-9),
       (-21,11),(0,11),(21,11),(12,18),(-12,18),(0,0))

def approach_rate(gap,turning):
    """C2 speed envelope for free approach only. Distance is the normal gap.

    Meet each existing cap from below. Zero slope and curvature at the
    joins avoid changing gears on repeated observations close to a boundary.
    Insertion and retreat have separate, lower limits.
    """
    if not np.isfinite(gap):raise ValueError("端面轴距无效")
    if gap<=10.:return .60
    midspeed=1.18 if turning else 1.
    cruise=1.55 if turning else 1.28
    if gap>=44.:return cruise
    if gap<18.:lo,hi,a,b=10.,18.,.60,.84
    elif gap<30.:lo,hi,a,b=18.,30.,.84,midspeed
    else:lo,hi,a,b=30.,44.,midspeed,cruise
    u=(gap-lo)/(hi-lo)
    return float(a+(b-a)*u**3*(10.+u*(-15.+6.*u)))

def view(anchor,index,cfg,scale=1.):
    import wrist
    # Include a second reachable gripper heading if the closest wrist branch
    # cannot cover a side view. Compute about the optical frame, not base Z.
    cycle,step=divmod(index,len(SWEEP))
    heading=[180,158,192,0,-18,145][cycle%6]
    turn,pitch=[int(round(v*scale)) for v in SWEEP[step]]
    base=orientation(np.deg2rad(heading))
    A=wrist.A[:3,:3]
    swing=Rotation.from_euler('yx',[turn,pitch],degrees=True).as_matrix()
    R=base@A@swing@A.T
    pt=anchor.copy()
    pt[2]+=49.
    pt+=base[:,1]*(21.+turn*.5)+base[:,2]*(pitch*.6)
    return pt,R,turn,pitch

def approach_options(t,p,r,cfg,clearance,*,confirmed=False):
    """Sort observation poses by proximity and wrist twist. Final seating has no lateral or tilt alternatives."""
    from .alignment import axes,tool_rotation,errors
    a,b,gap,turn,tilt=errors(t,p,r,cfg)
    n=axes(t)[:,2]
    lateral=np.hypot(a,b)
    continuous_approach=(cfg.get('_single_stroke') and confirmed and 14.<gap<=44.
                         and lateral<1.2 and abs(turn)<.04 and tilt<.05)
    far=(gap>40 and not continuous_approach) or lateral>28 or tilt>.32
    radial=t.xyz.copy();radial[2]=0;radial/=max(1.,np.linalg.norm(radial))
    tangent=np.cross(-n,radial)
    tangent/=max(1.e-6,np.linalg.norm(tangent))
    candidates=[]
    if far:
        choices=[(38.,0,0),(26.,0,0),(44.,8,0),(32.,13,15),(29.,18,29),(32.,22,48),(45.,25,64)]
    else:
        # Keep enough room to align before the last descent. In particular
        # do not spend a full 16 mm descending while still off-axis.
        if continuous_approach:
            h=5.5
        elif gap>14:
            # Merge the final observation and approach only when the same
            # target is already nearly coaxial. Keep the larger clearance
            # for turns and large transverse changes.
            if (lateral<1.2 and abs(turn)<.04 and tilt<.05
                    and (gap<30 or (confirmed and gap<=40 and t.slot))):
                h=6.
            else:h=max(10.,min(25.,gap-12))
        elif gap>clearance:
            floor=max(clearance,gap-7.)
            weight=np.clip(max(lateral/1.2,abs(turn)/.055,tilt/.06)*1.5-.5,0.,1.)
            h=floor+(min(gap,9.)-floor)*weight*weight*(3.-2.*weight)
            # Keep the last part of descent separate from lateral or angular
            # corrections. The final axis-only approach takes over inside 6 mm.
            if lateral>.32 or abs(b)>.24 or abs(turn)>np.deg2rad(1.1) or tilt>np.deg2rad(1.1):
                h=max(h,min(gap,4.2))
        else:h=max(clearance,gap-7.)
        h=max(float(clearance),h)
        choices=[(h,0,0)]
        if h>clearance+3:choices.extend([(h+2,0,0),(h+4,0,0)])
    for flip in (False,True):
        aim=tool_rotation(t,r,cfg,flip)
        for height,pitch,back in choices:
            # The two plug faces are equivalent. A 180 degree wrist
            # change belongs at a clear approach pose, never in the socket.
            if flip and not far and gap<18:
                height=max(24.,height)
                back=0
            R=Rotation.from_rotvec(tangent*np.deg2rad(pitch)).as_matrix()@aim
            point=t.xyz+n*height-radial*back
            rotate=Rotation.from_matrix(R@r.T).magnitude()
            if far and gap>31. and np.linalg.norm(point-p)<2.0 and rotate<.022:
                # Do not keep selecting the same oblique high-angle view.
                # Other candidates must still pass full joint and tip checks.
                continue
            score=rotate*18+np.linalg.norm(point-p)*.04+pitch*1.4+back*.13+abs(choices[0][0]-height)*.45
            candidates.append((score,point,R,far or flip))
    # Outside the insertion corridor, a partial turn at observation height
    # can avoid an entire elbow branch switch. Finish the turn on the next fit.
    if far and np.hypot(a,b)>28:
        aim=tool_rotation(t,r,cfg)
        arc=Rotation.from_matrix(aim@r.T).as_rotvec()
        for fraction,height,rotation in ((.65,38.,.58),(.78,31.,.78),(.65,44.,.20)):
            point=t.xyz+n*height+(1.-fraction)*(p-t.xyz-gap*n)
            R=Rotation.from_rotvec(arc*rotation).as_matrix()@r
            score=18*np.linalg.norm(arc)+.04*np.linalg.norm(point-p)+7.+(1.-rotation)*12.
            candidates.append((score,point,R,True))
    return sorted(candidates,key=lambda v:v[0])

def nearby_views(anchor,index,cfg,p,r):
    # Observe from the current reachable side. Do not require going through
    # a particular overhead pose in order to start searching.
    targets=[]
    for scale in (1.,.55):
        pt,R,_,_=view(anchor,index,cfg,scale)
        inward=np.r_[anchor[:2],0.]
        inward/=max(1.,np.linalg.norm(inward))
        for height,back,tilt in [(46,0,0),(30,8,6),(41,30,15),(54,57,23)]:
            position=pt.copy()-back*inward
            position[2]=anchor[2]+height
            for sign in (1,-1):
                base=R@np.diag([1,sign,sign])
                axis=np.cross(base[:,0],inward)
                orient=Rotation.from_rotvec(axis*np.deg2rad(tilt)).as_matrix()@base
                cost=17*Rotation.from_matrix(orient@r.T).magnitude()+.05*np.linalg.norm(p-position)+.18*back+4*(1-scale)
                targets.append((cost,position,orient,True))
    return sorted(targets,key=lambda item:item[0])
