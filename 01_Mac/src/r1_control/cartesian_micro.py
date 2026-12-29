"""Relative Cartesian fine moves. Units are mm, radians, seconds.
The controller owns execution. This module never sends joint commands.
"""
from dataclasses import dataclass
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation

def planar(v,n):
    return v-n*(v@n)

def approach_reference(actual,command,wanted,target,normal):
    """Deduct pending XY motion before issuing a new open-space reference.

    All inputs use one measured pose and one current face. Do not re-anchor
    the arm or integrate a correction into a reference already past the goal.
    This is only used outside the rim, never on an axial or withdrawal leg.
    """
    n=np.asarray(normal,float)
    if not np.isfinite([actual,command,wanted,target,n]).all() or abs(n@n-1.)>1e-5:
        raise ValueError('对中位置无效')
    gap=float((actual-target)@n)
    residual=planar(target-actual,n)
    pending=planar(command-actual,n)
    requested=planar(wanted-actual,n)
    distance=float(np.linalg.norm(residual))
    lag=float(np.linalg.norm(pending))
    if (not 2.4<gap<=7. or not 2.4<float((command-target)@n)<=10.
        or not .12<=distance<=2.5 or lag<.12 or lag>4.85):
        return wanted
    # The existing pre-entry controller accepts at most 0.90 mm of lateral
    # lead. Leave a little room for feedback and the next real exposure.
    radius=max(.78,distance+.12)
    length=float(np.linalg.norm(requested))
    if length<=radius:return wanted
    # Keep the vision target absolute. A stationary actuator cannot wind
    # up this command on successive frames. Reduce an older excess in small
    # continuous moves, without crossing the measured position.
    endpoint=requested*(radius/length)
    if lag>radius+1.e-8:
        # Aim at the boundary, including when the preceding residual was
        # in a different direction. Don't oscillate between two setpoints.
        excess=endpoint-pending
        endpoint=pending+excess*min(1.,.32/max(np.linalg.norm(excess),1e-9))
    dz=float((wanted-command)@n)
    if lag>.80 or np.linalg.norm(endpoint)>.85:dz=max(0.,dz)
    return actual+endpoint+(float((command-actual)@n)+dz)*n

@dataclass(frozen=True)
class MicroMove:
    target: np.ndarray
    normal: np.ndarray
    previous: object=None
    lock: str|None=None
    basis: object=None
    converging: bool=False
    seat_preview: bool=False
    regulate: bool=False

    def resolve(self,actual,rotation,command,command_rotation,point,aim):
        n=np.asarray(self.normal,float)
        if not np.isfinite(n).all() or abs(np.linalg.norm(n)-1.)>1e-5:return None
        gap=float((actual-self.target)@n)
        error=planar(self.target-actual,n)
        distance=np.linalg.norm(error)
        lead=planar(command-actual,n)
        twist=Rotation.from_matrix(aim@rotation.T).as_rotvec()
        delta=float((point-actual)@n)
        if not (2.4<gap<15. and .18<=distance<=8. and abs(delta)<3.5
                and np.linalg.norm(twist)<.045 and np.linalg.norm(lead)<=4.85
                and abs((command-actual)@n)<3.
                and Rotation.from_matrix(command_rotation@rotation.T).magnitude()<.035):
            return None
        if self.lock is not None:
            basis=np.asarray(self.basis,float)
            if (self.lock not in ('along','across') or basis.shape!=(3,3)
                or not np.isfinite(basis).all() or np.linalg.norm(basis.T@basis-np.eye(3))>1e-5
                or np.linalg.norm(basis[:,2]-n)>1e-5):return None
            i=0 if self.lock=='along' else 1
            # A measured nearly-centred axis is given at most a small step.
            # Keep the *existing command lead*; dropping it moves the other
            # axis despite the correct sign of the new vision increment.
            component=float(error@basis[:,i])
            bound=min(.19 if i==0 else .14,.30*abs(float(error@basis[:,1-i])))
            error+=basis[:,i]*(np.clip(component,-bound,bound)-component)
            distance=np.linalg.norm(error)
            if distance<.18:return None
        direction=error/distance
        gain=.96 if self.lock is not None or (self.basis is not None and 1.<=distance<=2.) else (.68 if distance<1. else .82)
        if self.previous is not None:
            prior=planar(self.previous,n)
            if prior@direction<-.20:gain=.40
            elif 0<prior@direction-distance<.1:gain=.88
        if self.seat_preview and not self.lock and distance<=.8 and (
                self.previous is None or planar(self.previous,n)@direction>=0.):
            gain=.85
        # Retain the lateral holding reference. Limit the NEW increment along
        # the error direction, without rotating it by clipping the sum.
        parallel=float(lead@direction)
        radius=4.85
        room=np.sqrt(max(0.,radius**2-float(lead@lead)+parallel**2))-parallel
        step=max(0.,min(gain*distance,.60 if gap<=4. else 1.65,room))
        # A saturated first step should not strand a residual just inside
        # the coarse window. Reserve a measurable last step, which is never
        # queued in advance and still needs a new visual observation.
        if (self.basis is not None and self.previous is None and gap>4.
                and step>=1.65-1.e-8 and .10<distance-step<.32):
            step=min(step,distance-.40)
        # Separate transverse motion from descent while off axis. Preserve
        # current axial command unless a lift was explicitly requested.
        z0=float((command-actual)@n)
        if distance>.65 or gap<=4.:
            axial=min(.85,max(0.,delta-z0)) if delta>.10 else 0.
        else:
            axial=np.clip(delta-z0,-.85,.85)
        if self.lock is not None:axial=0.
        if self.converging and .18<=distance<=.9 and gap>3.65 and step>.12:
            # A single C2 line combines the first lateral correction and a
            # small approach. Both the measured and command start retain
            # >3 mm stand-off. There is no lateral steering once in contact.
            axial=-max(0.,min(.90,gap-3.20,gap+z0-3.20))
        requested=direction*step+n*axial
        end=command+requested
        if (end-self.target)@n<2.4:return None
        # Make a small measured orientation increment in the command frame.
        turn=twist*min(.65,.009/max(1e-9,np.linalg.norm(twist)))
        if self.lock is not None and np.linalg.norm(twist)<np.deg2rad(.22):turn=np.zeros(3)
        return end,Rotation.from_rotvec(turn).as_matrix()@command_rotation,requested

def landing_metrics(start,end,requested):
    actual=end-start
    length=np.linalg.norm(requested)
    unit=requested/max(length,1.e-9)
    travel=float(actual@unit)
    error=float(np.linalg.norm(actual-requested))
    return dict(request_mm=float(length),travel_mm=travel,
                cross_mm=float(np.linalg.norm(actual-travel*unit)),
                residual_mm=error,within_micro=bool(error<=.20))

class TipWindow:
    """Evaluate the actual calibrated tip only after command motion ends."""
    def __init__(self):
        self.samples=deque(maxlen=4)
        self.stamps=None
    def add(self,point,stamps):
        current=np.asarray(stamps,dtype=np.int64)
        if self.stamps is not None:
            if np.any(current<=self.stamps):return False
            if np.max(current-self.stamps)>120_000_000:self.samples.clear()
        self.stamps=current.copy()
        self.samples.append(np.array(point,float))
        return (len(self.samples)==4 and
                np.linalg.norm(np.ptp(np.stack(self.samples),axis=0))<=.12)
