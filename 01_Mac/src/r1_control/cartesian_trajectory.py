"""Time scaling for a checked, continuous path on one IK branch."""

from dataclasses import dataclass, field
import math
from bisect import bisect_right
from typing import Callable, ClassVar

import numpy as np
from scipy.interpolate import CubicSpline, PPoly, make_interp_spline


PAPER_DESCENT_MAX_UPDATES = 5
PAPER_DESCENT_MAX_TOTAL_MM = 30.

FREE_SPACE_PHASES = frozenset(("approach", "transfer", "return"))


def detour_points(points_deg, lateral_mm, rise_mm):
    """Keep the exact task endpoints; seed the interior IK continuously."""
    from geometry import _ik
    from wrist import grip, tool

    start, end = points_deg[0], points_deg[-1]
    chord = grip(end) - grip(start)
    normal = np.array([-chord[1], chord[0], 0.])
    normal /= max(1., np.linalg.norm(normal))
    offset = lateral_mm * normal + np.array([0., 0., rise_mm])
    nodes = [start]
    knots = np.linspace(0., 1., 7)
    for u in knots[1:-1]:
        reference = points_deg[round(u * (len(points_deg) - 1))]
        pose = tool(reference)
        target = grip(reference) + np.sin(np.pi * u)**2 * offset
        nodes.append(_ik(target, pose[:3, :3], nodes[-1]))
    nodes.append(end)
    return CubicSpline(knots, nodes, axis=0)(np.linspace(0., 1., len(points_deg)))


def smooth_step7(u):
    """Unit progress with velocity, acceleration and jerk zero at both ends."""
    return u**4*(35.+u*(-84.+u*(70.-20.*u)))


def integral_step7(u):
    return u**5*(7.+u*(-14.+u*(10.-2.5*u)))


@dataclass(slots=True)
class CartesianTrajectory:
    correction_end: ClassVar[float] = .25
    path: PPoly
    duration: float
    start: np.ndarray
    goal: np.ndarray
    measured_start: np.ndarray
    smooth_pacing: bool = False
    jerk_continuous: bool = False
    sample_count: int = 111
    elapsed: float = field(default=0., init=False)
    clock_scale: float = field(default=1., init=False)
    recovery_from: float = field(default=1., init=False)
    recovery_time: float = field(default=0., init=False)
    transition_time: float | None = field(default=None, init=False)
    transition_ready: Callable[[],bool] | None = field(default=None, init=False)
    transition_span: float = field(default=0., init=False)
    transition_mode: str = field(default="approach", init=False)
    transition_clock: float = field(default=0., init=False)
    origin: np.ndarray = field(init=False)
    reference_duration: float | None = field(default=None,init=False)
    time_warp: np.ndarray | None = field(default=None,init=False)
    rolling_rejoin: bool = field(default=False,init=False)
    free_alignment: bool = field(default=False, init=False)
    hold_time: float = field(default=0.,init=False)
    compare_hold: bool = field(default=False,init=False)
    integral: np.ndarray = field(default_factory=lambda:np.zeros(7),init=False)
    frozen: np.ndarray = field(default_factory=lambda:np.zeros(7,bool),init=False)
    micro_step: np.ndarray | None = field(default=None, init=False)
    rolling_attempted: bool = field(default=False,init=False)
    rolling_path: object | None = field(default=None,init=False)

    landing_trims: tuple[tuple[float,float,np.ndarray], ...] = field(default=(),init=False)

    @staticmethod
    def landing_delta(elapsed, trim):
        start,end,delta=trim
        u=float(np.clip((elapsed-start)/(end-start),0.,1.))
        return smooth_step7(u)*delta

    def __post_init__(self):
        self.origin=self.path(0.)

    def progress(self,u):
        if self.jerk_continuous:
            if self.time_warp is not None:
                mapped=0.
                for coefficient in self.time_warp[::-1]:
                    mapped=mapped*u+coefficient
                u=min(1.,max(0.,mapped))
            return smooth_step7(u)
        return u**3*(10.+u*(-15.+6.*u))

    def guard_transition(self,fraction,ready):
        """Allow the checked suffix only after its live evidence is accepted."""
        if not 0.<fraction<1.:
            raise ValueError("连续轨迹交界位置无效")
        lo,hi=0.,1.
        for _ in range(32):
            u=(lo+hi)*.5
            if self.progress(u)<fraction:
                lo=u
            else:
                hi=u
        self.transition_time=self.duration*(lo+hi)*.5
        self.transition_ready=ready
        self.transition_span=min(.18,.5*self.transition_time,.5*(self.duration-self.transition_time))

    @classmethod
    def build(cls,points_deg,command_deg,measured_deg,speed,axis_speeds,*,
              smooth_pacing=False,jerk_continuous=False,
              local_retiming=False,rolling_rejoin=False):
        points=np.radians(np.asarray(points_deg))
        command,measured=np.radians([command_deg,measured_deg])
        fractions=np.linspace(0.,1.,len(points))
        limits=np.minimum(axis_speeds,speed)
        if jerk_continuous:
            if len(points)<6:
                dense=np.linspace(0.,1.,6)
                points=np.column_stack([np.interp(dense,fractions,col) for col in points.T])
                fractions=dense
            spline=make_interp_spline(fractions,points,k=5)
            # B-spline derivative coefficients provide a convex-hull bound
            # on joint speed over the entire fitted path.
            per_axis=np.max(np.abs(spline.derivative().c),axis=0)
            peak_progress_rate=2.1875
            per_axis+=np.abs(command-points[0])*peak_progress_rate/cls.correction_end
            pieces=[PPoly.from_spline((spline.t,col,spline.k)) for col in spline.c.T]
            path=PPoly(np.stack([piece.c for piece in pieces],axis=-1),pieces[0].x)
        else:
            path=CubicSpline(fractions,points,axis=0)
            a,b,c=3.*path.c[0],2.*path.c[1],path.c[2]
            width=np.diff(fractions)[:,None]
            vertex=np.zeros_like(a)
            np.divide(-b,2.*a,out=vertex,where=a!=0.)
            np.clip(vertex,0.,width,out=vertex)
            derivatives=np.maximum.reduce((np.abs(c),np.abs((a*width+b)*width+c),
                                            np.abs((a*vertex+b)*vertex+c)))
            peak_progress_rate=1.875
            derivatives[fractions[:-1]<cls.correction_end]+=(
                np.abs(command-points[0])*peak_progress_rate/cls.correction_end)
            per_axis=np.max(derivatives,axis=0)
        duration=peak_progress_rate*float(np.max(per_axis/limits))
        route=cls(path,duration,command,points[-1],measured,smooth_pacing,
                  jerk_continuous,len(points))
        route.reference_duration=duration
        route.rolling_rejoin=rolling_rejoin
        if local_retiming and jerk_continuous and duration>0.:
            from .cartesian_retiming import allocate_time
            try:
                route.duration,route.time_warp=allocate_time(
                    path,command-route.origin,cls.correction_end,duration,limits)
            except (ValueError,ArithmeticError,np.linalg.LinAlgError):
                # Retiming is optional. Keep the already bounded reference
                # when a candidate cannot be certified numerically.
                pass
        return route

    def corrected(self,fractions,positions,start):
        u=np.minimum(fractions/self.correction_end,1.)
        if self.jerk_continuous:
            fade=smooth_step7(1.-u)
        else:
            fade=(1.-u)**3*(1.+3.*u+6.*u**2)
        return positions+np.asarray(fade)[...,None]*(start-self.origin)

    def validation_paths(self,*,prefix_only=False):
        end=self.correction_end if prefix_only else 1.
        count=max(91,math.ceil((self.sample_count-1)*end)+1)
        fractions=np.linspace(0.,end,count)
        yield np.degrees(self.corrected(fractions,self.path(fractions),self.start))
        if not np.array_equal(self.measured_start,self.start):
            prefix=np.linspace(0.,self.correction_end,91)
            yield np.degrees(self.corrected(prefix,self.path(prefix),self.measured_start))

    def position(self,elapsed):
        if elapsed>=self.duration:
            return self.goal.copy()
        progress=self.progress(elapsed/self.duration)
        piece=min(len(self.path.x)-2,bisect_right(self.path.x,progress)-1)
        x=progress-self.path.x[piece]
        coeffs=self.path.c[:,piece]
        if len(coeffs)==4:
            a,b,c,d=coeffs
            position=((a*x+b)*x+c)*x+d
        else:
            a,b,c,d,e,f=coeffs
            position=((((a*x+b)*x+c)*x+d)*x+e)*x+f
        if progress<self.correction_end:
            position=self.corrected(progress,position,self.start)
        for trim in self.landing_trims:
            if elapsed>trim[0]:
                position=position+self.landing_delta(elapsed,trim)
        return position

    def transition_position(self,clock_value):
        """Map the guard's clock to the checked path without derivative jumps."""
        target=self.transition_time
        span=2.*self.transition_span
        if self.transition_mode=="brake":
            onset=target-self.transition_span
            if clock_value<=onset:
                return clock_value
            if clock_value>=onset+span:
                return target
            u=(clock_value-onset)/span
            return onset+span*(u-integral_step7(u))
        if self.transition_mode=="restart":
            if clock_value>=span:
                return target+self.transition_span+clock_value-span
            return target+span*integral_step7(clock_value/span)
        if self.transition_mode=="rolling":
            return float(self.rolling_path(clock_value))
        return clock_value

    def try_rolling_rejoin(self):
        from .cartesian_retiming import late_transition
        self.rolling_attempted=True
        span=2.*self.transition_span
        gate=self.transition_time
        onset=gate-self.transition_span
        x=float(np.clip((self.transition_clock-onset)/span,0.,1.))
        rate=1.-smooth_step7(x)
        acceleration=-140.*x**3*(1.-x)**3/span
        jerk=-420.*x*x*(1.-x)**2*(1.-2.*x)/span**2
        old_remaining=gate+self.transition_span-self.transition_clock+self.transition_span
        path=late_transition(self.elapsed,rate,acceleration,jerk,span,gate,
                             old_remaining,self.duration)
        if path is None:
            return
        self.rolling_path=path
        self.transition_mode="rolling"
        self.transition_clock=0.

    def next_interval(self,dt):
        target=self.transition_time
        if target is None or self.transition_mode=="passed":
            return self.elapsed,min(self.duration,self.elapsed+dt)
        if self.transition_mode=="approach":
            if self.transition_ready():
                self.transition_mode="passed"
                return self.elapsed,min(self.duration,self.elapsed+dt)
            if self.elapsed+dt<target-self.transition_span:
                return self.elapsed,self.elapsed+dt
            self.transition_mode="brake"
            self.transition_clock=self.elapsed
        if self.transition_mode=="brake":
            if self.elapsed<target:
                if self.rolling_rejoin and not self.rolling_attempted and self.transition_ready():
                    self.try_rolling_rejoin()
                if self.transition_mode=="brake":
                    limit=target+self.transition_span
                    return self.transition_clock,min(limit,self.transition_clock+dt)
            elif not self.transition_ready():
                return self.transition_clock,self.transition_clock
            else:
                self.transition_mode="restart"
                self.transition_clock=0.
        if self.transition_mode=="rolling":
            limit=float(self.rolling_path.x[-1])
            return self.transition_clock,min(limit,self.transition_clock+dt)
        limit=2.*self.transition_span
        return self.transition_clock,min(limit,self.transition_clock+dt)

    def commit(self,clock_value):
        self.elapsed=self.transition_position(clock_value)
        if self.transition_mode in ("brake","restart","rolling"):
            self.transition_clock=clock_value
        if (self.transition_mode=="restart" and clock_value>=2.*self.transition_span
                or self.transition_mode=="rolling" and clock_value>=self.rolling_path.x[-1]):
            self.transition_mode="passed"

    def advance(self,previous,measured,dt,step,pace):
        if dt<=0. or step<=0.:
            return previous,None,0.
        start,end=self.next_interval(dt*self.clock_scale)
        if end<=start:
            return previous,None,0.
        candidate=self.position(self.transition_position(end))
        _,axis=pace(previous,candidate,measured,step)
        if axis is None and np.max(np.abs(candidate-previous))<=step:
            self.commit(end)
            if self.smooth_pacing:
                if self.jerk_continuous:
                    self.recovery_time=min(.18,self.recovery_time+dt)
                    u=self.recovery_time/.18
                    self.clock_scale=self.recovery_from+(1.-self.recovery_from)*smooth_step7(u)
                else:
                    self.clock_scale=min(1.,self.clock_scale+dt*6.)
            return candidate,None,1.
        # Slow the shared clock instead of clipping individual joints.
        lo,hi=start,end
        command=previous
        for _ in range(8):
            mid=(lo+hi)*.5
            candidate=self.position(self.transition_position(mid))
            _,block=pace(previous,candidate,measured,step)
            if block is None and np.max(np.abs(candidate-previous))<=step:
                lo,command=mid,candidate
            else:
                hi=mid
        fraction=(lo-start)/max(end-start,math.ulp(end))
        self.commit(lo)
        if self.smooth_pacing:
            self.clock_scale=max(.20,self.clock_scale*(.60+.40*fraction))
            self.recovery_from=self.clock_scale
            self.recovery_time=0.
        return command,axis,fraction
