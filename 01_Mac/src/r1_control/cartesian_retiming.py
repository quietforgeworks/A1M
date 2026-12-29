"""Local time allocation on a fixed, checked joint path."""
from math import comb
from time import perf_counter

import numpy as np
from numpy.polynomial import Polynomial


STEP = Polynomial([0.,0.,0.,0.,35.,-84.,70.,-20.])
IDENTITY = Polynomial([0.,1.])
WARP_BASIS = tuple(Polynomial([0.,1.,-1.])*Polynomial([-1.,2.])**i for i in range(4))


def compose_derivatives(q,clock):
    v,a,j=clock
    dq,ddq,dddq=q
    return np.array((dq*v,ddq*v*v+dq*a,dddq*v**3+3.*ddq*v*a+dq*j))


def bounds(coefficients,left,right):
    """Taylor enclosure of a low-degree polynomial over each interval."""
    center=(left+right)*.5
    radius=(right-left)*.5
    degree=len(coefficients)-1
    value=np.zeros_like(center*coefficients[0])
    error=np.zeros_like(value)
    for order in range(degree+1):
        term=np.zeros_like(value)
        for power in range(degree,order-1,-1):
            term=term*center+comb(power,order)*coefficients[power]
        if order:
            error+=np.abs(term)*radius**order
        else:
            value=term
    return value-error,value+error


def add(first,second):
    return first[0]+second[0],first[1]+second[1]


def multiply(first,second):
    products=np.array([x*y for x in first for y in second])
    return products.min(axis=0),products.max(axis=0)


def scaled(value,factor):
    lo,hi=value
    return np.minimum(lo*factor,hi*factor),np.maximum(lo*factor,hi*factor)


def derivative_ranges(poly):
    return tuple(poly.deriv(order).coef[:,None,None] for order in (1,2,3))


def certified_peaks(warp,path,offset,prefix):
    """Enclose velocity, acceleration and jerk, including between sample times."""
    grid=np.linspace(0.,1.,641)
    left,right=grid[:-1,None],grid[1:,None]
    w=[bounds(c,left,right) for c in derivative_ranges(warp)]
    if w[0][0].min()<=0.:
        return None
    u0,u1=warp(left),warp(right)
    s0,s1=np.clip(STEP(u0),0.,1.),np.clip(STEP(u1),0.,1.)
    sv,sa,sj=[bounds(c,u0,u1) for c in derivative_ranges(STEP)]
    one,two,three=w
    one2=multiply(one,one)
    ds=multiply(sv,one)
    dds=add(multiply(sa,one2),multiply(sv,two))
    ddds=add(add(multiply(sj,multiply(one2,one)),scaled(multiply(sa,multiply(one,two)),3.)),
             multiply(sv,three))

    # Each query interval can overlap several spline pieces. Bound those
    # pieces separately, then combine them without assuming uniform knots.
    pieces=np.flatnonzero(np.diff(path.x)>0.)
    knots=np.r_[path.x[pieces],path.x[pieces[-1]+1]]
    first=np.clip(np.searchsorted(knots,s0[:,0],side="right")-1,0,len(pieces)-1)
    last=np.clip(np.searchsorted(knots,s1[:,0],side="right")-1,0,len(pieces)-1)
    size=last-first+1
    row=np.repeat(np.arange(len(first)),size)
    part=np.repeat(first,size)+np.arange(len(row))-np.repeat(np.cumsum(size)-size,size)
    actual=pieces[part]
    lo=np.maximum(s0[row],knots[part,None])-knots[part,None]
    hi=np.minimum(s1[row],knots[part+1,None])-knots[part,None]
    fade=1.-STEP(Polynomial([0.,1./prefix]))
    q=[]
    for order in (1,2,3):
        lower,upper=bounds(path.derivative(order).c[::-1,actual,:],lo,hi)
        low=np.full((len(first),len(offset)),np.inf)
        high=np.full_like(low,-np.inf)
        np.minimum.at(low,row,lower)
        np.maximum.at(high,row,upper)
        fading=s0[:,0]<prefix
        if fading.any():
            coeff=fade.deriv(order).coef[:,None,None]
            extra=bounds(coeff,s0[fading],np.minimum(s1[fading],prefix))
            low[fading],high[fading]=add((low[fading],high[fading]),scaled(extra,offset))
        q.append((low,high))

    dq,ddq,dddq=q
    ds2=multiply(ds,ds)
    result=(multiply(dq,ds),
            add(multiply(ddq,ds2),multiply(dq,dds)),
            add(add(multiply(dddq,multiply(ds2,ds)),scaled(multiply(ddq,multiply(ds,dds)),3.)),
                multiply(dq,ddds)))
    return np.array([np.maximum(np.abs(lo),np.abs(hi)).max(axis=0) for lo,hi in result])


def allocate_time(path,offset,prefix,duration,axis_limits):
    """Find a faster smooth law. The original timing is the default."""
    grid=np.linspace(0.,1.,257)
    fade=1.-STEP(Polynomial([0.,1./prefix]))
    path_derivatives=[path.derivative(i) for i in (1,2,3)]
    ease_derivatives=[STEP.deriv(i) for i in (1,2,3)]
    fade_derivatives=[fade.deriv(i) for i in (1,2,3)]

    def sampled(warp):
        u=warp(grid)
        v,a,j=[warp.deriv(i)(grid) for i in (1,2,3)]
        if v.min()<=.25:
            return None
        sv,sa,sj=[f(u) for f in ease_derivatives]
        s=STEP(u)
        q=np.array([p(s)+np.where((s<prefix)[:,None],f(s)[:,None]*offset,0.)
                    for p,f in zip(path_derivatives,fade_derivatives)])
        clock=[x[:,None] for x in (sv*v,sa*v*v+sv*a,sj*v**3+3.*sa*v*a+sv*j)]
        return np.max(np.abs(compose_derivatives(q,clock)),axis=1)

    reference=sampled(IDENTITY)
    floor=np.maximum(reference,1.e-9)
    powers=np.array([[1.],[.5],[1./3.]])

    def required(peak):
        return max(np.max((peak/floor)**powers),np.max(peak[0]/(axis_limits*duration)))

    def warp_for(parameters):
        return IDENTITY+sum((c*p for c,p in zip(parameters,WARP_BASIS)),Polynomial([0.]))

    # Search on the planner thread, outside the servo loop. The seed
    # family covers faster cruise while retaining smooth end transitions.
    deadline=perf_counter()+.016
    best=np.zeros(4)
    score=1.
    for seed in ((0.,-.30,0.,-.55),(0.,-.55,0.,-.75),(.10,-.55,.10,-.75),
                 (-.10,-.55,-.15,-.75),(0.,-.70,.10,-.75)):
        peak=sampled(warp_for(seed))
        if peak is not None and required(peak)<score:
            best,score=np.asarray(seed),required(peak)
    for step in (.16,.07):
        for axis in range(4):
            if perf_counter()>=deadline:
                break
            initial=best.copy()
            for direction in (-1.,1.):
                candidate=initial.copy()
                candidate[axis]+=direction*step
                peak=sampled(warp_for(candidate))
                if peak is not None and required(peak)<score:
                    best,score=candidate,required(peak)
    if score>=.99:
        return duration,None
    result=(duration,None)
    for candidate in (best,.65*best):
        if perf_counter()>=deadline:
            break
        warp=warp_for(candidate)
        enclosed=certified_peaks(warp,path,offset,prefix)
        if enclosed is None:
            continue
        ratio=required(enclosed)*1.002
        if ratio<.99 and duration*ratio<result[0]:
            result=(duration*ratio,warp.coef)
    return result


def late_transition(position,velocity,acceleration,jerk,old_span,gate,old_remaining,goal):
    """Find a C3 position bridge whose clock derivatives fit the old guard."""
    from scipy.interpolate import BPoly

    max_acc=2.1875/old_span
    max_jerk=(16.8*np.sqrt(.2))/old_span**2
    best=None
    for target in (1.,.80,.60,.40,.22):
        for span in old_span*np.linspace(.35,1.65,14):
            v0=velocity
            v1=v0+acceleration*span/7.
            v2=jerk*span**2/42.+2.*v1-v0
            delta=max_acc*span/7.
            bend=max_jerk*span**2/42.
            lo=max(0.,v2-delta,2.*v2-v1-bend)
            hi=min(1.,v2+delta,2.*v2-v1+bend)
            # Each bound on the fourth coefficient is affine in the
            # third. Intersect those scalar inequalities.
            lower=((0.,max(0.,target-delta,target-bend)),(1.,-delta),
                   (2.,-v2-bend),(.5,(target-bend)/2.))
            upper=((0.,min(1.,target+delta,target+bend)),(1.,delta),
                   (2.,-v2+bend),(.5,(target+bend)/2.))
            for a,b in lower:
                for c,d in upper:
                    slope=a-c
                    if slope>0.:
                        hi=min(hi,(d-b)/slope)
                    elif slope<0.:
                        lo=max(lo,(d-b)/slope)
                    elif b>d:
                        hi=-1.
            if lo>hi:
                continue
            v3=hi
            v4=min(a*v3+b for a,b in upper)
            speed=np.array([v0,v1,v2,v3,v4,target,target,target])
            if (speed.min()<-1.e-12 or speed.max()>1.+1.e-12 or
                    np.max(abs(np.diff(speed)))*7.>max_acc*span+1.e-10 or
                    np.max(abs(np.diff(speed,n=2)))*42.>max_jerk*span**2+1.e-10):
                continue
            first=position+np.r_[0.,np.cumsum(speed)*span/8.]
            end=first[-1]
            parts=[first]
            knots=[0.,span]
            if target<1.:
                # Continue above zero speed; accelerate with the same
                # septic law and finish at unit rate for direct handoff.
                recovery=old_span*np.sqrt(1.-target)
                recovery_speed=np.array([target]*4+[1.]*4)
                second=end+np.r_[0.,np.cumsum(recovery_speed)*recovery/8.]
                end=second[-1]
                parts.append(second)
                knots.append(span+recovery)
            if end<gate or end>goal:
                continue
            saved=old_remaining-knots[-1]+end-gate
            if saved>.015 and (best is None or saved>best[0]):
                best=saved,knots,np.stack(parts,axis=1)
    if best is None:
        return None
    _,knots,positions=best
    return BPoly(positions,knots)
