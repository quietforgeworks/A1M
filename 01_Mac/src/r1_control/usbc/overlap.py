"""Recognize the transverse end of a lit metal shank against a darker slot.

The region below a shank can be the black socket, not the surrounding face.
Measure a three-band step in the *same* image when the two surfaces overlap.
Neither an FK location nor an estimated length can create a positive reading.
"""
import numpy as np

def exposed_end(strip,y,span,sleeve,sep):
    if (not .66<sep<1.03 or not 118.<span<204. or sleeve.confidence<.72 or
        not sleeve.shoulder_observed or getattr(sleeve,'bright_transition',False)
        or not 29.<sleeve.width_px<50.):return None
    patch=strip[y:y+53]
    if len(patch)!=53 or patch.shape[1]!=41:return None
    # Two strips of housing outside the projected connector and socket.
    left=np.mean(patch[:,1:5],axis=1);right=np.mean(patch[:,-5:-1],axis=1)
    outside=np.minimum(left,right)
    mid=patch[:,14:27]
    ref=np.median(mid[5:15],axis=0)
    brightness=np.median(ref)
    if not 32.<brightness<205. or np.median(outside[4:15])<brightness+17.:return None
    # Sidewall contrast on the metal continues from shoulder to the
    # measured end. Reject a continuation of the same dark narrow slit.
    offset=mid-ref
    diff=np.mean(np.abs(offset),axis=1)
    moving=np.mean(mid[4:]-mid[:-4],axis=1)
    bands=mid[4:]-mid[:-4]
    transition=np.minimum(-bands[:,:5].mean(1),-bands[:,-5:].mean(1))
    score=transition+.36*(-moving)
    index=int(np.argmax(score[22:42])+22)
    end=index+2
    if (transition[index]<9. or -moving[index]<8. or
        np.mean(diff[5:end-3]<max(8.,.15*brightness))<.85 or
        np.median(outside[4:end-2])<brightness+16.):return None
    # Require two real dark edges AFTER the change, not one black line
    # advancing over a white sleeve. Check that the step spans the shank.
    after=mid[end+2:end+6]
    if (np.count_nonzero((ref-after.mean(axis=0))>7.)<7
        or np.mean(after)>brightness-7. or np.min(outside[end+1:end+5])<brightness+9.):return None
    transverse=patch[4:end-2]
    dx=transverse[:,4:]-transverse[:,:-4]
    support=(dx[:,3:16].min(1)<-7.)&(dx[:,21:34].max(1)>7.)
    if support.sum()<.60*len(support):return None
    return float(end)

def short_seam(s):
    """Visible return to the illuminated face. Never a release signal alone."""
    return (s.source=='marks' and not s.obstructed and s.visible_metal_px is None and
            (s.sleeve_quality or 0.)>=.88 and 160.<s.span<185. and
            .50<s.separation<.60 and abs(s.side)<.052 and .014<s.shadow<.078 and
            s.dark_run_px is not None and 2<=s.dark_run_px<=11 and
            s.tail_darkness is not None and 0<=s.tail_darkness<.42 and
            s.tail_recovery is not None and .96<s.tail_recovery<1.05)

def visible_shank(s):
    """A transverse end, two shank walls AND an independent long dark strip.

    A reflective dark port can make the local shadow metric nearly zero while
    the whole metal shank is still visible. Keep the signed shadow measurement
    intact for engagement and release. Never treat a dark line alone as metal.
    """
    return bool(s is not None and getattr(s,'visible_metal_px',None) is not None
        and not s.obstructed and not s.hidden and not getattr(s,'entering',False)
        and not getattr(s,'flush',False) and getattr(s,'source',None)=='marks' and .69<s.separation<1.04 and 119.<s.span<214.
        and (s.sleeve_quality or 0.)>=.80 and 27.<= (s.visible_metal_px or 0.) <=42.
        and getattr(s,'dark_run_px',None) is not None and 25<=s.dark_run_px<=44
        and abs(s.visible_metal_px-s.dark_run_px)<=4. and s.tail_darkness is not None
        and 3.0<s.tail_darkness<25. and s.tail_recovery is not None
        and .10<s.tail_recovery<.82)

