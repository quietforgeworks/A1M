"""Repeatable free-space tool paths for the one-click calibration."""
import numpy as np


def plans(origin, actual, tool):
    from scipy.spatial.transform import Rotation
    from geometry import verify_paper_trace
    from model import ik
    from transfer import OBS
    from .usbc.geometry_usb import tip_pose, tool_offset

    center, rotation = tip_pose(origin, tool)
    result = {}
    for name in ('直线往返', '平面八字'):
        for radius in (6., 4., 2.):
            t = np.linspace(0., 2*np.pi, 65)
            offsets = np.column_stack((radius*np.sin(t),
                radius*.5*np.sin(2*t) if name == '平面八字' else np.zeros_like(t),
                np.zeros_like(t)))
            nodes = [origin.copy()]
            try:
                for index, offset in enumerate(offsets[1:], 1):
                    target = center + offset
                    if index in (32, 64):
                        q = origin.copy()
                    else:
                        q, error = ik(target-rotation@tool_offset(tool), rotation,
                                      np.radians(nodes[-1]), bias=OBS, reg=.18, margin=2.65)
                        if error > .8:
                            raise ValueError('逆解残差')
                        q = np.degrees(q)
                    p, r = tip_pose(q, tool)
                    if (np.linalg.norm(p-target)>.8 or
                        Rotation.from_matrix(r@rotation.T).magnitude()>.02 or
                        np.max(abs(q-origin))>4. or np.max(abs(q-nodes[-1]))>.8):
                        raise ValueError('末端路径偏差')
                    nodes.append(q)
                q = np.asarray(nodes)
                for trace in (q, q+actual-origin):
                    verify_paper_trace(trace, name)
                    if any(tip_pose(j, tool)[0][2]<tool['face_z_mm']+12 for j in trace):
                        raise ValueError('末端净空不足')
            except (ValueError, RuntimeError):
                continue
            result[name] = [q[k:k+17] for k in range(0,64,16)]
            break
    return result


def measure(rows, tool):
    from scipy.spatial.transform import Rotation
    from .usbc.geometry_usb import tip_pose

    t,q,tau,cmd,*_ = map(np.asarray,zip(*rows))
    if len(t)<40 or not np.isfinite([q,tau,cmd]).all() or not np.isfinite(t).all():
        raise RuntimeError('末端轨迹反馈不足')
    if np.any(np.diff(t)<=0) or np.max(np.diff(t))>.045:
        raise RuntimeError('末端轨迹反馈不连续')
    actual, reference = (list(map(lambda x:tip_pose(np.degrees(x),tool), values))
                         for values in (q,cmd))
    e = np.array([np.linalg.norm(p-r) for (p,_),(r,_) in zip(actual,reference)])
    angle = np.degrees([Rotation.from_matrix(a@b.T).magnitude()
                        for (_,a),(_,b) in zip(actual,reference)])
    p = np.array([v for v,_ in reference])
    length = np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
    if length<6.:
        raise RuntimeError('末端参考轨迹行程不足')
    return dict(rms_mm=float(np.sqrt(np.mean(e**2))),p95_mm=float(np.percentile(e,95)),
                max_mm=float(e.max()),end_mm=float(np.median(e[-8:])),
                angle_rms_deg=float(np.sqrt(np.mean(angle**2))),length_mm=float(length),
                duration_s=float(t[-1]-t[0]),effort_nm=float(np.max(np.percentile(abs(tau),95,axis=0))))


def passes(old, final):
    return bool(old) and old.keys()==final.keys() and all(
        abs(a['length_mm']-b['length_mm'])<.4
        and abs(a['duration_s']-b['duration_s'])<=max(.5,.15*a['duration_s'])
        and all(b[k]<=a[k]+margin for k,margin in
                [('rms_mm',.05),('p95_mm',.1),('max_mm',.2),('end_mm',.1),
                 ('angle_rms_deg',.03),('effort_nm',.12)])
        for name,a in old.items() for b in (final[name],))
