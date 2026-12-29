"""Deterministic image and closed-loop stress cases for small-ring placement."""
import cv2 as cv
import numpy as np
import pytest

from paper_ring_flow import RingCycle, SMALL_RING_ALIGNMENT_MM, landing_tolerance, release_geometry
from paper_wrist import projected_battery_bottom, projected_ring_center
from perception import VisionLoss
from wrist import A, D, K, tool, unproject

Q = [40.1, 100.8, 24.4, 78.1, -59.4, -22.3, -50.3]
EXPECTED = unproject(Q,[320.,183.],z=0.)[0][:2]
ANG = np.linspace(0,2*np.pi,144,endpoint=False)
UNIT = np.column_stack((np.cos(ANG),np.sin(ANG)))


def project(points):
    transform = np.linalg.inv(tool(Q) @ A)
    local = points @ transform[:3,:3].T + transform[:3,3]
    return cv.projectPoints(local,np.zeros(3),np.zeros(3),K,D)[0][:,0]


def render(rng, center, radius, profile):
    yy,xx=np.indices((360,640))
    paper=205.+.04*(xx-320)-.065*(yy-180)
    if profile=="shadow":
        paper-=72.*np.exp(-((xx-330.)**2+(yy-178.)**2)/(2*50.**2))
    image=np.repeat(np.clip(paper,0,255).astype("uint8")[:,:,None],3,axis=2)

    def paint(xy,r,mask=None,color=(35,35,35)):
        world=np.column_stack((xy+r*UNIT,np.zeros(len(UNIT))))
        pixels=np.round(project(world)*16).astype("int32")
        cv.polylines(image,[pixels if mask is None else pixels[mask]],mask is None,color,
                     thickness=int(rng.integers(1,3)),lineType=cv.LINE_AA,shift=4)

    if profile not in ("blank","clutter_only","ambiguous"):
        if profile in ("partial","heavy"):
            missing=rng.uniform(.8,2.5) if profile=="partial" else rng.uniform(2.5,3.35)
            phase=int(rng.integers(0,len(UNIT)))
            visible=np.roll(np.arange(len(UNIT)),phase)[:int(len(UNIT)*(1-missing/(2*np.pi)))]
            paint(center,radius,visible)
            blocked=project(np.r_[center+radius*UNIT[phase-1],0.][None,:])[0]
            # Model a dark jaw beside the missing arc.
            cv.ellipse(image,tuple(np.rint(blocked).astype(int)),(5,15),0,0,360,(21,21,23),-1)
        else:
            paint(center,radius)
    if profile=="ambiguous":
        paint(EXPECTED+[-7.,0.],radius)
        paint(EXPECTED+[7.,0.],radius)
    if profile in ("clutter","clutter_only"):
        cv.line(image,(290,157),(339,161),(42,42,42),1,cv.LINE_AA)
        cv.ellipse(image,(349,190),(18,3),25,0,360,(55,55,55),1,cv.LINE_AA)
    if profile=="glare":
        glint=np.exp(-((xx-327.)**2+(yy-186.)**2)/(2*15.**2))*47.
        image=np.clip(image.astype(float)+glint[:,:,None],0,255).astype("uint8")
    image=cv.GaussianBlur(image,(3,3),.55 if profile!="blur" else 1.1)
    return np.clip(image.astype(float)+rng.normal(0.,1.7,image.shape[:2])[:,:,None],0,255).astype("uint8")


def test_small_circle_rendered_images_and_closed_loop():
    rng=np.random.default_rng(6302)
    profiles=("clean","shadow","glare","blur","partial","heavy","clutter")
    located={p:0 for p in profiles}
    closed=0
    noise=np.random.default_rng(6304)
    false_centers=0
    for profile in profiles:
        for _ in range(12):
            center=EXPECTED+rng.uniform(-7.,7.,size=2)
            radius=float(rng.uniform(4.5,10.))
            image=render(rng,center,radius,profile)
            try:
                found=projected_ring_center(image,Q,EXPECTED,radius*rng.uniform(.92,1.08))
            except VisionLoss:
                continue
            error=np.linalg.norm(found-center)
            if error>2.5:
                false_centers+=1
                continue
            located[profile]+=1
            bottom=center+noise.uniform(-10.,10.,size=2)
            for _ in range(3):
                measured=bottom+noise.normal(0.,.20,size=2)
                delta=found-measured
                if np.linalg.norm(delta)<=2.5:
                    break
                bottom+=delta*noise.uniform(.78,1.05)+noise.normal(0.,.14,size=2)
            closed+=np.linalg.norm(bottom-center)<=landing_tolerance(radius)+.35
    print("Rendered ring frames found:",located,"closed loop:",closed,"false centers:",false_centers)
    assert sum(located.values())>=62
    assert false_centers<=2
    assert closed>=.95*sum(located.values())


@pytest.mark.parametrize("profile",["blank","clutter_only","ambiguous"])
def test_missing_or_ambiguous_ring_rejected(profile):
    image=render(np.random.default_rng(6303),EXPECTED,5.,profile)
    with pytest.raises(VisionLoss):
        projected_ring_center(image,Q,EXPECTED,5.)


def test_sequence_and_placement_modes():
    targets=[]
    cycle=RingCycle(count=6)
    for _ in range(7):
        targets.append(cycle.ring)
        cycle.advance(cycle.ring)
    assert targets==[0,1,2,3,4,5,0]
    assert landing_tolerance(5.)==3.
    assert landing_tolerance(35.)==26.75
    assert release_geometry(1.5,.999)
    assert not release_geometry(7.,.999)



def test_full_occlusion_reuses_registered_center_for_same_descent(monkeypatch):
    from types import SimpleNamespace
    import paper_ring_flow as flow_module

    flow=flow_module.PaperRingFlow.__new__(flow_module.PaperRingFlow)
    flow.index=0
    flow.local_wrist_ring=None
    flow.m=SimpleNamespace(log=SimpleNamespace(note=lambda *a,**k:None))
    confirmed=np.array([20.,-310.])
    foot=np.array([18.,-309.])
    state=dict(joints=[dict(q_rad=0.) for _ in range(7)])
    flow.stable_photos=lambda judge,**_: [(None,None,None,judge(state,None,None)) for _ in range(3)]
    monkeypatch.setattr(flow_module,"projected_battery_bottom",lambda *a,**k:foot)
    task=SimpleNamespace(obj=dict(z=50.5))
    ring=dict(radius=6.)
    def hidden(*args,**kwargs):
        raise VisionLoss("完全遮挡")
    monkeypatch.setattr(flow_module,"projected_ring_center",hidden)
    assert flow.wrist_landing_error(task,ring,confirmed,np.r_[foot,2.]) is None
    monkeypatch.setattr(flow_module,"projected_ring_center",lambda *a,**k:confirmed)
    np.testing.assert_allclose(flow.wrist_landing_error(task,ring,confirmed,np.r_[foot,2.]),[2.,-1.])
    monkeypatch.setattr(flow_module,"projected_ring_center",hidden)
    np.testing.assert_allclose(flow.wrist_landing_error(task,ring,confirmed,np.r_[foot,2.]),[2.,-1.])


def render_held_battery(image, foot, height):
    camera=(tool(Q)@A)[:2,3]
    direction=camera-foot
    span=np.array([-direction[1],direction[0]])*7.25/np.linalg.norm(direction)
    def panel(low,high,color):
        base=np.column_stack((foot+7.25*UNIT,np.full(len(UNIT),low)))
        roof=np.column_stack((foot+7.25*UNIT,np.full(len(UNIT),high)))
        vertices=np.rint(project(np.vstack((base,roof)))*16).astype("int32")
        cv.fillConvexPoly(image,cv.convexHull(vertices),color,cv.LINE_AA,4)
    panel(height,height+50.5,(28,29,33))
    panel(height+22.,height+46.,(38,123,173))
    rim=np.column_stack((foot+7.25*UNIT,np.full(len(UNIT),height+50.5)))
    cv.polylines(image,[np.rint(project(rim)*16).astype("int32")],True,
                 (38,122,167),2,cv.LINE_AA,4)
    return image


def test_image_in_the_loop_with_battery_occluding_ring():
    rng=np.random.default_rng(8613)
    total=120
    success=0
    unsafe_release=0
    for i in range(total):
        profile=("clean","shadow","glare","blur","clutter","partial")[i%6]
        center=EXPECTED+rng.uniform(-4.,4.,size=2)
        radius=float(rng.uniform(5.0,9.))
        foot=center+rng.choice((-1.,1.),size=2)*rng.uniform(6.,11.,size=2)
        registered=None
        # The controller can register the ring at a clear viewing pose,
        # then preserve that datum while the battery partly covers it.
        high_views=[]
        for _ in range(3):
            image=render(rng,center,radius,profile)
            try:
                high_views.append(projected_ring_center(image,Q,EXPECTED,radius))
            except VisionLoss:
                continue
        if len(high_views)>=2:
            anchor=np.median(high_views,axis=0)
            if np.max(np.linalg.norm(high_views-anchor,axis=1))<=1.8:
                registered=anchor
        observation_bias=rng.normal(0.,1.,size=2)
        for step in range(4):
            height=12. if step==0 else 1.8
            arcs=[];feet=[]
            for _ in range(3):
                scene=render_held_battery(render(rng,center,radius,profile),foot,height)
                try:
                    arcs.append(projected_ring_center(scene,Q,EXPECTED,radius))
                except VisionLoss:
                    pass
                try:
                    feet.append(projected_battery_bottom(scene,Q,foot+observation_bias,height))
                except VisionLoss:
                    continue
            if len(arcs)>=2:
                arc=np.median(arcs,axis=0)
                if (registered is None or np.linalg.norm(arc-registered)<=3.) and np.max(np.linalg.norm(arcs-arc,axis=1))<=1.8:
                    registered=arc
            if registered is None or len(feet)<2:
                continue
            measured=np.median(feet,axis=0)
            if np.max(np.linalg.norm(feet-measured,axis=1))>1.8:
                continue
            delta=registered-measured
            if step and np.linalg.norm(delta)<=SMALL_RING_ALIGNMENT_MM:
                correct=np.linalg.norm(foot-center)<=3.5
                success+=correct
                unsafe_release+=not correct
                break
            foot+=.88*delta+rng.normal(0.,.10,size=2)
    print(f"Image-in-loop placed {success}/{total}; out-of-tolerance model releases {unsafe_release}")
    assert success>=.70*total
    assert unsafe_release<=2


def test_paper_motion_requires_two_matching_fresh_frames(monkeypatch):
    from types import SimpleNamespace
    import paper_ring_flow as flow_module

    base=np.array([[0.,0.],[0.,90.],[140.,0.],[140.,90.]])
    make=lambda shift:dict(center=base[0]+shift,layout_xy=base+shift)
    rings=iter([make(np.array([8.,0.])),None,make(np.zeros(2)),
                make(np.array([8.,0.])),make(np.array([8.2,0.]))])
    clock=iter(range(1,11))
    monkeypatch.setattr(flow_module,"monotonic",lambda:next(clock))
    flow=flow_module.PaperRingFlow.__new__(flow_module.PaperRingFlow)
    frame=iter(SimpleNamespace(seq=i,age=0.) for i in range(5))
    flow.m=SimpleNamespace(cam=SimpleNamespace(pair_now=lambda:next(frame)))
    def read(_):
        layout=next(rings)
        if layout is None:
            raise VisionLoss("暂时遮挡")
        return layout
    flow.target_from_frame=read
    watch=flow.moving_watch(make(np.zeros(2)))
    for _ in range(4):
        watch()
    with pytest.raises(flow_module.MovingRim):
        watch()


def test_paired_descent_features_recover_offset_with_battery_in_view():
    from paper_wrist import battery_occlusion_mask

    rng=np.random.default_rng(210)
    center=EXPECTED+np.array([2.,-3.])
    foot=center+np.array([8.,3.])
    height=20.
    radius=9.
    image=render_held_battery(render(rng,center,radius,"shadow"),foot,height)
    measured=projected_battery_bottom(image,Q,foot+[.8,-.7],height,require_unique=True)
    mask=battery_occlusion_mask(image,Q,np.r_[measured,height],[0.,0.,1.])
    assert mask.any()
    found=projected_ring_center(image,Q,EXPECTED,radius,occluded=mask)
    np.testing.assert_allclose(found-measured,center-foot,atol=1.8)
