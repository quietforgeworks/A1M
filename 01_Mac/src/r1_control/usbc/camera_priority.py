"""Wrist wins immediately. Global steering requires a sustained wrist loss."""
def wrist_owns(job,shot):
    w=getattr(shot,'wrist',None)
    if w is None:return False
    key=(id(getattr(shot,'cam',None)),getattr(w,'generation',0))
    ns=getattr(w,'ns',0)
    if not ns:return False
    if getattr(job,'_wrist_key',None)!=key:
        job._wrist_key=key
        job._wrist_scene_pair=None
        job._global_fallback=job._scene_transfer=job._peripheral_transfer=None
        job.guide_location=None;job._last_global_view=0
        job._previous_scene_angle=None;job._coverage_stamp=0
        job._wrist_seen=0
        job._wrist_checked=0
    if ns<=job._wrist_checked:return job._wrist_owner
    job._wrist_checked=ns
    face=getattr(shot,'face',None)
    if (face is not None or getattr(shot,'contact_occluded',False)) and 0<=getattr(w,'age',1)<.25:
        job._wrist_seen=ns
        job._scene_transfer=None
        job._next_hull=None
        job.global_hits=0
        job.pending_view=False
        # A peripheral bearing owns steering while local recentering is
        # underway. Preserve only the search index for repeated unresolved
        # views; the fallback still needs three new direct scene exposures.
        if not getattr(face,'recenter_only',False) or getattr(shot,'contact_occluded',False):
            job.guide_location=None
            job._previous_scene_angle=None;job._coverage_stamp=0
            job._last_global_view=0
            job._peripheral_transfer=None
        if not getattr(job,'scanning',False):job.anchor=None
        job.global_lock=None
        job.stable_scene=None
    job._wrist_owner=bool(job._wrist_seen and ns-job._wrist_seen<300_000_000)
    return job._wrist_owner

