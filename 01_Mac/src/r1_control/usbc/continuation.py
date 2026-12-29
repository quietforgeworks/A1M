"""One-way recovery decisions for the attended USB-C job.

Transient missing evidence never becomes permission to press, to release or
to withdraw. A failed planner call is distinct from verified lack of travel.
"""
import time

class AwaitObservation(RuntimeError):
    """Raised before withdrawal, never after a retreat has been dispatched."""

def pause_for_view(job,reason):
    if (job.occupied or job.finishing or job.opened or job.release_started or
        job.effort is None or job.effort.error):return False
    job.arm.poll()
    job.check_held(job.arm.read())
    if not (job.engaged or job.contact_sent):return False
    if (job.baseline if job.engaged else job.partial_baseline) is None:return False
    # Keep the exact former pressure goal and original rim. The next pass
    # through refine() can only verify seating, resolve a measured capture,
    # or confirm exposure before calling the existing guarded retreat.
    job.motion_frames.clear()
    job.approach_sample=job.entry_stamp=None
    job.capture_progress=None
    job.report_effort()
    job.stroke_ended()
    job.log('continue_observation',reason=str(reason),stage=job.stroke_stage,
            crossed=bool(getattr(job,'crossed_rim',False)))
    job.status('重新判断啮合','保持夹持，正用端面、套管和实测行程判断下一步',.88)
    job.d.cancel.wait(.035)
    job.arm.poll()
    return True

def recover_lift_planning(job,exc):
    if not (job.finishing and job.opened and job.release_started
            and job.lift_goal is not None and getattr(exc,'dispatched',None) is False):
        return False
    job.arm.poll()
    # The previous observation cannot be counted as a failed lift when no
    # reference left the planner. Preserve the count of actual failed moves.
    job.lift_previous=None
    job.lift_plan_misses=getattr(job,'lift_plan_misses',0)+1
    job.log('lift_replan',count=job.lift_plan_misses,dispatched=False,reason=str(exc))
    job.status('已松爪，重新规划抬手','从实测高度调整下一段竖直路径',.98)
    job.d.cancel.wait(min(.36,.055*job.lift_plan_misses))
    job.arm.poll()
    return True

def lift_lengths(remaining,misses):
    if not misses:return [remaining,remaining*.65,remaining*.35]
    # A blocked long stroke may have a valid short prefix on the same line.
    # Never accumulate requested rather than measured height.
    distances=[min(remaining,s) for s in (18.,9.,4.,2.)]
    return list(dict.fromkeys(d for d in distances if d>1.))

