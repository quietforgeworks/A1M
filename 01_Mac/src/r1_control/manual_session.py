"""Feedback gates shared by the workbench's manual stop and recovery paths."""
from .operator_native import settling_receipt
from .ai_supervisor import AISession

def confirm_grip_hold(op):
    _,stamp=op.feedback(grip=True)
    def check(state):
        g=state['gripper']
        return (not state['fault'] and not state['stale_channels'] and
                not state['stop_unconfirmed'] and not state['stream_blocked'] and
                not g['fault'] and g['active'] and g['mode']==1 and
                g['stamp_ns']>stamp[-1] and abs(g['dq_rad_s'])<=.04)
    return settling_receipt(lambda:op.feedback(grip=True),check,wait_s=1.2)

def manual_jaw(d,percent):
    if type(percent) not in (int,float) or not 0<=percent<=100:
        raise ValueError('开度必须是 0–100')
    state,_=d.op.feedback(grip=True)
    opening=percent/100.>state['gripper']['opening']
    if not state['gripper'].get('speed_percent',100):
        raise ValueError('夹爪速度为零，请先在设置中重新启用')
    if d.cancel.is_set():raise RuntimeError('现场已取消')
    try:
        return AISession(d.op,None,d.cancel.is_set).jaw(percent,force_percent=100)
    except Exception:
        try:
            # Closing and opening have different force semantics. In
            # particular, pausing a close must not open loaded fingers.
            if opening:d.arm.freeze_opening()
            else:d.arm.freeze_closing()
            confirm_grip_hold(d.op)
        except Exception as exc:
            d.block=True
            d.hold_review='jaw'
            raise RuntimeError('夹爪暂停回执未确认，请先核查夹持状态') from exc
        raise

