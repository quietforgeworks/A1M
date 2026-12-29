"""Camera calibration owns the normal action gate and the existing two streams."""


def preview(shot):
    info=dict(frames=True,wristNote="等待腕部画面",sceneNote="等待全局画面")
    for name in ("wrist","scene"):
        frame=getattr(shot,name,None)
        if frame is None:continue
        image=getattr(frame,"native_color",None) if name=="scene" else None
        if image is None:image=frame.image
        info[name]=image
        info[name+"NS"]=int(frame.ns)
        info[name+"Note"]=f"{image.shape[1]} × {image.shape[0]} · 标定原图"
    return info


def run(host,d,emit,phase):
    service=host.camera_calibration
    capture=d["action"]=="cameraCalibrate"
    requested=d.get("tour",False)
    mode=d.get("mode","both")
    changed=False
    try:
        if host.kind=="guide" or host.ai or host.pending_ai:
            raise RuntimeError("请先结束拖动或接管")
        if not capture:
            state=service.restore()
            changed=True
        else:
            if type(requested) is not bool or mode not in ("both","scene","wrist"):
                raise ValueError("请重新选择标定模式")
            if host.sim or host.cam is None:
                raise RuntimeError("请先连接相机")
            tour=None
            if requested:
                from .camera_tour import Survey
                if (mode=="scene" or host.kind!="manual" or host.block or host.hold_review or
                        host.arm is None or not host.arm.is_connected or not host.op or
                        host.next_action=="usbInsert" or host.usb.occupied or not host.calibration_ok):
                    raise RuntimeError("请确认空夹具、已使能并处于手动笛卡尔保持")
                tour=Survey(host)
            if host.cancel.is_set():raise InterruptedError
            host.preview_pair=None
            host.usb.install_camera_profiles({},calibrating=True)
            changed=True
            host.reset_display_target()
            phase("cameraCalibrate","桌面自动巡拍" if requested else "相机自动标定",
                  "固定标板，保持作业区空置" if requested else "缓慢移动标板，改变角度和距离")
            state=service.run(host,emit,mode=mode,fixed=requested,tour=tour)
    except Exception as exc:
        stopped=host.cancel.is_set() or isinstance(exc,InterruptedError)
        state=dict(service.snapshot(),state="cancelled" if stopped else "failed",
                   running=False,message="已停止，保留原参数" if stopped else str(exc))
    finally:
        if changed:
            from .usbc.regrip_reference import discard
            discard(host)
            host.preview_pair=None
            if getattr(getattr(host,"rig",None),"legacy",True):
                host.usb.install_camera_profiles(service.active())
            else:
                host.rig.attach(host.usb)
            host.reset_display_target()
        if requested and host.arm is not None and (host.arm._stop_unconfirmed or host.arm.state_dict().get("fault")):
            host.block=True
    emit(cameraStatus=state)
    if state["state"]=="failed":
        phase("attention","本次标定未完成",state["message"])
    elif state["state"]=="cancelled":
        phase("paused","已停止标定",state["message"])
    else:
        phase("ready" if host.arm else "idle","标定已保存" if capture else "已恢复相机参数",
              state.get("message",""),1.)
