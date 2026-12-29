import SwiftUI
import AppKit

@MainActor enum SelfCheck {
    static func run(_ s:Station,_ w:NSWindow,_ delegate:Delegate,_ remaining:Int=9) {
        precondition(s.verifying)
        DispatchQueue.main.asyncAfter(deadline:.now()+3) {
            if !s.online && remaining>0 {run(s,w,delegate,remaining-1);return}
            print(s.base.path,s.phase.label,s.phase.detail)
            print("VISIBLE",w.isVisible,"ONLINE",s.online,"CONNECTED",s.connected,"CAMERA",s.cameras)
            guard s.online && !s.connected && !s.cameras && !s.busy && s.calibrationOK else{exit(1)}
            let root=s.base.appendingPathComponent("验证")
            var failures=0
            print("INTERFACE",workflowChecks()+LineCheck.run()+CameraCalibrationCheck.run(),"assertions")
            func snap(_ window:NSWindow,_ name:String) {
                guard let view=window.contentView?.superview else{failures+=1;return}
                view.layoutSubtreeIfNeeded();view.displayIfNeeded()
                guard let rep=view.bitmapImageRepForCachingDisplay(in:view.bounds) else{failures+=1;return}
                view.cacheDisplay(in:view.bounds,to:rep)
                do {
                    if let data=rep.representation(using:.png,properties:[:]) {
                        try data.write(to:root.appendingPathComponent(name+".png"))
                        print("SNAP",name,rep.pixelsWide,rep.pixelsHigh)
                    } else {failures+=1}
                } catch {failures+=1;print(error)}
            }
            Task { @MainActor in
                // NSWindow updates toolbar appearance on the next run-loop pass.
                // This delay is confined to the device-disabled screenshot check.
                w.appearance=NSAppearance(named:.aqua)
                w.setContentSize(.init(width:1310,height:810))
                try? await Task.sleep(nanoseconds:420_000_000)
                snap(w,"工作台")
                w.appearance=NSAppearance(named:.darkAqua)
                s.page = .manual
                w.setContentSize(.init(width:995,height:630))
                try? await Task.sleep(nanoseconds:420_000_000)
                snap(w,"手动紧凑")
                s.page = .calibration
                w.appearance=NSAppearance(named:.aqua)
                try? await Task.sleep(nanoseconds:400_000_000)
                snap(w,"标定-待机")
                if let data=try? Data(contentsOf:root.appendingPathComponent("A1验收/历史结果自检.json")),
                   let payload=try? JSONSerialization.jsonObject(with:data) as? [String:Any] {
                    s.receive(["lineHistory":payload])
                    try? await Task.sleep(nanoseconds:350_000_000)
                    if s.visibleLineResult?.passed != 0 || s.visibleLineResult?.completed != 120 {failures+=1}
                    snap(w,"标定-历史验收")
                    s.lastHardwareResult=nil
                }
                LineCheck.connectedFixture(s)
                try? await Task.sleep(nanoseconds:400_000_000)
                snap(w,"标定-实机入口自检")
                s.connected=false;s.fresh=false;s.owner="";s.feedback=nil
                s.receive(["lineStatus":LineCheck.probing()])
                s.busy=true;s.action="lineCalibrateVerify"
                try? await Task.sleep(nanoseconds:400_000_000)
                snap(w,"标定-低位采样")
                s.busy=false;s.action=""
                s.receive(["lineStatus":LineCheck.sample()])
                w.appearance=NSAppearance(named:.darkAqua)
                try? await Task.sleep(nanoseconds:400_000_000)
                snap(w,"标定-紧凑")
                w.appearance=NSAppearance(named:.aqua)
                w.setContentSize(.init(width:1310,height:810))
                try? await Task.sleep(nanoseconds:400_000_000)
                snap(w,"标定-宽版")
                s.receive(["lineStatus":LineCheck.standalone()])
                try? await Task.sleep(nanoseconds:400_000_000)
                snap(w,"标定-上次低位")
                s.calibrationTab = .camera
                w.setContentSize(.init(width:995,height:630))
                try? await Task.sleep(nanoseconds:400_000_000)
                snap(w,"相机标定-待机")
                LineCheck.connectedFixture(s)
                if !CameraCalibrationCheck.populate(s,finished:false,tour:true){failures+=1}
                try? await Task.sleep(nanoseconds:400_000_000)
                snap(w,"相机标定-桌面巡拍")
                s.busy=false;s.action="";s.connected=false;s.fresh=false;s.owner="";s.feedback=nil
                s.cameraMethod = .board
                if !CameraCalibrationCheck.populate(s,finished:false){failures+=1}
                w.appearance=NSAppearance(named:.darkAqua)
                try? await Task.sleep(nanoseconds:400_000_000)
                snap(w,"相机标定-双摄采集")
                if !CameraCalibrationCheck.populate(s,finished:true){failures+=1}
                s.cameraSelection = .wrist
                w.appearance=NSAppearance(named:.aqua)
                try? await Task.sleep(nanoseconds:350_000_000)
                snap(w,"相机标定-腕部")
                s.cameraSelection = .both
                w.setContentSize(.init(width:1310,height:810))
                try? await Task.sleep(nanoseconds:400_000_000)
                snap(w,"相机标定-双摄结果")
                s.cameraSelection = .scene
                try? await Task.sleep(nanoseconds:300_000_000)
                snap(w,"相机标定-全局")
                s.cameras=false;s.camerasView.clear();s.calibrationTab = .motion
                s.page = .task
                try? await Task.sleep(nanoseconds:400_000_000)
                snap(w,"自动-恢复")
                for item in SettingsSection.allCases {
                    let win=delegate.commands.settings(item,show:false)
                    win.appearance=NSAppearance(named:item == .vision ? .darkAqua:.aqua)
                    try? await Task.sleep(nanoseconds:45_000_000)
                    snap(win,"设置-"+item.title)
                }
                s.shutdown()
                exit(failures==0 ? 0:1)
            }
        }
    }
}

extension SelfCheck {
    static func workflowChecks()->Int {
        var count=0
        func require(_ ok:Bool,_ name:String) {
            precondition(ok,"Offline workflow failed: "+name)
            count += 1
        }
        require(!Station.checksOnly(["R1Workbench"],[:]),"field default")
        require(Station.checksOnly(["R1Workbench","--verify"],[:]),"verify guard")
        require(Station.checksOnly(["R1Workbench","--ui-review"],[:]),"preview guard")
        require(Station.checksOnly(["R1Workbench"],["R1_SIM_ONLY":"1"]),"inherited device restriction")
        let s=Station(verifying:true)
        s.receive(["online":true,"microCalibration":["applied":true,"message":"verified"]])
        let feedback:[String:Any]=[
            "connected":true,"feedbackFresh":true,"fault":"","mode":"cartesian","port":"offline",
            "blocked":false,"active":false,"gripActive":true,"q":[Double](repeating:0,count:7),
            "feedback":[Int](repeating:1,count:7),"errors":[0.0],"temps":[20.0],
            "limits":[70.0],"torque":[0.0]]
        var beat:[String:Any]=["heartbeat":true,"sessionActive":true,"cameras":true,"owner":"manual",
                               "feedback":feedback,"revision":2]
        s.receive(beat)
        let idle=Station(verifying:true)
        idle.receive(["online":true,"microCalibration":["applied":true]])
        var relaxed=feedback
        relaxed["mode"]="idle";relaxed["gripActive"]=false
        relaxed["feedback"]=Array(repeating:0,count:7)
        idle.receive(["heartbeat":true,"sessionActive":true,"feedback":relaxed,"owner":"","foldedStart":true])
        require(idle.foldedStart && idle.canEnable,"folded enable")
        idle.fresh=false
        require(!idle.canEnable && idle.enableReason != nil,"explain unavailable")
        require(s.manual && s.canRun("usbInsert"),"manual")
        let live=Station(verifying:false)
        live.online=true
        live.calibrationOK=true
        live.activeController=WorkbenchController(rawValue:"native")
        live.jawSpeed=50
        var packetCheck=beat
        packetCheck["field"]=["native":true,"present":true,"freshPair":false,"reason":"缺少新帧","port":"test"] as [String:Any]
        live.receive(packetCheck)
        require(!live.canRun("usbInsert"),"no stale camera entry")
        packetCheck["field"]=["native":true,"present":true,"freshPair":true,"reason":"","port":"test"] as [String:Any]
        live.receive(packetCheck)
        require(live.canRun("usbInsert") && live.canRun("usbRemove") && live.canRun("usbGrasp"),"field jobs enabled by feedback")
        require(!live.send("usbInsert"),"explicit field confirmation")
        packetCheck["sim"]=true;live.receive(packetCheck)
        require(!live.canRun("usbInsert"),"no simulated fallback")
        packetCheck["sim"]=false;packetCheck["cameraGeometryReady"]=false;live.receive(packetCheck)
        require(!live.canRun("usbInsert"),"no unverified geometry")
        require(s.canGoInitial && s.canGuide && s.canRecord,"shared controls")
        for key in ["enable","initialPose"] {
            let params:[String:Any]=key=="enable" ? ["confirmed":true,"initialPose":true]:["confirmed":true]
            let message=s.command(key,params)
            require((message["action"] as? String)==key && message["confirmed"] as? Bool==true &&
                    (key != "enable" || message["initialPose"] as? Bool==true),"confirmed:"+key)
            s.busy=true;s.action=key
            require(s.canStop && !s.canGoInitial && !s.canEnable && !s.canGuide,"interrupt:"+key)
            require(!s.send(key,params),"offline:"+key)
            s.busy=false;s.action=""
        }
        s.page = .manual;s.layout = .model
        require(s.manual && !s.busy && s.page == .manual && s.layout == .model,"UI isolation")
        s.busy=true;s.action="usbRemove"
        require(!s.canRun("usbInsert") && s.canStop && !s.canConfigure,"exclusivity")
        s.receive(["done":true,"revision":3,"completedAction":"usbRemove","owner":"manual",
                   "nextAction":"usbInsert","sessionActive":true])
        s.receive(beat)
        require(!s.fresh && !s.canRun("usbRemove") && s.nextAction=="usbInsert","stale event")
        beat["revision"]=3;beat["nextAction"]="usbInsert";s.receive(beat)
        require(s.canRun("usbInsert") && !s.canRun("usbRemove") && s.canGoInitial,"held wait")
        s.receive(["heartbeat":true,"revision":3,"feedback":["broken":true]])
        require(s.connected && !s.fresh && !s.canRun("usbInsert"),"missing feedback")
        require(WorkbenchStatus(s).title=="已断联，请注意","disconnected title")
        s.receive(beat)
        require(!s.feedbackLost && WorkbenchStatus(s).title=="高位等待","feedback restored")
        s.preferences.feed=1.7;s.preferences.entryMM=0.35;s.preferences.symmetry=false
        let packet=s.command("usbInsert")
        let snapshot=packet["usbOptions"] as! [String:Any]
        s.preferences.feed=2.1;s.preferences.entryMM=0.5
        require((packet["feed"] as? Double)==1.7 && (snapshot["trial_entry_mm"] as? Double)==0.35,"task snapshot")
        require((snapshot["use_symmetry"] as? Bool)==false && (packet["usbForcePercent"] as? Int)==100,"force")
        require(!s.send("usbInsert"),"test forbids device command")
        var plan=FinishPlan(intent:.quit)
        var f=FinishFacts()
        require(plan.step(f) == .quit,"quit when idle")
        f.connected=true;f.busy=true;f.cancellable=true
        require(plan.step(f) == .pause,"pause before closing")
        plan.requestedPause=true
        if case .wait=plan.step(f){count+=1}else{preconditionFailure("pause receipt")}
        f.busy=false;f.holdReview=true
        require(plan.step(f) == .holdError,"hold failed")
        f.holdReview=false;f.recording="recording"
        require(plan.step(f) == .save,"ask before saving recording")
        f.recording="saving";plan.requestedSave=true
        if case .wait=plan.step(f){count+=1}else{preconditionFailure("recording")}
        f.recording="error"
        require(plan.step(f) == .saveError,"recorder failed")
        f.recording="done"
        require(plan.step(f) == .support,"support confirmation")
        plan.requestedDisconnect=true;f.disconnectDone=true
        require(plan.step(f) == .stopError,"no stop receipt")
        f.receipt=true
        if case .wait=plan.step(f){count+=1}else{preconditionFailure("detachment")}
        f.detachedBeat=true;f.connected=false
        require(plan.step(f) == .quit,"shutdown verified")
        plan=FinishPlan(intent:.disconnect)
        require(plan.step(f) == .disconnected,"disconnect keeps main window")
        f.lost=true;f.connected=true
        require(plan.step(f) == .abnormal,"lost bridge")
        f=FinishFacts(connected:true,cancellable:true,guide:true)
        require(plan.step(f) == .pause,"end guidance")
        f=FinishFacts(connected:true,cancellable:true,ai:true)
        require(plan.step(f) == .pause,"revoke AI session")
        return count
    }
}
