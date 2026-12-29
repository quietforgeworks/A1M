import SwiftUI
import AppKit

@MainActor enum LineCheck {
    /// Offline fixtures exercise the JSON bridge and typography only.
    static func sample()->[String:Any] {
        let old:[String:Any]=["mass":0.670,"com":[2.76,1.27,48.8],"lag":[Double](repeating:0,count:7),
                             "friction":[Double](repeating:0,count:7),"contour":0.10,"integral":0.28,"translationScale":1.0]
        var new=old
        new["mass"]=0.7373;new["com"]=[3.22,1.90,42.2];new["contour"]=0.34
        new["translationScale"]=0.85
        new["lag"]=[38.0,22.9,12.5,45.1,20.1,18.2,21.4]
        let points:[[Double]]=(0..<86).map {i in
            let t=Double(i)/85.0
            let z=84.0-5*t*t*(3-2*t)
            return [48.3+0.30*sin(t*4),-286+0.12*sin(t*8),z]
        }
        let dirs:[[String:Any]]=LineState.axes.enumerated().map {i,axis in
            ["axis":axis,"count":20,"passed":20,"pathMM":0.19+0.032*Double(i),"endMM":0.074+0.012*Double(i)]
        }
        return ["source":"simulation","backend":"robotune_rev488","action":"calibrateVerify",
                "state":"completed","phase":"标定与验收完成","progress":1.0,"pose":17,"poseTotal":17,
                "samples":825,"stepMM":5.0,"completed":120,"total":120,"passed":120,"axis":"Z-",
                "q":[17.531,107.107,38.011,79.98,-87.576,30.137,-64.289],
                "command":[17.563,107.206,38.08,80.003,-87.56,30.125,-64.35],
                "dq":[0.003,0.001,0.0,-0.006,0.004,0.002,-0.002],"tau":[2.365,-0.456,0.277,1.782,0.035,-0.325,-0.063],
                "trace":points,"tip":points.last!,"goal":[48.3,-286.0,79.0],"tick":15218,
                "pathMM":0.351,"endMM":0.134,"history":true,"profile":new,"candidate":new,"previous":old,
                "fit":["before":0.694,"after":0.474,"accepted":true,"selected":"gravity_contour",
                       "rmseBefore":0.023,"rmseAfter":0.013] as [String:Any],
                "within":true,"physicalPass":false,"directions":dirs,"version":"A1M 模拟样例",
                "localState":"measured","localCompleted":6,"localTotal":6,"localPathMM":0.241,
                "localEndMM":0.123,"visionGapMM":7.43,"visionLongMM":-0.16,"visionShortMM":0.07,
                "feedback_recovered":2,"settledMisses":1,
                "message":"界面自检样例，仅用于验证数据显示。"]
    }
    static func probing()->[String:Any] {
        var row=sample()
        row["state"]="running"
        row["phase"]="低位短边标定"
        row["axis"]="短边 +"
        row["localState"]="probing"
        row["localCompleted"]=3
        row["stepMM"]=0.5
        row["completed"]=0
        row["passed"]=0
        row["directions"]=[]
        row["progress"]=0.61
        row["within"]=nil
        row["message"]="界面自检样例，腕部估距与跟随误差分别记录。"
        return row
    }
    static func standalone()->[String:Any] {
        var row=sample()
        row["action"]="verify";row["phase"]="XYZ 验收完成"
        for key in ["localState","localCompleted","localTotal","localPathMM","localEndMM",
                    "visionGapMM","visionLongMM","visionShortMM","samples","poseTotal","pose"] {row[key]=nil}
        return row
    }
    static func connectedFixture(_ s:Station) {
        precondition(s.verifying && !s.connected)
        let feedback:[String:Any]=[
            "connected":true,"feedbackFresh":true,"fault":"","mode":"cartesian","port":"no-device",
            "blocked":false,"active":false,"gripActive":true,"q":[Double](repeating:0,count:7),
            "feedback":[Int](repeating:1,count:7),"errors":[0.0],"temps":[20.0],
            "limits":[70.0],"torque":[0.0]]
        s.receive(["heartbeat":true,"owner":"manual","feedback":feedback,"sessionActive":true])
        s.receive(["lineStatus":["source":"encoder","backend":"legacy","state":"idle","phase":"等待启动",
            "message":"界面自检样例，未连接设备。双摄定位线头与充电器后，沿长边、短边和法向采集。"]])
        precondition(s.canStartLine && s.command("lineCalibrateVerify")["simulation"] as? Bool==false)
        s.startLine("lineCalibrateVerify")
        precondition(!s.busy && s.action.isEmpty)
    }
    static func run()->Int {
        var n=0
        func check(_ condition:Bool) {precondition(condition);n+=1}
        let s=Station(verifying:true)
        s.online=true
        let audit=Station(verifying:true)
        audit.online=true
        let previous:[String:Any]=["source":"encoder","backend":"legacy","state":"completed",
            "action":"calibrateVerify","pose":17,"samples":845,"tick":24174,"retained":true,
            "total":120,"completed":120,"passed":0,"within":false,"progress":1.0,
            "fit":["accepted":false,"selected":"baseline","rejection":"初筛未通过"] as [String:Any],
            "localState":"unavailable","localReason":"未检测到已夹住的线头","pathMM":10.58759,"endMM":10.48914]
        audit.receive(["lineHistory":previous])
        check(audit.visibleLineResult?.resultHeadline=="已完成 120/120  ·  通过 0/120  ·  保留原参数")
        check(audit.visibleLineResult?.verdict=="验收未达标" && audit.line.profile==nil)
        check(audit.visibleLineResult?.resultErrors.contains("10.588 mm")==true)
        check(audit.visibleLineResult?.decisionReason=="初筛未通过")
        audit.connected=true
        var stopped=previous
        stopped["completed"]=0;stopped["tick"]=0;stopped["state"]="failed";stopped["retained"]=false
        audit.receive(["lineStatus":stopped])
        check(audit.line.noMotion && audit.line.startAdvice?.contains("相机巡拍请空爪")==true)
        check(audit.visibleLineResult==nil && audit.lastHardwareResult?.completed==120)
        audit.connected=false
        audit.receive(["lineHistory":stopped])
        check(audit.visibleLineResult?.completed==120 && audit.line.history != true)
        check(audit.visibleLineResult?.driveStatus(1)==["J1","—","—","—"])
        var axes=[[String:Any]]()
        for axis in 1...7 {
            var row:[String:Any]=["axis":axis,"staticPos":0.12,"staticNeg":0.10,
             "coulombPos":0.08,"coulombNeg":0.07,"viscousPos":0.04,"viscousNeg":0.03,
             "delayMs":Double(axis)*4.0,"deadPosDeg":0.12,"deadNegDeg":0.07,"holdDeg":0.045]
            row["modelled"]=axis<=5
            row["trial"]=axis<=3
            row["adopted"]=axis==2
            axes.append(row)
        }
        var response:[String:Any]=["state":"completed","source":"encoder","fit":
            ["accepted":true,"drives":Array(axes.reversed()),"scoreResponse":0.85,
             "responseNote":"自检样例"] as [String:Any]]
        let detailed=LineState.decode(response)!
        check(detailed.fit?.drive(2)?.delayMs==8 && detailed.fit?.drive(7)?.staticNeg==0.10)
        check(detailed.driveStatus(2)==["J2","是","是","是"])
        check(detailed.driveStatus(1)==["J1","是","是","否"])
        check(detailed.driveStatus(5)==["J5","是","否","否"])
        check(detailed.driveStatus(7)==["J7","否","否","否"])
        check(detailed.fit?.scoreResponse==0.85 && detailed.fit?.responseNote=="自检样例")
        check(detailed.responseSummary.contains("已生效 1 轴"))
        response["state"]="running"
        check(LineState.decode(response)?.driveStatus(2).last=="—")
        response["state"]="cancelled"
        check(LineState.decode(response)?.driveStatus(2).last=="否")
        response["state"]="completed"
        response["fit"]=["accepted":false,"drives":axes] as [String:Any]
        check(LineState.decode(response)?.driveStatus(2).last=="否")
        response["fit"]=["accepted":true,"drives":[["axis":4,"modelled":true] as [String:Any]]] as [String:Any]
        check(LineState.decode(response)?.driveStatus(4)==["J4","是","—","—"])
        check(LineState.decode(response)?.driveStatus(3)==["J3","—","—","—"])
        for page in WorkspacePage.allCases {
            s.page=page
            check(s.page==page && !s.busy && s.action.isEmpty && s.preferences.valid)
        }
        for key in LineState.actions {
            check(s.command(key)["simulation"] as? Bool==true)
            s.startLine(key)
            check(!s.busy && s.action.isEmpty)
        }
        s.receive(["lineStatus":sample()])
        check(s.line.tip?.count==3 && s.line.directions?.count==6 && s.line.history==true)
        check(s.line.verdict=="仿真通过" && s.line.physicalPass==false)
        check(s.line.hasLocalMeasurement && s.line.localTitle=="低位已测")
        check(s.line.localCount==" 6/6" && s.lastLocalMeasurement?.localEndMM==0.123)
        let idle=LineState(state:"idle",source:"simulation",backend:"robotune_rev488")
        let retained=idle.updating(s.line,simulation:true)
        check(retained.retained==true && retained.hasLocalMeasurement && retained.localEndMM==0.123)
        check(LineState.Profile(translationScale:0.5).translationPercent=="50.0%")
        check(LineState.Profile(translationScale:1.1).translationPercent=="—")
        let skipped=LineState.decode(["localState":"skipped","localReason":"缺少工作面"])
        check(skipped?.localTitle=="低位已跳过" && skipped?.hasLocalMeasurement==false)
        check(s.line.profile?.translationPercent=="85.0%" && s.line.previous?.translationPercent=="100.0%")
        check(s.line.feedbackText.contains("停稳后超差 1 段") && s.line.feedbackText.contains("反馈恢复 2 次"))
        s.receive(["lineStatus":standalone()])
        check(s.line.localState==nil && s.lastLocalMeasurement?.visionLongMM == -0.16)
        s.receive(["lineStatus":probing()])
        check(s.line.localTitle=="低位采样" && s.line.localCompleted==3)
        var lost=probing()
        lost["visionGapMM"]=nil
        lost["localState"]="unavailable"
        lost["localReason"]="测试失测"
        s.receive(["lineStatus":lost])
        check(s.line.visionGapMM==nil && s.line.localReason=="测试失测")
        s.receive(["lineStatus":sample()])
        check(s.canStartLine)
        s.connected=true
        check(s.lastLocalMeasurement==nil)
        check(!s.canStartLine && s.line.history != true && s.line.profile==nil)
        check(s.command("lineVerify")["simulation"] as? Bool==false)
        var hw=sample();hw["source"]="encoder";hw["physicalPass"]=true
        s.receive(["lineStatus":["source":"encoder","state":"running","action":"calibrateVerify",
            "phase":"双摄取景","localState":"locating","backend":"robotune_rev488"]])
        check(s.line.localTitle=="双摄取景" && s.line.localPathMM==nil && s.lastLocalMeasurement==nil)
        s.busy=true;s.action="lineCalibrateVerify"
        s.page = .task
        check(s.lineBusy && s.canStop && !s.canStartLine && s.command("lineCalibrateVerify")["simulation"] as? Bool==false)
        s.page = .calibration
        check(s.action=="lineCalibrateVerify" && !s.send("lineStop"))
        s.busy=false;s.action=""
        s.receive(["lineStatus":hw])
        check(s.line.physicalPass==false && s.line.verdict=="跟随通过")
        hw["source"]="external"
        s.receive(["lineStatus":hw])
        check(s.line.physicalPass==true && s.line.verdict=="外测通过")
        s.connected=false
        check(s.line.verdict=="仿真通过")
        s.busy=true;s.action="lineVerify";s.page = .manual
        check(s.lineBusy && s.canStop && !s.canStartLine)
        check(!s.send("lineStop"))
        var p=ModelViewpoint()
        let anchor=CGPoint(x:0.15,y:-0.07)
        p.magnify(2,at:anchor)
        check(abs(p.panX+0.15)<1e-9 && abs(p.panY-0.07)<1e-9)
        p.pan(dx:0.2,dy:-0.1)
        p.rotate(dx:45,dy:7)
        let a=p
        p.magnify(.nan,at:.zero)
        check(p==a)
        var views=ModelViews()
        let near:[Double]=[0,0,3,1,0,0,0,1,0,0,0,1,14,0]
        let packet:[String:Any]=["modelPose":near,"modelWorldPose":ModelRenderer.reference,
                                  "modelWristCloseup":true,"modelWristHeld":true]
        views.update(packet)
        check(views.close && views.sample?.live==false)
        views.adjust{$0=p}
        views.update(packet)
        check(views.viewpoint==p && views.focus == .wrist)
        views.choose(.world)
        check(!views.close && views.viewpoint==ModelViewpoint())
        views.adjust{$0.pan(dx:0.1,dy:0.2)}
        views.update(packet)
        check(!views.close && views.viewpoint.panX==0.1)
        views.choose(.automatic)
        check(views.viewpoint==p && views.close)
        views.reset()
        check(views.viewpoint==ModelViewpoint() && views.overall.panX==0.1)
        check(ModelRenderer.render(near,p) != nil && ModelRenderer.render(ModelRenderer.reference,p) != nil)
        return n
    }
}
