import Foundation

/// Sensor and controller measurements only. A displayed result is never a profile command.
struct LineState:Codable {
    struct Profile:Codable {
        var mass:Double?
        var com,lag,friction:[Double]?
        var contour,integral,translationScale:Double?
        var translationPercent:String {
            guard let scale=translationScale,scale.isFinite,(0.5...1.0).contains(scale) else{return "—"}
            return String(format:"%.1f%%",100*scale)
        }
    }
    struct Drive:Codable {
        var axis:Int?
        var staticPos,staticNeg,coulombPos,coulombNeg:Double?
        var viscousPos,viscousNeg,delayMs,deadPosDeg,deadNegDeg,holdDeg:Double?
        var modelled,trial,adopted:Bool?
    }
    struct Fit:Codable {
        var accepted:Bool?
        var selected,rejection:String?
        var before,after,verifiedBefore,verifiedAfter,rmseBefore,rmseAfter:Double?
        var scoreBaseline,scoreGravity,scoreFollow,scoreResponse:Double?
        var responseNote:String?
        var drives:[Drive?]?
        var selectionLabel:String {
            guard let selected,!selected.isEmpty else{return "—"}
            let titles=["baseline":"原参数","gravity":"负载补偿","follow":"跟随补偿",
                        "contour":"轮廓补偿","gravity_contour":"负载与轮廓补偿","response":"七轴响应补偿"]
            return titles[selected] ?? selected
        }

        /// Use explicit joint numbers when available. A sparse record with
        /// no joint identity cannot be safely assigned to a different joint.
        func drive(_ joint:Int)->Drive? {
            guard (1...7).contains(joint),let drives else{return nil}
            let zeroBased=drives.contains{$0?.axis==0}
            let id=zeroBased ? joint-1:joint
            let matches=drives.compactMap{$0}.filter{$0.axis==id}
            if !matches.isEmpty {return matches.count==1 ? matches[0]:nil}
            guard drives.count==7,let entry=drives[joint-1],entry.axis==nil else{return nil}
            return entry
        }
    }
    struct Direction:Codable {
        var axis:String
        var count,passed:Int?
        var pathMM,endMM:Double?
        var reason:String?
    }
    var state,action,source,backend,phase,phaseKey,axis,version,message:String?
    var progress,stepMM,stamp,pathMM,endMM:Double?
    var localState,localReason:String?
    var localCompleted,localTotal,feedback_recovered,settledMisses:Int?
    var localPathMM,localEndMM,visionGapMM,visionLongMM,visionShortMM:Double?
    var pose,poseTotal,samples,completed,total,passed,tick:Int?
    var q,command,dq,tau,tip,goal,delta:[Double]?
    var trace:[[Double]]?
    var profile,previous,candidate:Profile?
    var history,within,physicalPass:Bool?
    var fit:Fit?
    var directions:[Direction]?
    var retained:Bool?
    var ended,runLog,failedPhaseTitle:String?

    static let actions=["lineCalibrate","lineVerify","lineCalibrateVerify","lineRestore"]
    static let axes=["X+","X-","Y+","Y-","Z+","Z-"]
    var localTitle:String {
        switch localState {
        case "locating":return "双摄取景"
        case "probing":return "低位采样"
        case "measured":return "低位已测"
        case "unavailable":return "低位未完成"
        case "skipped":return "低位已跳过"
        default:return "低位标定"
        }
    }
    var hasLocalMeasurement:Bool {
        localState=="measured" && localPathMM != nil && localEndMM != nil
    }
    var localCount:String {
        guard let n=localTotal,n>0,let done=localCompleted else{return ""}
        return " \(done)/\(n)"
    }
    var feedbackText:String {
        var parts=[String]()
        if let n=feedback_recovered {parts.append("反馈恢复 \(n) 次")}
        if let n=settledMisses {parts.append("停稳后超差 \(n) 段")}
        return parts.joined(separator:"   ·   ")
    }
    var terminal:Bool {["completed","failed","cancelled"].contains(state ?? "")}
    var error:Bool {state=="failed" || within==false}
    var adoptionLabel:String {
        if source=="simulation" {return "仿真采用"}
        return retained==true ? "当次生效":"已生效"
    }
    func driveStatus(_ joint:Int)->[String] {
        let row=fit?.drive(joint)
        func mark(_ value:Bool?)->String {value.map{$0 ? "是":"否"} ?? "—"}
        // A winning load profile does not imply the response correction
        // was adopted. Never promote trial data or a partial run to active.
        var effective=row?.adopted
        if effective==true {
            if state=="running" {effective=nil}
            else if state != "completed" || fit?.accepted==false {effective=false}
        }
        return ["J\(joint)",mark(row?.modelled),mark(row?.trial),mark(effective)]
    }
    var responseSummary:String {
        let statuses=(1...7).map{driveStatus($0)}
        func count(_ column:Int)->String {
            let values=statuses.map{$0[column]}
            guard values.contains(where:{$0 != "—"}) else{return "—"}
            let recorded=values.filter{$0 != "—"}.count
            let yes=values.filter{$0=="是"}.count
            return recorded==7 ? "\(yes) 轴":"\(yes) 轴（记录 \(recorded) 轴）"
        }
        return "已拟合 "+count(1)+"   ·   参与候选 "+count(2)+"   ·   "+adoptionLabel+" "+count(3)
    }
    var noMotion:Bool {
        state=="failed" && tick==0 && (completed ?? 0)==0
    }
    var needsCable:Bool {
        localState=="unavailable" && completed==0 &&
            (localReason?.contains("线头")==true || localReason?.contains("夹持")==true)
    }
    var startAdvice:String? {
        guard needsCable else{return nil}
        return "低位标定需夹稳 Type‑C 线头。空爪请在高位做运动标定。相机巡拍请空爪。"
    }
    var hasQualification:Bool {
        (total ?? 0)>0 && (completed ?? 0)>0 && passed != nil
    }
    var completedAll:Bool {state=="completed" && hasQualification && completed==total}
    var ruleDecision:String? {
        guard action=="calibrate" || action=="calibrateVerify" else{return nil}
        if state=="cancelled" || state=="failed" {return nil}
        guard let adopted=fit?.accepted else{return nil}
        return adopted ? "已采用新参数":"保留原参数"
    }
    var resultHeadline:String {
        var parts=[String]()
        if hasQualification,let n=completed,let total,let passed {
            parts.append((completedAll ? "已完成 ":"已执行 ")+"\(n)/\(total)")
            parts.append("通过 \(passed)/\(total)")
        } else {parts.append(phase ?? heading)}
        if let decision=ruleDecision {parts.append(decision)}
        return parts.joined(separator:"  ·  ")
    }
    var worstPath:Double? {pathMM ?? directions?.compactMap(\.pathMM).max()}
    var worstEnd:Double? {endMM ?? directions?.compactMap(\.endMM).max()}
    var resultErrors:String {
        guard hasQualification,let path=worstPath,let end=worstEnd else{return ""}
        return String(format:"最坏路径 %.3f mm    最坏终点 %.3f mm",path,end)
    }
    var localSummary:String {
        if localState=="unavailable" || localState=="skipped" {
            let text=localReason?.trimmingCharacters(in:.whitespacesAndNewlines) ?? ""
            return text.isEmpty ? "低位未采集":"低位跳过 · "+text
        }
        return localState=="measured" ? localTitle+localCount:""
    }
    var evidenceSummary:String {
        var parts=[String]()
        if let n=pose,n>0 {parts.append("\(n) 个姿态")}
        if let n=samples,n>0 {parts.append("\(n) 个样本")}
        return parts.joined(separator:"  ·  ")
    }
    var endLabel:String {
        guard let ended,!ended.isEmpty else{return ""}
        return String(ended.prefix(19)).replacingOccurrences(of:"T",with:" ")
    }
    var decisionReason:String? {
        guard fit?.accepted==false else{return nil}
        if let reason=fit?.rejection,!reason.isEmpty {return reason}
        if let before=fit?.verifiedBefore,let after=fit?.verifiedAfter,after>=before {
            return "候选参数的独立复验评分没有降低。"
        }
        if fit?.selected=="baseline" {return "候选参数未优于原参数。"}
        return nil
    }
    var fraction:Double {min(1,max(0,progress ?? 0))}
    var controller:String {
        switch backend {
        case "native","legacy":return "原生笛卡尔"
        case "robotune","robotune_rev488":return "Robotune rev488"
        default:return backend ?? ""
        }
    }
    var evidence:String {
        switch source {
        case "simulation":return "离线仿真"
        case "external":return "独立外测"
        case "encoder":return "编码器反馈"
        default:return "等待状态"
        }
    }
    var heading:String {
        if noMotion {return "未启动运动"}
        if retained==true {return "上次结果"}
        if state=="cancelled" {return "已停止"}
        if state=="failed" {return "任务未完成"}
        if let phase,!phase.isEmpty {return phase}
        return state=="running" ? "进行中":"准备就绪"
    }
    var verdict:String {
        if noMotion {return "未执行验收"}
        if completedAll && within==false {return "验收未达标"}
        if error {return "未通过"}
        if state=="cancelled" {return "已停止"}
        if state=="completed",within==true {
            if source=="external" {return physicalPass==true ? "外测通过":"待外测确认"}
            return source=="simulation" ? "仿真通过":"跟随通过"
        }
        if state=="completed",let accepted=fit?.accepted {return accepted ? "已采用":"沿用原参数"}
        return ""
    }
    static func decode(_ object:Any)->Self? {
        if let ready=object as? Self{return ready}
        guard let d=object as? [String:Any],JSONSerialization.isValidJSONObject(d),
              let data=try? JSONSerialization.data(withJSONObject:d) else{return nil}
        return try? JSONDecoder().decode(Self.self,from:data)
    }
    static func storageKey(simulation:Bool,backend:String?)->String {
        "R10.line.last."+(simulation ? "sim.":"arm.")+(backend ?? "unset")
    }
    static func load(_ store:UserDefaults?,_ key:String)->Self? {
        guard let data=store?.data(forKey:key) else{return nil}
        return try? JSONDecoder().decode(Self.self,from:data)
    }
    func persist(_ store:UserDefaults?,_ key:String) {
        guard let store,terminal,let bytes=try? JSONEncoder().encode(self) else{return}
        store.set(bytes,forKey:key)
    }
    func updating(_ prior:Self,simulation:Bool)->Self {
        var next=self
        next.source=source ?? (simulation ? "simulation":"encoder")
        let same=prior.backend==backend || backend==nil
        if same {
            next.backend=backend ?? prior.backend
            if state=="idle",prior.terminal {
                next=prior
                next.retained=true
                next.profile=profile
                next.previous=previous
                next.history=history ?? false
                next.version=version
            } else if state != "idle" {
                next.profile=profile ?? prior.profile
                next.history=history ?? prior.history
                next.previous=previous ?? prior.previous
                next.version=version ?? prior.version
                if prior.state=="running" && (action==nil || action==prior.action) {
                    next.candidate=candidate ?? prior.candidate
                    next.fit=fit ?? prior.fit
                    next.directions=directions ?? prior.directions
                    next.trace=trace ?? prior.trace
                    next.q=q ?? prior.q
                    next.command=command ?? prior.command
                    next.dq=dq ?? prior.dq
                    next.tau=tau ?? prior.tau
                    next.goal=goal ?? prior.goal
                    next.tip=tip ?? prior.tip
                    next.delta=delta ?? prior.delta
                    next.feedback_recovered=feedback_recovered ?? prior.feedback_recovered
                    next.settledMisses=settledMisses ?? prior.settledMisses
                    // Final reports may omit the completed local section.
                    // Never fill an active vision dropout with an old distance.
                    if localState==nil && prior.hasLocalMeasurement {
                        next.localState=prior.localState
                        next.localReason=prior.localReason
                        next.localPathMM=prior.localPathMM
                        next.localEndMM=prior.localEndMM
                        next.localCompleted=prior.localCompleted
                        next.localTotal=prior.localTotal
                        next.visionGapMM=prior.visionGapMM
                        next.visionLongMM=prior.visionLongMM
                        next.visionShortMM=prior.visionShortMM
                    }
                }
            }
        }
        if next.source != "external" {next.physicalPass=false}
        return next
    }
}

extension Station {
    var line:LineState {connected ? lineHardware:lineOffline}
    var visibleLineResult:LineState? {
        if lineBusy && line.state=="running" {return nil}
        if connected && line.noMotion && line.retained != true {return nil}
        if line.state=="completed" && line.hasQualification && line.retained != true {
            if connected || didRunLineSimulation {return line}
        }
        if !lineBusy,let previous=lastHardwareResult,
           (!connected && !didRunLineSimulation || connected && previous.backend==line.backend &&
            (line.state=="idle" || line.retained==true || line.state==nil)) {
            return previous
        }
        return line.terminal && line.hasQualification ? line:nil
    }
    var lastLocalMeasurement:LineState? {
        let key=LineState.storageKey(simulation:!connected,backend:line.backend)
        return localHistory[key]
    }
    var lineBusy:Bool {busy && LineState.actions.contains(action)}
    var canStartLine:Bool {
        guard online,!busy,!finishing,!pendingAI,!ai else{return false}
        return !connected || (manual && feedback?.mode=="cartesian" && !stopUnconfirmed)
    }
    func startLine(_ key:String) {
        guard canStartLine,LineState.actions.contains(key),
              key != "lineRestore" || line.history==true else{return}
        send(key)
    }
}

extension Array where Element==Double {
    func metric(_ i:Int)->Double? {indices.contains(i) && self[i].isFinite ? self[i]:nil}
}
