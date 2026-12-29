import AppKit
import Observation

struct Feedback: Decodable,Equatable {
    let mode:String
    let connected:Bool
    let fault:String
    let feedbackFresh:Bool?
    let port:String
    let blocked:Bool
    let active:Bool
    let q:[Double], errors:[Double], temps:[Double], limits:[Double], torque:[Double]
    let grip:Double?, gripActive:Bool, gripTemp:Double?, gripTorque:Double?
    let tick:Double?, feedback:[Int]
    var powered:Bool {gripActive || feedback.contains(where:{$0 != 0})}
    var modeText:String {["cartesian":"笛卡尔保持","joint":"关节保持","hold":"姿态保持","guide":"零重力拖动","idle":"七轴失能","fault":"驱动故障","disconnected":"未连接","settling":"缓慢卸力"][mode] ?? mode}
}

struct Phase:Equatable {
    var code="launch"
    var label="正在启动工作台"
    var detail="正在核对本机视觉引擎和七轴控制参数…"
    var progress=0.0
}

@MainActor @Observable final class Station {
    nonisolated static func checksOnly(_ args:[String], _ env:[String:String]) -> Bool {
        env["R1_SIM_ONLY"]=="1" || args.contains("--verify") || args.contains("--ui-review") || args.contains("--no-device-check")
    }
    let verifying: Bool
    var inspecting:Bool {verifying && !CommandLine.arguments.contains("--verify")}
    let camerasView=CameraFeed()
    var lineOffline=LineState()
    var lineHardware=LineState()
    var lastHardwareResult:LineState?
    var didRunLineSimulation=false
    var calibrationTab=CalibrationTab.motion
    var cameraMethod=CameraMethod.tour {
        didSet {if cameraMethod == .tour && cameraSelection == .scene {cameraSelection = .both}}
    }
    var cameraSelection=CalibrationCamera.both
    var cameraReport=CameraCalibrationReport()
    var localHistory=[String:LineState]()
    let base: URL
    private let store: UserDefaults?
    @ObservationIgnored var layoutChanged:((Int)->Void)?
    var preferences:Preferences {
        didSet {
            guard preferences != oldValue,preferences.valid else{return}
            if preferences.camera != oldValue.camera {layoutChanged?(preferences.camera)}
            if let store { preferences.persist(store) }
            if preferences.preview != oldValue.preview {sendPreview()}
        }
    }
    var page:WorkspacePage {
        get { WorkspacePage(rawValue:preferences.page) ?? .task }
        set { preferences.page=newValue.rawValue }
    }
    var layout:CameraLayout {
        get {CameraLayout(rawValue:preferences.camera) ?? .split}
        set {preferences.camera=newValue.rawValue}
    }
    var section=SettingsSection.motion
    var panel=ProtectionPanel()
    var draft=[String:String]()
    var panelMessage=""
    var repairRequired=false
    var repairMessage=""
    var holdReview=""
    var confirmReconnect=false
    private var revision=0
    var online=false
    var lostBackend=false
    private(set) var feedbackLost=false
    var connected=false
    var busy=false
    var fresh=false
    var owner=""
    var action=""
    var sim=false
    var cameras=false
    var cameraGeometryReady=true
    var portDetected=false
    var portPath=""
    var nativeAvailable=false
    var camerasFresh=false
    var fieldReason="等待实机状态"
    var cameraReason="等待双摄"
    var hasFieldReport=false
    var showFieldCheck=false
    var effectiveSpeed:Double?
    var effectiveCap:Double?
    var ai=false
    var pendingAI=false
    var blocked=false
    var recoverable=false
    var retryStartup=false
    var phase=Phase()
    var tcp=[Double]()
    var feedback: Feedback?
    var recordingStatus="idle"
    var recordingMessage=""
    var nextAction=""
    var tipFeedback=""
    var axisNote=""
    var calibrationOK=false
    var calibrationText="正在核对控制参数"
    var calibrationComparison=""
    var calibrationReport=""
    var jawSpeed=100.0
    var jawDraft:Double?
    var jawDragging=false
    var jawSpeedError=""
    var jawPending=false
    var pct=50.0
    var confirmAI=false
    var confirmEnable=false
    var enableReason:String? {
        if !online {return "后台未就绪"}
        if !connected {return "请先连接机械臂"}
        if finishing || busy {return "当前操作未结束"}
        if !fresh || feedback == nil {return "等待机械臂反馈"}
        if let fault=feedback?.fault,!fault.isEmpty {return fault}
        if blocked || stopUnconfirmed || !holdReview.isEmpty {return "请先核查保持状态"}
        if repairRequired || !calibrationOK {return "请在设置中核对控制器"}
        if ai || pendingAI {return "请先结束接管"}
        if feedback?.mode != "idle" {return feedback?.mode=="cartesian" ? "已使能，可直接回初始位":"请先确认当前控制模式"}
        if !owner.isEmpty {return "当前控制会话未释放"}
        return nil
    }
    var confirmInitialPose=false
    var confirmRestoreEnable=false
    var foldedStart=false
    var confirmGuide=false
    var finishNote=""
    var stopUnconfirmed=false
    var onState: (() -> Void)?
    var showSettings: ((SettingsSection?) -> Void)?
    var requestDisconnect: (() -> Void)?
    var cancelFinish: (() -> Void)?
    var stopReceipt: Bool?
    var detachedBeat=false
    var completedDisconnect=false
    var guiding:Bool {owner=="guide" || (fresh && feedback?.mode=="guide")}
    var finishing:Bool {!finishNote.isEmpty}
    var healthy:Bool {online && connected && fresh && !busy && !blocked && holdReview.isEmpty && !repairRequired && feedback?.fault=="" && !finishing}
    var manual:Bool {healthy && owner=="manual" && !guiding && !pendingAI && !ai}
    var canGuide:Bool {manual && feedback?.mode=="cartesian"}
    var canGoInitial:Bool {manual && calibrationOK && !jawPending && feedback?.mode=="cartesian"}
    var awaitsManual:Bool {connected && ["paused","auto","standby"].contains(owner) && !guiding && !ai && !pendingAI}
    var recordButtonText:String {
        switch recordingStatus {
        case "starting":return "准备录像"
        case "saving":return "保存录像"
        case "recording":return "结束录像"
        default:return "示教录像"
        }
    }
    var canConfigure:Bool {online && !busy && !guiding && !ai && !pendingAI && !finishing && !jawPending}
    var activeController:WorkbenchController?
    var canStop:Bool {
        online && (guiding || pendingAI || ai || (busy && !["microCalibrate","cameraRestore","connect","settings","endGuide","disconnect"].contains(action)))
    }
    var powerText:String {connected ? (fresh ? (feedback?.modeText ?? "读取中"):"反馈未刷新"):"未连接"}
    var activeRecording:Bool {["starting","recording","saving"].contains(recordingStatus)}
    var canRecord:Bool {online && !finishing && (recordingStatus=="recording" || (!activeRecording && cameras && action != "disconnect"))}
    var canEnable:Bool {enableReason==nil}
    var canManual:Bool {healthy && ["auto","standby","paused"].contains(owner) && !guiding && !pendingAI && !ai}
    var canRecover:Bool {online && connected && fresh && recoverable && !busy && !finishing}
    var usbReason:String {
        if !online {return "等待后台"}
        if verifying {return "自检模式，设备控制已禁用"}
        if sim {return "模拟状态不能启动实机任务"}
        if !hasFieldReport {return "等待实机状态"}
        if !fieldReason.isEmpty {return fieldReason}
        if !fresh || feedback?.mode != "cartesian" {return "等待实测保持状态"}
        if activeController==nil {return "等待控制器确认"}
        if blocked || stopUnconfirmed || !holdReview.isEmpty {return "请先确认停稳与保持状态"}
        if !calibrationOK || repairRequired {return "请先核对控制参数与保护设置"}
        if jawPending || jawSpeed<=0 {return "请核对夹爪速度"}
        if busy || finishing {return "当前任务未结束"}
        return ""
    }
    func canRun(_ key:String)->Bool {
        let ready=verifying ? (!hasFieldReport || (nativeAvailable && camerasFresh && fieldReason.isEmpty)) : (nativeAvailable && camerasFresh && usbReason.isEmpty)
        return ready && !sim && !stopUnconfirmed && cameraGeometryReady && manual &&
            feedback?.mode=="cartesian" && feedback?.active==false && feedback?.blocked==false &&
            calibrationOK && jawSpeed>0 && !jawPending && cameras && (nextAction != "usbInsert" || key=="usbInsert")
    }

    private var proc:Process?
    private let writer=DispatchQueue(label:"workbench.commands",qos:.userInitiated)
    private var pipe:FileHandle?
    private var lastBeat=Date()
    private var timer:Timer?
    private var ending=false
    init(verifying:Bool=Station.checksOnly(CommandLine.arguments, ProcessInfo.processInfo.environment),store:UserDefaults?=nil) {
        self.verifying=verifying
        base=Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent()
        self.store=verifying ? store : (store ?? .standard)
        _preferences=self.store.map { Preferences.load($0) } ?? Preferences()
    }

    func start() {
        camerasView.switchAI={ [weak self] on in self?.send("shadowPreview",["on":on]) ?? false }
        guard proc==nil else{return}
        let p=Process(),input=Pipe(),out=Pipe()
        p.executableURL=base.appendingPathComponent("01_Mac/图形后台.sh")
        if verifying {p.arguments=["--no-device-check"]}
        p.currentDirectoryURL=base.appendingPathComponent("01_Mac")
        p.standardInput=input;p.standardOutput=out;p.standardError=FileHandle.standardError
        pipe=input.fileHandleForWriting;proc=p
        let reader=out.fileHandleForReading
        // A model pose cannot evict a JPEG or wait for JPEG decoding.
        let poses=AsyncStream<[String:Any]>.makeStream(bufferingPolicy:.bufferingNewest(1))
        Task { @MainActor [weak self] in
            for await packet in poses.stream {
                guard let self,!self.ending,!self.lostBackend else{return}
                self.camerasView.updatePose(packet)
            }
        }
        let frames=AsyncStream<[String:Any]>.makeStream(bufferingPolicy:.bufferingNewest(1))
        Task { @MainActor [weak self] in
            for await packet in frames.stream {
                guard let self,!self.ending,!self.lostBackend else{break}
                self.camerasView.update(packet)
            }
        }
        DispatchQueue.global(qos:.userInitiated).async { [weak self] in
            defer {frames.continuation.finish();poses.continuation.finish()}
            do {try p.run()} catch {
                DispatchQueue.main.async {
                    self?.lost()
                    self?.phase=Phase(code:"attention",label:"无法启动后台",detail:error.localizedDescription)
                }
                return
            }
            var pending=Data()
            while true {
                let part=reader.availableData
                if part.isEmpty {break}
                var offset=part.startIndex
                while let end=part[offset...].firstIndex(of:10) {
                    pending.append(part[offset..<end])
                    offset=end+1
                    let line=pending
                    pending=Data()
                    if let v=try? JSONSerialization.jsonObject(with:line) as? [String:Any] {
                        if v["poseTick"] != nil {poses.continuation.yield(v);continue}
                        if v["frames"] != nil {frames.continuation.yield(v);continue}
                        var packet=v
                        if let obj=v["cameraStatus"],let value=CameraCalibrationReport.decode(obj) {
                            packet["cameraStatus"]=value
                        }
                        if let obj=v["lineStatus"],let value=LineState.decode(obj) {
                            packet["lineStatus"]=value
                        }
                        if v["heartbeat"] != nil,let obj=v["feedback"],
                           let b=try? JSONSerialization.data(withJSONObject:obj) {
                            packet["feedback"]=try? JSONDecoder().decode(Feedback.self,from:b)
                        }
                        let ready=packet
                        DispatchQueue.main.async {self?.receive(ready)}
                    }
                }
                pending.append(part[offset...])
            }
            DispatchQueue.main.async {self?.lost()}
        }
        timer=Timer.scheduledTimer(withTimeInterval:0.4,repeats:true){[weak self] _ in
            Task { @MainActor in self?.watch() }
        }
    }
    func watch(){
        if connected && Date().timeIntervalSince(lastBeat)>1.5 {
            if fresh {fresh=false}
            if !feedbackLost {feedbackLost=true}
        }
        camerasView.expire()
    }
    func lost(){
        guard !ending else{return}
        online=false;lostBackend=true;fresh=false;busy=false;jawPending=false;camerasView.clear()
        phase=Phase(code:"attention",label:"后台连接已断开",detail:connected ? "未确认实际停车，请现场核查。":"关闭后可重新打开工作台。")
        onState?()
    }
    func receive(_ v:[String:Any]) {
        if v["frames"] != nil {camerasView.update(v);return}
        defer { onState?() }
        if let obj=v["cameraStatus"],let value=CameraCalibrationReport.decode(obj) {
            cameraReport=value
            if value.isRunning {
                if let activeTour=value.activeTour {cameraMethod=activeTour ? .tour:.board}
                if let mode=value.mode.flatMap(CalibrationCamera.init(rawValue:)),cameraMethod.cameras.contains(mode) {
                    cameraSelection=mode
                }
            }
        }
        if let obj=v["lineHistory"],var history=LineState.decode(obj),history.state=="completed",history.hasQualification,
           history.source=="encoder" || history.source=="external" {
            history.retained=true
            lastHardwareResult=history
        }
        if let obj=v["lineStatus"],let packet=LineState.decode(obj) {
            let simulation=packet.source.map{$0=="simulation"} ?? !connected
            let previous=simulation ? lineOffline:lineHardware
            let key=LineState.storageKey(simulation:simulation,backend:packet.backend ?? previous.backend)
            let changed=previous.state==nil || (packet.backend != nil && previous.backend != packet.backend)
            let prior=changed ? LineState.load(store,key) ?? LineState():previous
            if changed,let saved=LineState.load(store,key+".local"),saved.hasLocalMeasurement {
                localHistory[key]=saved
            }
            let next=packet.updating(prior,simulation:simulation)
            if simulation {lineOffline=next} else {lineHardware=next}
            if simulation && packet.state=="running" {didRunLineSimulation=true}
            if !simulation && packet.state=="running" {didRunLineSimulation=false}
            if packet.terminal {
                if !simulation && next.state=="completed" && next.hasQualification {
                    var history=next
                    history.retained=true
                    if history.ended==nil && lastHardwareResult?.stamp==next.stamp {
                        history.ended=lastHardwareResult?.ended
                    }
                    lastHardwareResult=history
                }
                if !next.noMotion {next.persist(store,key)}
                if next.hasLocalMeasurement && next.state=="completed" {
                    localHistory[key]=next
                    next.persist(store,key+".local")
                }
            }
        }
        if let result=v["microCalibration"] as? [String:Any] {
            calibrationOK=result["applied"] as? Bool ?? false
            calibrationText=result["message"] as? String ?? ""
            calibrationReport=result["report"] as? String ?? ""
            calibrationComparison=result["comparisonText"] as? String ?? ""
        }
        if let status=v["recordingStatus"] as? String {
            recordingStatus=status
            recordingMessage=v["recordingMessage"] as? String ?? ""
        }
        if v["online"] as? Bool==true {online=true;sendPreview()}
        if v["panel"] != nil {
            panel.update(v)
            repairRequired=v["panelRepairRequired"] as? Bool==true
            repairMessage=v["panelError"] as? String ?? ""
            draft=panel.strings()
            panelMessage=v["panelSaved"] as? Bool==true ? "已应用，温度和调速上限在重新连接后生效。" : ""
        }
        if let speed=v["jawSpeed"] as? Double {jawSpeed=speed;jawSpeedError="";jawPending=false}
        if let message=v["jawSpeedError"] as? String {jawSpeedError=message;jawPending=false}
        if let confirmed=v["stopConfirmed"] as? Bool {
            stopReceipt=confirmed && v["controlReleased"] as? Bool==true
            stopUnconfirmed=stopReceipt != true
        }
        if v["reconnectConfirmed"] as? Bool==true {stopUnconfirmed=false}
        if let raw=v["activeController"] as? String {activeController=WorkbenchController(rawValue:raw)}
        if v["done"] as? Bool==true {
            revision=max(revision,v["revision"] as? Int ?? 0)
            if let value=v["nextAction"] as? String {nextAction=value}
            if let value=v["blocked"] as? Bool {blocked=value}
            if let value=v["holdReview"] as? String {holdReview=value}
            if let value=v["ai"] as? Bool {ai=value}
            if let value=v["pendingAI"] as? Bool {pendingAI=value}
            if !["microCalibrate","settings"].contains(action) {fresh=false;recoverable=false}
            if let o=v["owner"] as? String {owner=o}
            if v["completedAction"] as? String=="stowDisconnect" && v["sessionActive"] as? Bool==true {cancelFinish?()}
            if v["completedAction"] as? String=="disconnect" || (v["completedAction"] as? String=="stowDisconnect" && v["sessionActive"] as? Bool==false) {
                completedDisconnect=true
                if stopReceipt != true {stopUnconfirmed=true}
            }
            if v["sessionActive"] as? Bool==true {connected=true}
            busy=false;action=""
        }
        if let name=v["label"] as? String {
            phase=Phase(code:v["code"] as? String ?? "",label:name,detail:v["detail"] as? String ?? "",progress:v["progress"] as? Double ?? 0)
            if action=="settings" && phase.code=="attention" {panelMessage=phase.detail}
        }
        if v["heartbeat"] != nil { heartbeat(v) }
    }

    private static func decodeFeedback(_ value:Any?)->Feedback? {
        if let f=value as? Feedback {return f}
        guard let obj=value as? [String:Any],let data=try? JSONSerialization.data(withJSONObject:obj) else{return nil}
        return try? JSONDecoder().decode(Feedback.self,from:data)
    }
    private func heartbeat(_ v:[String:Any]) {
        if let sequence=v["revision"] as? Int {
            guard sequence>=revision else{return}
            revision=sequence
        }
        holdReview=v["holdReview"] as? String ?? ""
        nextAction=v["nextAction"] as? String ?? ""
        tipFeedback=v["tipFeedback"] as? String ?? ""
        axisNote=v["axisNote"] as? String ?? ""
        lastBeat=Date()
        owner=v["owner"] as? String ?? ""
        cameras=v["cameras"] as? Bool ?? false
        if let ready=v["cameraGeometryReady"] as? Bool {cameraGeometryReady=ready}
        if let check=v["field"] as? [String:Any] {
            hasFieldReport=true
            nativeAvailable=check["native"] as? Bool == true
            portDetected=check["present"] as? Bool == true
            portPath=check["port"] as? String ?? ""
            camerasFresh=check["freshPair"] as? Bool == true
            fieldReason=check["reason"] as? String ?? "设备状态不完整"
            cameraReason=check["cameraReason"] as? String ?? "等待双摄"
            effectiveSpeed=check["feedLimit"] as? Double
            effectiveCap=check["insertLimit"] as? Double
        } else if !verifying {
            hasFieldReport=false;camerasFresh=false;fieldReason="等待实机状态"
        }
        foldedStart=v["foldedStart"] as? Bool==true
        pendingAI=v["pendingAI"] as? Bool ?? false
        ai=v["ai"] as? Bool ?? false
        sim=v["sim"] as? Bool ?? false
        recoverable=v["recoverable"] as? Bool ?? false
        retryStartup=v["retryStartup"] as? Bool ?? false
        blocked=v["blocked"] as? Bool ?? false
        tcp=v["tcp"] as? [Double] ?? []
        if v["sessionActive"] as? Bool==true {connected=true}
        if let f=Self.decodeFeedback(v["feedback"]),f.connected {
            feedback=f;connected=true;fresh=f.feedbackFresh==true;feedbackLost = !fresh
            if !f.fault.isEmpty {phase=Phase(code:"attention",label:"驱动状态",detail:f.fault)}
        } else {
            // A stale packet or failed decoding never releases the session.
            if connected {feedbackLost = !(completedDisconnect && stopReceipt==true)}
            fresh=false
            if v["sessionActive"] as? Bool==false && !busy && !cameras {
                connected=false;feedback=nil
                activeController=nil
                detachedBeat=completedDisconnect
            }
        }
    }

    func command(_ action:String,_ extra:[String:Any]=[:]) -> [String:Any] {
        var d=extra;d["rgbOnly"]=true;d["action"]=action;d["feed"]=preferences.feed
        if LineState.actions.contains(action) {d["simulation"] = !connected}
        if ["usbGrasp","usbInsert","usbRemove"].contains(action){
            d["usbForcePercent"]=100;d["usbOptions"]=preferences.task
        }
        if action=="connect" {
            d["hd"]=preferences.hd || ProcessInfo.processInfo.environment["R1_SCENE_COLOR"]=="detail"
            d["controller"]=WorkbenchController.selected(in:base).rawValue
        }
        return d
    }
    @discardableResult func send(_ key:String,_ extra:[String:Any]=[:])->Bool {
        guard !verifying,online else{return false}
        if ["usbGrasp","usbInsert","usbRemove"].contains(key) && (!canRun(key) || extra["fieldConfirmed"] as? Bool != true) {return false}
        let sideChannel=["stop","lineStop","cameraStop","recordStart","recordStop","jawSpeed","previewOptions","shadowPreview"].contains(key)
        guard !busy || sideChannel else{return false}
        guard !finishing || ["stop","lineStop","cameraStop","endGuide","disconnect","stowDisconnect","recordStop"].contains(key) else{return false}
        guard let pipe,proc?.isRunning==true else{lost();return false}
        do {
            var bytes=try JSONSerialization.data(withJSONObject:command(key,extra))
            bytes.append(10)
            writer.async { [weak self,bytes] in
                do { try pipe.write(contentsOf:bytes) }
                catch { DispatchQueue.main.async {self?.lost()} }
            }
            if key=="connect" || key=="disconnect" || key=="stowDisconnect" {
                completedDisconnect=false;stopReceipt=nil;detachedBeat=false
            }
            if key=="jawSpeed" {jawPending=true}
            if key=="recordStart" {recordingStatus="starting";recordingMessage=""}
            if key=="recordStop" {recordingStatus="saving"}
            if !sideChannel {busy=true;action=key}
            return true
        }catch{lost();return false}
    }
    func jog(_ index:Int,_ sign:Double){
        guard manual,(0..<6).contains(index) else{return}
        var v=[Double](repeating:0,count:6)
        v[index]=sign*(index<3 ? preferences.step:preferences.angle)
        send("move",["xyz":Array(v.prefix(3)),"angles":Array(v.suffix(3))])
    }
    func saveProtection(){
        let parsed=panel.parse(draft)
        guard canConfigure,parsed.1==nil else{panelMessage=parsed.1 ?? "";return}
        if send("settings",["values":parsed.0,"repair":repairRequired]) {panelMessage="正在应用…"}
    }
    func sendPreview(){send("previewOptions",["preview":preferences.preview])}
    func toggleRecorder(){if canRecord {send(recordingStatus=="recording" ? "recordStop":"recordStart")}}
    func showLogs(){
        let u=FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/R1-7A")
        try? FileManager.default.createDirectory(at:u,withIntermediateDirectories:true)
        NSWorkspace.shared.open(u)
    }
    var stopCommand:String {
        if cameraCollecting {return "cameraStop"}
        if lineBusy {return "lineStop"}
        return guiding && !busy && !pendingAI ? "endGuide":"stop"
    }
    func stop(){if canStop {send(stopCommand)}}
    func shutdown(){
        ending=true;timer?.invalidate();timer=nil;try? pipe?.close()
    }
}
