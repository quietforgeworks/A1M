import AppKit

/// One policy for closing the main window, ⌘Q, and explicit disconnect.
/// Tab changes and closing Settings never enter this state machine.
enum FinishIntent {case disconnect, quit}
enum FinishStep: Equatable {
    case wait(String), pause, save, support, disconnected, quit, abnormal, saveError, stopError, holdError
}
struct FinishFacts {
    var lost=false,connected=false,busy=false,cancellable=false,guide=false,ai=false,jawPending=false
    var recording="idle",stopUnconfirmed=false
    var disconnectDone=false,detachedBeat=false
    var holdReview=false
    var receipt:Bool?
}
struct FinishPlan {
    let intent: FinishIntent
    var requestedPause=false
    var requestedSave=false
    var requestedDisconnect=false
    var acknowledgedSaveError=false
    func step(_ f:FinishFacts) -> FinishStep {
        if f.lost && (f.connected || f.busy || f.ai || f.guide || ["starting","saving","recording"].contains(f.recording)) {return .abnormal}
        if requestedDisconnect {
            if f.busy || !f.disconnectDone {return .wait("正在缓停，等待驱动回执…")}
            if f.receipt != true || f.stopUnconfirmed {return .stopError}
            if f.connected || !f.detachedBeat {return .wait("正在释放双摄和控制会话…")}
            return intent == .quit ? .quit:.disconnected
        }
        if f.stopUnconfirmed && !f.connected {return .stopError}
        if requestedPause && !f.busy && (f.holdReview || f.guide || f.ai) {return .holdError}
        if f.busy || f.guide || f.ai {
            if !requestedPause && f.cancellable {return .pause}
            return .wait(requestedPause ? "正在等待当前操作结束…":"正在等待后台回执…")
        }
        if f.jawPending {return .wait("正在确认夹爪设置…")}
        if f.recording=="starting" {return .wait("正在等待录像启动…")}
        if f.recording=="recording" {return requestedSave ? .wait("正在结束录像…") : .save}
        if f.recording=="saving" {return .wait("正在保存并校验示教录像…")}
        if f.recording=="error" && !acknowledgedSaveError {return .saveError}
        if f.connected {return .support}
        return intent == .quit ? .quit:.disconnected
    }
}

extension Station {
    var finishFacts:FinishFacts {
        FinishFacts(lost:lostBackend,connected:connected,busy:busy,cancellable:canStop,guide:guiding,
                    ai:ai || pendingAI,jawPending:jawPending,recording:recordingStatus,stopUnconfirmed:stopUnconfirmed,
                    disconnectDone:completedDisconnect,detachedBeat:detachedBeat,holdReview:!holdReview.isEmpty,receipt:stopReceipt)
    }
}

/// Async sheets keep preview, stop hotkey and telemetry live. A cancellation
/// abandons only the exit request, never tries to undo a physical stop.
@MainActor final class ExitFlow {
    let station: Station
    weak var window:NSWindow?
    private var plan:FinishPlan?
    private var sheetOpen=false
    private var queued=false
    private(set) var approved=false
    init(_ s:Station) {
        station=s
        s.onState={ [weak self] in self?.schedule() }
        s.requestDisconnect={ [weak self] in self?.request(.disconnect) }
        s.cancelFinish={ [weak self] in self?.cancel() }
    }
    var readyToQuit:Bool {
        approved || (plan==nil && !sheetOpen && window?.attachedSheet==nil && FinishPlan(intent:.quit).step(station.finishFacts) == .quit)
    }
    func request(_ intent:FinishIntent){
        guard let window,window.attachedSheet==nil,!sheetOpen else{return}
        window.makeKeyAndOrderFront(nil)
        guard plan==nil else{schedule();return}
        plan=FinishPlan(intent:intent)
        station.finishNote=intent == .quit ? "准备退出…" : "准备断开…"
        schedule()
    }
    func cancel(){
        guard !sheetOpen else{return}
        if station.action=="stowDisconnect" && station.busy {station.stop()}
        plan=nil;station.finishNote=""
    }
    private func schedule(){
        guard !queued,!sheetOpen,plan != nil else{return}
        queued=true
        DispatchQueue.main.async { [weak self] in self?.queued=false; self?.advance() }
    }
    private func ask(_ title:String,_ body:String,_ accept:String?,_ callback:@escaping ()->Void) {
        guard let window else {cancel();return}
        let a=NSAlert();a.messageText=title;a.informativeText=body
        a.addButton(withTitle:accept==nil ? "知道了" : "取消")
        if let accept {
            a.buttons[0].keyEquivalent="\u{1b}"
            a.addButton(withTitle:accept).keyEquivalent=""
        }
        sheetOpen=true
        a.beginSheetModal(for:window){[weak self] response in
            guard let self else{return}
            self.sheetOpen=false
            guard accept != nil,response == .alertSecondButtonReturn else{self.cancel();return}
            callback()
            self.schedule()
        }
    }
    private func quit(){
        approved=true
        NSApp.terminate(nil)
    }
    private func advance(){
        guard let plan,!sheetOpen else{return}
        let s=station, goal=plan.intent == .quit ? "退出":"断开"
        switch plan.step(s.finishFacts) {
        case let .wait(note):s.finishNote=s.action=="stowDisconnect" ? (s.phase.code=="stow" ? s.phase.label+" · "+s.phase.detail : "正在核对收纳条件…"):note
        case .pause:
            let action=s.guiding ? "结束拖动并保持" : s.ai || s.pendingAI ? "撤销接管" : "暂停当前操作"
            ask(action+"后继续"+goal+"？","等待操作结束后再确认卸力。不会自动松爪。",action) {
                guard plan.step(s.finishFacts) == .pause else{return}
                self.plan?.requestedPause=true;s.stop()
            }
        case .save:
            ask("结束并保存双摄示教？","打包和校验完成后继续"+goal+"。","结束并保存") {
                guard s.recordingStatus=="recording" else{return}
                if s.send("recordStop"){self.plan?.requestedSave=true}
            }
        case .saveError:
            ask("示教未能保存",s.recordingMessage,"仍要继续"+goal){self.plan?.acknowledgedSaveError=true}
        case .support:
            if plan.intent == .disconnect && s.connected && s.owner=="manual" && s.fresh && !s.blocked && s.feedback?.mode=="cartesian" && !s.stopUnconfirmed && s.holdReview.isEmpty {
                guard let window else{cancel();return}
                let prompt=NSAlert()
                prompt.messageText="收纳并断开？"
                prompt.informativeText="请确认已离孔、线缆有余量、路径和收纳支撑处已清空。途中保持夹持，断开后夹爪会卸力，物件可能掉落。"
                prompt.addButton(withTitle:"收纳并断开")
                prompt.addButton(withTitle:"取消").keyEquivalent="\u{1b}"
                prompt.addButton(withTitle:"已承托，原位断开")
                sheetOpen=true
                prompt.beginSheetModal(for:window){[weak self] answer in
                    guard let self else{return}
                    self.sheetOpen=false
                    guard plan.step(s.finishFacts) == .support else{self.cancel();return}
                    let stow=answer == .alertFirstButtonReturn
                    guard stow || answer == .alertThirdButtonReturn else{self.cancel();return}
                    if s.send(stow ? "stowDisconnect":"disconnect",["confirmed":true]) {
                        self.plan?.requestedDisconnect=true
                    } else {self.cancel()}
                    self.schedule()
                }
                return
            }
            ask("已承托机械臂且夹爪为空？","断开会缓慢卸力。请先确认机械臂有支撑、夹爪为空且周围安全。仍夹着线头时请取消，先处理现场。","已承托且空爪，缓停断开") {
                guard plan.step(s.finishFacts) == .support else{return}
                if s.send("disconnect") {self.plan?.requestedDisconnect=true}
            }
        case .disconnected:cancel()
        case .quit:quit()
        case .abnormal:
            ask("后台失联，无法确认现场状态","请先现场核查机械臂、夹爪及录像状态。关闭界面不能保证设备停稳或文件已保存。",
                plan.intent == .quit ? "已核查，仅退出界面" : nil) {self.quit()}
        case .holdError:
            ask("尚未确认保持","退出请求已停止，请持续扶稳并检查设备，确认状态后再操作。",nil){}
        case .stopError:
            ask("未收到有效停稳回执","请立即核查现场。控制会话释放不代表机械臂已经停稳。",
                plan.intent == .quit && !s.connected ? "已核查，仅退出界面" : nil) {self.quit()}
        }
    }
}
