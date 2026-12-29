import SwiftUI
import AppKit

/// One short title is always visible, including in the minimum-size window.
/// Hover or click the title for the complete status and recovery guidance.
struct WorkbenchStatus {
    let title:String
    let brief:String
    let details:String
    let alert:Bool
    let offline:Bool
    let color:Color

    @MainActor init(_ s:Station) {
        let explanation=s.phase.label+" "+s.phase.detail
        let disconnected=s.lostBackend || s.feedbackLost ||
            (s.phase.code=="attention" && ["已断联","已失联","反馈丢失","失去反馈","设备断开","连接丢失","串口已关闭","连接已断开"].contains(where:explanation.contains))
        offline=disconnected
        alert=disconnected || s.blocked || s.stopUnconfirmed || s.repairRequired || !s.holdReview.isEmpty || s.phase.code=="attention" || s.phase.code=="terminalReview"
        color=disconnected ? .red : alert ? .orange : s.guiding || s.busy ? .accentColor : s.connected && s.fresh ? .green:.secondary
        var note=""
        if disconnected {
            title="已断联，请注意"
            note="设备状态未确认，请先核查现场和机械臂支撑。"
        } else if s.stopUnconfirmed {
            title="停稳待核查"
        } else if s.repairRequired {
            title="设置待核查"
            note=s.repairMessage
        } else if !s.holdReview.isEmpty {
            title="保持待核查"
            note="请继续扶稳机械臂，核查反馈后再恢复。"
        } else if s.finishing {
            title=s.action=="disconnect" ? "正在断开":"准备退出"
            note=s.finishNote
        } else if s.retryStartup {
            title=s.busy ? "重新回限中":"可重新回限"
            note="保持通电，点击重新回限"
        } else if s.phase.code=="terminalReview" {
            title="请接管";note="末端保持夹持，请核对插深"
        } else if s.recoverable {
            title="待恢复"
        } else if s.phase.code=="attention" && ["关节反馈超时","启动连接失败"].contains(s.phase.label) {
            title=s.phase.label
        } else if s.blocked || s.phase.code=="attention" {
            title=explanation.contains("J6") ? "J6 需回限" : explanation.contains("负载") || explanation.contains("高阻力") ? "负载保护" : "请核查"
        } else if s.action=="connect" {
            title="连接中"
        } else if s.cameraCollecting {
            title=s.cameraMethod == .tour ? "巡拍中":"采集中"
        } else if s.action=="cameraRestore" {
            title="恢复参数"
        } else if s.lineBusy {
            title=s.connected ? (s.action=="lineVerify" ? "验收中":"标定中"):"仿真中"
        } else if s.inspecting {
            title="离线验证"
            note="硬件接入已禁用。按 ⇧⌘D 查看日志与性能对照。"
        } else if !s.connected {
            title=s.hasFieldReport && !s.portDetected ? "未检测到串口" : "未连接"
            note=s.fieldReason
        } else if s.action=="endGuide" {
            title="确认保持"
        } else if s.guiding {
            title="拖动中"
            note="请持续扶稳，结束拖动并确认保持后再松手。"
        } else if s.ai || s.pendingAI {
            title="AI 接管"
        } else if s.busy {
            title=Self.shortAction(s.action,s.phase.label)
        } else if !s.calibrationOK {
            title="参数待核查"
            note=s.calibrationText
        } else if s.awaitsManual {
            title="待命"
            note="请先点击转回手动。"
        } else if s.recordingStatus=="recording" {
            title="录像中"
        } else if s.jawSpeed==0 {
            title="夹爪暂停"
            note="请在夹爪设置中调高速度。"
        } else if s.nextAction=="usbInsert" {
            title="高位等待"
            note="线头仍在夹爪中。请按重新插入继续。"
        } else if s.phase.code=="paused" {
            title="已暂停"
        } else if s.owner.isEmpty {
            title="已连接"
        } else {
            title="已就绪"
        }
        brief=disconnected ? "已断联":title
        let receipts=[
            "TCP_REACHED_BY_FEEDBACK":"末端已到位",
            "OPENING_REACHED_BY_FEEDBACK":"夹爪已达到目标开度",
            "OPENING_REACHED":"夹爪已达到目标开度",
            "CONTACT_REPORTED":"已检测到夹爪接触",
            "GRIPPER_PAUSED":"夹爪速度为零"]
        let text=receipts[s.phase.detail] ?? s.phase.detail
        let values=[note,s.phase.label,text,s.tipFeedback,s.axisNote,s.connected ? s.powerText:"",
                    s.hasFieldReport ? s.fieldReason:""]
        var seen=Set<String>()
        details=values.filter{!$0.isEmpty && seen.insert($0).inserted}.joined(separator:"\n")
    }

    static func shortAction(_ key:String,_ phase:String)->String {
        switch key {
        case "enable":
            if phase.contains("回限"){return "回限中"}
            if phase.contains("展开"){return "展开中"}
            if phase.contains("初始位"){return "回初始位"}
            return "使能中"
        case "initialPose":return "回初始位"
        case "home":return "回使能位"
        case "connect":return "连接中"
        case "disconnect":return "断开中"
        case "resume","manual","hold":return "确认保持"
        case "settings":return "应用设置"
        case "microCalibrate":return "核对参数"
        case "move":return "移动中"
        case "grip":return "调整夹爪"
        case "beginGuide":return "准备拖动"
        default:break
        }
        if !phase.isEmpty && phase.count<=6 && phase.unicodeScalars.allSatisfy({(0x3400...0x9fff).contains($0.value)}) {
            return phase
        }
        let terms=[("重定位","重定位"),("重新","重新定位"),("外壳","外壳跟踪"),
                   ("长边","修正长边"),("短边","修正短边"),("对中","对中调整"),("对准","对准中"),
                   ("啮合","复核啮合"),("松爪","松爪中"),("抬起","抬起中"),("夹紧","夹紧中"),
                   ("插入","插入中"),("拔出","拔出中"),("观察","观察中"),("复测","复测中"),("等待","等待中")]
        return terms.first(where:{phase.contains($0.0)})?.1 ?? "运行中"
    }
}

@MainActor private final class StatusPopoverState:ObservableObject {
    @Published var visible=false
}

struct Activity:View {
    @Bindable var s:Station
    let compact:Bool
    @StateObject private var bubble=StatusPopoverState()
    var body:some View {
        let status=WorkbenchStatus(s)
        Button {bubble.visible.toggle()} label:{
            HStack(spacing:compact ? 6:9) {
                if status.alert {
                    Image(systemName:"exclamationmark.triangle.fill").foregroundStyle(status.color)
                } else if s.busy || s.finishing {
                    ProgressView().controlSize(.small)
                } else {Circle().fill(status.color).frame(width:8,height:8)}
                ViewThatFits(in:.horizontal) {
                    Text(status.title).fixedSize()
                    Text(status.brief).fixedSize()
                }.font(.system(size:compact ? 13:14,weight:.semibold))
            }.contentShape(Rectangle())
        }.buttonStyle(.plain)
         .help(status.details)
         .accessibilityLabel(status.title)
         .accessibilityHint("点击查看详情。"+status.details)
         .popover(isPresented:$bubble.visible,arrowEdge:.bottom) {
             VStack(alignment:.leading,spacing:12) {
                 HStack {
                     StatusLight(text:status.title,color:status.color)
                     Spacer()
                     Button {bubble.visible=false} label:{Image(systemName:"xmark.circle.fill")}
                         .buttonStyle(.plain).accessibilityLabel("关闭状态详情")
                 }
                 if status.alert {
                     Divider()
                     Text("当前记录").font(.headline)
                 }
                 ScrollView {
                     Text(status.details).textSelection(.enabled).fixedSize(horizontal:false,vertical:true)
                         .frame(maxWidth:.infinity,alignment:.leading)
                 }.frame(maxHeight:210).fixedSize(horizontal:false,vertical:true)
                 if status.alert || s.inspecting {
                     Divider()
                     HStack {
                         Button("复制详情",systemImage:"doc.on.doc") {
                             NSPasteboard.general.clearContents()
                             NSPasteboard.general.setString(status.details,forType:.string)
                         }
                         Spacer()
                         Button("离线诊断",systemImage:"chart.xyaxis.line"){
                             NSWorkspace.shared.open(s.base.appendingPathComponent("离线诊断.html"))
                         }
                     }
                 }
                 if s.busy && s.phase.progress>0 && s.phase.progress<=1 {ProgressView(value:s.phase.progress)}
             }.padding(16).frame(width:330)
         }
         .frame(maxWidth:.infinity,alignment:.leading)
    }
}

private struct RecordingNotice:View {
    @Bindable var s:Station
    var body:some View {
        HStack(spacing:10) {
            if s.recordingStatus=="saving" {
                StatusLight(text:"正在校验示教…",color:.orange)
            } else if s.recordingStatus=="done" {
                Label("示教已保存",systemImage:"checkmark.circle.fill").foregroundStyle(.green)
                Button("在访达中显示") {
                    NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath:s.recordingMessage)])
                }.buttonStyle(.link).help(s.recordingMessage)
            } else {
                Label("示教未保存",systemImage:"exclamationmark.triangle").foregroundStyle(.orange)
                Text(s.recordingMessage).lineLimit(1).truncationMode(.middle).help(s.recordingMessage)
            }
            Spacer(minLength:0)
        }.font(.body)
    }
}

struct Desktop:View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    private var fade:Animation? {reduceMotion ? nil : .easeInOut(duration:0.22)}
    @Bindable var s:Station
    var body:some View {
        GeometryReader {proxy in
            let grid=WorkspaceGrid(size:proxy.size,focused:s.layout != .split,
                                   hasNotice:s.recordingStatus=="saving" || (!s.activeRecording && !s.recordingMessage.isEmpty))
            VStack(alignment:.leading,spacing:grid.spacing) {
                OperationBarLayout(narrow:grid.narrowBar,spacing:grid.barSpacing) {
                    HStack(spacing:grid.barSpacing) {
                        Group {
                            if #available(macOS 26,*) {
                                ControlModePicker(s:s).padding(3)
                                    .glassEffect(.regular.interactive(),in:.capsule)
                            } else { ControlModePicker(s:s) }
                        }
                            .frame(width:grid.narrowBar ? 208:242)
                            .help("⌘1 自动拔插，⌘2 手动控制，⌘3 标定。切换面板不启动动作。")
                        Divider().frame(height:24)
                        Activity(s:s,compact:grid.narrowBar)
                    }
                    if s.page == .calibration && s.calibrationTab == .camera && s.cameraMethod == .board {
                        Label("只采集图像，无需使能机械臂",systemImage:"camera")
                            .foregroundStyle(.secondary).fixedSize()
                    } else {
                        OperationStrip(s:s,compact:grid.narrowBar)
                    }
                    HStack(spacing:grid.barSpacing) {
                        SessionAction(s:s)
                        Divider().frame(height:24)
                        ControlStrip(s:s,compact:grid.narrowBar)
                    }.fixedSize(horizontal:true,vertical:false)
                }.frame(width:grid.contentWidth,height:grid.top)
                let arrangement = grid.focused ? AnyLayout(HStackLayout(spacing:grid.spacing)) :
                                                AnyLayout(VStackLayout(spacing:grid.spacing))
                let camera=s.layout
                ZStack {
                    if s.page == .calibration {
                        if s.calibrationTab == .camera {
                            CameraCalibrationWorkspace(s:s,grid:grid)
                        } else {
                            LineWorkspace(s:s,grid:grid)
                        }
                    } else {
                    arrangement {
                    CameraDeck(feed:s.camerasView,layout:Binding(get:{camera},set:{s.layout=$0}),connected:s.connected || s.cameras,
                               grid:grid,hd:s.preferences.hd || ProcessInfo.processInfo.environment["R1_SCENE_COLOR"]=="detail")
                    ZStack {
                        Inspector(page:s.page,s:s,grid:grid).id(s.page).transition(.opacity)
                    }.animation(fade,value:s.page)
                    }.id(camera).transition(.opacity)
                    }
                }.frame(width:grid.contentWidth,height:grid.stageHeight)
                 .animation(fade,value:camera)
                if grid.hasNotice {RecordingNotice(s:s).frame(height:24)}
            }
            .padding(.horizontal,grid.inset).padding(.bottom,grid.inset)
            .frame(width:proxy.size.width,height:proxy.size.height)
        }
        .frame(minWidth:995,minHeight:630)
        .background(Color(nsColor:.textBackgroundColor))
         .alert("上次停稳未确认",isPresented:$s.confirmReconnect){
             Button("取消",role:.cancel){}
             Button("已核查，重新连接"){if !s.connected && s.canConfigure && !s.repairRequired {s.send("connect",["reviewed":true])}}
         } message:{Text("请先在现场确认机械臂已停稳且有可靠承托。重新连接后仍需单独使能。")}
         .alert("进入零重力拖动？",isPresented:$s.confirmGuide){
             Button("取消",role:.cancel){}
             Button("已扶稳，开始拖动"){if s.canGuide{s.send("beginGuide",["confirmed":true])}}
         } message:{Text("拖动会解除位置保持，保留重力补偿和阻尼。请持续扶稳，结束后等保持回执再松手。")}
         .alert("回到半折叠初始位？",isPresented:$s.confirmInitialPose){
             Button("取消",role:.cancel){}
             Button("已核查，回初始位"){
                 if s.canGoInitial {s.send("initialPose",["confirmed":true])}
             }
         } message:{
             Text("保持当前夹持。请确认已离孔、线缆有余量，回位路径无遮挡。")
         }
         .alert("回到本次使能位置？",isPresented:$s.confirmRestoreEnable){
             Button("取消",role:.cancel){}
             Button("回使能位"){if s.manual {s.send("home")}}
         } message:{
             Text("将返回本次使能时记录的位置。请确认空爪、已离开插口且运动路径畅通。")
         }
         .alert("允许本机 AI 会话控制机械臂？",isPresented:$s.confirmAI){
             Button("取消",role:.cancel){}
             Button("交给 AI 控制"){if s.manual && s.cameras {s.send("ai",["takeover":true])}}
         } message:{Text("请核对双摄、夹持和现场急停。确认停稳后交给 AI。点击撤销接管会保持当前位置。")}
    }
}



/// Keep the four shared actions aligned with the primary toolbar. Reserve
/// the complete width of the live connection/stop group before fitting text.
private struct OperationBarLayout:Layout {
    let narrow:Bool
    let spacing:CGFloat
    func sizeThatFits(proposal:ProposedViewSize,subviews:Subviews,cache:inout ())->CGSize {
        CGSize(width:proposal.width ?? 965,height:proposal.height ?? 64)
    }
    func placeSubviews(in bounds:CGRect,proposal:ProposedViewSize,subviews:Subviews,cache:inout ()) {
        guard subviews.count==3 else{return}
        let center=subviews[1].sizeThatFits(.unspecified).width
        let right=subviews[2].sizeThatFits(.unspecified).width
        let rightX=bounds.maxX-right
        let minimum:CGFloat=narrow ? 329:390
        let midX=min(rightX-spacing-center,max(bounds.minX+minimum,bounds.midX-center/2))
        let leftWidth=max(0,midX-spacing-bounds.minX)
        subviews[0].place(at:.init(x:bounds.minX,y:bounds.midY),anchor:.leading,
                          proposal:.init(width:leftWidth,height:bounds.height))
        subviews[1].place(at:.init(x:midX,y:bounds.midY),anchor:.leading,proposal:.unspecified)
        subviews[2].place(at:.init(x:rightX,y:bounds.midY),anchor:.leading,proposal:.unspecified)
    }
}
