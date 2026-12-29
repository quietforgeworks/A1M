import SwiftUI
import AppKit

/// All pages use the same strip. Opening a confirmation never changes the owner.
struct OperationStrip:View {
    @Bindable var s:Station
    let compact:Bool

    private var actionHint:String {
        if !s.connected {return "请先连接机械臂。"}
        if s.owner.isEmpty {return "先使能并回初始位。"}
        if s.awaitsManual {return "请先点击转回手动。"}
        if s.guiding {return "先结束拖动并确认保持。"}
        return "保持当前夹持，确认已离孔且路径无遮挡。"
    }
    @State private var confirmStartup=false
    private var enableButton:some View {
        Button {s.confirmEnable=true} label:{
            Label(s.connected && s.feedback?.mode=="cartesian" ? "已使能":"使能",systemImage:"bolt").frame(minHeight:21)
        }
        .help(s.enableReason ?? "选择使能方式")
        .popover(isPresented:$s.confirmEnable,arrowEdge:.bottom) {
            VStack(alignment:.leading,spacing:12) {
                Text("选择使能方式").font(.headline)
                Text(s.enableReason ?? (s.foldedStart ? "回限停稳后连续展开。仅需小幅展开时才选中途停靠。" : "确认机械臂静止、净空充足、急停可用。"))
                    .foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
                VStack(spacing:8) {
                    if s.activeController?.rawValue=="native" {
                        Button("原生控制 · 当前位置使能"){enable(["stationaryOnly":true])}
                    } else {
                        Button("仅回限和小幅展开（停在中途）"){enable(["recoverOnly":true,"workingClearance":true])}
                    }
                    Button("空爪一键展开到初始位"){enable(["initialPose":true])}
                }.buttonStyle(.bordered).controlSize(.large).disabled(!s.canEnable)
                Text("回限和展开时关节会移动。夹有线头请勿回限或回初始位。")
                    .font(.callout).fixedSize(horizontal:false,vertical:true)
            }.padding(18).frame(width:290)
        }
    }
    private func enable(_ choice:[String:Any]) {
        guard s.canEnable else{return}
        s.confirmEnable=false
        s.send("enable",choice.merging(["confirmed":true]) { old,_ in old })
    }
    var body:some View {
        HStack(spacing:compact ? 6:8) {
            if s.retryStartup {
                Button("重新回限并回初始位") {s.send("retryStartup",["confirmed":true,"initialPose":true])}
                    .buttonStyle(.borderedProminent)
                    .disabled(!s.online || !s.connected || !s.fresh || s.busy || s.finishing || s.stopUnconfirmed)
                    .help("保持通电，从当前实测位置重新向内回限")
            } else if s.canEnable {
                Button("空爪展开到初始位…"){confirmStartup=true}
                    .alert("确认空爪启动",isPresented:$confirmStartup) {
                        Button("取消",role:.cancel){}
                        Button("使能并移动到初始位"){enable(["initialPose":true])}
                    } message:{Text("将使能并实际移动机械臂。请先确认夹爪空载、工作区净空、急停可用。")}
                    .buttonStyle(.borderedProminent)
                    .help("空爪启动，自动向内回限并移动到半折叠初始位")
                enableButton.buttonStyle(.bordered)
            } else {enableButton.buttonStyle(.bordered)}
            Button {if s.canGoInitial {s.confirmInitialPose=true}} label:{
                Label("回初始位",systemImage:"house").frame(minHeight:21)
            }.disabled(!s.canGoInitial)
             .help(actionHint)
            Button {if s.canRecord {s.toggleRecorder()}} label:{
                Label {
                    Text(s.recordButtonText)
                } icon:{
                    Image(systemName:s.recordingStatus=="recording" ? "stop.circle.fill":"record.circle")
                        .foregroundStyle(s.activeRecording ? Color.red:s.canRecord ? Color.primary:Color.secondary)
                }.frame(minHeight:21)
            }.disabled(!s.canRecord)
             .help("录制双摄示教，结束后自动打包并校验（⇧⌘R）。")
            Button {if s.canGuide {s.confirmGuide=true}} label:{
                Label(s.guiding ? "拖动中":"手动拖动",systemImage:"hand.draw").frame(minHeight:21)
            }.disabled(!s.canGuide)
             .help(s.awaitsManual ? "请先点击转回手动。":"扶稳机械臂后进入零重力拖动。右侧可结束并保持（Esc）。")
        }.controlSize(compact ? .regular:.large)
         .fixedSize(horizontal:true,vertical:false)
    }
}

struct SessionAction:View {
    @Bindable var s:Station
    var body:some View {
        Group {
            if s.finishing {
                Button("取消"){s.cancelFinish?()}.help("取消退出或断开请求")
            } else if s.repairRequired {
                Button("核查设置…"){s.showSettings?(.protection)}
            } else if s.recoverable {
                Button("恢复手动"){if s.canRecover {s.send("resume")}}
                    .help("确认现场后恢复手动，保留当前位置。").disabled(!s.canRecover)
            } else if s.awaitsManual && !s.blocked {
                Button("转回手动"){if s.canManual {s.send("manual")}}
                    .disabled(!s.canManual).help("确认停稳后转回手动，保持当前位置。")
            }
        }.controlSize(.regular).fixedSize(horizontal:true,vertical:false)
    }
}

/// Connection and pause stay pinned to the right, including during guide,
/// startup, initial-pose and camera layout changes.
struct ControlStrip:View {
    @Bindable var s:Station
    let compact:Bool
    @Environment(\.controlActiveState) private var windowState
    @Environment(\.accessibilityReduceTransparency) private var solid
    @Environment(\.colorSchemeContrast) private var contrast
    private var glass:Bool { !solid && windowState == .key && contrast != .increased }
    var body:some View {
        GlassGroup {
            HStack(spacing:compact ? 6:9) {
                let connect=Button {
                    if s.connected {s.requestDisconnect?()}
                    else if s.stopUnconfirmed {s.confirmReconnect=true}
                    else if s.canConfigure && !s.repairRequired {s.send("connect")}
                } label:{
                    Label(s.action=="connect" ? "连接中…" : s.connected ? "断开":compact ? "连接":"连接机械臂",
                          systemImage:"cable.connector")
                        .frame(minHeight:22).fixedSize(horizontal:true,vertical:false)
                }.disabled(!s.online || s.busy || s.finishing || s.jawPending || (!s.connected && s.repairRequired))
                if !s.connected {connect.primaryStyle(.accentColor,glass:glass)}
                else if #available(macOS 26,*),glass {connect.buttonStyle(.glass)}
                else {connect.buttonStyle(.bordered)}
                let pause=Button {s.stop()} label:{
                    Label(s.cameraCollecting || s.lineBusy ? "停止":s.guiding ? "结束并保持" : s.ai || s.pendingAI ? "撤销接管":"暂停",
                          systemImage:s.cameraCollecting || s.lineBusy ? "stop.fill":"pause.fill").fontWeight(.semibold)
                        .frame(minWidth:compact ? 48:61,minHeight:22)
                        .fixedSize(horizontal:true,vertical:false)
                }.disabled(!s.canStop).help(s.cameraCollecting ? "停止相机标定（Esc）":s.lineBusy ? "停止本次标定或验收（Esc）":"暂停当前操作并等待反馈（Esc）")
                if s.canStop {pause.primaryStyle(.red,glass:glass)}
                else {pause.buttonStyle(.bordered)}
            }
        }.controlSize(compact ? .regular:.large).fixedSize(horizontal:true,vertical:false)
    }
}

private enum Job:String,CaseIterable {
    case insert="usbInsert",remove="usbRemove",grasp="usbGrasp"
    var icon:String {
        switch self {case .insert:return "arrow.down.to.line";case .remove:return "arrow.up.from.line";case .grasp:return "arrow.left.and.right"}
    }
    var title:String {
        switch self {case .insert:return "插入并松爪抬起";case .remove:return "拔出至高位";case .grasp:return "仅夹紧线头"}
    }
    var help:String {
        switch self {
        case .insert:return "夹紧、找孔并沿轴一次推进。确认就位后松爪抬起。"
        case .remove:return "插头在充电器中时，夹紧后拔出并在高位等待。"
        case .grasp:return "定位已插线头，机械臂可能移动到夹取位置，夹紧后停止。"
        }
    }
}

private struct TaskPanel:View {
    @Bindable var s:Station
    @State private var requested:Job?
    let grid:WorkspaceGrid
    var body:some View {
        VStack(alignment:.leading,spacing:grid.condensed ? 3:6) {
            HStack {
                Button {s.showFieldCheck=true} label:{
                    Label("实机检查",systemImage:s.usbReason.isEmpty ? "checkmark.circle.fill":"list.bullet.clipboard")
                }.buttonStyle(.link).help(s.usbReason.isEmpty ? "查看本次连接与实机条件":s.usbReason)
                Spacer()
                Button {s.showSettings?(.alignment)} label:{
                    HStack(spacing:5) {
                        Text("容差 "+number(s.preferences.entryMM,2)+" mm").monospacedDigit()
                        Image(systemName:"slider.horizontal.3")
                    }
                }.buttonStyle(.link).help("调整试插容差")
            }.frame(height:24)
            ForEach(Job.allCases,id:\.self) {job in
                Spacer(minLength:0)
                action(job)
            }
        }.consolePanel(grid)
            .popover(isPresented:$s.showFieldCheck){FieldCheck(s:s)}
            .alert("确认开始实机任务",isPresented:Binding(
                get:{requested != nil},set:{if !$0 {requested=nil}}),presenting:requested) { choice in
                Button("取消",role:.cancel){}
                Button("启动"+choice.title){
                    guard s.canRun(choice.rawValue) else {s.showFieldCheck=true;return}
                    s.send(choice.rawValue,["fieldConfirmed":true,"confirmGrip":choice == .insert])
                }
            } message:{choice in
                Text(choice.help+"\n"+s.commandSummary+"\n请确认基础运动、双摄定位和夹持状态已核对，工作区净空且急停可用。参数核对不代表运动精度已达标。")
            }
    }

    private func action(_ job:Job)->some View {
        let next=s.nextAction==job.rawValue || (s.nextAction.isEmpty && job == .insert)
        let active=s.busy && s.action==job.rawValue
        let title=job == .insert ? (s.nextAction==job.rawValue ? "重新插入并松爪抬起":"夹紧并插入"):job.title
        let enabled=s.canRun(job.rawValue)
        let button=Button {
            guard s.canRun(job.rawValue) else{return}
            requested=job
        } label:{
            HStack(spacing:10) {
                Image(systemName:job.icon).font(.body.weight(.semibold)).frame(width:21)
                Text(title).font(.body.weight(.medium)).lineLimit(1)
                Spacer()
                if active {ProgressView().controlSize(.small)}
            }.padding(.horizontal,5).frame(maxWidth:.infinity,minHeight:grid.condensed ? 18:grid.compact ? 21:25)
        }
        .disabled(!enabled)
        .accessibilityLabel(title)
        .help(enabled ? job.help : (s.usbReason.isEmpty ? "高位已夹持，下一步为重新插入":s.usbReason))
        return Group {
            if enabled && next {button.buttonStyle(.borderedProminent)}
            else {button.buttonStyle(.bordered)}
        }.controlSize(grid.condensed ? .regular:.large)
    }
}

private struct PosePanel:View {
    @Bindable var s:Station
    let grid:WorkspaceGrid
    var body:some View {
        VStack(alignment:.leading,spacing:0) {
            HStack {
                Label("末端位姿",systemImage:"move.3d").font(.headline)
                Spacer()
                if let tick=s.live?.tick {
                    if let peak=s.live?.temps.max(),let limit=s.live?.limits.min(),limit>0,peak>=limit-5 {
                        Label(number(peak,0)+" °C",systemImage:"thermometer.high")
                            .foregroundStyle(.orange).help("关节最高温度")
                    } else {
                        Text(number(tick)+" ms").digits().foregroundStyle(.secondary)
                            .help("反馈周期，关节最高温度 "+number(s.live?.temps.max(),0)+" °C")
                    }
                } else if !s.connected {
                    Button {s.showSettings?(.controller)} label:{
                        Label(s.calibrationOK ? "已核对":"核对参数",systemImage:s.calibrationOK ? "checkmark.circle":"info.circle")
                    }.buttonStyle(.link).help(s.calibrationText)
                }
            }.frame(height:24)
            Spacer(minLength:8)
            HStack(spacing:grid.inner) {
                axisGroup(0)
                Divider()
                axisGroup(3)
            }.padding(.vertical,2)
        }.consolePanel(grid)
    }

    private func axisGroup(_ start:Int)->some View {
        VStack(spacing:0) {
            ForEach(start..<(start+3),id:\.self) {i in
                if i != start {Divider()}
                HStack(spacing:4){
                    Text(axes[i]).font(.body.weight(.medium)).foregroundStyle(.secondary)
                    Spacer(minLength:1)
                    Text(s.value(i)).digits(grid.compact ? 14:16,weight:.semibold)
                        .lineLimit(1).minimumScaleFactor(0.74)
                }.frame(maxWidth:.infinity,maxHeight:.infinity)
            }
        }
    }
}

private struct GripperPanel:View {
    @Bindable var s:Station
    let grid:WorkspaceGrid
    var body:some View {
        VStack(alignment:.leading,spacing:grid.condensed ? 3:6) {
            HStack {
                Label("夹爪",systemImage:"arrow.left.and.right").font(.headline)
                JawSettingsButton(s:s)
                Spacer()
                Text("夹持力 100%").foregroundStyle(.secondary).help("USB-C 任务的设定力度")
            }.frame(height:24)
            HStack(spacing:4) {
                metric("开度",s.live?.grip.map{$0*100},"%")
                metric("力矩",s.live?.gripTorque," N·m",2)
                metric("温度",s.live?.gripTemp," °C",0)
            }.frame(maxWidth:.infinity,maxHeight:.infinity)
            Divider()
            Spacer(minLength:0)
            if s.page == .manual {
                JawOpening(s:s).frame(minHeight:22)
                Spacer(minLength:0)
                JawControl(s:s).frame(minHeight:22)
            } else {SpeedControl(s:s).frame(height:34)}
        }.consolePanel(grid)
    }

    private func metric(_ label:String,_ value:Double?,_ unit:String,_ precision:Int=1)->some View {
        VStack(spacing:grid.condensed ? 3:8) {
            Text(label).font(.body).foregroundStyle(.secondary)
            Text(value.map{number($0,precision)+unit} ?? "—").digits(grid.compact ? 14:16,weight:.semibold)
                .lineLimit(1).minimumScaleFactor(0.8)
        }.frame(maxWidth:.infinity).accessibilityElement(children:.combine)
    }
}

private let axes=["X","Y","Z","Roll","Pitch","Yaw"]
private extension Station {
    var live:Feedback? {fresh && connected && feedback?.q.count==7 ? feedback:nil}
    func value(_ i:Int)->String {
        guard tcp.count==6, live != nil else{return "—"}
        return number(tcp[i],2)+(i<3 ? " mm":"°")
    }
}

private struct JogPanel:View {
    @Bindable var s:Station
    let grid:WorkspaceGrid
    let first:Int
    var body:some View {
        VStack(spacing:0) {
            HStack {
                Label(first==0 ? "平移":"旋转",systemImage:first==0 ? "arrow.up.and.down.and.arrow.left.and.right":"rotate.3d")
                    .font(.headline)
                Spacer()
                StepPicker(s:s,angular:first==3)
            }.frame(height:26)
            Spacer(minLength:8)
            ForEach(first..<(first+3),id:\.self){i in
                if i != first {Divider()}
                HStack(spacing:6) {
                    Text(axes[i]).font(.body.weight(.medium)).foregroundStyle(.secondary).frame(width:36,alignment:.leading)
                    Text(s.value(i)).digits(14,weight:.semibold).lineLimit(1).minimumScaleFactor(0.72)
                    Spacer(minLength:0)
                    ForEach([-1.0,1.0],id:\.self){sign in
                        Button {
                            if s.manual {s.jog(i,sign)}
                        } label:{
                            Image(systemName:sign<0 ? "minus":"plus")
                                .frame(width:grid.compact ? 28:34,height:18)
                        }.disabled(!s.manual)
                            .accessibilityLabel(axes[i]+(sign<0 ? " 减少":" 增加"))
                    }
                }.frame(maxWidth:.infinity,maxHeight:.infinity)
            }
        }.consolePanel(grid)
    }
}

struct Inspector:View {
    let page:WorkspacePage
    @Bindable var s:Station
    let grid:WorkspaceGrid
    var body:some View {
        let group = grid.focused ? AnyLayout(VStackLayout(spacing:grid.spacing)) :
                                   AnyLayout(HStackLayout(spacing:grid.spacing))
        group {
            if page == .task {
                TaskPanel(s:s,grid:grid)
                PosePanel(s:s,grid:grid)
                GripperPanel(s:s,grid:grid)
            } else {
                JogPanel(s:s,grid:grid,first:0)
                JogPanel(s:s,grid:grid,first:3)
                GripperPanel(s:s,grid:grid)
            }
        }.frame(width:grid.focused ? grid.column:grid.contentWidth,
                height:grid.focused ? grid.stageHeight:grid.controlHeight)
    }
}

/// Deliberately separate a target value from execution. Opening a panel,
/// adjusting the slider and cancelling it cannot send a grip motion.
struct JawOpening:View {
    @Bindable var s:Station
    var showLabel=true
    var allowsExecution=true
    var body:some View {
        HStack(spacing:9) {
            if showLabel {Text("目标开度").fixedSize()}
            Slider(value:Binding(get:{s.pct},set:{s.pct=$0.rounded()}),in:0...100)
                .labelsHidden().accessibilityLabel("目标开度").disabled(!s.canConfigure)
                .accessibilityValue(number(s.pct,0)+"%")
            if allowsExecution {
                Button("执行 "+number(s.pct,0)+"%") {
                    if s.manual && s.jawSpeed>0 && !s.jawPending {s.send("grip",["pct":s.pct])}
                }.disabled(!s.manual || s.jawSpeed==0 || s.jawPending)
                 .help("执行当前目标开度。")
            } else {
                Text(number(s.pct,0)+"%").digits().frame(width:45,alignment:.trailing)
            }
        }
    }
}

@MainActor private final class JawPopoverState:ObservableObject {
    @Published var visible=false
}

private struct JawSettingsButton:View {
    @Bindable var s:Station
    @StateObject private var popup=JawPopoverState()
    var body:some View {
        Button {popup.visible.toggle()} label:{
            Image(systemName:"gearshape").font(.system(size:14,weight:.medium))
                .frame(width:23,height:23).contentShape(Circle())
        }.buttonStyle(.borderless)
         .accessibilityLabel("夹爪设置").help("就地调整夹爪开度和速度")
         .disabled(s.finishing)
         .onChange(of:s.finishing) {_,closing in if closing {popup.visible=false}}
         .popover(isPresented:$popup.visible,arrowEdge:.bottom){
            JawSettingsPanel(s:s) {popup.visible=false}
         }
    }
}

struct JawSettingsPanel:View {
    @Bindable var s:Station
    let dismiss:()->Void
    var body:some View {
        VStack(alignment:.leading,spacing:15) {
            HStack {
                Text("夹爪设置").font(.headline)
                Spacer()
                if let g=s.live?.grip {Text("当前开度 "+number(g*100)+"%").monospacedDigit().foregroundStyle(.secondary)}
                Button(action:dismiss){Image(systemName:"xmark.circle.fill").foregroundStyle(.secondary)}
                    .buttonStyle(.plain).accessibilityLabel("关闭夹爪设置")
            }
            JawOpening(s:s)
            JawControl(s:s)
            Divider()
            HStack {
                Text("自动夹持力度")
                Spacer()
                Text("100%").monospacedDigit()
            }
            HStack {
                if s.canStop {
                    Button(s.guiding ? "结束拖动并保持":"暂停"){s.stop()}
                        .buttonStyle(.borderedProminent).tint(.red)
                } else if !s.manual {
                    Text("使能后可执行开度。").font(.callout).foregroundStyle(.secondary)
                } else if s.jawSpeed==0 {
                    Text("夹爪速度为零。").font(.callout).foregroundStyle(.orange)
                }
                Spacer()
                Button("运动设置…"){dismiss();s.showSettings?(.motion)}.buttonStyle(.link)
            }
        }.padding(18).frame(width:352)
    }
}
