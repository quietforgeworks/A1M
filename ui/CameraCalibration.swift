import AppKit
import SwiftUI

enum CalibrationTab:String,CaseIterable {
    case motion="运动",camera="相机"
}

enum CalibrationCamera:String,CaseIterable {
    case both,wrist,scene
    var title:String {
        switch self {
        case .both:return "双摄"
        case .wrist:return "腕部"
        case .scene:return "全局"
        }
    }
    var streams:[Self] {self == .both ? [.scene,.wrist]:[self]}
}

enum CameraMethod:String,CaseIterable {
    case tour="桌面自动巡拍",board="移动标板"
    var cameras:[CalibrationCamera] {self == .tour ? [.both,.wrist]:CalibrationCamera.allCases}
    var instruction:String {
        switch self {
        case .tour:return "请保持空爪，清空作业区。低位识别固定标板后，机械臂会自动升高巡拍，结束返回巡拍高位。可随时停止。"
        case .board:return "保持机械臂静止，移动纸板至四角和中心，改变远近与倾角。短暂停留，采集完成后自动计算。"
        }
    }
}

/// The preview and detector have independent delivery clocks. Normalized
/// detector vertices are valid only in the complete image with the same stamp.
struct CameraSample:Decodable {
    var state,hint,source,sourceLabel:String?
    var accepted,required,corners,width,height,holdoutViews,trainingViews:Int?
    var coverage,rmsPx,holdoutPx,holdoutP95Px:Double?
    var stampNS:Int64?
    var cells:[Bool]?
    var polygon:[Double]?
    var calibrated:Bool?

    var label:String {
        if let sourceLabel,!sourceLabel.isEmpty {return sourceLabel}
        if source=="local" || calibrated==true {return "本机标定"}
        if source=="bundle" {return "随包参数"}
        return "未标定"
    }
    var resolution:String {
        guard let width,let height,width>0,height>0 else{return ""}
        return "\(width) × \(height)"
    }
    var sampleText:String {
        guard let n=accepted,n>=0 else{return "—"}
        if let total=required,total>0{return "\(n) / \(total)"}
        return String(n)
    }
    var coverageText:String {
        guard let c=coverage,c.isFinite,(0...1).contains(c) else{return "—"}
        return number(c*100,0)+"%"
    }
    var regions:[String] {
        guard let cells,cells.count==9 else{return []}
        let names=["左上","上方","右上","左侧","中间","右侧","左下","下方","右下"]
        return cells.indices.filter{!cells[$0]}.map{names[$0]}
    }
    var vertices:[CGPoint] {
        guard let polygon,polygon.count==8,polygon.allSatisfy({$0.isFinite && (0...1).contains($0)}) else{return []}
        return stride(from:0,to:8,by:2).map{CGPoint(x:polygon[$0],y:polygon[$0+1])}
    }
    func displayVertices(stamp:Int64?,imageSize:CGSize?,bounds:CGSize)->[CGPoint] {
        guard let stamp,stamp>0,stamp==stampNS,let size=imageSize,
              size.width>0,size.height>0,bounds.width>0,bounds.height>0 else{return []}
        if let width,let height,width>0,height>0,
           abs((Double(width)/Double(height))/(size.width/size.height)-1)>0.01 {return []}
        let k=min(bounds.width/size.width,bounds.height/size.height)
        let w=k*size.width,h=k*size.height
        return vertices.map {CGPoint(x:(bounds.width-w)*0.5+$0.x*w,y:(bounds.height-h)*0.5+$0.y*h)}
    }
}

struct CameraCalibrationReport:Decodable {
    var state,mode,message,savedAt:String?
    var tour,fixed:Bool?
    var tourNote:String?
    var tourStep,tourTotal:Int?
    var running,canRestore:Bool?
    var progress:Double?
    var scene,wrist:CameraSample?
    var terminal:Bool {["failed","cancelled","saved","restored"].contains(state ?? "")}
    var isRunning:Bool {running==true && !terminal}
    var activeTour:Bool? {
        guard isRunning else{return nil}
        if mode=="scene" {return false}
        // The fixed-board service reports "fixed". The request and some
        // bridge revisions use "tour". A prior step number is not a mode.
        return tour ?? fixed
    }
    var liveMessage:String? {
        if isRunning && state != "fitting" && activeTour==true,
           let note=tourNote,!note.isEmpty {return note}
        if let text=message,!text.isEmpty {return text}
        if state=="failed" {return "标定未完成，请查看运行日志。"}
        if state=="cancelled" {return "已停止采集，保留原参数。"}
        return nil
    }
    var tourProgress:String? {
        guard let step=tourStep,let total=tourTotal,total>0,step>=0 else{return nil}
        return "巡拍 \(step) / \(total)"
    }
    var title:String {
        switch state {
        case "collecting":return "自动采集"
        case "fitting":return "拟合与留出验证"
        case "saved":return "已保存"
        case "restored":return "已恢复"
        case "failed":return "标定未完成"
        case "cancelled":return "已停止"
        default:return "等待开始"
        }
    }
    static func decode(_ obj:Any)->Self? {
        if let v=obj as? Self {return v}
        guard let dict=obj as? [String:Any],JSONSerialization.isValidJSONObject(dict),
              let data=try? JSONSerialization.data(withJSONObject:dict) else{return nil}
        return try? JSONDecoder().decode(Self.self,from:data)
    }
}

extension Station {
    var cameraCollecting:Bool {busy && action=="cameraCalibrate"}
    var cameraRequest:[String:Any] {["mode":cameraSelection.rawValue,"tour":cameraMethod == .tour]}
    var canStartCamera:Bool {
        guard canConfigure,cameras,!lostBackend,cameraMethod.cameras.contains(cameraSelection) else{return false}
        if cameraMethod == .board {return true}
        return cameraGeometryReady && manual && feedback?.mode=="cartesian" && !stopUnconfirmed
    }
    var canRestoreCamera:Bool {canConfigure && !lostBackend && cameraReport.canRestore==true}
    var boardFile:URL {base.appendingPathComponent("标定板/R1-A4-01.pdf")}
    func startCameraCalibration(){
        if canStartCamera {send("cameraCalibrate",cameraRequest)}
    }
    func restoreCameraCalibration(){
        if canRestoreCamera {send("cameraRestore")}
    }
}

struct CalibrationTabs:View {
    @Bindable var s:Station
    var body:some View {
        Picker("标定类型",selection:$s.calibrationTab) {
            ForEach(CalibrationTab.allCases,id:\.self){tab in Text(tab.rawValue).tag(tab)}
        }.pickerStyle(.segmented).labelsHidden().frame(width:126)
         .accessibilityLabel("标定类型")
         .help("切换运动与相机标定。切换时不启动采集或运动。")
    }
}

struct CameraCalibrationWorkspace:View {
    @Bindable var s:Station
    let grid:WorkspaceGrid
    @State private var printError=""
    private var report:CameraCalibrationReport {s.cameraReport}
    private var header:CGFloat {(grid.compact ? 129:151)+(report.state=="failed" ? 17:0)}
    private var tour:Bool {s.cameraMethod == .tour}
    private var disabledMessage:String? {
        if !s.online {return "等待工作台后台"}
        if tour && !s.cameraGeometryReady {return "新相机组合仅支持移动标板标定。"}
        if !s.cameras {return tour ? "请先连接相机与机械臂，使能后在手动保持状态启动巡拍。":"请先连接相机，无需使能机械臂。"}
        if s.guiding || s.pendingAI || s.ai {return "请先结束拖动或接管。"}
        if s.busy && !s.cameraCollecting {return "请等待当前操作完成。"}
        if tour && !s.cameraCollecting && !s.canStartCamera {
            if !s.connected {return "请先连接机械臂并使能。"}
            if !s.fresh {return "等待关节反馈。"}
            if s.awaitsManual {return "请先转回手动保持。"}
            return "请使能并确认机械臂在手动笛卡尔保持状态。"
        }
        return nil
    }
    private var explanation:String {
        if report.state=="failed",let text=report.liveMessage {return text}
        if !printError.isEmpty {return printError}
        if report.terminal,let text=report.liveMessage {return text}
        if !report.isRunning,let disabledMessage {return disabledMessage}
        if let text=report.liveMessage {return text}
        return tour ? "请先让腕部相机看到平放的标板。全局相机仅定位标板。":"无需使能。请按各路画面下方提示移动标板。"
    }
    private func showPDF() {
        guard !s.verifying else{return}
        let file=s.boardFile
        if !FileManager.default.isReadableFile(atPath:file.path) {
            printError="未找到 R1-A4-01.pdf，请核对工作台内的标定板目录。"
        } else if !NSWorkspace.shared.open(file) {
            printError="无法打开标定板 PDF，请检查默认 PDF 阅读器。"
        } else {printError=""}
    }
    private var actions:some View {
        HStack(spacing:grid.compact ? 9:13) {
            CalibrationTabs(s:s)
            Label("相机标定",systemImage:"viewfinder").font(.system(size:grid.compact ? 15:17,weight:.semibold))
            Picker("采集方式",selection:$s.cameraMethod) {
                ForEach(CameraMethod.allCases,id:\.self){method in Text(method.rawValue).tag(method)}
            }.pickerStyle(.segmented).labelsHidden().frame(width:grid.compact ? 200:224)
             .disabled(s.cameraCollecting || s.action=="cameraRestore").accessibilityLabel("采集方式")
            Spacer(minLength:2)
            Button {showPDF()} label:{Label("查看打印标板",systemImage:"doc.richtext")}
                .help("用本机 PDF 阅读器打开 R1-A4-01.pdf，不直接打印。")
            Button("恢复上次参数"){s.restoreCameraCalibration()}
                .help("恢复上一套相机参数，整套恢复与本次相机选择无关。")
                .disabled(!s.canRestoreCamera)
            if s.cameraCollecting {
                Button(tour ? "停止巡拍":"停止采集"){s.stop()}.disabled(!s.canStop).buttonStyle(.bordered)
            } else {
                Button(tour ? "启动机械臂巡拍":"开始标定"){printError="";s.startCameraCalibration()}
                    .buttonStyle(.borderedProminent).disabled(!s.canStartCamera)
                    .help(disabledMessage ?? s.cameraMethod.instruction)
            }
        }.controlSize(grid.compact ? .regular:.large).fixedSize(horizontal:false,vertical:true)
    }
    private var status:some View {
        HStack(spacing:10) {
            let progress=report.progress
            StatusLight(text:s.cameraCollecting && !report.isRunning && !report.terminal ? "准备采集":report.title,
                        color:report.state=="failed" ? .orange:report.isRunning ? .accentColor:
                            ["saved","restored"].contains(report.state ?? "") ? .green:.secondary)
                .fixedSize()
            if tour,let position=report.tourProgress,report.isRunning {
                Text(position).fontWeight(.medium).fixedSize()
            }
            if let fraction=progress,(0...1).contains(fraction),report.isRunning {
                ProgressView(value:fraction).progressViewStyle(.linear).frame(width:grid.compact ? 126:195)
                Text(number(100*fraction,0)+"%").fixedSize()
            }
            Text(explanation).lineLimit(report.state=="failed" ? 2:1).help(explanation)
                .foregroundStyle(report.state=="failed" || !printError.isEmpty ? Color.orange:
                                  report.isRunning ? Color.primary:Color.secondary)
            Spacer(minLength:0)
            if let saved=report.savedAt,!saved.isEmpty,!report.isRunning,report.state != "failed" {
                Text("上次保存 "+String(saved.prefix(19)).replacingOccurrences(of:"T",with:" "))
                    .foregroundStyle(.secondary).help(saved).fixedSize()
            }
        }
    }
    var body:some View {
        VStack(spacing:grid.spacing) {
            VStack(alignment:.leading,spacing:grid.compact ? 7:10) {
                actions
                HStack(spacing:8) {
                    Image(systemName:"printer").foregroundStyle(Color.accentColor)
                    Text("R1-A4-01   ·   A4 横向   ·   100% 原尺寸打印   ·   核对黑线长 100 mm")
                    Spacer()
                    Text("ChArUco 9 × 6   ·   格边 28 mm   ·   标记 21 mm").foregroundStyle(.secondary)
                }.lineLimit(1).minimumScaleFactor(0.9)
                HStack(spacing:10) {
                    Picker("选择相机",selection:$s.cameraSelection) {
                        ForEach(s.cameraMethod.cameras,id:\.self){cam in Text(cam.title).tag(cam)}
                    }.pickerStyle(.segmented).labelsHidden().frame(width:tour ? 130:178)
                     .disabled(s.cameraCollecting || s.action=="cameraRestore").accessibilityLabel("选择相机")
                    Image(systemName:tour ? "exclamationmark.triangle.fill":"hand.draw")
                        .foregroundStyle(tour ? Color.orange:Color.accentColor)
                    Text(s.cameraMethod.instruction).fontWeight(tour ? .medium:.regular)
                        .lineLimit(1).minimumScaleFactor(0.88)
                        .help(s.cameraMethod.instruction)
                }
                status
            }.linePanel(grid,height:header)
            HStack(spacing:grid.spacing) {
                ForEach(s.cameraSelection.streams,id:\.self){kind in
                    let sample=kind == .wrist ? report.wrist:report.scene
                    let frames=kind == .wrist ? s.camerasView.wristFrames:s.camerasView.sceneFrames
                    BoardCameraPanel(kind:kind,channel:frames,sample:sample ?? CameraSample(),
                        connected:s.cameras,collecting:s.cameraCollecting && report.isRunning,
                        dual:s.cameraSelection == .both,tour:tour,grid:grid)
                        .linePanel(grid,height:grid.stageHeight-header-grid.spacing)
                }
            }
        }.frame(width:grid.contentWidth,height:grid.stageHeight)
         .font(.system(size:grid.compact ? 12:13)).monospacedDigit()
    }
}

private struct BoardCameraPanel:View {
    let kind:CalibrationCamera
    let channel:FrameChannel
    let sample:CameraSample
    let connected,collecting,dual,tour:Bool
    let grid:WorkspaceGrid
    private var active:Bool {connected && channel.size != nil}
    private var poseOnly:Bool {tour && kind == .scene}
    private var resolution:String {
        if !sample.resolution.isEmpty {return sample.resolution}
        guard active,let size=channel.size else{return ""}
        return "\(Int(size.width)) × \(Int(size.height))"
    }
    private var hint:String {
        if !connected {return "连接后显示完整取景画面。"}
        if !active {return "等待相机画面"}
        if poseOnly {return "固定全局相机仅测标板位姿，保留现有内参。"}
        if tour && !collecting {return "请将标板固定在桌面，先确认腕部画面能看到标板。"}
        if let text=sample.hint,!text.isEmpty {return text}
        if !collecting {return "开始后自动识别标板。"}
        if sample.vertices.isEmpty {return tour ? "正在检测固定标板。":"将整张标板放入画面。"}
        if tour {return "巡拍时请保持标板固定。"}
        let missing=sample.regions
        if !missing.isEmpty {return "请移向"+missing.prefix(3).joined(separator:"、")}
        return "请改变纸板距离或倾角。"
    }
    private var pane:some View {
        ZStack {
            Color(red:0.062,green:0.092,blue:0.129)
            if active {
                VideoSurface(channel:channel,fill:false)
                if collecting {
                    LiveBoardOverlay(channel:channel,sample:sample)
                }
            } else {
                VStack(spacing:8) {
                    Image(systemName:kind == .wrist ? "viewfinder":"camera.aperture")
                        .font(.system(size:35,weight:.light))
                    Text(connected ? "等待画面":"等待相机连接").font(.callout)
                }.foregroundStyle(.white.opacity(0.72))
            }
        }.clipShape(RoundedRectangle(cornerRadius:grid.compact ? 10:13))
         .accessibilityLabel(kind.title+"相机全幅画面")
         .accessibilityValue(hint)
    }
    private var heading:some View {
        HStack(spacing:9) {
            StatusLight(text:kind.title+"相机",color:active ? .green:.secondary)
            Text(resolution).foregroundStyle(.secondary)
            Spacer(minLength:3)
            if collecting && active {
                if let n=sample.corners,n>0 {Text("\(n) 个角点").foregroundStyle(Color.accentColor)}
                else {Text("寻找标板").foregroundStyle(.secondary)}
            }
            Text(sample.label+(sample.source=="bundle" && sample.calibrated != true ? " · 未标定":""))
                .foregroundStyle(.secondary)
        }.lineLimit(1).minimumScaleFactor(0.9)
    }
    private var coverage:some View {
        let map=CoverageView(sample:sample,showBoard:active && collecting)
            .frame(width:dual ? 70:88,height:dual ? 48:62)
        let instruction=Text(hint).font(.callout).lineLimit(dual ? 2:3)
            .help(hint).fixedSize(horizontal:false,vertical:true)
        let count=Text(sample.sampleText).digits(dual ? 15:17,weight:.semibold)
            .fixedSize().help("有效样本数 / 最低样本数。覆盖不足时仍需继续采集。")
        let fraction=Text(sample.coverageText).digits(dual ? 15:17,weight:.semibold).fixedSize()
        return Group {
            if dual {
                HStack(spacing:12) {
                    map
                    VStack(alignment:.leading,spacing:5) {
                        HStack {
                            Text("有效样本").foregroundStyle(.secondary)
                            count
                            Spacer(minLength:2)
                            Text("覆盖").foregroundStyle(.secondary)
                            fraction
                        }
                        instruction
                    }
                }
            } else {
                VStack(alignment:.leading,spacing:13) {
                    HStack(spacing:16) {
                        map
                        VStack(spacing:8) {
                            HStack {Text("有效样本").foregroundStyle(.secondary);Spacer();count}
                            HStack {Text("覆盖").foregroundStyle(.secondary);Spacer();fraction}
                        }
                    }
                    instruction
                }
            }
        }
    }
    private func metric(_ label:String,_ text:String)->some View {
        VStack(alignment:.leading,spacing:4) {
            Text(label).foregroundStyle(.secondary).font(.caption)
            Text(text).digits(dual ? 13:16,weight:.medium)
        }.lineLimit(1).frame(maxWidth:.infinity,alignment:.leading)
    }
    private func error(_ v:Double?)->String {v.map{number($0,3)+" px"} ?? "—"}
    private var metrics:some View {
        let counts=sample.trainingViews.flatMap {n in sample.holdoutViews.map{n+$0>0 ? "\(n) / \($0)":"—"}} ?? "—"
        return Group {
            if dual {
                HStack(spacing:4) {
                    metric("训练 / 留出",counts)
                    metric("拟合 RMS",error(sample.rmsPx))
                    metric("留出 RMS",error(sample.holdoutPx))
                    metric("留出 P95",error(sample.holdoutP95Px))
                }
            } else {
                VStack(spacing:18) {
                    HStack {metric("训练 / 留出",counts);metric("拟合 RMS",error(sample.rmsPx))}
                    HStack {metric("留出 RMS",error(sample.holdoutPx));metric("留出 P95",error(sample.holdoutP95Px))}
                }
            }
        }.help("按不同姿态整组留出，再计算未参与拟合图像的角点重投影误差。单位为原图像素。")
    }
    var body:some View {
        VStack(spacing:grid.compact ? 9:13) {
            heading
            if dual {
                pane
                if poseOnly {
                    HStack(spacing:12) {
                        Image(systemName:"scope").font(.title2).foregroundStyle(Color.accentColor)
                        VStack(alignment:.leading,spacing:6) {
                            Text("仅定位标板").fontWeight(.semibold)
                            Text("固定全局相机保留现有内参。若需重新标定全局相机，请选择“移动标板”。")
                                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
                        }
                        Spacer(minLength:0)
                    }.frame(minHeight:grid.compact ? 86:105)
                } else {
                    coverage
                    Divider()
                    metrics
                }
            } else {
                HStack(spacing:18) {
                    pane
                    VStack(alignment:.leading,spacing:19) {
                        coverage
                        Divider()
                        metrics
                        Divider()
                        Text("留出画面独立于拟合样本。误差按原图像素计，无法直接换算为毫米。")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
                        if !sample.regions.isEmpty {
                            Text("待覆盖  "+sample.regions.joined(separator:"、"))
                                .font(.callout).lineLimit(2)
                        }
                    }.frame(width:grid.compact ? 287:352,alignment:.leading)
                }
            }
        }
    }
}

private struct CoverageView:View {
    let sample:CameraSample
    let showBoard:Bool
    private var description:String {
        guard sample.cells?.count==9 else{return "尚无覆盖数据"}
        return sample.regions.isEmpty ? "九个区域均有采样":"待覆盖 "+sample.regions.joined(separator:"、")
    }
    var body:some View {
        Canvas {context,size in
            let stepX=size.width/3,stepY=size.height/3
            for i in 0..<9 {
                let rect=CGRect(x:Double(i%3)*stepX,y:Double(i/3)*stepY,width:stepX,height:stepY).insetBy(dx:1,dy:1)
                let done=sample.cells?.count==9 && sample.cells?[i]==true
                context.fill(Path(roundedRect:rect,cornerRadius:2.5),with:.color(done ? .accentColor.opacity(0.7):.secondary.opacity(0.18)))
            }
            if showBoard {
                let points=sample.vertices.map{CGPoint(x:$0.x*size.width,y:$0.y*size.height)}
                if let first=points.first {
                    var p=Path();p.move(to:first)
                    for point in points.dropFirst(){p.addLine(to:point)}
                    p.closeSubpath()
                    context.stroke(p,with:.color(.primary),lineWidth:1.4)
                }
            }
        }.accessibilityLabel("采集覆盖区域").accessibilityValue(description).help(description)
    }
}

private struct LiveBoardOverlay:View {
    let channel:FrameChannel
    let sample:CameraSample
    var body:some View {
        let stamp=channel.captureNS,extent=channel.size
        Canvas {context,size in
            let points=sample.displayVertices(stamp:stamp,imageSize:extent,bounds:size)
            guard let first=points.first else{return}
            var path=Path()
            path.move(to:first)
            for p in points.dropFirst(){path.addLine(to:p)}
            path.closeSubpath()
            context.stroke(path,with:.color(.black.opacity(0.58)),lineWidth:4)
            context.stroke(path,with:.color(.mint),lineWidth:2)
            for p in points {
                let circle=CGRect(x:p.x-3.5,y:p.y-3.5,width:7,height:7)
                context.fill(Path(ellipseIn:circle),with:.color(.mint))
            }
        }.allowsHitTesting(false).accessibilityHidden(true)
    }
}
