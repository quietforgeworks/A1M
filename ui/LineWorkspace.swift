import SwiftUI

/// A separate workspace sharing the connection and stop strip. Opening a page
/// or inspecting an older result never sends a device command.
struct LineWorkspace:View {
    @Bindable var s:Station
    let grid:WorkspaceGrid
    private var data:LineState {
        if !s.connected && !s.lineBusy,let report=s.visibleLineResult,
           report.retained==true && report.source != "simulation" {return report}
        return s.line
    }
    private var compact:Bool {grid.compact}
    private var summaryHeight:CGFloat {compact ? 142:170}
    private var rowHeight:CGFloat {
        (grid.stageHeight-summaryHeight-2*grid.spacing)/2
    }
    var body:some View {
        VStack(spacing:grid.spacing) {
            LineSummary(s:s,data:data,compact:compact)
                .linePanel(grid,height:summaryHeight)
            HStack(spacing:grid.spacing) {
                TipTrace(data:data,compact:compact)
                    .frame(maxWidth:.infinity,maxHeight:.infinity)
                    .padding(compact ? 12:17)
                    .background(LinearGradient(colors:[Color(red:0.105,green:0.185,blue:0.267),Color(red:0.05,green:0.087,blue:0.135)],startPoint:.topLeading,endPoint:.bottomTrailing),
                                in:RoundedRectangle(cornerRadius:grid.radius))
                    .foregroundStyle(.white).frame(height:rowHeight)
                JointReadout(data:data,compact:compact).linePanel(grid,height:rowHeight)
            }
            HStack(spacing:grid.spacing) {
                ParameterReadout(s:s,data:data,compact:compact).linePanel(grid,height:rowHeight)
                DirectionReadout(data:data,compact:compact).linePanel(grid,height:rowHeight)
            }
        }
        .font(.system(size:compact ? 12:13)).monospacedDigit()
        .frame(width:grid.contentWidth,height:grid.stageHeight)
    }
}

extension View {
    func linePanel(_ g:WorkspaceGrid,height:CGFloat)->some View {
        let shape=RoundedRectangle(cornerRadius:g.radius,style:.continuous)
        return self.padding(.horizontal,g.compact ? 13:17)
            .padding(.vertical,g.compact ? 9:14)
            .frame(maxWidth:.infinity,minHeight:height,maxHeight:height,alignment:.topLeading)
            .background(Color(nsColor:.controlBackgroundColor),in:shape)
            .overlay(shape.strokeBorder(Color(nsColor:.separatorColor),lineWidth:0.75))
    }
}
private struct LineSummary:View {
    @Bindable var s:Station
    let data:LineState
    let compact:Bool
    @State private var showDetail=false
    @State private var showPrevious=false
    private var plan:String {
        if !s.connected {
            return "未连接，按钮仅运行仿真。高位可空爪，孔外标定需夹稳线头。相机巡拍请空爪。"
        }
        return "高位可空爪。孔外标定需夹稳线头，会自动移至孔外，不插入、不松爪。相机巡拍请空爪。"
    }
    private var detail:String {
        if !s.online {return "等待工作台后台"}
        if let advice=data.startAdvice {return advice}
        if data.terminal,let message=data.message,!message.isEmpty {return message}
        if let reason=data.localReason,!reason.isEmpty,
           data.localState=="unavailable" || data.localState=="skipped" {
            return data.localTitle+" · "+reason
        }
        if data.state != "running" && s.connected && !s.canStartLine {
            if s.awaitsManual {return "请先转回手动保持。"}
            if !s.fresh {return "等待最新关节反馈。"}
            if s.feedback?.mode != "cartesian" {return "使能后可在手动保持下标定。"}
        }
        if let m=data.message,!m.isEmpty {return m}
        if !s.connected {return "仿真参数单独保存，连接设备后使用实机参数。"}
        return "双摄定位已夹持的线头与充电器，沿长边、短边和端面法向采集。请确认摆动空间充足。"
    }
    private var status:String {
        let d=data
        if d.noMotion {return d.localReason ?? d.failedPhaseTitle ?? ""}
        var parts=[String]()
        if d.action != "verify",let p=d.pose,let total=d.poseTotal,total>0 {parts.append("姿态 \(p)/\(total)")}
        if let count=d.samples,count>0 {parts.append("\(count) 个样本")}
        if let axis=d.axis,!axis.isEmpty {parts.append(axis+(d.stepMM.map{"  "+number($0,2)+" mm"} ?? ""))}
        if let done=d.completed,let total=d.total,total>0 {parts.append("\(done)/\(total) 段")}
        return parts.joined(separator:"    ")
    }
    var body:some View {
        VStack(alignment:.leading,spacing:compact ? 5:7) {
            HStack(spacing:compact ? 10:14) {
                CalibrationTabs(s:s)
                Label("直线运动标定",systemImage:"ruler").font(.system(size:compact ? 15:17,weight:.semibold))
                Text(s.connected || (data.retained==true && data.source != "simulation") ? data.evidence:"离线仿真")
                    .font(.body.weight(.medium)).foregroundStyle(s.connected ? Color.secondary:Color.accentColor)
                Text(data.controller).foregroundStyle(.secondary).lineLimit(1)
                Spacer(minLength:2)
                if let previous=s.lastHardwareResult,s.visibleLineResult?.retained != true {
                    Button("上次实机"){showPrevious=true}.buttonStyle(.link)
                        .popover(isPresented:$showPrevious){LineResultDetail(result:previous)}
                }
                HStack(spacing:8) {
                    Button("自动标定"){s.startLine("lineCalibrate")}
                        .help("采集七轴角度、速度和力矩，辨识负载、正反向摩擦、延时和死区。各轴是否采用以结果为准。")
                    Button("XYZ 验收"){s.startLine("lineVerify")}
                        .help("独立验收在当前高度进行，沿工作台 X、Y、Z 正反方向测试。")
                    Button("标定并验收"){s.startLine("lineCalibrateVerify")}
                        .buttonStyle(.borderedProminent)
                        .help("高位辨识后，双摄引导已夹持的线头移至孔外。低位沿长边、短边和法向升降标定，再做六方向验收。")
                }.disabled(!s.canStartLine).controlSize(compact ? .regular:.large).fixedSize()
            }
            HStack(spacing:7) {
                Image(systemName:s.connected ? "arrow.down.to.line":"desktopcomputer")
                    .foregroundStyle(Color.accentColor)
                Text(plan).lineLimit(1).minimumScaleFactor(0.9)
                Spacer(minLength:4)
                Text("单独 XYZ 验收从当前高度开始").foregroundStyle(.secondary).fixedSize()
            }.help(plan)
            if let outcome=s.visibleLineResult {
                LineOutcome(result:outcome,compact:compact)
            } else {
            HStack(spacing:11) {
                Text(s.lineBusy && data.state != "running" ? "正在准备":data.heading)
                    .fontWeight(.semibold).lineLimit(1).help(data.heading)
                Text(status).foregroundStyle(.secondary).lineLimit(1).help(status)
                ProgressView(value:data.fraction).progressViewStyle(.linear).frame(minWidth:90)
                Text(number(data.fraction*100,0)+"%").fontWeight(.medium)
                if !data.verdict.isEmpty {
                    Text(data.verdict).foregroundStyle(data.error ? Color.orange:Color.primary)
                }
            }
            HStack(spacing:6) {
                if data.error {Image(systemName:"exclamationmark.triangle.fill").foregroundStyle(.orange)}
                Text(detail).lineLimit(1).truncationMode(.tail).help(detail)
                if data.error || detail.count>36 {
                    Button("详情"){showDetail=true}.buttonStyle(.link)
                        .popover(isPresented:$showDetail) {
                            Text(detail).textSelection(.enabled).fixedSize(horizontal:false,vertical:true)
                                .padding(14).frame(width:330)
                        }
                }
                Spacer(minLength:6)
                Text(data.feedbackText.isEmpty ? "运动跟随与视觉估距分开记录":data.feedbackText)
                    .font(.caption).fixedSize().help("仿真与编码器结果仅反映模拟或关节跟随，物理精度须由独立外测确认。")
            }.foregroundStyle(.secondary)
            }
            Divider()
            LocalMeasurements(data:data,previous:s.lastLocalMeasurement,compact:compact)
        }.frame(maxHeight:.infinity,alignment:.center)
    }
}

private struct LineOutcome:View {
    let result:LineState
    let compact:Bool
    @State private var expanded=false
    private var source:String {
        if result.retained==true {return result.source=="simulation" ? "上次仿真":"上次实机"}
        return result.evidence
    }
    var body:some View {
        VStack(alignment:.leading,spacing:compact ? 4:6) {
            HStack(spacing:9) {
                Text(source).foregroundStyle(.secondary).fixedSize()
                Text(result.resultHeadline).fontWeight(.semibold).fixedSize()
                ProgressView(value:result.fraction).progressViewStyle(.linear).frame(minWidth:45)
                Text(number(100*result.fraction,0)+"%").fontWeight(.medium)
                Text(result.verdict).fontWeight(.semibold)
                    .foregroundStyle(result.error ? Color.orange:Color.primary).fixedSize()
                Button("查看结果"){expanded=true}.buttonStyle(.link).fixedSize()
                    .popover(isPresented:$expanded){LineResultDetail(result:result)}
            }
            HStack(spacing:14) {
                if !result.resultErrors.isEmpty {Text(result.resultErrors).fontWeight(.medium).fixedSize()}
                if !result.localSummary.isEmpty {
                    Text(result.localSummary).lineLimit(1).help(result.localSummary)
                        .foregroundStyle(result.localState=="unavailable" ? Color.orange:Color.secondary)
                } else if result.state != "completed",let message=result.message {
                    Text(message).lineLimit(1).help(message)
                }
                Spacer(minLength:0)
                Text(result.evidenceSummary).foregroundStyle(.secondary).fixedSize()
            }
        }.accessibilityElement(children:.contain)
    }
}

/// This inspector is opened only by a deliberate click. No status packet
/// changes application focus or starts, retries or restores an operation.
private struct LineResultDetail:View {
    let result:LineState
    private func score(_ title:String,_ value:Double?) -> some View {
        LabeledContent(title,value:number(value,3))
    }
    var body:some View {
        ScrollView {
            VStack(alignment:.leading,spacing:10) {
                Text("运动验收结果").font(.title3.weight(.semibold))
                Text([result.evidence,result.controller,result.endLabel].filter{!$0.isEmpty}.joined(separator:"  ·  "))
                    .foregroundStyle(.secondary).font(.callout)
                Text(result.resultHeadline).font(.headline)
                if !result.resultErrors.isEmpty {Text(result.resultErrors)}
                if !result.evidenceSummary.isEmpty {Text(result.evidenceSummary)}
                if !result.localSummary.isEmpty {Text(result.localSummary)}
                if !result.feedbackText.isEmpty {Text(result.feedbackText).foregroundStyle(.secondary)}
                if let message=result.message,result.state != "completed",!message.isEmpty {
                    Text(message).fixedSize(horizontal:false,vertical:true)
                }
                if let fit=result.fit {
                    Divider()
                    Text("参数选择").font(.headline)
                    if let reason=result.decisionReason {
                        Text(reason).fixedSize(horizontal:false,vertical:true)
                    }
                    if fit.scoreBaseline != nil || fit.scoreGravity != nil || fit.scoreFollow != nil || fit.scoreResponse != nil {
                        score("原参数评分",fit.scoreBaseline ?? fit.before)
                        score("负载补偿评分",fit.scoreGravity)
                        score("跟随补偿评分",fit.scoreFollow)
                        score("七轴响应补偿评分",fit.scoreResponse)
                    } else if fit.before != nil || fit.after != nil {
                        score("原参数评分",fit.before)
                        score("入选方案评分",fit.after)
                    }
                    if let a=fit.verifiedBefore,let b=fit.verifiedAfter {
                        LabeledContent("独立复验评分",value:number(a,3)+" → "+number(b,3))
                    }
                    if let a=fit.rmseBefore,let b=fit.rmseAfter {
                        LabeledContent("力矩 RMSE",value:number(a,4)+" → "+number(b,4)+" N·m")
                    }
                    Text("轨迹评分越低越好，评分没有毫米单位。").font(.caption).foregroundStyle(.secondary)
                    Divider()
                    DriveDetails(data:result)
                }
                if let rows=result.directions,!rows.isEmpty {
                    Divider()
                    Text("六方向最坏误差").font(.headline)
                    MetricRow(values:["方向","通过次数","路径 mm","终点 mm"],heading:true)
                    ForEach(rows.indices,id:\.self) {i in
                        let row=rows[i]
                        MetricRow(values:[row.axis,"\(row.passed ?? 0) / \(row.count ?? 0)",
                                          number(row.pathMM,3),number(row.endMM,3)])
                        if let reason=row.reason,!reason.isEmpty {
                            Text(reason).font(.callout).foregroundStyle(.secondary)
                                .fixedSize(horizontal:false,vertical:true)
                        }
                    }
                }
            }.padding(18).monospacedDigit().textSelection(.enabled)
        }.frame(width:452,height:408)
    }
}

private struct LocalMeasurements:View {
    let data:LineState
    let previous:LineState?
    let compact:Bool
    @State private var inspectLast=false
    private var active:Bool {data.state=="running" && data.action != "verify"}
    private var useLast:Bool {
        !active && previous != nil && (inspectLast || data.localState==nil || data.retained==true)
    }
    private var result:LineState {useLast ? previous ?? data:data}
    private func signed(_ value:Double?)->String {
        guard let v=value,v.isFinite else{return "—"}
        return String(format:"%+.2f",v)
    }
    var body:some View {
        let d=result
        HStack(spacing:compact ? 10:15) {
            Text((useLast ? "上次低位":d.localTitle)+d.localCount)
                .fontWeight(.semibold)
                .foregroundStyle(!useLast && d.localState=="unavailable" ? Color.orange:Color.primary)
                .help(d.localReason ?? d.localTitle)
            Divider().frame(height:14)
            HStack(spacing:compact ? 8:12) {
                Text(d.source=="simulation" ? "仿真跟随误差":"运动跟随误差").fontWeight(.medium)
                Text("路径 "+number(d.localPathMM,3))
                Text("终点 "+number(d.localEndMM,3)+" mm")
            }.help("低位长边、短边和法向升降的跟随误差，由运动反馈计算。")
            Spacer(minLength:0)
            Divider().frame(height:14)
            HStack(spacing:compact ? 8:12) {
                Text(useLast ? "上次腕部估距":"腕部估距").fontWeight(.medium)
                Text("长边 "+signed(d.visionLongMM))
                Text("短边 "+signed(d.visionShortMM))
                Text("间距 "+number(d.visionGapMM,2)+" mm")
            }.help("腕部视觉估计的线头相对插口偏移及轴向间距，单位毫米。")
            if !active,previous != nil,data.localState != nil,!data.hasLocalMeasurement,data.retained != true {
                Button(inspectLast ? "本次":"上次低位"){inspectLast.toggle()}.buttonStyle(.link)
            }
        }.lineLimit(1).minimumScaleFactor(0.85)
         .font(.system(size:compact ? 12:13)).monospacedDigit()
         .onChange(of:data.state) {_,_ in inspectLast=false}
    }
}

private struct TipTrace:View {
    let data:LineState
    let compact:Bool
    private let colors=[Color.cyan,Color.orange,Color.mint]
    private var worst:Bool {data.terminal && (data.directions?.isEmpty==false)}
    private var series:[[Double]] {(data.trace ?? []).filter{$0.count==3 && $0.allSatisfy(\.isFinite)}}
    var body:some View {
        VStack(alignment:.leading,spacing:compact ? 5:8) {
            HStack {
                Label("尖端轨迹",systemImage:"point.topleft.down.to.point.bottomright.curvepath")
                    .font(.headline)
                Spacer()
                Text("相对起点位移  ·  mm").font(.caption).foregroundStyle(.white.opacity(0.74))
            }
            HStack(spacing:4) {
                ForEach(0..<3,id:\.self) {i in
                    HStack(spacing:5) {
                        Text(["X","Y","Z"][i]).fontWeight(.semibold).foregroundStyle(colors[i])
                        Text(number(data.tip?.metric(i),2)).digits(compact ? 16:19)
                    }.frame(maxWidth:.infinity,alignment:.leading)
                     .accessibilityLabel("尖端坐标"+["X","Y","Z"][i]+" "+number(data.tip?.metric(i),2)+" 毫米")
                }
            }
            let points=series
            Canvas {context,size in
                let left=CGFloat(42),right=size.width-3
                let h=max(10,size.height-14),top=CGFloat(7)
                let start=points.first ?? [0,0,0]
                let maxDelta=points.reduce(0.0){best,v in max(best,abs(v[0]-start[0]),abs(v[1]-start[1]),abs(v[2]-start[2]))}
                let peak=max(0.01,maxDelta*1.06)
                var grid=Path()
                for i in 0...4 {
                    let y=top+h*CGFloat(i)/4
                    grid.move(to:CGPoint(x:left,y:y));grid.addLine(to:CGPoint(x:right,y:y))
                    if i%2==0 && !points.isEmpty {
                        let text=number(peak*(1-Double(i)/2),peak>=10 ? 1:2)
                        context.draw(Text(text).font(.system(size:10).monospacedDigit()).foregroundColor(.white.opacity(0.68)),
                                     at:CGPoint(x:left-6,y:y),anchor:.trailing)
                    }
                }
                for i in 0...8 {
                    let x=left+(right-left)*CGFloat(i)/8
                    grid.move(to:CGPoint(x:x,y:top));grid.addLine(to:CGPoint(x:x,y:top+h))
                }
                context.stroke(grid,with:.color(.white.opacity(0.12)),lineWidth:0.7)
                guard points.count>1 else{
                    context.draw(Text("等待轨迹采样").font(.callout).foregroundColor(.white.opacity(0.74)),
                                 at:CGPoint(x:size.width/2,y:size.height/2));return
                }
                for axis in 0...2 {
                    var line=Path()
                    for (j,v) in points.enumerated() {
                        let point=CGPoint(x:left+(right-left)*Double(j)/Double(points.count-1),
                                          y:top+h*0.5*(1-(v[axis]-start[axis])/peak))
                        if j==0 {line.move(to:point)} else {line.addLine(to:point)}
                    }
                    context.stroke(line,with:.color(colors[axis]),lineWidth:1.8)
                    if let p=line.currentPoint {
                        context.fill(Path(ellipseIn:CGRect(x:p.x-2.6,y:p.y-2.6,width:5.2,height:5.2)),with:.color(colors[axis]))
                    }
                }
            }.accessibilityLabel("尖端相对起点位移，\(points.count) 个采样点")
            HStack(spacing:7) {
                Text(worst ? "最坏路径":"路径偏差").foregroundStyle(.white.opacity(0.76))
                Text(number(data.pathMM,3)+" mm").fontWeight(.medium)
                Spacer()
                Text(worst ? "最坏终点":"终点误差").foregroundStyle(.white.opacity(0.76))
                Text(number(data.endMM,3)+" mm").fontWeight(.medium)
            }.lineLimit(1)
        }
    }
}

private struct MetricRow:View {
    let values:[String]
    var heading=false
    var warning=false
    var emphasized=false
    var body:some View {
        HStack(spacing:5) {
            ForEach(values.indices,id:\.self) {i in
                Text(values[i]).lineLimit(1).minimumScaleFactor(0.85)
                    .frame(maxWidth:.infinity,alignment:i==0 ? .leading:.trailing)
                    .foregroundStyle(heading ? Color.secondary:warning ? Color.orange:
                        emphasized && i==values.count-1 ? Color.accentColor:Color.primary)
                    .fontWeight(heading || i==0 || (emphasized && i==values.count-1) ? .medium:.regular)
            }
        }.frame(maxHeight:.infinity)
         .accessibilityElement(children:.combine)
    }
}

private struct JointReadout:View {
    let data:LineState
    let compact:Bool
    var body:some View {
        VStack(spacing:compact ? 1:3) {
            HStack {
                Label("七轴反馈",systemImage:"waveform.path.ecg").font(.headline)
                Spacer()
                Text(data.tick.map{"周期 \($0)"} ?? "角度与关节力矩")
                    .font(.caption).foregroundStyle(.secondary)
            }.padding(.bottom,compact ? 1:5)
            MetricRow(values:["关节","指令 °","反馈 °","差值 °","速率 rad/s","力矩 N·m"],heading:true)
            Divider()
            ForEach(0..<7,id:\.self) {i in
                let feedback=data.q?.metric(i)
                let command=data.command?.metric(i)
                let diff=feedback.flatMap {q in command.map{q-$0}}
                MetricRow(values:["J\(i+1)",number(command,2),number(feedback,2),number(diff,3),
                                  number(data.dq?.metric(i),3),number(data.tau?.metric(i),3)])
            }
        }
    }
}

private enum DriveMetric:String,CaseIterable {
    case status="应用情况",friction="摩擦力矩",viscosity="黏滞系数",response="响应与死区"
    var units:String {
        switch self {
        case .status:return "参与候选仅表示已试用。— 表示没有记录。"
        case .friction:return "正向和反向的静摩擦、库仑摩擦力矩，单位 N·m。"
        case .viscosity:return "正向和反向的黏滞摩擦系数，单位 N·m·s/rad。"
        case .response:return "延时单位 ms。死区和保持偏差单位 °。"
        }
    }
}

private struct DriveTable:View {
    let data:LineState
    let metric:DriveMetric
    private var labels:[String] {
        switch metric {
        case .status:return ["关节","已拟合","参与候选",data.adoptionLabel]
        case .friction:return ["关节","静摩擦 +","静摩擦 −","库仑 +","库仑 −"]
        case .viscosity:return ["关节","正向系数","反向系数"]
        case .response:return ["关节","延时","死区 +","死区 −","保持偏差"]
        }
    }
    private func values(_ joint:Int)->[String] {
        let row=data.fit?.drive(joint)
        let name="J\(joint)"
        switch metric {
        case .status:return data.driveStatus(joint)
        case .friction:return [name,number(row?.staticPos,4),number(row?.staticNeg,4),
                                number(row?.coulombPos,4),number(row?.coulombNeg,4)]
        case .viscosity:return [name,number(row?.viscousPos,5),number(row?.viscousNeg,5)]
        case .response:return [name,number(row?.delayMs,2),number(row?.deadPosDeg,4),
                               number(row?.deadNegDeg,4),number(row?.holdDeg,4)]
        }
    }
    var body:some View {
        VStack(spacing:1) {
            MetricRow(values:labels,heading:true)
            Divider()
            ForEach(1..<8,id:\.self) {joint in MetricRow(values:values(joint))}
        }.monospacedDigit()
    }
}

private struct DriveDetails:View {
    let data:LineState
    @State private var metric=DriveMetric.status
    var body:some View {
        VStack(alignment:.leading,spacing:9) {
            HStack {
                Text("七轴辨识").font(.headline)
                Spacer()
                Text("响应评分 "+number(data.fit?.scoreResponse,3)).foregroundStyle(.secondary)
            }
            Text(data.responseSummary).font(.callout).fixedSize(horizontal:false,vertical:true)
            Picker("辨识项目",selection:$metric) {
                ForEach(DriveMetric.allCases,id:\.self) {kind in Text(kind.rawValue).tag(kind)}
            }.labelsHidden().pickerStyle(.segmented)
            DriveTable(data:data,metric:metric).frame(height:184)
            Text(metric.units).font(.caption).foregroundStyle(.secondary)
            if let note=data.fit?.responseNote,!note.isEmpty {
                Text(note).font(.callout).fixedSize(horizontal:false,vertical:true)
            } else if data.fit?.drives?.isEmpty != false {
                Text("本次记录没有逐轴辨识数据。").font(.callout).foregroundStyle(.secondary)
            }
        }
    }
}

private enum ParameterMode:String,CaseIterable {
    case base="基本参数",drives="七轴辨识",lag="跟随时间",friction="摩擦补偿",fit="拟合结果"
}
private struct ParameterReadout:View {
    @Bindable var s:Station
    let data:LineState
    let compact:Bool
    @State private var mode=ParameterMode.base
    @State private var showDrives=false
    private func compare(_ name:String,_ getter:(LineState.Profile)->Double?,_ places:Int=3)->some View {
        let values=[data.previous,data.candidate,data.profile].map {number($0.flatMap(getter),places)}
        return MetricRow(values:[name]+values,emphasized:true)
    }
    var body:some View {
        VStack(spacing:compact ? 1:3) {
            HStack(spacing:8) {
                Label("标定参数",systemImage:"slider.horizontal.3").font(.headline)
                Picker("参数组",selection:$mode) {
                    ForEach(ParameterMode.allCases,id:\.self){m in Text(m.rawValue).tag(m)}
                }.labelsHidden().frame(width:104).controlSize(.small)
                Spacer(minLength:1)
                if mode == .drives {
                    Button("辨识详情"){showDrives=true}.buttonStyle(.link).fixedSize()
                        .popover(isPresented:$showDrives) {
                            ScrollView {DriveDetails(data:data).padding(16).textSelection(.enabled)}
                                .frame(width:452,height:388)
                        }
                } else {
                    Text(data.version ?? "").lineLimit(1).truncationMode(.middle)
                        .foregroundStyle(.secondary).help(data.version ?? "")
                }
                Button("恢复上次参数"){s.startLine("lineRestore")}
                    .controlSize(.small).fixedSize().disabled(!s.canStartLine || data.history != true)
                    .help("平滑恢复本控制器的上一组参数。")
            }.padding(.bottom,compact ? 1:4)
            if mode == .drives {
                DriveTable(data:data,metric:.status)
                    .help(data.fit?.responseNote ?? DriveMetric.status.units)
            } else if mode == .fit {
                MetricRow(values:["指标","原参数","候选参数"],heading:true)
                Divider()
                MetricRow(values:["轨迹评分",number(data.fit?.scoreBaseline ?? data.fit?.before,3),
                                  number(data.fit?.after,3)])
                MetricRow(values:["七轴响应评分",number(data.fit?.scoreBaseline,3),number(data.fit?.scoreResponse,3)])
                MetricRow(values:["独立复验评分",number(data.fit?.verifiedBefore,3),number(data.fit?.verifiedAfter,3)])
                MetricRow(values:["力矩 RMSE (N·m)",number(data.fit?.rmseBefore,4),number(data.fit?.rmseAfter,4)])
                HStack {
                    Text("评分越低越好").foregroundStyle(.secondary)
                    Spacer()
                    Text(data.fit?.selectionLabel ?? "等待拟合").lineLimit(1)
                }.font(.caption)
            } else {
                MetricRow(values:["参数","标定前","候选值","当前采用"],heading:true)
                Divider()
                switch mode {
                case .base:
                    compare("负载 (kg)",{$0.mass},4)
                    ForEach(0..<3,id:\.self) {i in compare("重心 "+["X","Y","Z"][i]+" (mm)",{$0.com?.metric(i)},2)}
                    compare("轮廓增益",{$0.contour})
                    compare("积分增益 (s⁻¹)",{$0.integral})
                    MetricRow(values:["平移比例",data.previous?.translationPercent ?? "—",
                        data.candidate?.translationPercent ?? "—",data.profile?.translationPercent ?? "—"],
                        emphasized:true).help("平移比例范围 50% 至 100%。")
                case .lag,.friction:
                    ForEach(0..<7,id:\.self) {i in
                        compare("J\(i+1)"+(mode == .lag ? " (ms)":" (°)"),{(mode == .lag ? $0.lag:$0.friction)?.metric(i)})
                    }
                case .fit,.drives:EmptyView()
                }
            }
        }
    }
}

private struct DirectionReadout:View {
    let data:LineState
    let compact:Bool
    @State private var showReasons=false
    private var reasons:[String] {
        (data.directions ?? []).compactMap {d in
            guard let reason=d.reason,!reason.isEmpty else{return nil}
            return d.axis+"   "+reason
        }
    }
    var body:some View {
        VStack(spacing:compact ? 1:3) {
            HStack {
                Label("六方向验收",systemImage:"axis.3d").font(.headline)
                if data.noMotion {
                    Text("尚未开始").foregroundStyle(.secondary)
                } else if let progress=data.passed,let total=data.total,total>0 {
                    Text("通过 \(progress)/\(total)").foregroundStyle(.secondary)
                }
                Spacer()
                if !reasons.isEmpty {
                    Button("未通过原因"){showReasons=true}.buttonStyle(.link)
                        .popover(isPresented:$showReasons) {
                            ScrollView {Text(reasons.joined(separator:"\n")).textSelection(.enabled)
                                .frame(maxWidth:.infinity,alignment:.leading).padding(14)}
                                .frame(width:340,height:180)
                        }
                }
            }.padding(.bottom,compact ? 1:5)
            MetricRow(values:["方向","通过次数","最坏路径 mm","最坏终点 mm"],heading:true)
            Divider()
            ForEach(LineState.axes,id:\.self) {axis in
                let d=data.directions?.first{$0.axis==axis}
                let counts=(d?.count ?? 0)>0 ? "\(d?.passed ?? 0) / \(d?.count ?? 0)":"—"
                MetricRow(values:[axis,counts,number(d?.pathMM,3),number(d?.endMM,3)],
                          warning:(d?.passed ?? 0)<(d?.count ?? 0)).help(d?.reason ?? "")
            }
            Text("全程与终点 ≤ 0.50 mm    ·    0.50 mm 微步终点 ≤ 0.25 mm")
                .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                .frame(maxWidth:.infinity,alignment:.leading).padding(.top,compact ? 2:4)
        }
    }
}
