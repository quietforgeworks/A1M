import SwiftUI
import AppKit
import Combine

/// The settings list is also the search catalogue. A result always names an
/// existing row. Selecting it only navigates, never sends a device command.
struct SettingEntry: Identifiable {
    let id:String
    let section:SettingsSection
    let group:String
    let title:String
    let aliases:String
    var panel:PanelRow?
    init(_ id:String,_ section:SettingsSection,_ group:String,_ title:String,_ aliases:String="",
         panel:PanelRow?=nil) {
        self.id=id;self.section=section;self.group=group;self.title=title;self.aliases=aliases
        self.panel=panel
    }
    private static func rules(_ group:String,_ fields:[PanelRow])->[SettingEntry] {
        fields.map {SettingEntry("safety."+$0.id,.protection,group,$0.label,
                                 $0.id+" "+$0.unit+" 限值 安全",panel:$0)}
    }
    static let all:[SettingEntry]=[
        SettingEntry("motion",.modules,"USB-C 自动任务","运动控制","限速 倍率 motion"),
        SettingEntry("vision",.modules,"USB-C 自动任务","图像识别","并行 并发 双摄 视觉 vision"),
        SettingEntry("position",.modules,"USB-C 自动任务","相对位置估计","重投影 视角 鲜度 position"),
        SettingEntry("workflow",.modules,"USB-C 自动任务","状态机与控制流程","等待 重规划 workflow"),
        SettingEntry("feed",.motion,"自动拔插","动作倍率","速度 调速 快慢 运动速度 动作速度 机械臂速度 速度倍率 speed feed"),
        SettingEntry("cap",.motion,"自动拔插","入孔速度上限","插入 插入速度 轴向速度 入孔限速 限速 轴向 mm/s"),
        SettingEntry("move",.motion,"手动单步","平移步长","距离 XYZ mm"),
        SettingEntry("angle",.motion,"手动单步","旋转步长","姿态 角度 Roll Pitch Yaw"),
        SettingEntry("opening",.motion,"夹爪","目标开度","夹爪开度 夹持开度 开爪 闭爪 夹头 开合 开口 大小 行程"),
        SettingEntry("jaw",.motion,"夹爪","夹爪速度","夹头 开合速度 夹持速度 调速 jaw gripper"),
        SettingEntry("force",.motion,"夹爪","自动夹持力度","夹爪力度 夹紧力 夹爪力 夹紧 力量 力度 100% 自动执行"),
        SettingEntry("converge",.alignment,"入口平面","收敛范围","误差 微调 mm"),
        SettingEntry("trial",.alignment,"入口平面","试插容差","误差参数 误差 精度 对准误差 插入误差 插入 mm"),
        SettingEntry("symmetry",.alignment,"腕部定位","遮挡时按外壳双边校正","腕部相机 边缘 轮廓 对称 辅助"),
        SettingEntry("arrival",.alignment,"手动控制","手动到位误差","位置误差 姿态误差 容差"),
        SettingEntry("hd",.vision,"图像采集","全局相机高清彩色","全局高清 高清相机 摄像头 分辨率 ASTRA HD"),
        SettingEntry("detail",.vision,"画面标注","局部放大图","相机 放大镜"),
        SettingEntry("forecast",.vision,"画面标注","全局轨迹和遮挡预测","充电器 运动 跟踪"),
        SettingEntry("sections",.vision,"画面标注","孔口与插头截面对照","模型 3D 投影 对齐"),
        SettingEntry("measurements",.vision,"画面标注","外壳左右距离","对称 尺度 边缘"),
        SettingEntry("driver",.controller,"设备","当前控制器","Robotune rev488 驱动"),
        SettingEntry("controllerMode",.controller,"设备","下次连接的控制器","切换 原生 笛卡尔 Robotune rev488"),
        SettingEntry("drivers",.controller,"设备","控制参数","增益 控制器 参数 反馈 前馈 速度 PID Kp Kd"),
        SettingEntry("rate",.controller,"设备","控制频率","100 Hz 周期"),
        SettingEntry("arm",.controller,"设备","机械臂","Unitree R1-7A 右臂"),
        SettingEntry("workpiece",.controller,"设备","工件","Apple 苹果 充电器 A2244 20W iPhone USB-C 编织线"),
        SettingEntry("version",.controller,"设备","工作台版本","A1M 版本号"),
        SettingEntry("verify",.controller,"本机参数","参数核对","检查 驱动 标定 校验"),
        SettingEntry("report",.controller,"本机参数","参数报告","Robotune YAML 负载"),
        SettingEntry("log",.controller,"本机参数","运行日志","记录 Finder 访达")
    ] + rules("手动到位误差",PanelRow.arrival)
      + rules("保护上限",PanelRow.limits)
      + rules("兼容旧任务",PanelRow.legacy)

    private static func normalized(_ text:String)->String {
        text.folding(options:[.widthInsensitive,.caseInsensitive,.diacriticInsensitive],locale:Locale(identifier:"zh_Hans"))
    }
    static func find(_ query:String)->[SettingEntry] {
        let tokens=normalized(query).split(whereSeparator:\.isWhitespace).map(String.init)
        guard !tokens.isEmpty else{return []}
        let title=tokens.joined()
        return all.compactMap {row -> (Int,SettingEntry)? in
            let label=normalized(row.title)
            let source=normalized([row.group,row.section.title,row.title,row.aliases].joined(separator:" "))
            guard tokens.allSatisfy({source.contains($0)}) else{return nil}
            let score=label==title ? 0:label.hasPrefix(title) ? 1:label.contains(title) ? 2:3
            return (score,row)
        }.sorted {a,b in
            a.0 != b.0 ? a.0<b.0 : a.1.section.rawValue<b.1.section.rawValue
        }.map(\.1)
    }
}

@MainActor final class SettingsSearch:ObservableObject {
    @Published private(set) var input=""
    @Published private(set) var hits=[SettingEntry]()
    @Published private(set) var selected=0
    @Published private(set) var reveal:String?
    var active:Bool {!input.isEmpty}
    var show:((SettingEntry)->Void)?
    private var revision=0
    func update(_ text:String) {
        input=text.trimmingCharacters(in:.whitespacesAndNewlines)
        hits=SettingEntry.find(input)
        selected=0
        if active {clearHighlight()}
    }
    func move(_ delta:Int) {
        guard !hits.isEmpty else{return}
        selected=min(hits.count-1,max(0,selected+delta))
    }
    func choose() {
        if hits.indices.contains(selected) {show?(hits[selected])}
    }
    func highlight(_ id:String) {
        revision+=1
        let token=revision
        reveal=id
        DispatchQueue.main.asyncAfter(deadline:.now()+2.4){[weak self] in
            if self?.revision==token {self?.reveal=nil}
        }
    }
    func clearHighlight(){revision+=1;reveal=nil}
}

private struct SettingResults: View {
    @ObservedObject var search:SettingsSearch
    var body:some View {
        if search.hits.isEmpty {
            ContentUnavailableView("未找到设置",systemImage:"magnifyingglass",
                                   description:Text("试试“速度”“容差”或“夹爪”。"))
                .frame(maxWidth:.infinity,maxHeight:.infinity)
        } else {
            ScrollViewReader {proxy in
                ScrollView {
                    VStack(alignment:.leading,spacing:2) {
                        Text("搜索结果").font(.headline).padding(.bottom,8)
                        ForEach(Array(search.hits.enumerated()),id:\.element.id){index,row in
                            Button {
                                search.show?(row)
                            } label:{
                                HStack(spacing:12){
                                    Image(systemName:row.section.icon).frame(width:20)
                                    Text(row.title)
                                    Spacer()
                                    Text(row.section.title+" · "+row.group).foregroundStyle(.secondary)
                                    Image(systemName:"chevron.right").foregroundStyle(.secondary).font(.caption)
                                }.padding(.horizontal,13).frame(maxWidth:.infinity,minHeight:42)
                                 .background(Color.accentColor.opacity(index==search.selected ? 0.12:0),
                                             in:RoundedRectangle(cornerRadius:10))
                                 .contentShape(Rectangle())
                            }.buttonStyle(.plain).id(index)
                        }
                    }.padding(.horizontal,24).padding(.vertical,18)
                }
                .onChange(of:search.selected){_,position in proxy.scrollTo(position)}
                .onChange(of:search.input){_,_ in proxy.scrollTo(0,anchor:.top)}
            }
        }
    }
}

struct SettingsView:View {
    @Bindable var s:Station
    @ObservedObject var search:SettingsSearch
    @Environment(\.colorScheme) var scheme
    @Environment(\.colorSchemeContrast) var contrast
    private var groups:[String] {
        SettingEntry.all.filter{$0.section==s.section}.reduce(into:[]){list,row in
            if !list.contains(row.group){list.append(row.group)}
        }
    }

    var body:some View {
        VStack(spacing:0) {
            if s.canStop {
                HStack {
                    StatusLight(text:"当前操作仍在进行",color:.orange)
                    Spacer()
                    Button(s.guiding ? "结束拖动并保持" : s.ai ? "撤销接管":"暂停  Esc"){s.stop()}
                        .buttonStyle(.borderedProminent).tint(.red)
                }.padding(.horizontal,24).padding(.vertical,9)
                Divider()
            }
            if search.active {SettingResults(search:search)}
            else {
                page.id(s.section)
                if s.section == .protection { protectionFooter }
            }
        }
        .frame(minWidth:635,minHeight:435)
        .background(Color(nsColor:.textBackgroundColor))
    }

    private var page:some View {
        ScrollViewReader {proxy in
            ScrollView {
                VStack(alignment:.leading,spacing:16) {
                    if s.section == .protection {protectionMessage}
                    if s.section == .modules {CameraSources(s:s);Divider()}
                    ForEach(groups,id:\.self) {group in section(group)}
                    if s.section == .modules {
                        Button("在访达中查看配置文件"){NSWorkspace.shared.open(s.base.appendingPathComponent("模块配置"))}
                    } else if s.section != .protection && s.section != .controller {
                        HStack {
                            Button("恢复本页默认值"){
                                s.preferences.reset(s.section)
                                if s.section == .motion {s.pct=50}
                            }
                                .disabled(!s.canConfigure || (s.section == .vision && s.connected))
                            Spacer()
                            if !s.canConfigure {Text("任务参数暂不可改").foregroundStyle(.secondary)}
                        }
                    }
                }.padding(.horizontal,24).padding(.vertical,20)
            }
            .onAppear{scroll(proxy)}
            .onChange(of:search.reveal){_,_ in scroll(proxy)}
        }
    }
    private func scroll(_ proxy:ScrollViewProxy) {
        guard let row=search.reveal else{return}
        DispatchQueue.main.async {
            if search.reveal==row {proxy.scrollTo(row,anchor:.center)}
        }
    }

    private func section(_ name:String)->some View {
        let items=SettingEntry.all.filter{$0.section==s.section && $0.group==name}
        return VStack(alignment:.leading,spacing:7){
            Text(name).font(.headline)
            VStack(spacing:0){
                ForEach(items){row in
                    if row.id != items.first?.id {
                        Divider().padding(.horizontal,16)
                    }
                    HStack(spacing:12) {
                        Text(row.title).lineLimit(1).layoutPriority(1)
                        Spacer(minLength:4)
                        control(row)
                    }
                    .padding(.horizontal,16).frame(maxWidth:.infinity,minHeight:48)
                    .background(search.reveal==row.id ? Color.accentColor.opacity(0.13):.clear)
                    .id(row.id)
                    .accessibilityElement(children:.contain)
                }
            }
            .background(Color.primary.opacity(contrast == .increased ? 0.13:scheme == .dark ? 0.065:0.032))
            .clipShape(RoundedRectangle(cornerRadius:12,style:.continuous))
            if let tip=footnote(name) {Text(tip).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)}
        }
    }
    private func footnote(_ group:String)->String? {
        switch (s.section,group) {
        case (.modules,_):return "这里显示已保存的参数。断开连接后可分别编辑，重启工作台后生效。自动任务采用模块上限和运动页请求值中较低的一项。手动与标定沿用 A1。"
        case (.motion,"夹爪"):return "在工作台执行开度。夹爪速度单独保存，0% 暂停夹爪。"
        case (.alignment,"入口平面"):return "试插还需通过截面、姿态和接触检查。"
        case (.alignment,"腕部定位"):return "仅在接触前、近期有真实孔缘且两侧可见时校正。"
        case (.vision,"图像采集"):return ProcessInfo.processInfo.environment["R1_SCENE_COLOR"]=="detail" ? "本次从高清入口启动。" : "断开设备后可更改，下次连接生效。"
        case (.vision,"画面标注"):return "只影响显示。腕部优先定位，丢失目标后由全局相机搜索。"
        case (.controller,"本机参数"):return s.calibrationComparison.isEmpty ? nil:s.calibrationComparison
        default:return nil
        }
    }

    @ViewBuilder private func control(_ row:SettingEntry)->some View {
        switch row.id {
        case "motion","vision","position","workflow":
            ModuleEditor(root:s.base,name:row.id,title:row.title).disabled(s.connected || s.busy || s.finishing)
        case "feed":numberControl(row,value:$s.preferences.feed,bounds:0.2...5,step:0.1,unit:"×",places:1)
        case "cap":numberControl(row,value:$s.preferences.insertCap,bounds:3...6,step:0.5,unit:"mm/s",places:1)
        case "move":StepPicker(s:s,angular:false)
        case "angle":StepPicker(s:s,angular:true)
        case "opening":JawOpening(s:s,showLabel:false,allowsExecution:false).frame(width:320)
        case "jaw":JawControl(s:s,showLabel:false).frame(width:320)
        case "force":Text("100%").monospacedDigit()
        case "converge":numberControl(row,value:$s.preferences.convergeMM,bounds:0.55...0.8,step:0.05,unit:"mm")
        case "trial":numberControl(row,value:$s.preferences.entryMM,bounds:0.25...0.50,step:0.05,unit:"mm")
        case "symmetry":toggle(row,$s.preferences.symmetry).disabled(!s.canConfigure)
        case "arrival":
            Text(number(s.panel.saved["mm"],2)+" mm · "+number(s.panel.saved["deg"],2)+"°")
                .monospacedDigit().foregroundStyle(.secondary)
            Button("编辑…"){s.showSettings?(.protection)}
        case "hd":
            let forced=ProcessInfo.processInfo.environment["R1_SCENE_COLOR"]=="detail"
            toggle(row,forced ? .constant(true):$s.preferences.hd)
                .disabled(!s.canConfigure || s.connected || forced)
        case "detail":toggle(row,$s.preferences.detail).disabled(s.finishing)
        case "forecast":toggle(row,$s.preferences.forecast).disabled(s.finishing)
        case "sections":toggle(row,$s.preferences.sections).disabled(s.finishing)
        case "measurements":toggle(row,$s.preferences.measurements).disabled(s.finishing)
        case "driver":Text(s.activeController?.title ?? "未连接")
        case "controllerMode":
            ControllerOptions(root:s.base,active:s.activeController).disabled(s.busy || s.finishing)
        case "drivers":DriverEditor(root:s.base).disabled(s.connected || s.busy || s.finishing)
        case "rate":Text("100 Hz")
        case "arm":Text("Unitree R1-7A 右臂")
        case "workpiece":Text("Apple A2244 · USB-C 编织线")
        case "version":Text("A1M")
        case "verify":
            Text(s.calibrationText).textSelection(.enabled).foregroundStyle(.secondary).lineLimit(2)
            Button("重新核对"){if s.canConfigure {s.send("microCalibrate")}}.disabled(!s.canConfigure)
        case "report":
            if s.calibrationReport.isEmpty {Text("暂无报告").foregroundStyle(.secondary)}
            else {Button("打开…"){NSWorkspace.shared.open(URL(fileURLWithPath:s.calibrationReport))}}
        case "log":Button("在访达中显示"){s.showLogs()}
        default:
            if let field=row.panel {
                if let cap=s.panel.maximum[field.id] {
                    Text("≤ "+String(format:"%g",cap)).foregroundStyle(.secondary).monospacedDigit()
                }
                TextField(field.label,text:Binding(get:{s.draft[field.id] ?? ""},set:{s.draft[field.id]=$0;s.panelMessage=""}))
                    .labelsHidden().textFieldStyle(.roundedBorder).multilineTextAlignment(.trailing)
                    .frame(width:85).disabled(!s.canConfigure)
                Text(field.unit).frame(width:40,alignment:.leading)
            }
        }
    }
    private func toggle(_ row:SettingEntry,_ value:Binding<Bool>)->some View {
        Toggle(row.title,isOn:value).labelsHidden().toggleStyle(.switch).controlSize(.regular)
    }
    private func numberControl(_ row:SettingEntry,value:Binding<Double>,bounds:ClosedRange<Double>,
                               step:Double,unit:String,places:Int=2)->some View {
        let quantized=Binding<Double>(get:{value.wrappedValue},set:{v in
            let scale=pow(10.0,Double(places))
            let snapped=((v/step).rounded()*step*scale).rounded()/scale
            value.wrappedValue=max(bounds.lowerBound,min(bounds.upperBound,snapped))
        })
        return HStack(spacing:9){
            Slider(value:quantized,in:bounds).labelsHidden().accessibilityLabel(row.title)
            Text(number(value.wrappedValue,places)+(unit=="×" ? "":" ")+unit).digits()
                .frame(width:72,alignment:.trailing)
            Stepper(row.title,value:quantized,in:bounds,step:step).labelsHidden()
        }.frame(width:320).disabled(!s.canConfigure)
    }
    @ViewBuilder private var protectionMessage:some View {
        if s.repairRequired {
            Text(s.repairMessage+"。修复前会备份原文件，请核查每项数值。").foregroundStyle(.orange)
        }
        if let warning=s.panel.parse(s.draft).1 {
            Text(s.draft.isEmpty ? "等待后台返回参数…" : warning).foregroundStyle(.orange)
        } else if !s.panelMessage.isEmpty {
            Text(s.panelMessage).foregroundStyle(.secondary)
        } else {
            Text("本机工作台共享这些参数。点击「应用保护参数」后生效。").foregroundStyle(.secondary)
        }
    }
    private var protectionFooter:some View {
        VStack(spacing:0) {
            Divider()
            HStack {
                Button("填入默认值"){s.draft=s.panel.strings(reset:true);s.panelMessage=""}.disabled(!s.canConfigure)
                Spacer()
                Button("撤销修改"){s.draft=s.panel.strings();s.panelMessage=""}
                    .disabled(s.draft==s.panel.strings() || !s.canConfigure)
                Button(s.repairRequired ? "备份并修复设置":"应用保护参数"){s.saveProtection()}
                    .buttonStyle(.borderedProminent)
                    .disabled(!s.canConfigure || s.panel.parse(s.draft).1 != nil ||
                              (!s.repairRequired && s.draft==s.panel.strings()))
            }.padding(.horizontal,24).frame(height:52)
        }.background(.bar)
    }
}
