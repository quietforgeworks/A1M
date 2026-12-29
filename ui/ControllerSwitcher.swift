import SwiftUI

struct WorkbenchController: Hashable, Identifiable {
    let rawValue:String
    var id:String {rawValue}
    var title:String {["robotune":"Robotune rev488","native":"原生笛卡尔"][rawValue] ?? rawValue}
    static let preference = "controllerOnNextConnect"
    static let store = UserDefaults(suiteName:"local.r17a.a1m.offline.controllers") ?? .standard
    struct Assembly:Decodable {let defaultController:String;let controllers:[String]}
    static func catalog(in root:URL) -> Assembly {
        guard let data=try? Data(contentsOf:root.appendingPathComponent("controller_assembly.json")),
              let a=try? JSONDecoder().decode(Assembly.self,from:data),
              Set(a.controllers).count == a.controllers.count,
              a.controllers.contains(a.defaultController),
              a.controllers.allSatisfy({$0.range(of:"^[A-Za-z0-9_-]{1,48}$",options:.regularExpression) != nil})
        else{return Assembly(defaultController:"unavailable",controllers:[])}
        return a
    }
    static func selected(in root:URL)->Self {
        let list=catalog(in:root)
        let stored=store.string(forKey:preference) ?? list.defaultController
        return Self(rawValue:list.controllers.contains(stored) ? stored:"unavailable")
    }
}

struct ControllerOptions: View {
    let root: URL
    let active: WorkbenchController?
    @AppStorage(WorkbenchController.preference,store:WorkbenchController.store)
    private var stored=""

    private var selected: WorkbenchController {
        WorkbenchController.selected(in:root)
    }
    var body: some View {
        VStack(alignment:.trailing,spacing:5) {
            Picker("下次连接",selection:Binding(get:{selected},set:{stored=$0.rawValue})) {
                ForEach(WorkbenchController.catalog(in:root).controllers,id:\.self) { id in let mode=WorkbenchController(rawValue:id);Text(mode.title).tag(mode) }
            }.labelsHidden().accessibilityLabel("下次连接的控制器")
            if let active,active != selected {
                Text("断开后重新连接生效").font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

struct DriverEditor:View {
    let root:URL
    @State private var open=false
    @State private var name=""
    @State private var speed=5.0
    @State private var cap=6.0
    @State private var before:Data?
    @State private var note=""
    private var dir:URL {root.appendingPathComponent("模块配置")}
    private var file:URL {dir.appendingPathComponent("drivers.json")}
    private var candidate:URL {dir.appendingPathComponent("控制器/"+name+"/candidate.json")}
    private func load() {
        before=nil;note=""
        name=WorkbenchController.selected(in:root).rawValue
        do {
            let raw=try Data(contentsOf:file)
            guard let all=try JSONSerialization.jsonObject(with:raw) as? [String:[String:Any]],
                  let row=all[name],let f=row["feed_limit"] as? Double,let c=row["insert_limit"] as? Double,
                  (0.2...5).contains(f),(3...6).contains(c) else {throw CocoaError(.fileReadCorruptFile)}
            speed=f;cap=c;before=raw
        } catch {note="请核对 drivers.json 和控制器选择"}
    }
    private func save() {
        do {
            let raw=try Data(contentsOf:file)
            guard raw==before, var all=try JSONSerialization.jsonObject(with:raw) as? [String:[String:Any]],all[name] != nil else {note="文件已变动，请重新打开";return}
            all[name]?["feed_limit"]=(speed*10).rounded()/10
            all[name]?["insert_limit"]=(cap*2).rounded()/2
            try JSONSerialization.data(withJSONObject:all,options:[.prettyPrinted,.sortedKeys]).write(to:file,options:.atomic)
            open=false
        } catch {note=error.localizedDescription}
    }
    var body:some View {
        Button("编辑下次连接的参数…"){load();open=true}.popover(isPresented:$open){
            VStack(alignment:.leading,spacing:13){
                Text(WorkbenchController(rawValue:name).title).font(.headline)
                Stepper("动作倍率上限   "+String(format:"%.1f ×",speed),value:$speed,in:0.2...5,step:0.1)
                Stepper("入孔限速   "+String(format:"%.1f mm/s",cap),value:$cap,in:3...6,step:0.5)
                Text("下次连接生效，自动任务按三处限速中最低值执行。").foregroundStyle(.secondary)
                Divider()
                Text("增益与前馈 · 离线候选").font(.headline)
                Text("编辑 candidate.json，运行离线对照可查看参数差异。实机仍读取 A1 原值。").fixedSize(horizontal:false,vertical:true)
                HStack {
                    Button("编辑候选…"){NSWorkspace.shared.open([candidate],withApplicationAt:URL(fileURLWithPath:"/System/Applications/TextEdit.app"),configuration:NSWorkspace.OpenConfiguration())}
                    Button("运行离线对照"){NSWorkspace.shared.open(root.appendingPathComponent("控制器离线对照.command"))}
                }.disabled(before==nil)
                if !note.isEmpty {Text(note).foregroundStyle(.red)}
                HStack{
                    Button("恢复 A1 限速"){speed=5;cap=6}
                    Spacer()
                    Button("取消"){open=false}
                    Button("保存"){save()}.disabled(before==nil).keyboardShortcut(.defaultAction)
                }
            }.padding(20).frame(width:410)
        }
    }
}
