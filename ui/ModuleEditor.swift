import AppKit
import SwiftUI

/// Edits one on-disk snapshot. No Station command or device handle.
struct ModuleEditor: View {
    let root: URL
    let name: String
    let title: String
    private struct Field: Identifiable {
        let id: String, label: String, unit: String, kind: String
        let low: Double, high: Double, step: Double, initial: Double
        init(_ raw: [String:Any]) throws {
            guard let key=raw["key"] as? String, let label=raw["title"] as? String,
                  let kind=raw["kind"] as? String, let unit=raw["unit"] as? String,
                  let lo=raw["low"] as? NSNumber, let hi=raw["high"] as? NSNumber,
                  let step=raw["step"] as? NSNumber, let value=raw["value"] as? NSNumber,
                  step.doubleValue>0, lo.doubleValue<=hi.doubleValue else {throw CocoaError(.fileReadCorruptFile)}
            self.id=key; self.label=label; self.kind=kind; self.unit=unit
            self.low=lo.doubleValue; self.high=hi.doubleValue
            self.step=step.doubleValue; self.initial=value.doubleValue
        }
    }
    @State private var fields=[Field]()
    @State private var values=[String:Double]()
    @State private var original:Data?
    @State private var message=""
    @State private var expanded=false
    @State private var changed=false
    private var directory:URL {root.appendingPathComponent("模块配置")}
    private var file:URL {directory.appendingPathComponent(name+".json")}
    private var summary:String {
        fields.map { f in
            let n=values[f.id] ?? f.initial
            if f.kind=="bool" {return name=="vision" ? (n==1 ? "并行":"串行") : (n==1 ? "停下复核":"自动重规划")}
            return String(format:"%g",n)+(f.id=="views" ? " 视角":" "+f.unit)
        }.joined(separator:"  ·  ")
    }
    private func read() {
        message=""; fields=[]; original=nil
        do {
            let schema=try Data(contentsOf:directory.appendingPathComponent("schema.json"))
            guard let obj=try JSONSerialization.jsonObject(with:schema) as? [String:[[String:Any]]],
                  let rows=obj[name],!rows.isEmpty else {throw CocoaError(.fileReadCorruptFile)}
            fields=try rows.map(Field.init)
            let data=try Data(contentsOf:file)
            original=data
            guard let obj=try JSONSerialization.jsonObject(with:data) as? [String:NSNumber],
                  obj.count==fields.count else {throw CocoaError(.fileReadCorruptFile)}
            var next=[String:Double]()
            for f in fields {
                guard let n=obj[f.id], (CFGetTypeID(n)==CFBooleanGetTypeID())==(f.kind=="bool"),
                      (f.low...f.high).contains(n.doubleValue),
                      f.kind != "int" || n.doubleValue.rounded()==n.doubleValue else {throw CocoaError(.fileReadCorruptFile)}
                next[f.id]=n.doubleValue
            }
            values=next
        } catch {message="配置无法读取，请检查 "+file.lastPathComponent}
    }
    private func save() {
        do {
            guard try Data(contentsOf:file)==original else {message="文件已变化，请关闭后重新编辑";return}
            var out=[String:NSNumber]()
            for f in fields {
                let n=values[f.id] ?? f.initial
                switch f.kind {
                case "bool":out[f.id]=NSNumber(value:n==1)
                case "int":out[f.id]=NSNumber(value:Int(n))
                default:out[f.id]=NSNumber(value:n)
                }
            }
            let data=try JSONSerialization.data(withJSONObject:out,options:[.prettyPrinted,.sortedKeys])
            try data.write(to:file,options:.atomic)
            changed=true;expanded=false
        } catch {message="未保存 · "+error.localizedDescription}
    }
    @ViewBuilder private func editor(_ f:Field)->some View {
        let bind=Binding<Double>(get:{values[f.id] ?? f.initial},set:{values[f.id]=($0*1000).rounded()/1000})
        if f.kind=="bool" {
            Toggle(f.label,isOn:Binding(get:{bind.wrappedValue==1},set:{bind.wrappedValue=$0 ? 1:0})).toggleStyle(.switch)
        } else {
            HStack {
                Text(f.label);Spacer()
                Text(String(format:"%g",bind.wrappedValue)+" "+f.unit).monospacedDigit()
                Stepper(f.label,value:bind,in:f.low...f.high,step:f.step).labelsHidden()
            }
        }
    }
    var body:some View {
        HStack {
            Text(message.isEmpty ? summary:"请检查配置").foregroundStyle(.secondary).monospacedDigit()
            if changed {Text("待重启").foregroundStyle(.orange)}
            Button("编辑…"){read();expanded=true}
        }.onAppear {read()}
        .popover(isPresented:$expanded) {
            VStack(alignment:.leading,spacing:16) {
                Text(title).font(.headline)
                ForEach(fields) { f in editor(f) }
                if !message.isEmpty {Text(message).foregroundStyle(.red)}
                Text("仅保存本模块。重新启动 A1M 后生效。").foregroundStyle(.secondary)
                HStack {
                    Button("恢复 A1 默认值"){for f in fields {values[f.id]=f.initial};message=""}
                    Spacer()
                    Button("取消"){expanded=false}
                    Button("保存"){save()}.disabled(!message.isEmpty || original==nil || fields.isEmpty).keyboardShortcut(.defaultAction)
                }
            }.padding(20).frame(width:395)
        }.onChange(of:expanded){_,show in if !show {read()}}
    }
}
