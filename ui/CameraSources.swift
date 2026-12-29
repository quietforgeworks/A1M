import SwiftUI
import AVFoundation

struct CameraSources:View {
    @Bindable var s:Station
    @State private var selected=[String:String]()
    @State private var discovered=[String:String]()
    @State private var note=""
    @State private var dirty=false
    @State private var original:Data?
    private var file:URL {s.base.appendingPathComponent("模块配置/camera.json")}
    private var locked:Bool {s.connected || s.cameras || s.busy || s.finishing}
    private func scan(){
        // Enumerate only on request. Opening a stream is a separate action.
        let devices=AVCaptureDevice.DiscoverySession(deviceTypes:[.external],mediaType:.video,position:.unspecified).devices
        discovered=Dictionary(uniqueKeysWithValues:devices.map{("av:"+$0.uniqueID,$0.localizedName+" · "+$0.uniqueID.suffix(10))})
        note=devices.isEmpty ? "未发现外接相机，仍可使用已保存的配置。":"已列出 \(devices.count) 台外接相机。"
    }
    private func read(){
        do {
            let data=try Data(contentsOf:file)
            let config=try JSONDecoder().decode([String:String].self,from:data)
            guard Set(config.keys)==Set(["scene","wrist","sceneMount","wristMount"]) else {throw CocoaError(.fileReadCorruptFile)}
            original=data;selected=config;dirty=false
        } catch {note="无法读取 camera.json"}
    }
    private func save(){
        do {
            guard try Data(contentsOf:file)==original else {note="配置已变化，请重新打开本页";return}
            guard selected["scene"]=="off" || selected["scene"] != selected["wrist"] else {note="同一设备不能同时作为全局和腕部相机";return}
            for name in ["sceneMount","wristMount"] {
                guard let value=selected[name], !value.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty,value.count<=80 else {note="请填写安装位编号";return}
            }
            let data=try JSONSerialization.data(withJSONObject:selected,options:[.prettyPrinted,.sortedKeys])
            try data.write(to:file,options:.atomic)
            original=data;dirty=false;note="已保存，重启后按新组合加载标定。"
        } catch {note=error.localizedDescription}
    }
    private func field(_ name:String)->Binding<String>{
        Binding(get:{selected[name] ?? ""},set:{selected[name]=$0;dirty=true})
    }
    private func row(_ key:String,_ label:String,_ fixed:String,_ title:String)->some View{
        let saved=selected[key] ?? ""
        return HStack {
            Text(label).frame(width:54,alignment:.leading)
            Picker(label,selection:field(key)){
                Text(title).tag(fixed)
                Text("停用").tag("off")
                if saved.hasPrefix("av:"),discovered[saved]==nil {Text("已绑定 · "+saved.dropFirst(3)).tag(saved)}
                ForEach(discovered.keys.sorted(),id:\.self){id in Text(discovered[id] ?? id).tag(id)}
            }.labelsHidden().frame(maxWidth:.infinity)
            TextField("安装位",text:field(key+"Mount")).frame(width:91).textFieldStyle(.roundedBorder)
        }.disabled(locked)
    }
    var body:some View {
        VStack(alignment:.leading,spacing:10){
            HStack{
                Text("设备与安装位").font(.headline)
                Spacer()
                Button("刷新设备"){scan()}.disabled(locked)
                Button("保存组合"){save()}.disabled(locked || !dirty || original==nil)
            }
            row("scene","全局","astra","ASTRA S · A1")
            row("wrist","主腕","hj","HJ · A1")
            Text("外接设备按系统 ID 和安装位分别保存标定。全局使用 640 × 480，主腕使用 1920 × 1080。重新安装请更换安装位编号。").font(.callout).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
            HStack {
                Button(s.cameras ? "关闭相机":"仅打开相机"){
                    s.send(s.cameras ? "cameraClose":"cameraOpen")
                }.disabled(!s.canConfigure || s.connected || s.verifying || s.activeRecording || dirty)
                Text(s.cameraGeometryReady ? "本次使用 A1 双摄配置":"本次只支持预览和移动标板标定").foregroundStyle(.secondary)
            }
            if !note.isEmpty {Text(note).font(.callout).foregroundStyle(.secondary)}
        }.onAppear{read()}
    }
}
