import Foundation
import SwiftUI

enum WorkspacePage: Int, CaseIterable {
    case task, manual, calibration
    var name: String { ["自动拔插","手动控制","标定"][rawValue] }
}

enum CameraLayout: Int, CaseIterable {
    case split, wrist, scene, model
    var name: String { ["总览", "腕部", "全局", "模型"][rawValue] }
    var icon: String { ["rectangle.split.3x1", "viewfinder", "camera.aperture", "cube"][rawValue] }
}

enum SettingsSection: Int, CaseIterable {
    case motion, alignment, vision, protection, controller, modules
    var title: String { ["运动", "对准", "视觉", "保护", "控制器", "模块"][rawValue] }
    var icon: String { ["speedometer", "scope", "camera.aperture", "shield", "cpu", "square.grid.2x2"][rawValue] }
}

/// Window and task values persist locally. Saving this value can never send a motion.
struct Preferences: Codable, Equatable {
    static let key = "R1USB.Workbench.Settings.v1"
    static let steps = [1.0, 2, 5, 10]
    static let angles = [0.5, 1, 2, 5]
    var feed = 2.0
    var step = 2.0
    var angle = 1.0
    var entryMM = 0.5
    var convergeMM = 0.8
    var insertCap = 6.0
    var symmetry = true
    var forecast = true
    var detail = true
    var sections = true
    var measurements = true
    var hd = false
    var page = WorkspacePage.task.rawValue
    var camera = CameraLayout.split.rawValue
    var valid: Bool {
        (0.2...5).contains(feed) && Self.steps.contains(step) && Self.angles.contains(angle)
            && (0.25...0.5).contains(entryMM) && (0.55...0.8).contains(convergeMM)
            && (3...6).contains(insertCap) && WorkspacePage(rawValue:page) != nil
            && CameraLayout(rawValue:camera) != nil
    }
    static func load(_ store: UserDefaults) -> Self {
        guard let data=store.data(forKey:key),
              let value=try? JSONDecoder().decode(Self.self,from:data), value.valid else { return Self() }
        return value
    }
    func persist(_ store: UserDefaults) {
        guard valid, let data=try? JSONEncoder().encode(self) else {return}
        store.set(data,forKey:Self.key)
    }
    var task: [String:Any] {
        ["trial_entry_mm":entryMM,"converge_mm":convergeMM,"insert_cap_mm_s":insertCap,"use_symmetry":symmetry]
    }
    var preview: [String:Bool] {
        ["forecast":forecast,"detail":detail,"sections":sections,"measurements":measurements]
    }
    mutating func reset(_ section: SettingsSection) {
        let d=Self()
        switch section {
        case .motion: feed=d.feed; step=d.step; angle=d.angle; insertCap=d.insertCap
        case .vision: forecast=d.forecast; detail=d.detail; sections=d.sections; measurements=d.measurements; hd=d.hd
        case .alignment: entryMM=d.entryMM; convergeMM=d.convergeMM; symmetry=d.symmetry
        default: break
        }
    }
}

struct PanelRow: Identifiable {
    let id: String
    let label: String
    let unit: String
    init(_ key:String,_ label:String,_ unit:String) {id=key;self.label=label;self.unit=unit}
    static let arrival = [PanelRow("mm","位置","mm"),PanelRow("deg","姿态","°")]
    static let limits = [
        PanelRow("path","下发前起点偏差","°"),PanelRow("branch","手动回位构型偏差","°"),
        PanelRow("temp","关节温度","°C"),PanelRow("grip","夹爪温度","°C"),
        PanelRow("j2","J2 调速余量","°"),PanelRow("tracking","其他轴调速余量","°"),
        PanelRow("still","自动到位速度","rad/s"),PanelRow("wait","到位等待","秒")]
    static let legacy = [PanelRow("roll","旧任务跟踪偏差","°"),PanelRow("hover_mm","旧任务悬停","mm")]
    static let all = arrival + limits + legacy
}

struct ProtectionPanel: Equatable {
    var saved = [String:Double]()
    var defaults = [String:Double]()
    var maximum = [String:Double]()
    var revision = 0
    mutating func update(_ v:[String:Any]) {
        guard let panel=v["panel"] as? [String:Double],let defs=v["panelDefaults"] as? [String:Double],
            let max=v["panelMaximum"] as? [String:Double],
            let mm=v["mm"] as? Double,let deg=v["deg"] as? Double else{return}
        saved=panel; saved["mm"]=mm; saved["deg"]=deg
        defaults=defs; defaults["mm"]=1.5; defaults["deg"]=1.5
        maximum=max; maximum["deg"]=180
        revision += 1
    }
    func strings(reset:Bool=false) -> [String:String] {
        let values=reset ? defaults:saved
        return Dictionary(uniqueKeysWithValues:PanelRow.all.compactMap { row in
            values[row.id].map { (row.id, String($0)) }
        })
    }
    func parse(_ draft:[String:String]) -> ([String:Double],String?) {
        var result=[String:Double]()
        for row in PanelRow.all {
            let text=(draft[row.id] ?? "").trimmingCharacters(in:.whitespacesAndNewlines)
            guard let value=Double(text),value.isFinite,value>0 else{return ([:],row.label+"须为正数")}
            if let limit=maximum[row.id],value>limit{return ([:],row.label+"不能超过 "+String(limit)+" "+row.unit)}
            result[row.id]=value
        }
        return (result,nil)
    }
}
