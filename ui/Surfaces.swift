import SwiftUI
import AppKit

func number(_ value:Double?,_ places:Int=1)->String {
    guard let value, value.isFinite else {return "—"}
    return String(format:"%.*f",places,value)
}

/// Common horizontal grid shared by the camera deck and the controls.
struct WorkspaceGrid {
    let size:CGSize
    let focused:Bool
    let hasNotice:Bool
    var compact:Bool { size.width < 1120 || size.height < 710 }
    var narrowBar:Bool {size.width<1180}
    var barSpacing:CGFloat {narrowBar ? 9:14}
    var inset:CGFloat { compact ? 14 : 20 }
    var spacing:CGFloat { compact ? 10 : 14 }
    var contentWidth:CGFloat { size.width - inset*2 }
    var column:CGFloat { (contentWidth-spacing*2)/3 }
    var deckWidth:CGFloat { focused ? contentWidth-column-spacing : contentWidth }
    var noticeHeight:CGFloat {hasNotice ? 24+spacing:0}
    var stageHeight:CGFloat {size.height-top-spacing-inset-noticeHeight}
    var controlHeight:CGFloat {
        if focused {return (stageHeight-spacing*2)/3}
        return min(252,max(207,round(size.height*0.29)))
    }
    var condensed:Bool {controlHeight<192}
    var inner:CGFloat { condensed ? 10 : compact ? 13 : 17 }
    var radius:CGFloat { compact ? 14 : 17 }
    var top:CGFloat { compact ? 62 : 72 }
}

extension View {
    func digits(_ size:CGFloat=13,weight:Font.Weight = .medium)->some View {
        self.font(.system(size:size,weight:weight)).monospacedDigit()
    }
    func consolePanel(_ grid:WorkspaceGrid)->some View {
        let outline=RoundedRectangle(cornerRadius:grid.radius,style:.continuous)
        return self
            .padding(grid.inner)
            .frame(width:grid.column,height:grid.controlHeight,alignment:.topLeading)
            .background(Color(nsColor:.controlBackgroundColor),in:outline)
            .overlay(outline.strokeBorder(Color(nsColor:.separatorColor),lineWidth:0.75))
            .shadow(color:.black.opacity(0.045),radius:4,y:1.5)
    }
    @ViewBuilder func primaryStyle(_ color:Color = .accentColor,glass:Bool=true)->some View {
        if #available(macOS 26,*),glass {
            self.buttonStyle(.glassProminent).tint(color)
        } else {
            self.buttonStyle(.borderedProminent).tint(color)
        }
    }
}

struct GlassGroup<Content:View>:View {
    @Environment(\.accessibilityReduceTransparency) var reduced
    let content:Content
    init(@ViewBuilder content:()->Content) {self.content=content()}
    var body:some View {
        if #available(macOS 26,*), !reduced {
            GlassEffectContainer(spacing:6) {content}
        } else {content}
    }
}

struct StatusLight:View {
    let text:String
    let color:Color
    var body:some View {
        HStack(spacing:7) {
            Circle().fill(color).frame(width:7,height:7).accessibilityHidden(true)
            Text(text).font(.body.weight(.medium)).lineLimit(1)
        }.accessibilityElement(children:.combine)
    }
}

/// NSSegmentedControl keeps native keyboard navigation and focus rings.
struct ControlModePicker:NSViewRepresentable {
    @Bindable var s:Station
    func makeCoordinator()->Coordinator {Coordinator(s)}
    func makeNSView(context:Context)->NSSegmentedControl {
        let control=NSSegmentedControl(labels:WorkspacePage.allCases.map(\.name),trackingMode:.selectOne,
                                       target:context.coordinator,action:#selector(Coordinator.change(_:)))
        if #available(macOS 26,*) {control.cell?.isBordered=false}
        control.segmentDistribution = .fillProportionally
        control.controlSize = .large
        control.setContentHuggingPriority(.defaultLow,for:.horizontal)
        control.setAccessibilityLabel("控制面板")
        for item in WorkspacePage.allCases {
            control.setToolTip(item.name+"（⌘\(item.rawValue+1)）",forSegment:item.rawValue)
        }
        return control
    }
    func updateNSView(_ control:NSSegmentedControl,context:Context) {
        if control.selectedSegment != s.page.rawValue {control.selectedSegment=s.page.rawValue}
        control.isEnabled = !s.finishing
    }
    @MainActor final class Coordinator:NSObject {
        let s:Station
        init(_ s:Station) {self.s=s}
        @objc func change(_ sender:NSSegmentedControl) {
            guard !s.finishing,let page=WorkspacePage(rawValue:sender.selectedSegment) else{return}
            s.page=page
        }
    }
}

struct SpeedControl:View {
    @Bindable var s:Station
    var body:some View {
        HStack(spacing:10) {
            Text("动作倍率").fixedSize()
            Slider(value:Binding(get:{s.preferences.feed},set:{s.preferences.feed=($0*10).rounded()/10}),in:0.2...5)
                .labelsHidden().accessibilityLabel("动作倍率").accessibilityValue(number(s.preferences.feed)+" 倍")
            Text(number(s.preferences.feed)+"×").digits(14,weight:.semibold)
                .foregroundStyle(Color.accentColor).frame(width:42,alignment:.trailing)
        }.disabled(!s.canConfigure)
         .help("0.2 至 5 倍。下一次任务生效，入孔及退离另有限速。")
    }
}

struct StepPicker:View {
    @Bindable var s:Station
    let angular:Bool
    var body:some View {
        Picker(angular ? "旋转步长":"平移步长",selection:angular ? $s.preferences.angle:$s.preferences.step) {
            ForEach(angular ? Preferences.angles:Preferences.steps,id:\.self) {step in
                Text(number(step,angular && step<1 ? 1:0)+(angular ? "°":" mm")).tag(step)
            }
        }.pickerStyle(.menu).labelsHidden().frame(width:94).disabled(!s.canConfigure)
    }
}

struct JawControl:View {
    @Bindable var s:Station
    var showLabel=true
    var body:some View {
        VStack(alignment:.leading,spacing:4) {
            HStack(spacing:10) {
                if showLabel {Text("夹爪速度").fixedSize()}
                Slider(value:Binding(get:{s.jawDraft ?? s.jawSpeed},set:{value in
                    if s.jawDragging {s.jawDraft=value.rounded()}
                    else if s.canConfigure {s.send("jawSpeed",["percent":value.rounded()])}
                }),in:0...500,onEditingChanged:{active in
                    s.jawDragging=active
                    if !active,let draft=s.jawDraft {
                        if s.canConfigure {s.send("jawSpeed",["percent":draft])}
                        s.jawDraft=nil
                    }
                }).labelsHidden().accessibilityLabel("夹爪速度")
                Text(number(s.jawDraft ?? s.jawSpeed,0)+"%").digits().frame(width:45,alignment:.trailing)
            }
            if !s.jawSpeedError.isEmpty {
                Text(s.jawSpeedError).font(.callout).foregroundStyle(.orange).lineLimit(2).help(s.jawSpeedError)
            }
        }
        .disabled(!s.canConfigure)
        .onChange(of:s.canConfigure) {_,on in if !on {s.jawDraft=nil; s.jawDragging=false}}
        .help("0% 暂停夹爪操作。夹爪速度和夹持力度独立。")
    }
}
