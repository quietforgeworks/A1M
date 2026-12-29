import SwiftUI
import AppKit
import Combine

struct CameraDeck:View {
    let feed:CameraFeed
    @Binding var layout:CameraLayout
    let connected:Bool
    let grid:WorkspaceGrid
    let hd:Bool

    var body:some View {
        HStack(spacing:grid.spacing) {
            ForEach([CameraLayout.scene,.wrist,.model],id:\.self) {kind in
                if layout == .split || layout == kind {
                    MonitorPane(feed:feed,layout:$layout,kind:kind,connected:connected,hd:hd,
                                radius:grid.radius)
                        .frame(width:layout == .split ? grid.column:grid.deckWidth)
                }
            }
        }.frame(maxHeight:.infinity)
    }
}

@MainActor private final class WristSelection:ObservableObject {
    @Published var full=false
}

/// A display-only crop in normalized sensor coordinates, with a top-left
/// origin. The full-resolution detector and recording never see this frame.
struct WristFraming {
    static let sensor=CGRect(x:0,y:0,width:1,height:1)
    static let defaultROI=CGRect(x:0.341,y:0.20,width:0.29,height:0.54)
    let source:CGRect
    let crop:CGRect
    let detailed:Bool
    static func acceptable(_ frame:CGRect?)->CGRect? {
        guard let f=frame,[f.minX,f.minY,f.width,f.height].allSatisfy({$0.isFinite}),
              f.width>0.003,f.height>0.003,f.minX>=0,f.minY>=0,
              f.maxX<1.00001,f.maxY<1.00001 else{return nil}
        return f.intersection(sensor)
    }
    init(size:CGSize,roi:CGRect?,aspect:CGFloat,detail:CGRect?) {
        let box=Self.acceptable(roi) ?? Self.defaultROI
        let imageRatio=aspect.isFinite && aspect>0.1 ? aspect : 16.0/9.0
        let target=size.width.isFinite && size.height.isFinite && size.width>1 && size.height>1 ?
            size.width/size.height : imageRatio
        let ratio=target/imageRatio
        let width=min(max(box.width,box.height*ratio),1,ratio)
        let height=width/ratio
        if let area=Self.acceptable(detail),area.width>=width-0.00001,area.height>=height-0.00001,
           area.insetBy(dx:-0.0001,dy:-0.0001).contains(box) {
            source=area
            detailed=true
        } else {
            source=Self.sensor
            detailed=false
        }
        let left=max(source.minX,min(box.midX-width*0.5,source.maxX-width))
        let top=max(source.minY,min(box.midY-height*0.5,source.maxY-height))
        crop=CGRect(x:left,y:top,width:width,height:height)
    }

    func frame(in size:CGSize)->CGRect {
        let sx=size.width/crop.width,sy=size.height/crop.height
        return CGRect(x:(source.minX-crop.minX)*sx,y:(source.minY-crop.minY)*sy,
                      width:source.width*sx,height:source.height*sy)
    }
}

// Keep the image layer independent of the native controls and their hit areas.
struct VideoSurface:NSViewRepresentable {
    let channel:FrameChannel
    let fill:Bool
    final class Surface:NSView {
        weak var displayed:FrameChannel?
        var stream:AnyCancellable?
        override func hitTest(_ point:NSPoint)->NSView? {nil}
    }
    func makeNSView(context:Context)->Surface {
        let view=Surface()
        view.layer=CALayer()
        view.wantsLayer=true
        return view
    }
    func updateNSView(_ view:Surface,context:Context) {
        guard view.displayed !== channel,let layer=view.layer else{return}
        layer.contentsGravity=fill ? .resize : .resizeAspect
        view.stream=channel.pixels.sink { [weak layer] cg in
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            layer?.contents=cg
            CATransaction.commit()
        }
        view.displayed=channel
    }
}
private struct WristCloseup:View {
    let full:FrameChannel
    let roi:CGRect?
    let high:FrameChannel?
    let bounds:CGRect?
    let size:CGSize
    var body:some View {
        let extent=full.size ?? CGSize(width:16,height:9)
        let aspect=extent.width/max(1.0,extent.height)
        let crop=WristFraming(size:size,roi:roi,aspect:aspect,detail:high == nil ? nil:bounds)
        let src=crop.detailed ? high ?? full:full
        let rect=crop.frame(in:size)
        VideoSurface(channel:src,fill:true)
            .frame(width:rect.width,height:rect.height)
            .position(x:rect.midX,y:rect.midY)
            .frame(width:size.width,height:size.height).clipped()
            .accessibilityLabel("腕部相机操作区")
    }
}

private struct WristSwitch:View,Equatable {
    @ObservedObject var framing:WristSelection
    let identity:ObjectIdentifier
    nonisolated static func ==(a:Self,b:Self)->Bool {a.identity == b.identity}
    var body:some View {
                    Picker("腕部取景",selection:$framing.full) {
                        Text("近景").tag(false)
                        Text("全幅").tag(true)
                    }.pickerStyle(.segmented).labelsHidden().controlSize(.regular)
                    .environment(\.colorScheme,.dark)
                    .help("近景让操作区铺满窗口，全幅显示整幅腕部图像。")
    }
}
private struct MonitorPane:View {
    @StateObject private var framing=WristSelection()
    let feed:CameraFeed
    @Binding var layout:CameraLayout
    let kind:CameraLayout
    let connected:Bool
    let hd:Bool
    let radius:CGFloat

    private var visual:FrameChannel? {
        switch kind {
        case .scene:return feed.sceneFrames.size == nil ? nil : feed.sceneFrames
        case .wrist:return feed.wristFrames.size == nil ? nil : feed.wristFrames
        case .model:return feed.modelFrames.size == nil ? nil : feed.modelFrames
        case .split:return nil
        }
    }
    private var name:String {
        switch kind {
        case .scene:return "全局相机"
        case .wrist:return "腕部相机"
        case .model:return "三维模型"
        case .split:return "总览"
        }
    }
    private var live:Bool {kind == .model ? feed.modelLive && visual != nil:visual != nil}
    private var world:Bool {[39,46,55].contains(feed.modelPose.count)}
    private var estimated:Bool {
        guard kind == .model,!feed.modelLive,visual != nil else{return false}
        if world {return feed.modelPose[36]>0}
        return [14,27,35].contains(feed.modelPose.count)
    }
    private var indicator:Color {estimated ? .orange:live ? .green:.white.opacity(0.42)}
    private var note:String {
        switch kind {
        case .scene:return connected ? feed.sceneNote:""
        case .wrist:return connected ? feed.wristNote:""
        case .model:return feed.modelNote=="参考模型" || feed.modelNote==feed.modelSource ? "":feed.modelNote
        case .split:return ""
        }
    }
    private var detail:String {
        switch kind {
        case .scene:return hd ? "HD":""
        case .wrist:return visual == nil ? "" : feed.visionMs.map {number($0,1)+" ms"} ?? ""
        case .model:
            if visual == nil {return "暂无模型"}
            if feed.waitingForWrist {return "等待近景"}
            if feed.modelPose.isEmpty {return "参考模型"}
            let rate="  ·  \(feed.poseHz) Hz"
            if world && feed.modelPose[36]==0 {return "无目标"+rate}
            if !feed.modelSource.isEmpty {return feed.modelSource+rate}
            return estimated ? "估计":world ? "全局":"近景"
        case .split:return ""
        }
    }
    private var expanded:Bool {layout == kind}
    private var modeTitle:String {expanded ? "返回总览":"单独显示"+name}
    private func toggle(){layout=expanded ? .split:kind}
    private func displayWidth(_ size:CGSize)->CGFloat {
        return size.width
    }

    var body:some View {
        let source=visual
        VStack(spacing:0) {
            HStack(spacing:kind == .wrist && !expanded ? 5:9) {
                Circle().fill(indicator).frame(width:7,height:7)
                    .accessibilityLabel(estimated ? "估计" : live ? "实时":kind == .model ? detail:"未接收实时数据")
                Text(name).font(.system(size:14,weight:.semibold)).fixedSize()
                Spacer(minLength:4)
                if !detail.isEmpty && (kind != .wrist || expanded) {
                    Text(detail).font(.callout.monospacedDigit()).lineLimit(1)
                        .frame(width:kind == .wrist ? 66:nil,alignment:.trailing)
                        .foregroundStyle(estimated ? Color.orange:.white.opacity(0.78)).help(detail)
                }
                if kind == .wrist {
                    Button(feed.aiPreview ? (expanded ? "双摄 AI":"AI") : "原识别"){feed.toggleAI()}
                        .font(.system(size:11,weight:.semibold)).buttonStyle(.plain)
                        .fixedSize()
                        .foregroundStyle(feed.aiPreview ? Color.cyan : Color.white)
                        .help("全局网络辅助筛选充电头，腕部青色十字仅作对照。点此切回原识别。")
                    WristSwitch(framing:framing,identity:ObjectIdentifier(framing)).equatable().frame(width:expanded ? 136:111)
                }
                if kind == .model && source != nil {
                    Menu {
                        Picker("模型取景",selection:Binding(get:{feed.modelFocus},set:{feed.selectModelFocus($0)})) {
                            ForEach(ModelFocus.allCases,id:\.self) {mode in Text(mode.rawValue).tag(mode)}
                        }.pickerStyle(.inline)
                    } label:{
                        Image(systemName:feed.modelFocus.icon).frame(width:22,height:26)
                    }.menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                     .accessibilityLabel("模型取景，"+feed.modelFocus.rawValue)
                     .help("取景模式 · "+feed.modelFocus.rawValue+"。调整视角会锁定取景，选自动可恢复跟随。")
                    smallButton("arrow.counterclockwise","复位视角"){feed.resetModelView()}
                }
                smallButton(expanded ? "arrow.down.right.and.arrow.up.left":"arrow.up.left.and.arrow.down.right",modeTitle) { toggle() }
            }.padding(.leading,15).padding(.trailing,9).frame(height:41)
            GeometryReader {proxy in
                ZStack {
                    if let source,kind == .wrist && !framing.full {
                        WristCloseup(full:source,roi:feed.wristROI,high:feed.detailFrames.size == nil ? nil:feed.detailFrames,
                                    bounds:feed.wristDetailBounds,size:proxy.size)
                            .accessibilityValue(note)
                    } else if let source {
                        VideoSurface(channel:source,fill:false)
                            .frame(width:displayWidth(proxy.size),height:proxy.size.height)
                            .accessibilityLabel(name)
                            .accessibilityValue(note)
                        if kind == .model {
                            ModelOrbit(feed:feed).frame(width:proxy.size.width,height:proxy.size.height)
                                .help("拖动旋转，双指轻扫或按住 ⇧ 拖动平移。双指捏合或滚轮缩放，连按两次复位。")
                        }
                    } else {
                        IdleCameraGraphic(kind:kind)
                    }
                }.frame(width:proxy.size.width,height:proxy.size.height)
            }
            .frame(maxWidth:.infinity,maxHeight:.infinity)
            .clipped()
            HStack {
                if !note.isEmpty {
                    Text(note).lineLimit(1).font(.body).monospacedDigit().minimumScaleFactor(0.75).help(note)
                        .frame(maxWidth:.infinity,alignment:.leading)
                } else if connected && source==nil && kind != .model {
                    Text("等待图像").font(.body)
                }
                Spacer(minLength:0)
            }.foregroundStyle(.white.opacity(0.84)).padding(.horizontal,15).frame(height:34)
        }
        .foregroundStyle(.white)
        .frame(maxHeight:.infinity)
        .background {
            if kind == .model && source != nil {
                LinearGradient(colors:[Color(red:0.12,green:0.17,blue:0.23),Color(red:0.053,green:0.085,blue:0.124)],startPoint:.top,endPoint:.bottom)
            } else if source != nil {
                Color(red:0.065,green:0.078,blue:0.10)
            } else {
                let tint:Color = kind == .wrist ? Color(red:0.16,green:0.24,blue:0.36):
                    (kind == .scene ? Color(red:0.10,green:0.26,blue:0.31):Color(red:0.18,green:0.20,blue:0.29))
                LinearGradient(colors:[tint,Color(red:0.075,green:0.095,blue:0.135)],
                               startPoint:.topLeading,endPoint:.bottomTrailing)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius:radius,style:.continuous))
        .contextMenu {
            Button(modeTitle){toggle()}
            if kind == .wrist {Button(framing.full ? "铺满操作区":"显示全幅"){framing.full.toggle()}}
            if kind == .model {Button("复位视角"){feed.resetModelView()}}
        }
    }

    private func smallButton(_ icon:String,_ label:String,perform:@escaping ()->Void)->some View {
        Button(action:perform) {
            Image(systemName:icon).font(.system(size:13,weight:.medium))
                .foregroundStyle(.white.opacity(0.86)).frame(width:27,height:27)
                .contentShape(Circle())
        }.buttonStyle(.plain).help(label).accessibilityLabel(label)
    }
}

/// No synthetic detections or motion indicators are drawn into live camera images.
private struct IdleCameraGraphic:View {
    let kind:CameraLayout
    var body:some View {
        GeometryReader {proxy in
            let size=proxy.size
            let radius=min(58,max(26,min(size.width,size.height)*0.155))
            ZStack {
                Canvas {context,bounds in
                    let center=CGPoint(x:bounds.width/2,y:bounds.height/2)
                    var lines=Path()
                    let spacing:CGFloat=26
                    let w=Int(center.x/spacing),h=Int(center.y/spacing)
                    for i in -w...w {
                        let x=center.x+CGFloat(i)*spacing
                        lines.move(to:CGPoint(x:x,y:0)); lines.addLine(to:CGPoint(x:x,y:bounds.height))
                    }
                    for i in -h...h {
                        let y=center.y+CGFloat(i)*spacing
                        lines.move(to:CGPoint(x:0,y:y)); lines.addLine(to:CGPoint(x:bounds.width,y:y))
                    }
                    context.stroke(lines,with:.color(.white.opacity(0.05)),lineWidth:0.75)
                }.mask(RadialGradient(colors:[.white,.white.opacity(0)],center:.center,startRadius:radius*0.7,endRadius:radius*5))
                Image(systemName:kind == .model ? "cube" : kind == .wrist ? "viewfinder" : "camera.aperture")
                    .symbolRenderingMode(.hierarchical)
                    .font(.system(size:radius,weight:.light)).foregroundStyle(.white.opacity(0.68))
                    .frame(width:radius*2,height:radius*2)
                    .background(.white.opacity(0.045),in:Circle())
                    .overlay(Circle().strokeBorder(.white.opacity(0.10),lineWidth:0.6))
            }.frame(width:size.width,height:size.height)
        }.accessibilityHidden(true)
    }
}

/// Pointer gestures change the local model viewpoint. No control command or station access.
private struct ModelOrbit:NSViewRepresentable {
    let feed:CameraFeed
    func makeNSView(context:Context)->OrbitSurface {
        let view=OrbitSurface()
        view.feed=feed
        return view
    }
    func updateNSView(_ view:OrbitSurface,context:Context){view.feed=feed}
    final class OrbitSurface:NSView {
        weak var feed:CameraFeed?
        private var last=NSPoint.zero
        private var extent:CGSize {
            let w=max(1,min(bounds.width,bounds.height*4/3))
            return CGSize(width:w,height:w*0.75)
        }
        private func pan(_ dx:Double,_ dy:Double) {
            let size=extent
            feed?.adjustModel{$0.pan(dx:dx/size.width,dy:dy/size.height)}
        }
        private func zoom(_ scale:Double,_ event:NSEvent) {
            let p=convert(event.locationInWindow,from:nil)
            let point=CGPoint(x:(p.x-bounds.midX)/extent.width,y:(bounds.midY-p.y)/extent.height)
            feed?.adjustModel{$0.magnify(scale,at:point)}
        }
        override func acceptsFirstMouse(for event:NSEvent?)->Bool {true}
        override func resetCursorRects(){addCursorRect(bounds,cursor:.openHand)}
        override func mouseDown(with event:NSEvent){
            if event.clickCount==2 {feed?.resetModelView()}
            last=event.locationInWindow
        }
        override func mouseDragged(with event:NSEvent){
            guard let feed,event.clickCount<2 else{return}
            let p=event.locationInWindow
            let dx=p.x-last.x,dy=p.y-last.y
            last=p
            if event.modifierFlags.contains(.shift) {pan(dx,-dy)}
            else {feed.adjustModel{$0.rotate(dx:dx,dy:dy)}}
        }
        override func otherMouseDown(with event:NSEvent){last=event.locationInWindow}
        override func otherMouseDragged(with event:NSEvent){
            let p=event.locationInWindow
            pan(p.x-last.x,last.y-p.y);last=p
        }
        override func magnify(with event:NSEvent){
            if event.magnification != 0 {zoom(max(0.1,1+event.magnification),event)}
        }
        override func scrollWheel(with event:NSEvent){
            let x=event.scrollingDeltaX,y=event.scrollingDeltaY
            guard x != 0 || y != 0 else{return}
            if event.hasPreciseScrollingDeltas && !event.modifierFlags.contains(.command) {
                pan(x,y)
            } else {zoom(exp(max(-0.4,min(0.4,y*(event.hasPreciseScrollingDeltas ? 0.008:0.12)))),event)}
        }
    }
}
