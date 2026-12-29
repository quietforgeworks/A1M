import AppKit
import Observation
import ImageIO
import simd
import Combine

private final class DecodedSet: @unchecked Sendable {
    private let lock=NSLock()
    private var images=[String:CGImage]()
    func set(_ key:String,_ image:CGImage) {lock.withLock {images[key]=image}}
    func snapshot()->[String:CGImage] {lock.withLock {images}}
}

/// Keep pixel swaps out of SwiftUI's layout pass. Only the transition to
/// and from an empty surface (or a size change) needs to invalidate layout.
@MainActor @Observable final class FrameChannel {
    @ObservationIgnored let pixels=CurrentValueSubject<CGImage?,Never>(nil)
    private(set) var size:CGSize?
    @ObservationIgnored private(set) var image:NSImage?
    private(set) var captureNS:Int64?
    func publish(_ cg:CGImage?,stamp:Int64?=nil) {
        let next=cg == nil ? nil:stamp
        if captureNS != next {captureNS=next}
        guard let cg else {
            if size != nil {size=nil;image=nil;pixels.send(nil)}
            return
        }
        let dimensions=CGSize(width:cg.width,height:cg.height)
        if size != dimensions {size=dimensions}
        image=NSImage(cgImage:cg,size:dimensions)
        pixels.send(cg)
    }
}

/// A single serial render clock. A slow draw skips a tick instead of
/// queuing old inputs or asking the main run loop to time the next frame.
private final class ModelClock: @unchecked Sendable {
    struct Packet:Equatable,Sendable {
        var pose=[Double]()
        var stamp:Int64=0
        var viewpoint=ModelViewpoint()
        var generation=0
        var note="参考模型",source="",live=false
    }
    private let queue=DispatchQueue(label:"workbench.model",qos:.userInitiated)
    private let timer:DispatchSourceTimer
    private let lock=NSLock()
    private var incoming:Packet?
    private var result:(Packet,CGImage?)?
    private var deliveryScheduled=false
    private var current:Packet?
    // Render-queue only. Never reuse pixels across sessions, viewpoints or poses.
    private var raster:(Int,ModelViewpoint,[Double],CGImage)?
    private var lastChange=0.0, start=0.0, interval=0.0
    private var cadence=0.0
    private var fromPose=[Double]()
    private var interpolating=false
    private let display:@MainActor @Sendable (Packet,CGImage?)->Void
    init(_ display:@escaping @MainActor @Sendable (Packet,CGImage?)->Void) {
        self.display=display
        timer=DispatchSource.makeTimerSource(queue:queue)
        timer.schedule(deadline:.now(),repeating:.nanoseconds(16_666_667),leeway:.milliseconds(1))
        timer.setEventHandler { [weak self] in self?.tick() }
        timer.resume()
    }
    deinit {timer.cancel()}
    func submit(_ packet:Packet) {lock.withLock {incoming=packet}}
    private func tick() {
        let next=lock.withLock {let value=incoming;incoming=nil;return value}
        guard interpolating || (next != nil && next != current) else{return}
        let now=ProcessInfo.processInfo.systemUptime
        if let next,next.pose != current?.pose || next.generation != current?.generation {
            let previous=current.map{drawPose(now,$0.pose)} ?? []
            let dt=now-lastChange
            let global=next.pose.count>=39
            let continuous=next.generation==current?.generation && !next.pose.isEmpty &&
                previous.count==next.pose.count && dt>0 && dt<0.34
            // Never extrapolate past the most recent measured pose.
            cadence=continuous ? max(dt,cadence-1.0/60.0):0
            interval=continuous ? min(0.055,cadence+0.004):0
            fromPose=previous
            // Visibility transitions must not move a target through the
            // origin. They may coincide with a perfectly continuous arm move.
            if continuous && global && (previous[36]==0 || next.pose[36]==0) {
                fromPose.replaceSubrange(27..<36,with:next.pose[27..<36])
            }
            start=now;lastChange=now
        }
        if let next {current=next}
        guard let packet=current else{return}
        let time=now+1.0/60.0
        interpolating=time<start+interval
        let pose=drawPose(time,packet.pose)
        let bitmap:CGImage?
        if let cached=raster,cached.0==packet.generation,cached.1==packet.viewpoint,cached.2==pose {
            bitmap=cached.3
        } else {
            bitmap=ModelRenderer.render(pose,packet.viewpoint)
            if let bitmap {raster=(packet.generation,packet.viewpoint,pose,bitmap)}
        }
        let schedule=lock.withLock {
            result=(packet,bitmap)
            guard !deliveryScheduled else{return false}
            deliveryScheduled=true
            return true
        }
        if schedule {
            DispatchQueue.main.async { [weak self] in
                guard let self else{return}
                let completed=self.lock.withLock {
                    let pair=self.result;self.result=nil;self.deliveryScheduled=false
                    return pair
                }
                if let completed {self.display(completed.0,completed.1)}
            }
        }
    }
    private func drawPose(_ now:Double,_ goal:[Double])->[Double] {
        let a=fromPose
        guard interval>0,now-start<interval,a.count==goal.count,!goal.isEmpty else{return goal}
        let u=min(1.0,max(0.0,(now-start)/interval))
        var v=zip(a,goal).map{$0+u*($1-$0)}
        func basis(_ x:[Double],_ k:Int)->simd_quatd {
            func col(_ j:Int)->SIMD3<Double>{SIMD3(x[j],x[j+1],x[j+2])}
            return simd_quatd(simd_double3x3(col(k),col(k+3),col(k+6)))
        }
        func rotate(_ i:Int) {
            let m=simd_double3x3(simd_slerp(basis(a,i),basis(goal,i),u))
            for j in 0..<3 {for k in 0..<3 {v[i+j*3+k]=m[j][k]}}
        }
        if goal.count>=39 {
            ModelRenderer.rebuild(&v,from:a,to:goal,fraction:u)
            v[36]=goal[36];v[37]=goal[37]
            if goal.count==55 {rotate(46)}
        } else {
            v[13]=goal[13];rotate(3)
            if goal.count>=27 {rotate(17)}
        }
        return v
    }
}

/// Independent of the operator/session model. Preview updates never trigger commands.
@MainActor @Observable final class CameraFeed {
    @ObservationIgnored private let decoder=DispatchQueue(label:"workbench.jpeg",qos:.userInitiated)
    let sceneFrames=FrameChannel(),wristFrames=FrameChannel(),detailFrames=FrameChannel(),modelFrames=FrameChannel()
    var scene:NSImage? {sceneFrames.image}
    var wrist:NSImage? {wristFrames.image}
    var wristDetail:NSImage? {detailFrames.image}
    var model:NSImage? {modelFrames.image}
    var wristROI:CGRect?
    var wristDetailBounds:CGRect?
    @ObservationIgnored private var modelViews=ModelViews()
    private(set) var modelFocus=ModelFocus.automatic
    private(set) var waitingForWrist=false
    var modelViewpoint:ModelViewpoint {modelViews.viewpoint}
    @ObservationIgnored private var pending=ModelClock.Packet()
    @ObservationIgnored private lazy var clock=ModelClock { [weak self] packet,cg in
        guard let self,self.generation==packet.generation,
              self.pending.pose.count==packet.pose.count else{return}
        guard let cg else{return}
        if self.modelFrames.pixels.value !== cg {self.modelFrames.publish(cg)}
        if packet.stamp>self.lastStamp {
            self.lastStamp=packet.stamp
            self.poseCount+=1
        }
        if self.modelPose != packet.pose {self.modelPose=packet.pose}
        let source=packet.source
        let live=packet.live
        let note=packet.note
        if self.modelSource != source {self.modelSource=source}
        if self.modelLive != live {self.modelLive=live}
        if self.modelNote != note {self.modelNote=note}
    }
    init() {refreshModel()}
    @ObservationIgnored private var poseStart=ProcessInfo.processInfo.systemUptime
    @ObservationIgnored private var poseCount=0
    @ObservationIgnored private var lastStamp:Int64=0
    var poseHz=0
    func updatePose(_ fields:[String:Any]) {
        pending.stamp=(fields["poseTick"] as? NSNumber)?.int64Value ?? 0
        modelViews.update(fields)
        refreshModel()
    }
    func refreshModel() {
        let sample=modelViews.sample
        pending.pose=sample?.pose ?? []
        pending.note=sample?.note ?? "参考模型"
        pending.source=sample?.source ?? ""
        pending.live=sample?.live ?? false
        if modelFocus != modelViews.focus {modelFocus=modelViews.focus}
        let waiting=modelViews.focus == .wrist && !modelViews.close
        if waiting != waitingForWrist {waitingForWrist=waiting}
        if modelViews.close && modelViews.held {pending.note="短时保留  ·  "+pending.note}
        pending.generation=generation
        pending.viewpoint=modelViews.viewpoint
        clock.submit(pending)
    }
    func selectModelFocus(_ mode:ModelFocus){modelViews.choose(mode);refreshModel()}
    func adjustModel(_ change:(inout ModelViewpoint)->Void){modelViews.adjust(change);refreshModel()}
    func resetModelView(){modelViews.reset();refreshModel()}
    var modelNote = ""
    var modelLive = false
    var modelSource = ""
    var modelPose: [Double] = []
    var aiPreview=true
    @ObservationIgnored var switchAI:((Bool)->Bool)?
    func toggleAI(){
        if switchAI?(!aiPreview)==true {aiPreview.toggle()}
    }
    var sceneNote = ""
    var wristNote = ""
    var sequence: Int?
    var visionMs: Double?
    @ObservationIgnored private var lastFrame: Date?
    @ObservationIgnored private var decoding=false
    @ObservationIgnored private var waiting:([String:Any],Date)?
    @ObservationIgnored private var generation=0

    func update(_ fields:[String:Any]) {
        if fields["scene"] == nil && fields["wrist"] == nil && fields["wristDetail"] == nil {
            clear()
            return
        }
        if fields["modelPose"] != nil {updatePose(fields)}
        waiting=(fields,Date())
        decodeLatest()
    }

    // One frame set in flight, one replaceable pending set. Never block
    // feedback or button actions on JPEG decompression.
    private func decodeLatest() {
        guard !decoding,let (fields,received)=waiting else{return}
        waiting=nil
        decoding=true
        let token=generation
        decoder.async { [weak self] in
            let decoded=DecodedSet()
            let keys=["scene","wrist","wristDetail"]
            DispatchQueue.concurrentPerform(iterations:keys.count) { index in
                let key=keys[index]
                guard let text=fields[key] as? String,let data=Data(base64Encoded:text),
                      let source=CGImageSourceCreateWithData(data as CFData,nil),
                      let cg=CGImageSourceCreateImageAtIndex(source,0,
                          [kCGImageSourceShouldCacheImmediately:true] as CFDictionary) else{return}
                decoded.set(key,cg)
            }
            let images=decoded.snapshot()
            DispatchQueue.main.async { [weak self] in
                guard let self else{return}
                self.decoding=false
                if token==self.generation && Date().timeIntervalSince(received)<1 {
                    self.apply(fields,images,received)
                }
                self.decodeLatest()
            }
        }
    }
    private func apply(_ fields:[String:Any],_ images:[String:CGImage],_ received:Date) {
        lastFrame=received
        if let v=fields["wristROI"] as? [Double], v.count==4,v.allSatisfy({$0.isFinite && $0>=0 && $0<=1}),
            v[2]>0,v[3]>0 {wristROI=CGRect(x:v[0],y:v[1],width:v[2],height:v[3])}
        else {wristROI=nil}
        if let v=fields["wristDetailBounds"] as? [Double],v.count==4,v.allSatisfy({$0.isFinite && $0>=0 && $0<=1}),
           v[2]>0,v[3]>0,let image=images["wristDetail"] {
            wristDetailBounds=CGRect(x:v[0],y:v[1],width:v[2],height:v[3])
            detailFrames.publish(image)
        } else {wristDetailBounds=nil;detailFrames.publish(nil)}
        sceneFrames.publish(images["scene"],stamp:(fields["sceneNS"] as? NSNumber)?.int64Value)
        wristFrames.publish(images["wrist"],stamp:(fields["wristNS"] as? NSNumber)?.int64Value)
        sceneNote=fields["sceneNote"] as? String ?? ""
        wristNote=fields["wristNote"] as? String ?? ""
        sequence=fields["sequence"] as? Int
        if received.timeIntervalSince(lastMetric) >= 0.25 {
            visionMs=fields["visionMs"] as? Double
            lastMetric=received
        }
    }
    @ObservationIgnored private var lastMetric=Date.distantPast
    func expire() {
        let now=ProcessInfo.processInfo.systemUptime
        let elapsed=now-poseStart
        if elapsed>=1 {
            poseHz=Int((Double(poseCount)/elapsed).rounded())
            poseCount=0;poseStart=now
        }
        if let lastFrame,Date().timeIntervalSince(lastFrame)>1 {
            // Missing JPEG frames have no authority over the pose channel.
            self.lastFrame=nil
            sceneFrames.publish(nil);wristFrames.publish(nil);detailFrames.publish(nil)
            wristROI=nil;wristDetailBounds=nil;visionMs=nil
        }
    }
    func clear() {
        poseCount=0;poseHz=0;lastStamp=0;poseStart=ProcessInfo.processInfo.systemUptime
        generation &+= 1;waiting=nil;lastMetric = .distantPast
        lastFrame=nil;sceneFrames.publish(nil);wristFrames.publish(nil);wristROI=nil
        detailFrames.publish(nil);wristDetailBounds=nil;sequence=nil;visionMs=nil
        sceneNote="";wristNote="";modelPose=[];modelNote="参考模型";modelLive=false;modelSource=""
        modelFrames.publish(nil)
        modelViews.update([:])
        pending=ModelClock.Packet()
        refreshModel()
    }
}
