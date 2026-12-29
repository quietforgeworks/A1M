import AppKit

/// Normalized viewport coordinates are local to the renderer. A frame change,
/// a main-window resize and a switch between cameras leave these intact.
struct ModelViewpoint: Equatable, Sendable {
    private(set) var yaw=0.0, pitch=0.0, zoom=1.0, panX=0.0, panY=0.0
    var unregisteredGrip=false

    mutating func rotate(dx:Double,dy:Double) {
        guard dx.isFinite,dy.isFinite else{return}
        yaw=(yaw+dx*0.48).truncatingRemainder(dividingBy:360)
        pitch=min(47,max(-24,pitch+dy*0.32))
    }
    mutating func pan(dx:Double,dy:Double) {
        guard dx.isFinite,dy.isFinite else{return}
        let limit=min(4.5,zoom*0.52+0.20)
        panX=max(-limit,min(limit,panX+dx))
        panY=max(-limit,min(limit,panY+dy))
    }
    mutating func magnify(_ multiplier:Double,at anchor:CGPoint) {
        guard multiplier>0,multiplier.isFinite,anchor.x.isFinite,anchor.y.isFinite else{return}
        let next=max(0.35,min(8,zoom*multiplier))
        let ratio=next/zoom
        zoom=next
        pan(dx:(panX-anchor.x)*(ratio-1),dy:(panY-anchor.y)*(ratio-1))
    }
}

enum ModelFocus:String,CaseIterable {
    case automatic="自动",world="全局",wrist="腕部"
    var icon:String {
        switch self {
        case .automatic:return "scope"
        case .world:return "cube"
        case .wrist:return "viewfinder"
        }
    }
}

/// Swift owns the two camera transforms. Only the vision stream supplies poses
/// and decides whether an automatically held close-up is still trustworthy.
struct ModelViews {
    struct Sample {
        var pose:[Double]
        var source:String
        var note:String
        var live:Bool
        var unregisteredGrip:Bool
        init?(_ fields:[String:Any],prefix:String) {
            guard var v=fields[prefix+"Pose"] as? [Double],
                [14,27,35,39,46,55].contains(v.count),v.allSatisfy(\.isFinite) else{return nil}
            // Older wrist packets referenced the cable's nominal +3.08 mm
            // cross-axis offset. New packets carry the physical pad centre.
            if (v.count==27 || v.count==35),fields[prefix+"PadCentered"] as? Bool != true {
                for i in 0..<3 {v[14+i]-=3.08*v[17+i]}
            }
            if v.count==27,let marks=fields[prefix+"Marks"] as? [Double],marks.count==8,
               marks.allSatisfy({$0.isFinite && abs($0)<22}) {v+=marks}
            pose=v
            source=fields[prefix+"Source"] as? String ?? ""
            note=fields[prefix+"Note"] as? String ?? ""
            live=fields[prefix+"Live"] as? Bool == true
            let gripping=(v.count>=27 && v.count<39) || (v.count>=39 && (v[37]==1 || v[37]==4))
            unregisteredGrip=gripping && fields[prefix+"GripRegistered"] as? Bool == false
            if unregisteredGrip && !note.contains("夹指未配准") {
                note+=(note.isEmpty ? "":"  ·  ")+"夹指未配准"
            }
        }
        var close:Bool {pose.count<39}
    }
    private(set) var focus=ModelFocus.automatic
    private(set) var overall=ModelViewpoint()
    private(set) var detail=ModelViewpoint()
    private var world:Sample?
    private var wrist:Sample?
    private var preferWrist=false
    private(set) var held=false
    var close:Bool {wrist != nil && (focus == .wrist || (focus == .automatic && preferWrist))}
    var sample:Sample? {close ? wrist:world}
    var viewpoint:ModelViewpoint {
        var view=close ? detail:overall
        view.unregisteredGrip=sample?.unregisteredGrip ?? false
        return view
    }
    mutating func update(_ fields:[String:Any]) {
        let primary=Sample(fields,prefix:"model")
        world=primary?.close == false ? primary:Sample(fields,prefix:"modelWorld")
        wrist=primary?.close == true ? primary:Sample(fields,prefix:"modelClose")
        if world?.close == true {world=nil}
        if wrist?.close == false {wrist=nil}
        preferWrist=(fields["modelWristCloseup"] as? Bool ?? (primary?.close == true)) || world==nil
        held=fields["modelWristHeld"] as? Bool == true
        if held {wrist?.live=false}
    }
    mutating func choose(_ mode:ModelFocus) {focus=mode}
    mutating func adjust(_ change:(inout ModelViewpoint)->Void) {
        if close {change(&detail);focus = .wrist}
        else {change(&overall);focus = .world}
    }
    mutating func reset() {
        if close {detail=ModelViewpoint()} else {overall=ModelViewpoint()}
    }
}
