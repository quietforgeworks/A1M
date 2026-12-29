import SwiftUI
import AppKit

/// These samples are rendered from the printable A4 page for UI tests only.
/// No camera or motor can be opened through a verifying Station.
@MainActor enum CameraCalibrationCheck {
    static let stamp:Int64=259_110_600_000_000
    static func board(_ file:URL,_ wrist:Bool)->(CGImage,[Double])? {
        guard let pdf=CGPDFDocument(file as CFURL),let page=pdf.page(at:1) else{return nil}
        let w=wrist ? 1920:1280,h=wrist ? 1080:960
        guard let context=CGContext(data:nil,width:w,height:h,bitsPerComponent:8,bytesPerRow:w*4,
                  space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGImageAlphaInfo.premultipliedLast.rawValue) else{return nil}
        let width=CGFloat(w),height=CGFloat(h)
        let paper=page.getBoxRect(.mediaBox)
        let scale=min(width/paper.width,height/paper.height)*(wrist ? 0.70:0.79)
        context.setFillColor(CGColor(red:0.18,green:0.22,blue:0.27,alpha:1))
        context.fill(CGRect(x:0,y:0,width:width,height:height))
        context.translateBy(x:width*(wrist ? 0.61:0.47),y:height*(wrist ? 0.46:0.52))
        context.rotate(by:wrist ? -0.12:0.075)
        context.scaleBy(x:scale,y:scale)
        context.translateBy(x:-paper.midX,y:-paper.midY)
        context.setFillColor(CGColor(gray:1,alpha:1))
        context.fill(paper)
        context.drawPDFPage(page)
        let corners=[CGPoint(x:22.5,y:21),CGPoint(x:274.5,y:21),CGPoint(x:274.5,y:189),CGPoint(x:22.5,y:189)]
        var p=[Double]()
        for c in corners {
            let xy=CGPoint(x:paper.width*c.x/297,y:paper.height*(1-c.y/210)).applying(context.ctm)
            p += [Double(xy.x/width),Double(1-xy.y/height)]
        }
        guard let image=context.makeImage() else{return nil}
        return (image,p)
    }

    static func sample(_ wrist:Bool,polygon:[Double],finished:Bool)->[String:Any] {
        let cells=wrist ? [true,true,false,true,true,true,false,true,false]:
                          [true,true,true,false,true,true,true,true,true]
        var d:[String:Any]=["state":finished ? "saved":"collecting","width":wrist ? 1920:1280,
            "height":wrist ? 1080:960,"calibrated":finished,"source":finished ? "local":"bundle",
            "accepted":finished ? 20:wrist ? 10:16,"required":18,"stampNS":stamp,"corners":40,
            "hint":finished ? "样例已完成留出验证。":wrist ? "请将纸板移至右上角，并向后倾斜。":"请补拍左侧，保持整张标板可见。",
            "coverage":finished ? 1.0:wrist ? 6.0/9.0:8.0/9.0,"polygon":polygon,"cells":finished ? Array(repeating:true,count:9):cells]
        if finished {
            d["trainingViews"]=16;d["holdoutViews"]=4;d["rmsPx"]=0.246
            d["holdoutPx"]=0.313;d["holdoutP95Px"]=0.548
        }
        return d
    }

    static func run()->Int {
        var n=0
        func check(_ condition:Bool) {precondition(condition);n+=1}
        let s=Station(verifying:true)
        s.receive(["online":true])
        s.page = .calibration;s.calibrationTab = .camera
        check(!s.connected && !s.busy && !s.canStartCamera)
        check(s.boardFile.lastPathComponent=="R1-A4-01.pdf")
        check(s.cameraMethod == .tour && s.cameraMethod.cameras == [.both,.wrist])
        s.cameras=true
        check(!s.canStartCamera && s.cameraRequest["tour"] as? Bool==true)
        let arm=Station(verifying:true)
        arm.online=true
        LineCheck.connectedFixture(arm)
        arm.cameras=true
        arm.page = .calibration;arm.calibrationTab = .camera
        check(arm.canStartCamera && arm.manual && !arm.busy)
        arm.cameraSelection = .wrist
        let request=arm.command("cameraCalibrate",arm.cameraRequest)
        check(request["tour"] as? Bool==true && request["mode"] as? String=="wrist")
        arm.startCameraCalibration()
        check(!arm.busy && arm.action.isEmpty)
        arm.cameraSelection = .scene
        check(!arm.canStartCamera)
        arm.cameraSelection = .both
        arm.fresh=false
        check(!arm.canStartCamera)
        arm.fresh=true;arm.owner="paused"
        check(!arm.canStartCamera)
        arm.owner="manual";arm.stopUnconfirmed=true
        check(!arm.canStartCamera)
        arm.stopUnconfirmed=false;arm.busy=true;arm.action="cameraCalibrate"
        arm.receive(["cameraStatus":["running":true,"mode":"wrist","tour":true,
            "tourStep":4,"tourTotal":12,"tourNote":"测试拍摄位"] as [String:Any]])
        check(arm.cameraReport.tourProgress=="巡拍 4 / 12" && arm.cameraSelection == .wrist)
        check(CameraMethod.tour.instruction.contains("结束返回巡拍高位"))
        arm.cameraMethod = .board
        arm.receive(["cameraStatus":["state":"collecting","running":true,"mode":"both","fixed":true,
            "tourStep":1,"tourTotal":24,"tourNote":"正在自动升高至巡拍高位"] as [String:Any]])
        check(arm.cameraMethod == .tour && arm.cameraReport.liveMessage=="正在自动升高至巡拍高位")
        check(arm.cameraRequest["tour"] as? Bool==true && arm.stopCommand=="cameraStop")
        arm.receive(["cameraStatus":["state":"fitting","running":true,"fixed":true,"mode":"wrist",
            "tourNote":"上一巡拍位","message":"正在拟合"] as [String:Any]])
        check(arm.cameraReport.liveMessage=="正在拟合")
        arm.receive(["cameraStatus":["state":"failed","running":false,"fixed":true,
            "tourNote":"正在返回巡拍高位","message":"腕部相机画面中断"] as [String:Any]])
        check(arm.cameraReport.liveMessage=="腕部相机画面中断" && !arm.cameraReport.isRunning)
        let stopped=CameraCalibrationReport.decode(["state":"cancelled","running":true,"tour":true,
            "tourNote":"上一巡拍位","message":"停止回执"] as [String:Any])
        check(stopped?.activeTour==nil && stopped?.liveMessage=="停止回执")
        let fixedScene=CameraCalibrationReport.decode(["mode":"scene","running":true,"fixed":true] as [String:Any])
        check(fixedScene?.activeTour==false)
        let manual=CameraCalibrationReport.decode(["running":true,"tour":false,"fixed":true] as [String:Any])
        check(manual?.activeTour==false)
        arm.page = .manual
        check(arm.stopCommand=="cameraStop" && !arm.canGoInitial && !arm.canStartLine)
        s.cameraMethod = .board
        check(s.canStartCamera && !s.manual && !s.canEnable)
        for camera in CalibrationCamera.allCases {
            s.cameraSelection=camera
            let packet=s.command("cameraCalibrate",s.cameraRequest)
            check(packet["tour"] as? Bool==false)
            check(packet["action"] as? String=="cameraCalibrate" && packet["mode"] as? String==camera.rawValue)
            s.startCameraCalibration()
            check(!s.busy && s.action.isEmpty)
        }
        s.busy=true;s.action="usbInsert"
        check(!s.canStartCamera && !s.canRestoreCamera)
        s.action="cameraCalibrate"
        s.calibrationTab = .motion
        check(!s.canStartLine && s.stopCommand=="cameraStop" && s.canStop)
        s.page = .manual
        check(s.cameraCollecting && !s.canStartCamera)
        s.stop()
        check(s.action=="cameraCalibrate")
        let poly:[Double]=[0.1,0.1,0.8,0.1,0.8,0.8,0.1,0.8]
        s.receive(["cameraStatus":["state":"collecting","running":true,"mode":"both","progress":0.25,
                   "scene":sample(false,polygon:poly,finished:false)] as [String:Any]])
        let frame=s.cameraReport.scene!
        check(s.cameraSelection == .both && frame.regions==["左侧"] && frame.vertices.count==4)
        let image=CGSize(width:1280,height:960),bounds=CGSize(width:500,height:300)
        let points=frame.displayVertices(stamp:stamp,imageSize:image,bounds:bounds)
        check(points.first==CGPoint(x:90,y:30))
        check(frame.displayVertices(stamp:stamp-1,imageSize:image,bounds:bounds).isEmpty)
        check(frame.displayVertices(stamp:nil,imageSize:image,bounds:bounds).isEmpty)
        check(frame.displayVertices(stamp:stamp,imageSize:CGSize(width:1920,height:1080),bounds:bounds).isEmpty)
        check(CameraSample(polygon:[1,2,3]).vertices.isEmpty)
        check(CameraSample(polygon:[0,0,0,1,1,1,1,Double.nan]).vertices.isEmpty)
        s.receive(["cameraStatus":["state":"saved","running":false,"canRestore":true,
                   "wrist":sample(true,polygon:[],finished:true)] as [String:Any],"done":true])
        s.cameras=false
        check(!s.busy && !s.canStartCamera && s.canRestoreCamera)
        check(s.cameraReport.wrist?.holdoutPx==0.313 && s.cameraReport.wrist?.holdoutViews==4)
        check(s.command("cameraRestore")["mode"]==nil)
        s.restoreCameraCalibration()
        check(!s.busy)
        s.ai=true
        check(!s.canStartCamera && !s.canRestoreCamera)
        s.cameraSelection = .scene
        s.cameraMethod = .tour
        check(s.cameraSelection == .both && !s.busy)
        return n
    }

    static func populate(_ s:Station,finished:Bool,tour:Bool=false)->Bool {
        precondition(s.verifying)
        guard let (a,ap)=board(s.boardFile,false),let (b,bp)=board(s.boardFile,true) else{return false}
        s.cameras=true
        s.busy = !finished
        s.action=finished ? "":"cameraCalibrate"
        s.camerasView.sceneFrames.publish(a,stamp:stamp)
        s.camerasView.wristFrames.publish(b,stamp:stamp)
        var status:[String:Any]=[
            "tour":tour,
            "running":!finished,"state":finished ? "saved":"collecting","mode":"both",
            "progress":finished ? 1.0:0.56,"canRestore":finished,
            "message":"界面自检样例，画面来自标板 PDF，未连接设备。",
            "scene":sample(false,polygon:ap,finished:finished),
            "wrist":sample(true,polygon:bp,finished:finished)]
        if tour {
            var w=sample(true,polygon:bp,finished:finished)
            w["hint"]="正在变换腕部视角，请保持桌面标板固定。"
            status["wrist"]=w
            status["tourStep"]=7;status["tourTotal"]=20
            status["tourNote"]="界面自检样例 · 正在巡拍，结束返回巡拍高位。未连接设备。"
        }
        s.receive(["cameraStatus":status])
        return true
    }
}

