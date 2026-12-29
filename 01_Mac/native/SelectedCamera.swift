import Foundation
import AVFoundation
import CoreImage
import Darwin
import ImageIO

func err(_ msg:String, _ code:Int32) -> Never {
    FileHandle.standardError.write(Data((msg+"\n").utf8)); exit(code)
}
signal(SIGPIPE, SIG_IGN)
let external = AVCaptureDevice.DiscoverySession(deviceTypes:[.external],mediaType:.video,position:.unspecified).devices
// This separate helper accepts only an exact hardware ID selected by the operator.
let scene=CommandLine.arguments.contains("--scene")
guard let id=CommandLine.arguments.first(where:{$0.hasPrefix("--device=")})?.dropFirst(9),
      !id.isEmpty else {err("MISSING_DEVICE_ID",2)}
let matched=external.filter {$0.uniqueID==String(id)}
guard matched.count==1, let dev=matched.first else {
    err(matched.isEmpty ? "NO_DEVICE" : "AMBIGUOUS",2)
}
if AVCaptureDevice.authorizationStatus(for:.video) == .notDetermined {
    let answered=DispatchSemaphore(value:0)
    AVCaptureDevice.requestAccess(for:.video){ _ in answered.signal() }
    if answered.wait(timeout:.now()+25) != .success {err("PERMISSION_WAIT",3)}
}
guard AVCaptureDevice.authorizationStatus(for:.video) == .authorized else {err("DENIED",3)}
final class Frames:NSObject,AVCaptureVideoDataOutputSampleBufferDelegate {
    weak var captureSession:AVCaptureSession?
    let tty=FileHandle.standardOutput
    var previousStamp:UInt64=0
    let ci=CIContext(options:[.useSoftwareRenderer:true])
    var seq:UInt32=0
    let probe=CommandLine.arguments.contains("--probe")
    let timedStream=CommandLine.arguments.contains("--timed-stream")
    func captureOutput(_ output:AVCaptureOutput,didOutput b:CMSampleBuffer,from c:AVCaptureConnection) {
        let delivered=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        guard let pix=CMSampleBufferGetImageBuffer(b) else{return}
        var sampledAt=delivered
        if timedStream {
            // PTS is expressed in the session clock. Transfer its measured
            // age to the workbench monotonic clock, never assume a fixed lag.
            guard let clock=captureSession?.synchronizationClock else {return}
            let pts=CMSampleBufferGetPresentationTimeStamp(b)
            guard pts.isValid && pts.isNumeric else {return}
            let host=CMClockGetHostTimeClock()
            let hostPTS=CMSyncConvertTime(pts,from:clock,to:host)
            let hostNow=CMClockGetTime(host)
            let ts=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let age=CMTimeGetSeconds(CMTimeSubtract(hostNow,hostPTS))
            guard age.isFinite, age>=0.0, age<0.38, Double(ts)>age*1e9 else {return}
            sampledAt=ts-UInt64((age*1e9).rounded())
            guard sampledAt>previousStamp else {return}
            previousStamp=sampledAt
        }
        let src=CIImage(cvPixelBuffer:pix)
        guard src.extent.width==(scene ? 640:1920) && src.extent.height==(scene ? 480:1080) else {err("FORMAT_MISMATCH",6)}
        let im=src
        guard let jpg=ci.jpegRepresentation(of:im,colorSpace:CGColorSpaceCreateDeviceRGB(),
            options:[CIImageRepresentationOption(rawValue:kCGImageDestinationLossyCompressionQuality as String):0.95]),
            jpg.count<5_000_000 else{return}
        seq &+= 1
        var size=UInt32(jpg.count).bigEndian
        let sequence=seq & 0x7fff_ffff
        var mark=(timedStream ? sequence | 0x8000_0000 : sequence).bigEndian
        do {
            try tty.write(contentsOf:Data(bytes:&size,count:4))
            try tty.write(contentsOf:Data(bytes:&mark,count:4))
            if timedStream {
                var timestamp=sampledAt.bigEndian
                try tty.write(contentsOf:Data(bytes:&timestamp,count:8))
            }
            try tty.write(contentsOf:jpg)
        } catch {exit(8)}
        if probe && seq>=12 {exit(0)}
    }
}
let frames=Frames()
let s=AVCaptureSession()
frames.captureSession=s
s.beginConfiguration()

do {
    let input=try AVCaptureDeviceInput(device:dev)
    guard s.canAddInput(input) else {err("BUSY",4)}
    s.addInput(input)
} catch {err("BUSY",4)}
let preset:AVCaptureSession.Preset = scene ? .vga640x480 : .hd1920x1080
guard s.canSetSessionPreset(preset) else {err("UNSUPPORTED_FORMAT",6)}
s.sessionPreset = preset
let output=AVCaptureVideoDataOutput()
output.videoSettings=[kCVPixelBufferPixelFormatTypeKey as String:kCVPixelFormatType_32BGRA]
output.alwaysDiscardsLateVideoFrames=true
let queue=DispatchQueue(label:"local.r1.wrist.frames",qos:.utility)
output.setSampleBufferDelegate(frames,queue:queue)
guard s.canAddOutput(output) else {err("BUSY",5)}
s.addOutput(output)
s.commitConfiguration()
// Preserve the negotiated 1080p format. Some USB modes do not support 30 Hz.
if dev.activeFormat.videoSupportedFrameRateRanges.contains(where: {
    $0.minFrameRate <= 30 && 30 <= $0.maxFrameRate
}) {
    do {
        try dev.lockForConfiguration()
        defer { dev.unlockForConfiguration() }
        let interval = CMTime(value: 1, timescale: 30)
        dev.activeVideoMinFrameDuration = interval
        dev.activeVideoMaxFrameDuration = interval
    } catch {
        FileHandle.standardError.write(Data("Using negotiated camera timing\n".utf8))
    }
}
s.startRunning()
guard s.isRunning else {err("BUSY",5)}
RunLoop.current.run()
