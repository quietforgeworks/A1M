import SwiftUI

extension Station {
    var commandSummary:String {
        let feed=min(preferences.feed,effectiveSpeed ?? preferences.feed)
        let cap=min(preferences.insertCap,effectiveCap ?? preferences.insertCap)
        return (activeController?.title ?? "未连接")+" · "+String(format:"%.2g× · 入孔上限 %.2g mm/s",feed,cap)
    }
}

struct FieldCheck:View {
    @Bindable var s:Station
    private func item(_ title:String,_ passed:Bool,_ text:String)->some View {
        HStack(alignment:.firstTextBaseline,spacing:9){
            Image(systemName:passed ? "checkmark.circle.fill":"circle.dashed")
                .foregroundStyle(passed ? Color.green:Color.secondary)
            Text(title).frame(width:82,alignment:.leading)
            Text(text).textSelection(.enabled).foregroundStyle(.secondary)
                .fixedSize(horizontal:false,vertical:true)
            Spacer(minLength:0)
        }
    }
    var body:some View {
        VStack(alignment:.leading,spacing:13){
            HStack{Text("A1M 实机检查").font(.headline); Spacer()
                Button("关闭"){s.showFieldCheck=false}
            }
            item("本机驱动",s.nativeAvailable,s.nativeAvailable ? "原生驱动已加载":"未加载或硬件访问已禁用")
            item("串口",s.portDetected,s.portPath.isEmpty ? "等待设备状态":s.portPath)
            item("机械臂",s.connected && s.fresh,s.connected ? s.powerText:"未连接")
            item("控制器",s.activeController != nil,s.commandSummary)
            item("相机标定",s.cameraGeometryReady && s.hasFieldReport,s.cameraGeometryReady && s.hasFieldReport ? "A1 双摄组合，安装位置待现场核对":"未确认 A1 双摄组合")
            item("双摄新帧",s.camerasFresh,s.camerasFresh ? "全局和腕部就绪 · 腕部有时间戳":s.cameraReason)
            item("参数核对",s.calibrationOK && !s.repairRequired,s.calibrationText)
            Divider()
            Text(s.usbReason.isEmpty ? "可提交任务。启动前将再次检查曝光与实测反馈同步。":s.usbReason)
                .fontWeight(.medium).fixedSize(horizontal:false,vertical:true)
            Text("设备状态不代表精度验收。先验证基础运动和反馈，再核对定位，最后进行实机拔插。")
                .foregroundStyle(.secondary).font(.callout).fixedSize(horizontal:false,vertical:true)
            Button("在访达中显示运行日志"){s.showLogs()}.buttonStyle(.link)
        }.padding(20).frame(width:406)
    }
}
