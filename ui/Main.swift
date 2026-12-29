import SwiftUI
import AppKit

@MainActor final class Delegate:NSObject,NSApplicationDelegate,NSWindowDelegate {
    let station=Station()
    lazy var exits=ExitFlow(station)
    lazy var commands=WindowCommands(station)
    func windowShouldClose(_ sender:NSWindow)->Bool {
        if !exits.approved {NSApp.terminate(nil)}
        return exits.approved
    }
    func applicationShouldTerminate(_ sender:NSApplication)->NSApplication.TerminateReply {
        if exits.readyToQuit {station.shutdown();return .terminateNow}
        exits.request(.quit)
        return .terminateCancel
    }
    func applicationShouldHandleReopen(_ sender:NSApplication,hasVisibleWindows flag:Bool)->Bool {
        commands.showMain();return true
    }
}

@main @MainActor struct Workbench {
    static func main() {
        let app=NSApplication.shared
        let delegate=Delegate(), s=delegate.station
        let results=CommandLine.arguments.contains("--calibration-results") && !s.verifying
        if results {s.page = .calibration;s.calibrationTab = .motion}
        app.setActivationPolicy(s.verifying && !s.inspecting ? .prohibited:.regular)
        app.delegate=delegate
        let screen=NSScreen.main?.visibleFrame.size ?? CGSize(width:1320,height:850)
        let size=NSSize(width:max(995,min(screen.width-32,1340)),height:max(630,min(screen.height-84,814)))
        let window=NSWindow(contentRect:NSRect(origin:.zero,size:size),styleMask:[.titled,.closable,.miniaturizable,.resizable],backing:.buffered,defer:false)
        window.delegate=delegate;window.isReleasedWhenClosed=false
        window.contentMinSize = .init(width:995,height:630)
        delegate.exits.window=window
        delegate.commands.install(window)
        window.contentView=NSHostingView(rootView:Desktop(s:s))
        window.center()
        if !s.verifying || s.inspecting {
            if !s.verifying {window.setFrameAutosaveName("R1.Workbench")}
            else {window.subtitle="A1M  ·  离线预览，设备控制已禁用"}
            if results && CommandLine.arguments.contains("--background") {
                window.orderBack(nil)
            } else {
                window.makeKeyAndOrderFront(nil)
                app.activate(ignoringOtherApps:true)
            }
        }
        DispatchQueue.main.async {
            s.start()
            if s.verifying && !s.inspecting { SelfCheck.run(s,window,delegate) }
        }
        withExtendedLifetime((window,delegate)){app.run()}
    }
}
