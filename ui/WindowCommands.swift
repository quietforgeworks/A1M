import AppKit
import SwiftUI
import Combine

@MainActor final class WindowCommands: NSObject, NSToolbarDelegate, NSMenuItemValidation, NSSearchFieldDelegate {
    let s:Station
    weak var main:NSWindow?
    private(set) var preferencesWindow:NSWindow?
    private let prefsBar=NSToolbar(identifier:"R1.Workbench.Settings")
    private let mainBar=NSToolbar(identifier:"R1.Workbench.Main")
    private var keyMonitor:Any?

    private let views:[CameraLayout]=[.split,.scene,.wrist,.model]
    private let viewID=NSToolbarItem.Identifier("view-mode")
    private let sectionsID=NSToolbarItem.Identifier("settings-sections")
    private let searchID=NSToolbarItem.Identifier("settings-search")
    private weak var settingsGroup:NSToolbarItemGroup?
    private weak var fieldItem:NSSearchToolbarItem?
    let search=SettingsSearch()
    private weak var viewGroup:NSToolbarItemGroup?
    init(_ station:Station) {
        s=station
        super.init()
        s.showSettings={ [weak self] page in self?.settings(page) }
        search.show={ [weak self] destination in
            guard let self else{return}
            self.settings(destination.section)
            self.search.highlight(destination.id)
        }
    }
    func install(_ window:NSWindow) {
        main=window
        mainBar.delegate=self
        mainBar.displayMode = .iconOnly
        mainBar.centeredItemIdentifiers = [viewID]
        s.layoutChanged = { [weak self] value in
            guard let self,let index=self.views.firstIndex(where:{$0.rawValue==value}) else{return}
            if self.viewGroup?.selectedIndex != index {self.viewGroup?.selectedIndex=index}
        }
        s.layoutChanged?(s.preferences.camera)
        window.toolbarStyle = .unified
        window.toolbar=mainBar
        window.title="R1-7A 工作台"
        window.subtitle="A1M   ·   USB-C 实机测试"
        window.tabbingMode = .disallowed
        createMenu()
        if !s.verifying {
            keyMonitor=NSEvent.addLocalMonitorForEvents(matching:.keyDown) { [weak self] event in
                guard let self,event.keyCode==53,!event.isARepeat,self.s.canStop else{return event}
                self.s.stop()
                return nil
            }
        }
    }
    @discardableResult func settings(_ page:SettingsSection?=nil,show:Bool=true)->NSWindow {
        if let page {s.section=page}
        if page != nil || preferencesWindow?.isVisible != true {clearSearch()}
        if preferencesWindow==nil {
            let win=NSWindow(contentRect:.init(x:0,y:0,width:670,height:532),
                             styleMask:[.titled,.closable,.resizable],backing:.buffered,defer:false)
            preferencesWindow=win
            win.isReleasedWhenClosed=false;win.tabbingMode = .disallowed
            win.contentMinSize=NSSize(width:635,height:435)
            win.contentMaxSize=NSSize(width:790,height:790)
            win.contentView=NSHostingView(rootView:SettingsView(s:s,search:search))
            win.titleVisibility = .hidden
            win.titlebarSeparatorStyle = .line
            win.toolbarStyle = .unified
            prefsBar.delegate=self;prefsBar.displayMode = .iconOnly
            prefsBar.allowsUserCustomization=false
            win.toolbar=prefsBar
            win.setContentSize(.init(width:670,height:530))
            win.center()
            if !s.verifying {win.setFrameAutosaveName("R1.Settings")}
        }
        let w=preferencesWindow!
        settingsGroup?.selectedIndex=s.section.rawValue
        w.title=s.section.title+"设置"
        if show && (!s.verifying || s.inspecting) {w.makeKeyAndOrderFront(nil)}
        return w
    }
    private func clearSearch(){
        fieldItem?.searchField.stringValue=""
        fieldItem?.endSearchInteraction()
        search.update("")
        search.clearHighlight()
    }
    @objc func focusSearch(){
        settings()
        fieldItem?.beginSearchInteraction()
    }
    func controlTextDidChange(_ notification:Notification){
        guard let field=notification.object as? NSSearchField,field===fieldItem?.searchField else{return}
        search.update(field.stringValue)
    }
    func searchFieldDidEndSearching(_ sender:NSSearchField){
        if sender.stringValue.isEmpty {search.update("")}
    }
    func control(_ control:NSControl,textView:NSTextView,doCommandBy commandSelector:Selector)->Bool {
        guard control===fieldItem?.searchField,!textView.hasMarkedText(),search.active else{return false}
        switch commandSelector {
        case #selector(NSResponder.moveDown(_:)):search.move(1);return true
        case #selector(NSResponder.moveUp(_:)):search.move(-1);return true
        case #selector(NSResponder.insertNewline(_:)):search.choose();return true
        case #selector(NSResponder.cancelOperation(_:)):clearSearch();return true
        default:return false
        }
    }
    func toolbarDefaultItemIdentifiers(_ toolbar:NSToolbar)->[NSToolbarItem.Identifier]{
        if toolbar === prefsBar {return [sectionsID,.flexibleSpace,searchID]}
        return [.flexibleSpace,viewID,.flexibleSpace,.init("diagnostic"),.init("logs"),.init("settings")]
    }
    func toolbarAllowedItemIdentifiers(_ toolbar:NSToolbar)->[NSToolbarItem.Identifier]{toolbarDefaultItemIdentifiers(toolbar)}
    func toolbarSelectableItemIdentifiers(_ toolbar:NSToolbar)->[NSToolbarItem.Identifier]{
        []
    }
    func toolbar(_ toolbar:NSToolbar,itemForItemIdentifier id:NSToolbarItem.Identifier,willBeInsertedIntoToolbar flag:Bool)->NSToolbarItem? {
        if toolbar === prefsBar {
            if id==sectionsID {
                let group=NSToolbarItemGroup(itemIdentifier:id,titles:SettingsSection.allCases.map(\.title),
                    selectionMode:.selectOne,labels:nil,target:self,action:#selector(selectSettings(_:)))
                group.label="设置分类"
                group.controlRepresentation = .expanded
                if #available(macOS 27,*) {group.role = .tabs}
                group.selectedIndex=s.section.rawValue
                settingsGroup=group
                return group
            }
            if id==searchID {
                let item=NSSearchToolbarItem(itemIdentifier:id)
                let field=NSSearchField(frame:NSRect(x:0,y:0,width:181,height:28))
                field.placeholderString="搜索"
                field.maximumRecents=0
                field.delegate=self
                field.setAccessibilityLabel("搜索所有设置")
                item.label="搜索设置"
                item.searchField=field
                item.preferredWidthForSearchField=181
                let width=field.widthAnchor.constraint(lessThanOrEqualToConstant:181)
                width.priority = .init(999)
                width.isActive=true
                item.toolTip="搜索所有设置（⌘F）"
                item.visibilityPriority = .high
                fieldItem=item
                return item
            }
            return nil
        }
        if toolbar === mainBar && id==viewID {
            let item=NSToolbarItemGroup(itemIdentifier:id,titles:views.map(\.name),
                selectionMode:.selectOne,labels:nil,target:self,action:#selector(changeCameraTab(_:)))
            item.label="视图"
            item.controlRepresentation = .expanded
            if #available(macOS 27,*) {item.role = .tabs}
            item.selectedIndex=views.firstIndex(of:s.layout) ?? 0
            viewGroup=item
            return item
        }
        let item=NSToolbarItem(itemIdentifier:id);item.target=self
        func configure(_ name:String,_ icon:String,_ selector:Selector,_ tip:String) {
            item.label=name;item.paletteLabel=name;item.toolTip=tip
            item.image=NSImage(systemSymbolName:icon,accessibilityDescription:name)
            item.action=selector
        }
        switch id.rawValue {
            case "diagnostic":configure("离线诊断","chart.xyaxis.line",#selector(diagnostic),"诊断与性能对照（⇧⌘D）")
            case "logs":configure("运行日志","doc.text.magnifyingglass",#selector(logs),"显示运行日志（⇧⌘L）")
            case "settings":configure("设置","gearshape",#selector(openSettings),"工作台设置（⌘,）")
            default:return nil
        }
        return item
    }
    private var recordTitle:String {
        switch s.recordingStatus {case "starting":return "正在准备录像";case "saving":return "正在保存";case "recording":return "结束并保存示教";default:return "录制双摄示教"}
    }
    @objc func selectSettings(_ sender:Any) {
        guard let group=settingsGroup,let section=SettingsSection(rawValue:group.selectedIndex) else{return}
        settings(section)
    }
    @objc func changeCameraTab(_ sender:Any) {
        guard let index=viewGroup?.selectedIndex else{return}
        guard views.indices.contains(index) else{return}
        if s.page == .calibration {s.page = .task}
        s.layout=views[index]
    }
    @objc func openSettings(){settings()}
    @objc func diagnostic(){
        let file=s.base.appendingPathComponent("离线诊断.html")
        if !NSWorkspace.shared.open(file) {
            let alert=NSAlert()
            alert.messageText="无法打开离线诊断"
            alert.informativeText="请检查工作台目录下的离线诊断.html 文件。"
            alert.runModal()
        }
    }
    @objc func logs(){s.showLogs()}
    @objc func record(){s.toggleRecorder()}
    @objc func holdPose(){if s.manual {s.send("hold")}}
    @objc func returnToEnable(){if s.manual {showMain();s.confirmRestoreEnable=true}}
    @objc func showMain(){main?.makeKeyAndOrderFront(nil)}
    @objc func pause(){s.stop()}
    @objc func takeOver(){if s.manual && s.cameras {showMain();s.confirmAI=true}}
    @objc func showTask(){s.page = .task;showMain()}
    @objc func showCalibration(){s.page = .calibration;showMain()}
    @objc func showManual(){s.page = .manual;showMain()}
    @objc func showCamera(_ item:NSMenuItem){if let layout=CameraLayout(rawValue:item.tag){if s.page == .calibration {s.page = .task};s.layout=layout;showMain()}}
    @objc func resetModel(){s.camerasView.resetModelView()}
    @objc func help(){
        let doc=s.base.appendingPathComponent("README.md")
        if FileManager.default.fileExists(atPath:doc.path){NSWorkspace.shared.open(doc)}
        else {settings(.controller)}
    }
    func validateMenuItem(_ menuItem:NSMenuItem)->Bool{
        switch menuItem.action {
        case #selector(record):menuItem.title=recordTitle;return s.canRecord
        case #selector(holdPose),#selector(returnToEnable):return s.manual
        case #selector(takeOver):return s.manual && s.cameras
        case #selector(pause):menuItem.title=s.guiding ? "结束拖动并保持" : s.ai ? "撤销 AI 接管":"暂停当前操作";return s.canStop
        case #selector(showTask):menuItem.state=s.page == .task ? .on:.off;return !s.finishing
        case #selector(showCalibration):menuItem.state=s.page == .calibration ? .on:.off;return !s.finishing
        case #selector(showManual):menuItem.state=s.page == .manual ? .on:.off;return !s.finishing
        case #selector(showCamera(_:)):menuItem.state=s.layout.rawValue==menuItem.tag ? .on:.off
        default:break
        }
        return true
    }
    func createMenu(){
        let bar=NSMenu()
        func group(_ title:String)->NSMenu{
            let item=NSMenuItem();let menu=NSMenu(title:title)
            item.submenu=menu;bar.addItem(item);return menu
        }
        @discardableResult func item(_ menu:NSMenu,_ title:String,_ selector:Selector,_ key:String="",_ flags:NSEvent.ModifierFlags = .command,_ system:Bool=false)->NSMenuItem{
            let v=menu.addItem(withTitle:title,action:selector,keyEquivalent:key)
            v.target=system ? nil:self;v.keyEquivalentModifierMask=flags
            return v
        }
        let app=group("工作台")
        item(app,"关于工作台",#selector(NSApplication.orderFrontStandardAboutPanel(_:)),"",[],true)
        app.addItem(.separator())
        item(app,"设置…",#selector(openSettings),",")
        app.addItem(.separator())
        item(app,"隐藏工作台",#selector(NSApplication.hide(_:)),"h",.command,true)
        item(app,"隐藏其他",#selector(NSApplication.hideOtherApplications(_:)),"h",[.option,.command],true)
        item(app,"全部显示",#selector(NSApplication.unhideAllApplications(_:)),"",[],true)
        app.addItem(.separator())
        item(app,"退出工作台",#selector(NSApplication.terminate(_:)),"q",.command,true)
        let file=group("文件")
        item(file,recordTitle,#selector(record),"r",[.command,.shift])
        item(file,"离线诊断与性能对照…",#selector(diagnostic),"d",[.command,.shift])
        item(file,"显示运行日志…",#selector(logs),"l",[.command,.shift])
        file.addItem(.separator())
        item(file,"关闭窗口",#selector(NSWindow.performClose(_:)),"w",.command,true)
        let edit=group("编辑")
        for (name,sel,key) in [("撤销","undo:","z"),("重做","redo:","Z"),("剪切","cut:","x"),("复制","copy:","c"),("粘贴","paste:","v"),("全选","selectAll:","a")] {
            item(edit,name,NSSelectorFromString(sel),key.lowercased(),key=="Z" ? [.shift,.command]:.command,true)
        }
        edit.addItem(.separator())
        item(edit,"搜索设置…",#selector(focusSearch),"f")
        let view=group("显示")
        item(view,"自动拔插面板",#selector(showTask),"1")
        item(view,"手动控制面板",#selector(showManual),"2")
        item(view,"标定面板",#selector(showCalibration),"3")
        view.addItem(.separator())
        for (index,layout) in views.enumerated() {
            item(view,layout.name+"视图",#selector(showCamera(_:)),String(index+1),[.command,.option]).tag=layout.rawValue
        }
        view.addItem(.separator())
        item(view,"复位模型视角",#selector(resetModel),"0",[.command,.option])
        item(view,"进入全屏幕",#selector(NSWindow.toggleFullScreen(_:)),"f",[.command,.control],true)
        let device=group("控制")
        item(device,"暂停当前操作",#selector(pause),"\u{1b}",[])
        device.addItem(.separator())
        item(device,"保持当前姿态",#selector(holdPose))
        item(device,"回到本次使能位…",#selector(returnToEnable))
        device.addItem(.separator())
        item(device,"交给本机 AI 控制…",#selector(takeOver))
        let window=group("窗口")
        item(window,"最小化",#selector(NSWindow.performMiniaturize(_:)),"m",.command,true)
        item(window,"缩放",#selector(NSWindow.performZoom(_:)),"",[],true)
        item(window,"显示工作台",#selector(showMain),"0")
        let assistance=group("帮助")
        item(assistance,"打开工作台说明",#selector(help))
        NSApp.mainMenu=bar;NSApp.windowsMenu=window;NSApp.helpMenu=assistance
    }
}
