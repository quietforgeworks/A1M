import AppKit
import WebKit

@MainActor final class Check: NSObject, WKNavigationDelegate {
    let view=WKWebView(frame:NSRect(x:0,y:0,width:1270,height:870))
    let base=URL(fileURLWithPath:FileManager.default.currentDirectoryPath)
    var window:NSWindow!
    func begin(){
        window=NSWindow(contentRect:view.bounds,styleMask:[.borderless],backing:.buffered,defer:false)
        window.contentView=view
        view.navigationDelegate=self
        let path=base.appendingPathComponent("离线诊断.html")
        view.loadFileURL(path,allowingReadAccessTo:path)
        DispatchQueue.main.asyncAfter(deadline:.now()+25){exit(3)}
    }
    func webView(_ webView:WKWebView,didFinish navigation:WKNavigation!) {
        Task { @MainActor in
            do {
                let js="""
                (() => {
                    const check=(b,t)=>{if(!b) throw Error(t)};
                    check(document.querySelectorAll('#runs button').length===70,'count');
                    $('search').value='104024';$('search').dispatchEvent(new Event('input'));
                    check($('detail').innerText.includes('假到位反例'),'false positive');
                    $('search').value='';$('search').dispatchEvent(new Event('input'));
                    document.querySelector('#runs button').click();
                    document.querySelector('[data-field="across"]').click();
                    document.querySelector('[data-filter="下发与回执"]').click();
                    check($('table').innerText.includes('反馈回执'),'receipts');
                    check($('older')&&!$('older').disabled,'event pages');
                    $('older').click();
                    check($('table').innerText.includes('2 / 2'),'older');
                    $('newer').click();
                    const parsed=parseFile(JSON.stringify({time:2,event:'interrupted',reason:'<b>text</b>'}),'local');
                    check(parsed.events.length===1,'parse');
                    let failed=false;
                    try{parseFile('abc','broken')}catch{failed=true}
                    check(failed,'invalid log');
                    switchPage('fusion');
                    document.querySelector('[data-part="jump"]').click();
                    check(document.querySelectorAll('svg.chart circle').length===2,'jump markers');
                    document.querySelector('[data-stream="live"]').click();
                    check(document.body.innerText.includes('双标记测量'),'sim');
                    document.querySelector('[data-stream="relative"]').click();
                    document.querySelector('[data-part="stable"]').click();
                    return 'OK';
                })()
                """
                print(try await view.evaluateJavaScript(js) ?? "unknown")
                for page in ["log","speed","recovery","fusion"] {
                    _=try await view.evaluateJavaScript("switchPage('"+page+"')")
                    try await Task.sleep(nanoseconds:360_000_000)
                    let text=try await view.evaluateJavaScript("document.body.innerText.slice(0,135)")
                    print(page,text ?? "")
                    let bitmap=try await view.takeSnapshot(configuration:nil)
                    if let raw=bitmap.tiffRepresentation,let image=NSBitmapImageRep(data:raw),let data=image.representation(using:.png,properties:[:]){
                        try data.write(to:base.appendingPathComponent("验证/离线优化/"+page+".png"))
                    } else {exit(2)}
                }
                exit(0)
            } catch {print(error);exit(1)}
        }
    }
}
@main @MainActor struct Runner { static func main(){ 
let app=NSApplication.shared
app.setActivationPolicy(.prohibited)
let check=Check()
check.begin()
withExtendedLifetime(check){app.run()} } }
