import AppKit
import Foundation

struct MonitorJoint: Decodable {
    let q_deg: Double
    let q_cmd_deg: Double
    let tau_nm: Double
    let temp_c: Double
    let stamp_ns: Int64?
    let mode: Int
}
struct MonitorGrip: Decodable {
    let opening:Double?
    let active:Bool?
    let temp_c:Double?
    let tau_nm:Double?
}
struct MonitorArm: Decodable {
    let connected: Bool
    let mode: String
    let mock: Bool?
    let fault: String?
    let joints: [MonitorJoint]
    let gripper: MonitorGrip?
}
struct MonitorPayload: Decodable {
    let mock: Bool
    let arms: [String: MonitorArm]
}
struct MonitorCamera: Decodable {
    let mock:Bool?
    let role:String?
}
struct MonitorCameraList: Decodable { let cameras:[String:MonitorCamera] }

enum MonitorError: Error { case wrongBackend, invalidResponse }
final class NoRedirects:NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    nonisolated func urlSession(_ session: URLSession, task: URLSessionTask,
      willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
      completionHandler: @escaping (URLRequest?) -> Void) { completionHandler(nil) }
}
final class RealMonitor: @unchecked Sendable {
    static let base = URL(string:"http://127.0.0.1:18090")!
    private let session: URLSession
    init() {
        let c=URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest=2.7
        c.timeoutIntervalForResource=3.5
        c.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        c.httpShouldSetCookies=false
        session=URLSession(configuration:c,delegate:NoRedirects(),delegateQueue:nil)
    }
    func close() { session.invalidateAndCancel() }
    private func get(_ path:String,mime:String,limit:Int) async throws -> Data {
        guard let url=URL(string:path,relativeTo:Self.base) else {throw MonitorError.invalidResponse}
        var req=URLRequest(url:url);req.httpMethod="GET"
        req.setValue(mime,forHTTPHeaderField:"Accept")
        let (data,r)=try await session.data(for:req)
        guard let h=r as? HTTPURLResponse,h.statusCode==200,h.mimeType==mime,data.count<=limit else {
            throw MonitorError.invalidResponse
        }
        return data
    }
    static func arm(from data:Data) throws -> MonitorArm {
        let doc=try JSONDecoder().decode(MonitorPayload.self,from:data)
        guard !doc.mock, let arm=doc.arms["arm3"],arm.mock==false else {throw MonitorError.wrongBackend}
        return arm
    }
    func arm() async throws -> MonitorArm {
        try Self.arm(from:await get("/api/arms",mime:"application/json",limit:1_000_000))
    }
    func list() async throws -> MonitorCameraList {
        try JSONDecoder().decode(MonitorCameraList.self,from:await get("/api/cameras",mime:"application/json",limit:100_000))
    }
    func image(name:String) async -> Data? {
        guard name=="scene" || name=="arm3" else {return nil}
        guard let b=try? await get("/api/cameras/"+name+"/snapshot",mime:"image/jpeg",limit:5_000_000),
              b.starts(with:[255,216,255]),b.suffix(2).elementsEqual([255,217]) else {return nil}
        return b
    }
}
