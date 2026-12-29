import AppKit

@_silgen_name("workcell_inbetween")
private func rebuildOrigins(_ out:UnsafeMutablePointer<Double>,_ a:UnsafePointer<Double>,
                            _ b:UnsafePointer<Double>,_ count:Int32,_ u:Double)->Int32
@_silgen_name("render_workcell_registered")
private func drawCell(_ ptr:UnsafeMutablePointer<UInt8>,_ width:Int32,_ height:Int32,
                      _ params:UnsafePointer<Double>,_ n:Int32,_ yaw:Double,_ pitch:Double,
                      _ zoom:Double,_ panX:Double,_ panY:Double,_ unregistered:Int32)->Int32
@_silgen_name("install_workcell_meshes")
private func loadVisualGeometry(_ ptr:UnsafePointer<UInt8>,_ bytes:Int32,
                                _ spec:UnsafePointer<Double>,_ count:Int32)->Int32

/// Local scene-graph data only. The rendering code neither opens a device nor
/// writes workbench state. The shipped production geometry is shared read-only.
enum ModelRenderer {
    /// Empty gripper in the verified nominal work pose. The reference is
    /// visual only and is never used as a command or live feedback.
    static let reference:[Double]=[
        0.0, 0.0, 95.0, 0.0, 0.0, 141.9, -43.315298,
        83.875854, 195.601444, -47.951735, 156.531851, 244.364508, 4.633493, 110.293344,
        350.109511, 76.420836, 45.96677, 397.02432, 85.05305, 41.360883, 399.090884,
        119.57245, -103.205051, 321.552041, 124.789744, -131.297594, 309.747934, 0.0,
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.42, -0.476698, 0.561359, 0.379366,
        1.05172, -1.128575, -0.327084, -1.070731, -0.445803, -0.503431, 0.740147,
        0.871096, -0.053668, 0.488172, -0.206039, 0.862367, 0.462462
    ]

    private struct Assembly:Decodable {
        struct Link:Decodable {
            struct Mesh:Decodable {let offset:Int; let verts:Int}
            struct Joint:Decodable {let axis:[Double]?}
            let name:String
            let parent:String?
            let pos:[Double]
            let euler:[Double]
            let mesh:Mesh
            let joint:Joint?
        }
        let mesh_bytes:Int
        let links:[Link]
    }

    static func prepare(at directory:URL)->Bool {
        let names=["base_link","Link1","Link2","Link3","Link4","Link5","Link6","Link7",
                   "Dex1_base","Dex1_camera","Dex1_finger_1","Dex1_finger_2"]
        guard let description=try? Data(contentsOf:directory.appendingPathComponent("model3d.json")),
              let asset=try? JSONDecoder().decode(Assembly.self,from:description),
              asset.links.map(\.name)==names,asset.mesh_bytes>0,asset.mesh_bytes<=9_000_000,
              let bytes=try? Data(contentsOf:directory.appendingPathComponent("meshes.bin"),options:[.mappedIfSafe]),
              bytes.count==asset.mesh_bytes else{return false}
        var spec=[Double]()
        spec.reserveCapacity(12*12)
        for link in asset.links {
            let axis=link.joint?.axis ?? [0.0,0.0,0.0]
            guard link.pos.count==3,link.euler.count==3,axis.count==3 else{return false}
            let parent=link.parent.flatMap{names.firstIndex(of:$0)} ?? -1
            spec += [Double(link.mesh.offset),Double(link.mesh.verts),Double(parent)]
            spec += link.pos
            spec += link.euler
            spec += axis
        }
        return bytes.withUnsafeBytes { raw in
            guard let data=raw.bindMemory(to:UInt8.self).baseAddress else{return false}
            return loadVisualGeometry(data,Int32(raw.count),spec,Int32(spec.count))==1
        }
    }

    private static let loaded:Bool={
        // Reading a sibling in Documents before the first window can
        // block on file access. Keep the visual mesh inside the signed app.
        guard let resources=Bundle.main.resourceURL else { return false }
        return prepare(at:resources.appendingPathComponent("Geometry",isDirectory:true))
    }()

    static func rebuild(_ v:inout [Double],from a:[Double],to b:[Double],fraction u:Double) {
        let n=v.count
        guard (n==46 || n==55),a.count==n,b.count==n else{return}
        _ = rebuildOrigins(&v,a,b,Int32(n),u)
    }

    static func render(_ pose:[Double],_ camera:ModelViewpoint)->CGImage? {
        let values=pose.isEmpty ? reference:pose
        guard [14,27,35,39,46,55].contains(values.count) else{return nil}
        if values.count>=27 {_ = loaded}
        let w=768,h=576
        var rgba=Data(count:w*h*4)
        let rendered=rgba.withUnsafeMutableBytes {raw -> Bool in
            guard let data=raw.bindMemory(to:UInt8.self).baseAddress else{return false}
            return drawCell(data,Int32(w),Int32(h),values,Int32(values.count),
                            camera.yaw,camera.pitch,camera.zoom,camera.panX,camera.panY,
                            camera.unregisteredGrip ? 1:0)==1
        }
        guard rendered,let provider=CGDataProvider(data:rgba as CFData) else{return nil}
        return CGImage(width:w,height:h,bitsPerComponent:8,bitsPerPixel:32,bytesPerRow:w*4,
                       space:CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo:CGBitmapInfo(rawValue:CGImageAlphaInfo.last.rawValue),
                       provider:provider,decode:nil,shouldInterpolate:true,intent:.defaultIntent)
    }
}
