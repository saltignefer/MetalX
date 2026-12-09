// Run under the same GPU-worker lock as a game run. Pass the path to metal_texture.rs.
// Compares the actual production MSL, Metal depth/stencil blits, and typed view creation.
import Foundation
import Metal

struct BenchError: Error, CustomStringConvertible { let description: String; init(_ why: String) { description = why } }
func require<T>(_ value: T?, _ what: String) throws -> T {
    guard let value else { throw BenchError(what) }; return value
}
let device = try require(MTLCreateSystemDefaultDevice(), "Metal device unavailable")
let queue = try require(device.makeCommandQueue(), "command queue unavailable")
guard CommandLine.arguments.count == 2 else { throw BenchError("pass the path to metal_texture.rs") }
let rust = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
func library(_ name: String) throws -> MTLLibrary {
    guard let start = rust.range(of: "const " + name + ": &str = r#\""),
          let end = rust[start.upperBound...].range(of: "\"#;") else { throw BenchError("missing MSL: " + name) }
    return try device.makeLibrary(source: String(rust[start.upperBound..<end.lowerBound]), options: nil)
}
let oldLibrary = try library("DEPTH16_CONVERSION")
let newLibrary = try library("DEPTH16_DIRECT_CONVERSION")
func pipeline(_ library: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
    try device.makeComputePipelineState(function: require(library.makeFunction(name: name), name))
}
let oldPipeline = try pipeline(oldLibrary, "convert_depth16")
func align(_ size: Int) -> Int { (size + 255) / 256 * 256 }
func median(_ xs: [Double]) -> Double { xs.sorted()[xs.count / 2] }

func measure(_ w: Int, _ h: Int, array: Bool, level: Int) throws {
    let prefix = array ? "depth16_array_" : "depth16_"
    let toNative = try pipeline(newLibrary, prefix + "to_native")
    let toShadow = try pipeline(newLibrary, prefix + "to_shadow")
    let slice = array ? 1 : 0, p16 = align(2*w), p32 = align(4*w), ps = align(w)
    let size = MTLSize(width: w, height: h, depth: 1), origin = MTLOrigin(x: 0, y: 0, z: 0)
    func texture(_ format: MTLPixelFormat, _ usage: MTLTextureUsage) throws -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w<<level, height: h<<level, mipmapped: level>0)
        d.textureType = array ? .type2DArray : .type2D; d.arrayLength = array ? 2 : 1
        d.storageMode = .private; d.usage = usage
        return try require(device.makeTexture(descriptor: d), "texture \(format.rawValue)")
    }
    func buffer(_ length: Int, _ options: MTLResourceOptions) throws -> MTLBuffer {
        try require(device.makeBuffer(length: length, options: options), "buffer")
    }
    let depth = try texture(.depth32Float_stencil8, [.renderTarget, .shaderRead])
    let old = try texture(.r16Unorm, [.shaderRead,.shaderWrite,.pixelFormatView])
    let direct = try texture(.r16Uint, [.shaderRead,.shaderWrite,.pixelFormatView])
    for format in [MTLPixelFormat.r16Unorm,.r16Snorm,.r16Sint,.r16Float] {
        _ = try require(direct.makeTextureView(pixelFormat:format), "typed view \(format.rawValue)")
    }
    let native = try buffer(p32*h,.storageModePrivate), packed = try buffer(p16*h,.storageModePrivate)
    let initial = try buffer(p16*h,.storageModeShared), output = try buffer(p16*h,.storageModeShared)
    let stencil = try buffer(ps*h,.storageModeShared), stencilOut = try buffer(ps*h,.storageModeShared)
    let values = initial.contents().bindMemory(to:UInt16.self,capacity:p16*h/2)
    let stencilValues = stencil.contents().bindMemory(to:UInt8.self,capacity:ps*h)
    for y in 0..<h { for x in 0..<w {
        values[y*p16/2+x] = UInt16(truncatingIfNeeded:(y*w+x)*419)
        stencilValues[y*ps+x] = UInt8(truncatingIfNeeded:x+3*y)
    }}
    func blit(_ cb: MTLCommandBuffer, _ tex: MTLTexture, _ buf: MTLBuffer, _ row: Int,
              _ opt: MTLBlitOption, upload: Bool) throws {
        let enc = try require(cb.makeBlitCommandEncoder(),"blit")
        if upload { enc.copy(from:buf,sourceOffset:0,sourceBytesPerRow:row,sourceBytesPerImage:0,
                             sourceSize:size,to:tex,destinationSlice:slice,destinationLevel:level,destinationOrigin:origin,options:opt) }
        else { enc.copy(from:tex,sourceSlice:slice,sourceLevel:level,sourceOrigin:origin,sourceSize:size,
                        to:buf,destinationOffset:0,destinationBytesPerRow:row,destinationBytesPerImage:0,options:opt) }
        enc.endEncoding()
    }
    func complete(_ cb: MTLCommandBuffer) throws {
        cb.commit();cb.waitUntilCompleted()
        if let err=cb.error { throw err }
    }
    let initCB = try require(queue.makeCommandBuffer(),"init buffer")
    try blit(initCB,old,initial,p16,[],upload:true);try blit(initCB,direct,initial,p16,[],upload:true)
    try blit(initCB,depth,stencil,ps,.stencilFromDepthStencil,upload:true);try complete(initCB)
    func convert(_ cb: MTLCommandBuffer, directMode: Bool, toNativeSide: Bool) throws {
        let enc = try require(cb.makeComputeCommandEncoder(),"compute")
        enc.setComputePipelineState(directMode ? (toNativeSide ? toNative : toShadow) : oldPipeline)
        enc.setBuffer(native,offset:0,index:0)
        if directMode { enc.setTexture(direct,index:0) } else { enc.setBuffer(packed,offset:0,index:1) }
        let args=[p32/4,p16/2,w,h,toNativeSide ? 1:0,level,slice].map(UInt32.init)
        args.withUnsafeBytes { enc.setBytes($0.baseAddress!,length:$0.count,index:2) }
        enc.dispatchThreadgroups(MTLSize(width:(w+7)/8,height:(h+7)/8,depth:1),threadsPerThreadgroup:MTLSize(width:8,height:8,depth:1))
        enc.endEncoding()
    }
    func timed(directMode: Bool) throws -> Double {
        let cb = try require(queue.makeCommandBuffer(),"timed buffer")
        for _ in 0..<4 {
            if !directMode {try blit(cb,old,packed,p16,[],upload:false)}
            try convert(cb,directMode:directMode,toNativeSide:true)
            try blit(cb,depth,native,p32,.depthFromDepthStencil,upload:true)
            try blit(cb,depth,native,p32,.depthFromDepthStencil,upload:false)
            try convert(cb,directMode:directMode,toNativeSide:false)
            if !directMode {try blit(cb,old,packed,p16,[],upload:true)}
        }
        try complete(cb)
        let ms=(cb.gpuEndTime-cb.gpuStartTime)*1000/4
        guard ms.isFinite && ms>0 else {throw BenchError("no usable GPU timestamps")}
        return ms
    }
    func check(_ tex: MTLTexture) throws {
        let cb = try require(queue.makeCommandBuffer(),"readback")
        try blit(cb,tex,output,p16,[],upload:false);try blit(cb,depth,stencilOut,ps,.stencilFromDepthStencil,upload:false)
        try complete(cb)
        for y in 0..<h {
            if memcmp(initial.contents()+y*p16,output.contents()+y*p16,2*w) != 0 ||
                memcmp(stencil.contents()+y*ps,stencilOut.contents()+y*ps,w) != 0 {throw BenchError("round-trip mismatch on row \(y)")}
        }
    }
    _ = try timed(directMode:false);_ = try timed(directMode:true)
    var timings=[[Double](),[Double]()]
    for i in 0..<11 { for side in (i%2==0 ? [0,1] : [1,0]) {
        timings[side].append(try timed(directMode:side==1))
    }}
    try check(old);try check(direct)
    let a=median(timings[0]),b=median(timings[1])
    let row: [String:Any] = ["device":device.name,"width":w,"height":h,"mip":level,"slice":slice,
                             "pixels_verified":w*h,"legacy_gpu_ms":timings[0],"direct_gpu_ms":timings[1],
                             "legacy_median_ms":a,"direct_median_ms":b,"speedup":a/b]
    print(String(decoding:try JSONSerialization.data(withJSONObject:row,options:[.sortedKeys]),as:UTF8.self))
}
try measure(256,256,array:false,level:0)
try measure(853,479,array:true,level:1)
try measure(1706,960,array:false,level:0)
