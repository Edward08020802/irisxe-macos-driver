// irisxemtl (real-app engines): drives Apple's own high-level engines on the Iris Xe, headless, and checks what they
// produce. Unlike tools/irisxe_fwtest (one framework call per mode), every mode here is a whole engine with its own
// shader library and render graph -- the closest thing to a real app that still runs inside the kext's client gate
// (the process must be named irisxemtl).
//
// Modes (one per process, so a hang names the culprit):
//   --ciphoto   Core Image on a real photo (DefaultAerial.jpg): 14 built-in filters, each rendered by the GPU context
//               and by Core Image's software renderer, compared (PSNR); GPU outputs saved as PNG
//   --scenekit  SceneKit: lit red box on a floor, blue sky, 4x MSAA snapshot; colour checks, PNG saved
//   --spritekit SpriteKit: SKRenderer draws a red sprite and a green shape on blue into our texture; colour checks
//   --vision    Vision: text recognition (accurate) on CoreText-drawn words, GPU vs CPU-only; strings must match
//   --mpsgraph  MPSGraph: matmul + ReLU + softmax and a 3x3 conv, compared against the CPU
// Exit code = number of failed checks. Outputs: build/irisxe_realapps/out/. Build: tools/irisxe_realapps/build.sh
import AppKit
import CoreImage
import Metal
import MetalPerformanceShadersGraph
import SceneKit
import SpriteKit
import Vision

let t0 = DispatchTime.now().uptimeNanoseconds
func step(_ s: String) {
    FileHandle.standardError.write("[realapps u\(String(format: "%.3f", Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6))] \(s)\n".data(using: .utf8)!)
}
var fails = 0
func check(_ ok: Bool, _ s: String) { if !ok { fails += 1 }; step("\(s) \(ok ? "ok" : "MISMATCH")") }

let outDir = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appendingPathComponent("out")
try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
func savePNG(_ cg: CGImage, _ name: String) {
    let url = outDir.appendingPathComponent(name)
    guard let d = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else { return }
    CGImageDestinationAddImage(d, cg, nil)
    CGImageDestinationFinalize(d)
    step("saved \(url.path)")
}

// RGBA8 pixels of a CGImage (sRGB, premultiplied last)
func rgba(_ cg: CGImage) -> (w: Int, h: Int, px: [UInt8]) {
    let w = cg.width, h = cg.height
    var px = [UInt8](repeating: 0, count: w * h * 4)
    let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
    return (w, h, px)
}
// mean colour of a rectangle (x0,y0 from the TOP left, in pixels)
func meanRGB(_ p: (w: Int, h: Int, px: [UInt8]), _ x0: Int, _ y0: Int, _ x1: Int, _ y1: Int) -> (Double, Double, Double) {
    var r = 0.0, g = 0.0, b = 0.0, n = 0.0
    for y in y0..<y1 { for x in x0..<x1 { let i = (y * p.w + x) * 4; r += Double(p.px[i]); g += Double(p.px[i + 1]); b += Double(p.px[i + 2]); n += 1 } }
    return (r / n, g / n, b / n)
}
func fmt(_ c: (Double, Double, Double)) -> String { String(format: "%.0f,%.0f,%.0f", c.0, c.1, c.2) }

guard let dev = MTLCopyAllDevices().first(where: { $0.name.contains("Intel") || $0.name.contains("Iris") }) else {
    // IRISXE_NOGPU=1 --vision: run Vision anyway (CPU only), to tell a CPU-side freeze from a GPU one
    if env("IRISXE_NOGPU", "0") == "1" && CommandLine.arguments.contains("--vision") {
        step("no Intel Metal device; IRISXE_NOGPU=1 -> running --vision without the GPU"); runVision(); exit(0)
    }
    step("FAIL: no Intel Metal device (process must be named irisxemtl)"); exit(2)
}
step("device \"\(dev.name)\", default \"\(MTLCreateSystemDefaultDevice()?.name ?? "nil")\"")

// ---- Core Image on a real photo, GPU vs software renderer ----
func runCIPhoto() {
    let path = "/System/Library/Wallpapers/.default/DefaultAerial.jpg"
    guard var img = CIImage(contentsOf: URL(fileURLWithPath: path)) else { step("FAIL: cannot load \(path)"); fails += 1; return }
    let s = 768 / img.extent.width
    img = img.transformed(by: CGAffineTransform(scaleX: s, y: s))
    img = img.cropped(to: CGRect(x: 0, y: 0, width: floor(img.extent.width), height: floor(img.extent.height)))
    step("photo \(path) scaled to \(Int(img.extent.width))x\(Int(img.extent.height))")
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let gpu = CIContext(mtlDevice: dev, options: [.workingColorSpace: cs, .cacheIntermediates: false])
    let cpu = CIContext(options: [.useSoftwareRenderer: true, .workingColorSpace: cs])
    let center = CIVector(x: img.extent.midX, y: img.extent.midY)
    let filters: [(String, [String: Any])] = [
        ("CIGaussianBlur", [kCIInputRadiusKey: 6]),
        ("CIPhotoEffectChrome", [:]),
        ("CISepiaTone", [kCIInputIntensityKey: 0.8]),
        ("CIColorControls", [kCIInputSaturationKey: 1.6, kCIInputContrastKey: 1.2, kCIInputBrightnessKey: 0.05]),
        ("CIVignette", [kCIInputIntensityKey: 1.5, kCIInputRadiusKey: 2]),
        ("CIUnsharpMask", [kCIInputRadiusKey: 3, kCIInputIntensityKey: 1]),
        ("CISharpenLuminance", [kCIInputSharpnessKey: 0.8]),
        ("CIHighlightShadowAdjust", ["inputShadowAmount": 0.8, "inputHighlightAmount": 0.6]),
        ("CIEdges", [kCIInputIntensityKey: 4]),
        ("CIMorphologyGradient", [kCIInputRadiusKey: 3]),
        ("CIMedianFilter", [:]),
        ("CICrystallize", [kCIInputRadiusKey: 12, kCIInputCenterKey: center]),
        ("CIComicEffect", [:]),
        ("CIBokehBlur", [kCIInputRadiusKey: 10, "inputRingAmount": 0.2, "inputSoftness": 1]),
    ]
    for (name, params) in filters {
        guard let out = img.clampedToExtent().applyingFilter(name, parameters: params).cropped(to: img.extent) as CIImage? else { continue }
        let t = DispatchTime.now().uptimeNanoseconds
        guard let g = gpu.createCGImage(out, from: img.extent, format: .RGBA8, colorSpace: cs) else {
            check(false, "\(name): GPU render returned nil"); continue
        }
        let gms = Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6
        guard let c = cpu.createCGImage(out, from: img.extent, format: .RGBA8, colorSpace: cs) else {
            check(false, "\(name): software render returned nil"); continue
        }
        let a = rgba(g), b = rgba(c)
        var se = 0.0, mx = 0, big = 0
        for i in 0..<a.px.count where i % 4 != 3 {
            let d = Int(a.px[i]) - Int(b.px[i]); se += Double(d * d); mx = max(mx, abs(d)); if abs(d) > 32 { big += 1 }
        }
        let mse = se / Double(a.px.count / 4 * 3)
        let psnr = mse == 0 ? 99 : 10 * log10(255 * 255 / mse)
        // the two renderers differ in precision and some filters' sampling, never by whole regions
        let bigPct = 100 * Double(big) / Double(a.px.count / 4 * 3)
        check(psnr > 30 && bigPct < 1, (name.padding(toLength: 24, withPad: " ", startingAt: 0) + String(format: " GPU %6.1f ms  PSNR %5.1f dB  max |d| %3d  |d|>32 %.2f%%", gms, psnr, mx, bigPct)))
        savePNG(g, "ci-\(name).png")
    }
}

// ---- SceneKit ----
// IRISXE_SCN_SHADOW=0 no shadow map, IRISXE_SCN_LIGHT=omni|directional|spot (default omni: a 6-face cube shadow
// map), IRISXE_SCN_FLOOR=0 no floor -- to split a SceneKit hang by feature
func env(_ k: String, _ d: String) -> String { ProcessInfo.processInfo.environment[k] ?? d }
func runSceneKit() {
    let scene = SCNScene()
    scene.background.contents = NSColor(srgbRed: 0.1, green: 0.3, blue: 0.9, alpha: 1)
    let box = SCNBox(width: 1, height: 1, length: 1, chamferRadius: 0.05)
    box.firstMaterial?.diffuse.contents = NSColor(srgbRed: 0.9, green: 0.1, blue: 0.1, alpha: 1)
    box.firstMaterial?.lightingModel = .blinn
    let bn = SCNNode(geometry: box)
    bn.eulerAngles = SCNVector3(0.4, 0.6, 0)
    scene.rootNode.addChildNode(bn)
    let floor = SCNFloor()
    floor.firstMaterial?.diffuse.contents = NSColor(srgbRed: 0.8, green: 0.8, blue: 0.8, alpha: 1)
    let fn = SCNNode(geometry: floor)
    fn.position = SCNVector3(0, -1, 0)
    if env("IRISXE_SCN_FLOOR", "1") != "0" { scene.rootNode.addChildNode(fn) }
    let light = SCNNode(); light.light = SCNLight()
    light.light!.type = ["directional": SCNLight.LightType.directional, "spot": .spot][env("IRISXE_SCN_LIGHT", "omni")] ?? .omni
    light.light!.castsShadow = env("IRISXE_SCN_SHADOW", "1") != "0"
    light.look(at: SCNVector3(0, 0, 0))
    step("scenekit: light \(light.light!.type.rawValue), shadow \(light.light!.castsShadow), floor \(env("IRISXE_SCN_FLOOR", "1"))")
    light.position = SCNVector3(2, 4, 3)
    scene.rootNode.addChildNode(light)
    let amb = SCNNode(); amb.light = SCNLight(); amb.light!.type = .ambient; amb.light!.intensity = 300
    scene.rootNode.addChildNode(amb)
    let cam = SCNNode(); cam.camera = SCNCamera(); cam.position = SCNVector3(0, 0.5, 4)
    scene.rootNode.addChildNode(cam)
    let r = SCNRenderer(device: dev, options: nil)
    r.scene = scene
    r.pointOfView = cam
    for (mode, nm) in [(SCNAntialiasingMode.none, "noaa"), (.multisampling4X, "msaa4")] {
        let t = DispatchTime.now().uptimeNanoseconds
        let im = r.snapshot(atTime: 0, with: CGSize(width: 320, height: 240), antialiasingMode: mode)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6
        guard let cg = im.cgImage(forProposedRect: nil, context: nil, hints: nil) else { check(false, "scenekit \(nm): no image"); continue }
        let p = rgba(cg)
        let mid = meanRGB(p, p.w / 2 - 10, p.h / 2 - 10, p.w / 2 + 10, p.h / 2 + 10)
        let sky = meanRGB(p, 4, 4, 24, 24)
        step("scenekit \(nm) \(p.w)x\(p.h) in \(String(format: "%.1f", ms)) ms: box centre \(fmt(mid)), sky \(fmt(sky))")
        check(mid.0 > mid.1 + 40 && mid.0 > mid.2 + 40, "scenekit \(nm) box centre is red")
        check(sky.2 > sky.0 + 60 && sky.2 > 150, "scenekit \(nm) sky is blue")
        savePNG(cg, "scenekit-\(nm).png")
    }
}

// ---- SpriteKit ----
func runSpriteKit() {
    let W = 320, H = 240
    let scene = SKScene(size: CGSize(width: W, height: H))
    scene.backgroundColor = NSColor(srgbRed: 0.1, green: 0.2, blue: 0.9, alpha: 1)
    let sq = SKSpriteNode(color: NSColor(srgbRed: 0.95, green: 0.1, blue: 0.1, alpha: 1), size: CGSize(width: 80, height: 80))
    sq.position = CGPoint(x: 100, y: 120)
    sq.zRotation = 0.3
    scene.addChild(sq)
    let circ = SKShapeNode(circleOfRadius: 40)
    circ.fillColor = NSColor(srgbRed: 0.1, green: 0.9, blue: 0.2, alpha: 1)
    circ.strokeColor = .white
    circ.lineWidth = 3
    circ.position = CGPoint(x: 230, y: 120)
    scene.addChild(circ)
    let r = SKRenderer(device: dev)
    r.scene = scene
    let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: W, height: H, mipmapped: false)
    td.usage = [.renderTarget, .shaderRead]; td.storageMode = .private
    let tex = dev.makeTexture(descriptor: td)!
    let rb = dev.makeBuffer(length: W * H * 4, options: .storageModeShared)!
    memset(rb.contents(), 0xAB, W * H * 4)
    let q = dev.makeCommandQueue()!
    r.update(atTime: 0)
    let cb = q.makeCommandBuffer()!
    let rp = MTLRenderPassDescriptor()
    rp.colorAttachments[0].texture = tex
    rp.colorAttachments[0].loadAction = .clear
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.1, 0.2, 0.9, 1)   // SKRenderer leaves the background to the pass
    rp.colorAttachments[0].storeAction = .store
    let skDS = env("IRISXE_SK_STENCIL", "0")   // 1: depth32Float_stencil8 (as SKView), 2: depth32Float only
    if skDS == "2" {
        let dd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: W, height: H, mipmapped: false)
        dd.usage = .renderTarget; dd.storageMode = .private
        rp.depthAttachment.texture = dev.makeTexture(descriptor: dd)!; rp.depthAttachment.loadAction = .clear
        rp.depthAttachment.clearDepth = 1; rp.depthAttachment.storeAction = .dontCare
        step("spritekit: with a depth32Float attachment (no stencil)")
    }
    if skDS == "1" {   // SKView gives SpriteKit a depth/stencil buffer; a bare pass has none
        let dd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float_stencil8, width: W, height: H, mipmapped: false)
        dd.usage = .renderTarget; dd.storageMode = .private
        let ds = dev.makeTexture(descriptor: dd)!
        rp.depthAttachment.texture = ds; rp.depthAttachment.loadAction = .clear; rp.depthAttachment.clearDepth = 1
        rp.depthAttachment.storeAction = .dontCare
        rp.stencilAttachment.texture = ds; rp.stencilAttachment.loadAction = .clear; rp.stencilAttachment.clearStencil = 0
        rp.stencilAttachment.storeAction = .dontCare
        step("spritekit: with a depth32Float_stencil8 attachment")
    }
    r.render(withViewport: CGRect(x: 0, y: 0, width: W, height: H), commandBuffer: cb, renderPassDescriptor: rp)
    let bl = cb.makeBlitCommandEncoder()!
    bl.copy(from: tex, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOriginMake(0, 0, 0), sourceSize: MTLSizeMake(W, H, 1),
            to: rb, destinationOffset: 0, destinationBytesPerRow: W * 4, destinationBytesPerImage: W * H * 4)
    bl.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    step("spritekit cb status \(cb.status.rawValue) gpu \(String(format: "%.3f", (cb.gpuEndTime - cb.gpuStartTime) * 1e3)) ms")
    let s = rb.contents().assumingMemoryBound(to: UInt8.self)
    var px = [UInt8](repeating: 0, count: W * H * 4)   // BGRA -> RGBA
    for i in 0..<(W * H) { px[i * 4] = s[i * 4 + 2]; px[i * 4 + 1] = s[i * 4 + 1]; px[i * 4 + 2] = s[i * 4]; px[i * 4 + 3] = s[i * 4 + 3] }
    let p = (w: W, h: H, px: px)
    // SpriteKit's y axis points up; rows here run top-down
    let red = meanRGB(p, 90, H - 130, 110, H - 110), green = meanRGB(p, 220, H - 130, 240, H - 110), bg = meanRGB(p, 4, 4, 24, 24)
    step("spritekit: square \(fmt(red)), circle \(fmt(green)), background \(fmt(bg))")
    check(red.0 > 200 && red.1 < 60 && red.2 < 60, "spritekit red square")
    check(green.1 > 200 && green.0 < 60 && green.2 < 90, "spritekit green circle")
    check(bg.2 > 200 && bg.0 < 60, "spritekit blue background")
    let ctx = CGContext(data: &px, width: W, height: H, bitsPerComponent: 8, bytesPerRow: W * 4,
                        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    savePNG(ctx.makeImage()!, "spritekit.png")
}

// ---- Vision text recognition, GPU vs CPU-only ----
func runVision() {
    let W = 900, H = 260
    let ctx = CGContext(data: nil, width: W, height: H, bitsPerComponent: 8, bytesPerRow: W * 4,
                        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
    ctx.fill(CGRect(x: 0, y: 0, width: W, height: H))
    let lines = ["IRIS XE METAL ON TAHOE", "The quick brown fox 2026"]
    for (i, l) in lines.enumerated() {
        let a = NSAttributedString(string: l, attributes: [.font: NSFont.boldSystemFont(ofSize: 54), .foregroundColor: NSColor.black])
        let line = CTLineCreateWithAttributedString(a)
        ctx.textPosition = CGPoint(x: 30, y: H - 90 - i * 110)
        CTLineDraw(line, ctx)
    }
    let img = ctx.makeImage()!
    savePNG(img, "vision-input.png")
    // IRISXE_VISION=cpu|gpu|fast|both (default both): cpu = only the usesCPUOnly pass (Intel device still present),
    // gpu = only the GPU pass, fast = only a GPU pass with recognitionLevel .fast (smaller network) -- to bisect the freeze
    let vmode = env("IRISXE_VISION", "both")
    func recognize(cpuOnly: Bool) -> [String] {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = vmode == "fast" ? .fast : .accurate
        req.usesLanguageCorrection = false
        req.usesCPUOnly = cpuOnly
        let t = DispatchTime.now().uptimeNanoseconds
        do { try VNImageRequestHandler(cgImage: img, options: [:]).perform([req]) } catch { step("vision error: \(error)"); return [] }
        let r = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
        step("vision \(cpuOnly ? "CPU-only" : "default (GPU)") \(String(format: "%.0f", Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6)) ms: \(r)")
        return r
    }
    if vmode == "cpu" { step("vision IRISXE_VISION=cpu: \(recognize(cpuOnly: true))"); return }
    if vmode == "gpu" || vmode == "fast" { step("vision IRISXE_VISION=\(vmode): \(recognize(cpuOnly: false))"); return }
    let g = recognize(cpuOnly: false), c = recognize(cpuOnly: true)
    check(g == lines, "vision GPU result == drawn text")
    check(g == c, "vision GPU result == CPU-only result")
}

// ---- MPSGraph ----
func runMPSGraph() {
    let gdev = MPSGraphDevice(mtlDevice: dev)
    let M = 96, K = 160, N = 64
    var a = [Float](repeating: 0, count: M * K), b = [Float](repeating: 0, count: K * N)
    for i in 0..<a.count { a[i] = Float((i * 37) % 23 - 11) / 16 }
    for i in 0..<b.count { b[i] = Float((i * 53) % 19 - 9) / 16 }
    let g = MPSGraph()
    let ta = g.placeholder(shape: [M as NSNumber, K as NSNumber], dataType: .float32, name: "a")
    let tb = g.placeholder(shape: [K as NSNumber, N as NSNumber], dataType: .float32, name: "b")
    let mm = g.matrixMultiplication(primary: ta, secondary: tb, name: nil)
    let sm = g.softMax(with: g.reLU(with: mm, name: nil), axis: 1, name: nil)
    let da = MPSGraphTensorData(device: gdev, data: Data(bytes: a, count: a.count * 4), shape: [M as NSNumber, K as NSNumber], dataType: .float32)
    let db = MPSGraphTensorData(device: gdev, data: Data(bytes: b, count: b.count * 4), shape: [K as NSNumber, N as NSNumber], dataType: .float32)
    let t = DispatchTime.now().uptimeNanoseconds
    let res = g.run(feeds: [ta: da, tb: db], targetTensors: [mm, sm], targetOperations: nil)
    step("mpsgraph matmul+relu+softmax ran in \(String(format: "%.1f", Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6)) ms")
    var gm = [Float](repeating: 0, count: M * N), gs = [Float](repeating: 0, count: M * N)
    res[mm]!.mpsndarray().readBytes(&gm, strideBytes: nil)
    res[sm]!.mpsndarray().readBytes(&gs, strideBytes: nil)
    var emm: Float = 0, esm: Float = 0
    for i in 0..<M {
        var row = [Float](repeating: 0, count: N)
        for j in 0..<N { var s: Float = 0; for k in 0..<K { s += a[i * K + k] * b[k * N + j] }; row[j] = s; emm = max(emm, abs(s - gm[i * N + j])) }
        let r = row.map { max($0, 0) }, mx = r.max()!, ex = r.map { exp($0 - mx) }, z = ex.reduce(0, +)
        for j in 0..<N { esm = max(esm, abs(ex[j] / z - gs[i * N + j])) }
    }
    check(emm < 1e-3, "mpsgraph matmul \(M)x\(K)x\(N) max |err| \(emm)")
    check(esm < 1e-4, "mpsgraph relu+softmax max |err| \(esm)")

    // 3x3 conv, NHWC 1x24x24x8 -> 16 channels, SAME padding, + bias add
    let Hh = 24, Ww = 24, Ci = 8, Co = 16
    var x = [Float](repeating: 0, count: Hh * Ww * Ci), w = [Float](repeating: 0, count: 3 * 3 * Ci * Co)
    for i in 0..<x.count { x[i] = Float((i * 29) % 17 - 8) / 8 }
    for i in 0..<w.count { w[i] = Float((i * 41) % 13 - 6) / 8 }
    let g2 = MPSGraph()
    let tx = g2.placeholder(shape: [1, Hh as NSNumber, Ww as NSNumber, Ci as NSNumber], dataType: .float32, name: "x")
    let tw = g2.placeholder(shape: [3, 3, Ci as NSNumber, Co as NSNumber], dataType: .float32, name: "w")
    let desc = MPSGraphConvolution2DOpDescriptor(strideInX: 1, strideInY: 1, dilationRateInX: 1, dilationRateInY: 1, groups: 1,
                                                 paddingStyle: .TF_SAME, dataLayout: .NHWC, weightsLayout: .HWIO)!
    let cv = g2.convolution2D(tx, weights: tw, descriptor: desc, name: nil)
    let dx = MPSGraphTensorData(device: gdev, data: Data(bytes: x, count: x.count * 4), shape: [1, Hh as NSNumber, Ww as NSNumber, Ci as NSNumber], dataType: .float32)
    let dw = MPSGraphTensorData(device: gdev, data: Data(bytes: w, count: w.count * 4), shape: [3, 3, Ci as NSNumber, Co as NSNumber], dataType: .float32)
    let r2 = g2.run(feeds: [tx: dx, tw: dw], targetTensors: [cv], targetOperations: nil)
    var gc = [Float](repeating: 0, count: Hh * Ww * Co)
    r2[cv]!.mpsndarray().readBytes(&gc, strideBytes: nil)
    var ec: Float = 0
    for yy in 0..<Hh { for xx in 0..<Ww { for o in 0..<Co {
        var s: Float = 0
        for ky in 0..<3 { for kx in 0..<3 {
            let iy = yy + ky - 1, ix = xx + kx - 1
            if iy < 0 || iy >= Hh || ix < 0 || ix >= Ww { continue }
            for c in 0..<Ci { s += x[(iy * Ww + ix) * Ci + c] * w[((ky * 3 + kx) * Ci + c) * Co + o] }
        } }
        ec = max(ec, abs(s - gc[(yy * Ww + xx) * Co + o]))
    } } }
    check(ec < 1e-3, "mpsgraph conv3x3 1x\(Hh)x\(Ww)x\(Ci)->\(Co) max |err| \(ec)")
}

let modes: [String: () -> Void] = ["--ciphoto": runCIPhoto, "--scenekit": runSceneKit, "--spritekit": runSpriteKit,
                                   "--vision": runVision, "--mpsgraph": runMPSGraph]
guard CommandLine.arguments.count > 1, let fn = modes[CommandLine.arguments[1]] else {
    step("usage: irisxemtl --ciphoto|--scenekit|--spritekit|--vision|--mpsgraph"); exit(64)
}
fn()
step("\(CommandLine.arguments[1]) rc=\(fails) (\(fails) check failures)")
exit(Int32(min(fails, 100)))
