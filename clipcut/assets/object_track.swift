import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import ImageIO
import Vision

struct NormBox: Codable {
    var x: Double
    var y: Double
    var w: Double
    var h: Double

    var cx: Double { x + w * 0.5 }
    var cy: Double { y + h * 0.5 }
}

struct KeyframeOut: Codable {
    let t: Double
    let x: Double
    let y: Double
    let w: Double
    let h: Double
    let visible: Bool
}

struct TrackResultOut: Codable {
    let ok: Bool
    let mode: String
    let detected_initial: Bool
    let frames_processed: Int
    let keyframes: [KeyframeOut]
    let error: String?
}

struct DetectFrameOut: Codable {
    let ok: Bool
    let t: Double
    let mode: String
    let boxes: [NormBox]
    let error: String?
}

func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
    return max(lo, min(hi, v))
}

func round4(_ v: Double) -> Double {
    return (v * 10000.0).rounded() / 10000.0
}

func round3(_ v: Double) -> Double {
    return (v * 1000.0).rounded() / 1000.0
}

func sanitizeBox(_ b: NormBox, minSize: Double = 0.02) -> NormBox {
    let x = clamp(b.x, 0.0, 1.0 - minSize)
    let y = clamp(b.y, 0.0, 1.0 - minSize)
    let w = clamp(b.w, minSize, 1.0 - x)
    let h = clamp(b.h, minSize, 1.0 - y)
    return NormBox(x: round4(x), y: round4(y), w: round4(w), h: round4(h))
}

func fromVisionRect(_ vr: CGRect) -> NormBox {
    let x = clamp(Double(vr.origin.x), 0.0, 0.99)
    let y = clamp(1.0 - Double(vr.origin.y + vr.size.height), 0.0, 0.99)
    let w = clamp(Double(vr.size.width), 0.01, 1.0 - x)
    let h = clamp(Double(vr.size.height), 0.01, 1.0 - y)
    return NormBox(x: x, y: y, w: w, h: h)
}

func toVisionRect(_ b: NormBox) -> CGRect {
    let s = sanitizeBox(b, minSize: 0.01)
    return CGRect(x: s.x, y: clamp(1.0 - (s.y + s.h), 0.0, 0.99), width: s.w, height: s.h)
}

func iou(_ a: NormBox, _ b: NormBox) -> Double {
    let ix0 = max(a.x, b.x)
    let iy0 = max(a.y, b.y)
    let ix1 = min(a.x + a.w, b.x + b.w)
    let iy1 = min(a.y + a.h, b.y + b.h)
    let iw = max(0.0, ix1 - ix0)
    let ih = max(0.0, iy1 - iy0)
    let inter = iw * ih
    if inter <= 0 { return 0.0 }
    let uni = a.w * a.h + b.w * b.h - inter
    return uni > 0 ? inter / uni : 0.0
}

func orientationFromTransform(_ t: CGAffineTransform) -> CGImagePropertyOrientation {
    if t.a == 0 && t.b == 1.0 && t.c == -1.0 && t.d == 0 {
        return .right
    } else if t.a == 0 && t.b == -1.0 && t.c == 1.0 && t.d == 0 {
        return .left
    } else if t.a == -1.0 && t.b == 0 && t.c == 0 && t.d == -1.0 {
        return .down
    }
    return .up
}

func padForIdentity(_ b: NormBox, mode: String) -> NormBox {
    if mode == "face" {
        let px = b.w * 0.35
        let pt = b.h * 0.45
        let pb = b.h * 0.35
        let x0 = max(0.0, b.x - px)
        let y0 = max(0.0, b.y - pt)
        let x1 = min(1.0, b.x + b.w + px)
        let y1 = min(1.0, b.y + b.h + pb)
        return sanitizeBox(NormBox(x: x0, y: y0, w: max(0.02, x1 - x0), h: max(0.02, y1 - y0)))
    }
    if mode == "person" {
        // Tight upper-torso core excludes changing background walls and bottom subtitles
        let x0 = clamp(b.x + b.w * 0.20, 0.0, 0.98)
        let y0 = clamp(b.y + b.h * 0.06, 0.0, 0.98)
        let x1 = clamp(b.x + b.w * 0.80, x0 + 0.02, 1.0)
        let y1 = clamp(b.y + b.h * 0.66, y0 + 0.02, 1.0)
        return sanitizeBox(NormBox(x: x0, y: y0, w: x1 - x0, h: y1 - y0))
    }
    let px = b.w * 0.08
    let py = b.h * 0.08
    let x0 = max(0.0, b.x - px)
    let y0 = max(0.0, b.y - py)
    let x1 = min(1.0, b.x + b.w + px)
    let y1 = min(1.0, b.y + b.h + py)
    return sanitizeBox(NormBox(x: x0, y: y0, w: max(0.02, x1 - x0), h: max(0.02, y1 - y0)))
}

func faceInsidePersonUpper(_ face: NormBox, person: NormBox) -> Bool {
    return face.cx >= person.x - person.w * 0.12
        && face.cx <= person.x + person.w * 1.12
        && face.cy >= person.y - person.h * 0.12
        && face.cy <= person.y + person.h * 0.58
}

func blendBox(_ a: NormBox, _ b: NormBox, weightB: Double) -> NormBox {
    let wb = clamp(weightB, 0.0, 1.0)
    let wa = 1.0 - wb
    let cx = a.cx * wa + b.cx * wb
    let cy = a.cy * wa + b.cy * wb
    let w = max(0.02, a.w * wa + b.w * wb)
    let h = max(0.02, a.h * wa + b.h * wb)
    return sanitizeBox(NormBox(x: cx - w * 0.5, y: cy - h * 0.5, w: w, h: h))
}

func dampBoxSize(prev: NormBox, next: NormBox, maxRatio: Double = 1.18) -> NormBox {
    let inv = 1.0 / maxRatio
    let nw = clamp(next.w, prev.w * inv, prev.w * maxRatio)
    let nh = clamp(next.h, prev.h * inv, prev.h * maxRatio)
    return sanitizeBox(NormBox(x: next.cx - nw * 0.5, y: next.cy - nh * 0.5, w: nw, h: nh))
}

func computeFeaturePrint(
    pixelBuffer: CVPixelBuffer,
    orientation: CGImagePropertyOrientation,
    box: NormBox,
    mode: String
) -> VNFeaturePrintObservation? {
    let padded = padForIdentity(box, mode: mode)
    let req = VNGenerateImageFeaturePrintRequest()
    req.regionOfInterest = toVisionRect(padded)
    let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:])
    do {
        try handler.perform([req])
        return req.results?.first as? VNFeaturePrintObservation
    } catch {
        return nil
    }
}

func featureSimilarity(_ a: VNFeaturePrintObservation, _ b: VNFeaturePrintObservation) -> Double {
    var dist: Float = 999.0
    do {
        try a.computeDistance(&dist, to: b)
        return max(0.0, 1.0 - Double(dist) * 0.5)
    } catch {
        return 0.0
    }
}

func maxGallerySimilarity(_ gallery: [VNFeaturePrintObservation], _ cand: VNFeaturePrintObservation) -> Double {
    var best = 0.0
    for fp in gallery {
        let s = featureSimilarity(fp, cand)
        if s > best { best = s }
    }
    return best
}

func detectSemanticBoxes(
    mode: String,
    pixelBuffer: CVPixelBuffer,
    orientation: CGImagePropertyOrientation
) -> [NormBox] {
    let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:])
    var out: [NormBox] = []
    if mode == "face" {
        let req = VNDetectFaceRectanglesRequest()
        if (try? handler.perform([req])) != nil {
            for obs in req.results ?? [] {
                let b = fromVisionRect(obs.boundingBox)
                if b.w >= 0.015 && b.h >= 0.02 {
                    out.append(b)
                }
            }
        }
    } else if mode == "person" {
        let reqFull = VNDetectHumanRectanglesRequest()
        let reqUpper = VNDetectHumanRectanglesRequest()
        if #available(macOS 12.0, *) {
            reqFull.upperBodyOnly = false
            reqUpper.upperBodyOnly = true
        }
        let reqFace = VNDetectFaceRectanglesRequest()
        if (try? handler.perform([reqFull, reqUpper, reqFace])) != nil {
            for obs in reqFull.results ?? [] {
                let b = fromVisionRect(obs.boundingBox)
                if b.w >= 0.02 && b.h >= 0.04 {
                    out.append(b)
                }
            }
            for obs in reqUpper.results ?? [] {
                let b = fromVisionRect(obs.boundingBox)
                if b.w >= 0.02 && b.h >= 0.04 {
                    let extH = min(1.0 - b.y, b.h * 1.35)
                    let cand = sanitizeBox(NormBox(x: b.x, y: b.y, w: b.w, h: extH))
                    if !out.contains(where: { iou($0, cand) >= 0.35 }) {
                        out.append(cand)
                    }
                }
            }
            for obs in reqFace.results ?? [] {
                let f = fromVisionRect(obs.boundingBox)
                if f.w >= 0.02 && f.h >= 0.03 {
                    if !out.contains(where: { faceInsidePersonUpper(f, person: $0) }) {
                        let sw = clamp(f.w * 3.4, 0.08, 0.45)
                        let sh = clamp(f.h * 5.2, 0.18, 0.85)
                        let sx = clamp(f.cx - sw * 0.5, 0.0, 1.0 - sw)
                        let sy = clamp(f.y - f.h * 0.35, 0.0, 1.0 - sh)
                        let syn = sanitizeBox(NormBox(x: sx, y: sy, w: sw, h: sh))
                        if !out.contains(where: { iou($0, syn) >= 0.35 }) {
                            out.append(syn)
                        }
                    }
                }
            }
        }
    }
    return out.sorted { $0.x < $1.x }
}

func pickBestAnchorDetection(_ dets: [NormBox], anchor: NormBox) -> NormBox? {
    var best: NormBox? = nil
    var bestScore = 0.0
    for d in dets {
        let ov = iou(d, anchor)
        let inside = anchor.cx >= d.x - d.w * 0.25 && anchor.cx <= d.x + d.w * 1.25
            && anchor.cy >= d.y - d.h * 0.25 && anchor.cy <= d.y + d.h * 1.25
        let dist = hypot(d.cx - anchor.cx, d.cy - anchor.cy)
        let maxSpan = max(0.05, max(anchor.w, anchor.h, d.w, d.h))
        if ov >= 0.08 || inside || dist <= maxSpan * 0.65 {
            let sc = ov * 2.5 + (inside ? 0.5 : 0.0) + max(0.0, 1.0 - dist / maxSpan)
            if sc > bestScore {
                bestScore = sc
                best = d
            }
        }
    }
    return best
}

func mapDetToOutput(det: NormBox, rel: (dx: Double, dy: Double, sx: Double, sy: Double)) -> NormBox {
    let outW = max(0.02, det.w * rel.sx)
    let outH = max(0.02, det.h * rel.sy)
    let outCx = det.cx + rel.dx * det.w
    let outCy = det.cy + rel.dy * det.h
    return sanitizeBox(NormBox(x: outCx - outW * 0.5, y: outCy - outH * 0.5, w: outW, h: outH))
}

struct SampledFrame {
    let t: Double
    let buffer: CVPixelBuffer
}

func readFramesInRange(
    asset: AVAsset,
    track: AVAssetTrack,
    startS: Double,
    endS: Double,
    stepS: Double,
    fromEnd: Bool = false
) -> [SampledFrame] {
    guard endS >= startS else { return [] }
    guard let reader = try? AVAssetReader(asset: asset) else { return [] }
    let startTime = CMTime(seconds: max(0.0, startS), preferredTimescale: 600)
    let durTime = CMTime(seconds: max(0.05, endS - startS + 0.04), preferredTimescale: 600)
    reader.timeRange = CMTimeRange(start: startTime, duration: durTime)

    let outputSettings: [String: Any] = [
        kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
    ]
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: outputSettings)
    output.alwaysCopiesSampleData = false
    guard reader.canAdd(output) else { return [] }
    reader.add(output)
    guard reader.startReading() else { return [] }

    var collected: [SampledFrame] = []
    var nextT = startS - 0.001
    while reader.status == .reading {
        guard let sample = output.copyNextSampleBuffer() else { break }
        let pts = CMSampleBufferGetPresentationTimeStamp(sample)
        let t = pts.seconds
        if !t.isFinite { continue }
        if t > endS + 0.04 { break }
        if t + 0.005 >= nextT {
            if let pb = CMSampleBufferGetImageBuffer(sample) {
                collected.append(SampledFrame(t: t, buffer: pb))
                nextT = t + stepS - 0.005
            }
        }
    }
    reader.cancelReading()
    return fromEnd ? collected.reversed() : collected
}

struct TrackPassState {
    var detBox: NormBox
    var wasVisible: Bool
    var missStreak: Int
    var velX: Double
    var velY: Double
    var lastT: Double?
    var gallery: [VNFeaturePrintObservation]
    var lastGalleryT: Double
    var faceGallery: [VNFeaturePrintObservation]
    var lastFaceBox: NormBox?
    var lastFaceGalleryT: Double
    let rel: (dx: Double, dy: Double, sx: Double, sy: Double)
    let faceToPersonRel: (dx: Double, dy: Double, sx: Double, sy: Double)?
    let initiallyDetected: Bool
}

func makePrimedTracker(box: NormBox, buffer: CVPixelBuffer, orientation: CGImagePropertyOrientation) -> (VNSequenceRequestHandler, VNTrackObjectRequest) {
    let seq = VNSequenceRequestHandler()
    let req = VNTrackObjectRequest(detectedObjectObservation: VNDetectedObjectObservation(boundingBox: toVisionRect(box)))
    req.trackingLevel = .accurate
    do {
        try seq.perform([req], on: buffer, orientation: orientation)
        if let obs = req.results?.first as? VNDetectedObjectObservation {
            req.inputObservation = obs
        }
    } catch {
        // Keep initial inputObservation
    }
    return (seq, req)
}

func trackChunk(
    frames: [SampledFrame],
    mode: String,
    orientation: CGImagePropertyOrientation,
    sampleFps: Double,
    state: inout TrackPassState,
    skipFirstPrimeTrackOutput: Bool
) -> [KeyframeOut] {
    if frames.isEmpty { return [] }
    var (seq, tracker) = makePrimedTracker(box: state.detBox, buffer: frames[0].buffer, orientation: orientation)
    let maxTrackerHoldFrames = max(3, Int((sampleFps * 0.8).rounded()))
    var keyframes: [KeyframeOut] = []

    for (idx, frame) in frames.enumerated() {
        let dt = state.lastT != nil ? abs(frame.t - state.lastT!) : 0.0
        var trackerBox = state.detBox
        var trackConf: Float = 1.0
        var trackValid = true

        if idx > 0 || !skipFirstPrimeTrackOutput {
            if idx > 0 {
                do {
                    try seq.perform([tracker], on: frame.buffer, orientation: orientation)
                    if let obs = tracker.results?.first as? VNDetectedObjectObservation {
                        trackConf = obs.confidence
                        trackerBox = fromVisionRect(obs.boundingBox)
                        trackValid = trackConf >= (mode == "object" ? 0.28 : 0.25)
                        if trackValid {
                            tracker.inputObservation = obs
                        }
                    } else {
                        trackConf = 0.0
                        trackValid = false
                    }
                } catch {
                    trackConf = 0.0
                    trackValid = false
                }
            }
        }

        if mode == "object" {
            // Check appearance similarity periodically or when tracker confidence drops so scene cuts hide cleanly
            var appearanceOk = true
            if idx > 0 && (!trackValid || trackConf < 0.40 || idx % 5 == 0) {
                if !state.gallery.isEmpty,
                   let candFP = computeFeaturePrint(pixelBuffer: frame.buffer, orientation: orientation, box: trackerBox, mode: mode) {
                    let sim = maxGallerySimilarity(state.gallery, candFP)
                    if sim < 0.45 {
                        appearanceOk = false
                    }
                }
            }

            if trackValid && appearanceOk {
                state.missStreak = 0
                state.wasVisible = true
                state.detBox = trackerBox
                state.lastT = frame.t
                keyframes.append(KeyframeOut(
                    t: round3(frame.t),
                    x: round4(trackerBox.x),
                    y: round4(trackerBox.y),
                    w: round4(trackerBox.w),
                    h: round4(trackerBox.h),
                    visible: true
                ))
            } else {
                state.missStreak += 1
                let vis = state.wasVisible && state.missStreak < 3
                if !vis { state.wasVisible = false }
                state.lastT = frame.t
                keyframes.append(KeyframeOut(
                    t: round3(frame.t),
                    x: round4(state.detBox.x),
                    y: round4(state.detBox.y),
                    w: round4(state.detBox.w),
                    h: round4(state.detBox.h),
                    visible: vis
                ))
            }
            continue
        }

        // Semantic mode (face / person): detect on every frame for rock-solid precision
        let dets = detectSemanticBoxes(mode: mode, pixelBuffer: frame.buffer, orientation: orientation)
        let predCX = clamp(state.detBox.cx + state.velX * dt, 0.0, 1.0)
        let predCY = clamp(state.detBox.cy + state.velY * dt, 0.0, 1.0)
        let predVelBox = NormBox(
            x: clamp(predCX - state.detBox.w * 0.5, 0.0, 1.0 - state.detBox.w),
            y: clamp(predCY - state.detBox.h * 0.5, 0.0, 1.0 - state.detBox.h),
            w: state.detBox.w,
            h: state.detBox.h
        )
        let refBox = (state.wasVisible && trackValid) ? trackerBox : predVelBox

        // Dual face + upper-torso tracking for person mode
        var matchedFace: NormBox? = nil
        var matchedFaceSim = 0.0
        var bystanderFaces: [NormBox] = []
        var faceDerivedPerson: NormBox? = nil

        if mode == "person" && !state.faceGallery.isEmpty {
            let faceDets = detectSemanticBoxes(mode: "face", pixelBuffer: frame.buffer, orientation: orientation)
            let faceRef = state.lastFaceBox ?? NormBox(
                x: refBox.x + refBox.w * 0.15,
                y: refBox.y,
                w: refBox.w * 0.70,
                h: refBox.h * 0.45
            )
            var scoredFaces: [(box: NormBox, sim: Double, dist: Double)] = []
            for f in faceDets {
                let dist = hypot(f.cx - faceRef.cx, f.cy - faceRef.cy)
                var fSim = 0.0
                if let fFP = computeFeaturePrint(pixelBuffer: frame.buffer, orientation: orientation, box: f, mode: "face") {
                    fSim = maxGallerySimilarity(state.faceGallery, fFP)
                }
                scoredFaces.append((box: f, sim: fSim, dist: dist))
            }

            var bestFaceScore = -1.0
            for item in scoredFaces {
                let minFaceSim = state.wasVisible ? 0.65 : 0.72
                if item.sim < minFaceSim { continue }
                if state.wasVisible && item.dist > 0.35 && item.sim < 0.74 { continue }
                let sc = item.sim * 2.5 - (state.wasVisible ? item.dist * 1.4 : 0.0)
                if sc > bestFaceScore {
                    bestFaceScore = sc
                    matchedFace = item.box
                    matchedFaceSim = item.sim
                }
            }

            for item in scoredFaces {
                if let mf = matchedFace,
                   abs(mf.cx - item.box.cx) < 0.005 && abs(mf.cy - item.box.cy) < 0.005 {
                    continue
                }
                bystanderFaces.append(item.box)
            }

            if let mf = matchedFace, let f2p = state.faceToPersonRel {
                faceDerivedPerson = mapDetToOutput(det: mf, rel: f2p)
            }
        }

        var bestDet: NormBox? = nil
        var bestScore = -1.0
        var bestIdSim = 0.0
        var bestDetHadTargetFace = false
        var bestDetHadBystanderFace = false
        var rejectedOtherDetBoxes: [NormBox] = []

        for d in dets {
            let centerDist = hypot(d.cx - refBox.cx, d.cy - refBox.cy)
            let ov = iou(d, refBox)
            let scaleRatio = max(d.w / max(0.01, state.detBox.w), state.detBox.w / max(0.01, d.w))

            if mode == "person" {
                let hasTargetFace = matchedFace != nil && faceInsidePersonUpper(matchedFace!, person: d)
                let hasBystanderFace = bystanderFaces.contains { faceInsidePersonUpper($0, person: d) }
                if hasBystanderFace && !hasTargetFace {
                    rejectedOtherDetBoxes.append(d)
                    continue
                }
                if !hasTargetFace && state.wasVisible && (centerDist > max(0.22, max(state.detBox.w, state.detBox.h) * 2.0) || scaleRatio > 2.4) {
                    rejectedOtherDetBoxes.append(d)
                    continue
                }

                var torsoSim = 1.0
                if !state.gallery.isEmpty,
                   let candFP = computeFeaturePrint(pixelBuffer: frame.buffer, orientation: orientation, box: d, mode: "person") {
                    torsoSim = maxGallerySimilarity(state.gallery, candFP)
                }

                if hasTargetFace {
                    let sc = 3.0 + matchedFaceSim * 2.0 + torsoSim * 1.2 + ov * 0.8 - centerDist * 1.0
                    if sc > bestScore {
                        bestScore = sc
                        bestDet = d
                        bestIdSim = torsoSim
                        bestDetHadTargetFace = true
                        bestDetHadBystanderFace = hasBystanderFace
                    }
                } else {
                    if !state.wasVisible && !state.faceGallery.isEmpty {
                        rejectedOtherDetBoxes.append(d)
                        continue
                    }
                    let minTorso = !state.wasVisible
                        ? 0.76
                        : (!state.faceGallery.isEmpty ? 0.68 : (dets.count > 1 ? 0.64 : 0.58))
                    if torsoSim < minTorso {
                        rejectedOtherDetBoxes.append(d)
                        continue
                    }
                    let sc = torsoSim * 2.4 + ov * 1.4 - centerDist * 1.6
                    if sc > bestScore {
                        bestScore = sc
                        bestDet = d
                        bestIdSim = torsoSim
                        bestDetHadTargetFace = false
                        bestDetHadBystanderFace = false
                    }
                }
                continue
            }

            if state.wasVisible && (centerDist > max(0.20, max(state.detBox.w, state.detBox.h) * 2.4) || scaleRatio > 2.6) {
                rejectedOtherDetBoxes.append(d)
                continue
            }

            var idSim = 1.0
            if !state.gallery.isEmpty,
               let candFP = computeFeaturePrint(pixelBuffer: frame.buffer, orientation: orientation, box: d, mode: mode) {
                idSim = maxGallerySimilarity(state.gallery, candFP)
            }

            let strict = !state.wasVisible || !trackValid || dets.count > 1 || ov < 0.25
            let minSim = !state.wasVisible ? 0.67 : (strict ? 0.62 : 0.55)
            if idSim < minSim {
                rejectedOtherDetBoxes.append(d)
                continue
            }

            let sc = idSim * 2.4 + ov * 1.5 - centerDist * 1.6
            if sc > bestScore {
                bestScore = sc
                bestDet = d
                bestIdSim = idSim
            }
        }

        if mode == "person" {
            if let detRaw = bestDet, let fdp = faceDerivedPerson, bestDetHadTargetFace {
                let horizDrift = abs(detRaw.cx - fdp.cx) > 0.22 * max(0.05, fdp.w)
                let wRatio = detRaw.w / max(0.02, fdp.w)
                let sizeOff = wRatio < 0.72 || wRatio > 1.35
                let weightFace = (horizDrift || sizeOff || bestDetHadBystanderFace) ? 0.65 : 0.30
                bestDet = blendBox(detRaw, fdp, weightB: weightFace)
            } else if bestDet == nil, let fdp = faceDerivedPerson {
                bestDet = fdp
                bestIdSim = 0.0
            }
            if state.wasVisible, let bd = bestDet {
                bestDet = dampBoxSize(prev: state.detBox, next: bd, maxRatio: 1.18)
            }
        }

        if let det = bestDet {
            if state.wasVisible && dt > 0.01 && dt < 0.5 {
                let rawVx = (det.cx - state.detBox.cx) / dt
                let rawVy = (det.cy - state.detBox.cy) / dt
                state.velX = state.velX * 0.5 + clamp(rawVx, -1.5, 1.5) * 0.5
                state.velY = state.velY * 0.5 + clamp(rawVy, -1.5, 1.5) * 0.5
            } else {
                state.velX = 0.0
                state.velY = 0.0
            }
            state.missStreak = 0
            state.wasVisible = true
            state.detBox = det
            state.lastT = frame.t

            if bestIdSim >= 0.72 && state.gallery.count < 6 && abs(frame.t - state.lastGalleryT) >= 1.5 {
                if let newFP = computeFeaturePrint(pixelBuffer: frame.buffer, orientation: orientation, box: det, mode: mode) {
                    state.gallery.append(newFP)
                    state.lastGalleryT = frame.t
                }
            }

            if mode == "person", let mf = matchedFace {
                state.lastFaceBox = mf
                if matchedFaceSim >= 0.72 && state.faceGallery.count < 6 && abs(frame.t - state.lastFaceGalleryT) >= 1.5 {
                    if let newFaceFP = computeFeaturePrint(pixelBuffer: frame.buffer, orientation: orientation, box: mf, mode: "face") {
                        state.faceGallery.append(newFaceFP)
                        state.lastFaceGalleryT = frame.t
                    }
                }
            }

            // Re-seed AND immediately prime tracker on current frame so next frame tracks cleanly
            (seq, tracker) = makePrimedTracker(box: det, buffer: frame.buffer, orientation: orientation)

            let out = state.initiallyDetected ? mapDetToOutput(det: det, rel: state.rel) : det
            keyframes.append(KeyframeOut(
                t: round3(frame.t),
                x: round4(out.x),
                y: round4(out.y),
                w: round4(out.w),
                h: round4(out.h),
                visible: true
            ))
        } else {
            // Do not let raw optical tracker drift onto a rejected bystander
            let collidedWithRejected = rejectedOtherDetBoxes.contains { iou($0, trackerBox) >= (mode == "person" ? 0.25 : 0.35) }
            let collidedWithBystanderFace = (mode == "person") && bystanderFaces.contains { faceInsidePersonUpper($0, person: trackerBox) }
            let collidedWithBystander = collidedWithRejected || collidedWithBystanderFace
            if !collidedWithBystander && trackValid && state.wasVisible && trackConf >= 0.28 && state.missStreak < maxTrackerHoldFrames {
                state.missStreak += 1
                state.detBox = (mode == "person") ? dampBoxSize(prev: state.detBox, next: trackerBox, maxRatio: 1.15) : trackerBox
                state.lastT = frame.t
                let out = state.initiallyDetected ? mapDetToOutput(det: state.detBox, rel: state.rel) : state.detBox
                keyframes.append(KeyframeOut(
                    t: round3(frame.t),
                    x: round4(out.x),
                    y: round4(out.y),
                    w: round4(out.w),
                    h: round4(out.h),
                    visible: true
                ))
            } else {
                state.missStreak += 1
                state.wasVisible = false
                state.velX = 0.0
                state.velY = 0.0
                if mode == "person" {
                    state.lastFaceBox = nil
                }
                state.lastT = frame.t
                let out = state.initiallyDetected ? mapDetToOutput(det: state.detBox, rel: state.rel) : state.detBox
                keyframes.append(KeyframeOut(
                    t: round3(frame.t),
                    x: round4(out.x),
                    y: round4(out.y),
                    w: round4(out.w),
                    h: round4(out.h),
                    visible: false
                ))
            }
        }
    }
    return keyframes
}

func printTrackResult(_ res: TrackResultOut) {
    let enc = JSONEncoder()
    if let data = try? enc.encode(res), let str = String(data: data, encoding: .utf8) {
        print(str)
    } else {
        print("{\"ok\":false,\"mode\":\"object\",\"detected_initial\":false,\"frames_processed\":0,\"keyframes\":[],\"error\":\"json_encode_failed\"}")
    }
}

func printDetectResult(_ res: DetectFrameOut) {
    let enc = JSONEncoder()
    if let data = try? enc.encode(res), let str = String(data: data, encoding: .utf8) {
        print(str)
    } else {
        print("{\"ok\":false,\"t\":0,\"mode\":\"face\",\"boxes\":[],\"error\":\"json_encode_failed\"}")
    }
}

let args = CommandLine.arguments
if args.count >= 2 && args[1] == "--detect-frame" {
    if args.count < 5 {
        printDetectResult(DetectFrameOut(ok: false, t: 0, mode: "face", boxes: [], error: "usage: object_track --detect-frame <video> <face|person> <t>"))
        exit(1)
    }
    let videoPath = args[2]
    let mode = args[3]
    let reqT = max(0.0, Double(args[4]) ?? 0.0)
    let asset = AVURLAsset(url: URL(fileURLWithPath: videoPath))
    guard let track = asset.tracks(withMediaType: .video).first else {
        printDetectResult(DetectFrameOut(ok: false, t: reqT, mode: mode, boxes: [], error: "no_video_track"))
        exit(1)
    }
    let durS = max(0.1, asset.duration.seconds.isFinite ? asset.duration.seconds : reqT + 1.0)
    let targetT = clamp(reqT, 0.0, max(0.0, durS - 0.02))
    let orient = orientationFromTransform(track.preferredTransform)
    let frames = readFramesInRange(asset: asset, track: track, startS: max(0.0, targetT - 0.12), endS: min(durS, targetT + 0.15), stepS: 0.04)
    guard let bestFrame = frames.min(by: { abs($0.t - targetT) < abs($1.t - targetT) }) else {
        printDetectResult(DetectFrameOut(ok: false, t: targetT, mode: mode, boxes: [], error: "frame_read_failed"))
        exit(1)
    }
    let dets = detectSemanticBoxes(mode: mode, pixelBuffer: bestFrame.buffer, orientation: orient).map { sanitizeBox($0) }
    printDetectResult(DetectFrameOut(ok: true, t: round3(bestFrame.t), mode: mode, boxes: dets, error: nil))
    exit(0)
}

if args.count < 11 {
    printTrackResult(TrackResultOut(ok: false, mode: "object", detected_initial: false, frames_processed: 0, keyframes: [], error: "usage: object_track <video> <mode> <anchor_t> <x> <y> <w> <h> <start_s> <end_s> <fps>"))
    exit(1)
}

let videoPath = args[1]
let rawMode = args[2]
let mode = (rawMode == "auto" || rawMode == "animal") ? "object" : rawMode
let reqAnchorT = Double(args[3]) ?? 0.0
let reqX = Double(args[4]) ?? 0.0
let reqY = Double(args[5]) ?? 0.0
let reqW = Double(args[6]) ?? 0.2
let reqH = Double(args[7]) ?? 0.2
let reqStartS = max(0.0, Double(args[8]) ?? 0.0)
let reqEndS = Double(args[9]) ?? 0.0
let sampleFps = clamp(Double(args[10]) ?? 10.0, 2.0, 24.0)
let stepS = 1.0 / sampleFps

let asset = AVURLAsset(url: URL(fileURLWithPath: videoPath))
guard let track = asset.tracks(withMediaType: .video).first else {
    printTrackResult(TrackResultOut(ok: false, mode: mode, detected_initial: false, frames_processed: 0, keyframes: [], error: "no_video_track"))
    exit(1)
}

let durationS = max(0.1, asset.duration.seconds.isFinite ? asset.duration.seconds : reqEndS)
let startS = clamp(reqStartS, 0.0, max(0.0, durationS - 0.05))
let endS = reqEndS > startS ? min(durationS, reqEndS) : durationS
let anchorT = clamp(reqAnchorT, startS, endS)
let orient = orientationFromTransform(track.preferredTransform)
let anchorUserBox = sanitizeBox(NormBox(x: reqX, y: reqY, w: reqW, h: reqH))

let anchorFrames = readFramesInRange(asset: asset, track: track, startS: max(startS, anchorT - 0.08), endS: min(endS, anchorT + 0.25), stepS: stepS)
guard let anchorFrame = anchorFrames.min(by: { abs($0.t - anchorT) < abs($1.t - anchorT) }) ?? anchorFrames.first else {
    printTrackResult(TrackResultOut(ok: false, mode: mode, detected_initial: false, frames_processed: 0, keyframes: [], error: "anchor_frame_read_failed"))
    exit(1)
}

var seedBox = anchorUserBox
var detectedInitial = false
var rel: (dx: Double, dy: Double, sx: Double, sy: Double) = (0.0, 0.0, 1.0, 1.0)
var initialFaceGallery: [VNFeaturePrintObservation] = []
var initialFaceBox: NormBox? = nil
var faceToPersonRel: (dx: Double, dy: Double, sx: Double, sy: Double)? = nil

if mode == "face" || mode == "person" {
    let dets = detectSemanticBoxes(mode: mode, pixelBuffer: anchorFrame.buffer, orientation: orient)
    if let bestDet = pickBestAnchorDetection(dets, anchor: anchorUserBox) {
        detectedInitial = true
        seedBox = bestDet
        rel = (
            dx: (anchorUserBox.cx - bestDet.cx) / max(0.02, bestDet.w),
            dy: (anchorUserBox.cy - bestDet.cy) / max(0.02, bestDet.h),
            sx: anchorUserBox.w / max(0.02, bestDet.w),
            sy: anchorUserBox.h / max(0.02, bestDet.h)
        )
    }
}

if mode == "person" {
    let faceDets = detectSemanticBoxes(mode: "face", pixelBuffer: anchorFrame.buffer, orientation: orient)
    let targetUpperX = seedBox.cx
    let targetUpperY = seedBox.y + seedBox.h * 0.22
    let insideFaces = faceDets.filter { faceInsidePersonUpper($0, person: seedBox) }
    if let bestFace = insideFaces.min(by: {
        hypot($0.cx - targetUpperX, $0.cy - targetUpperY) < hypot($1.cx - targetUpperX, $1.cy - targetUpperY)
    }) {
        initialFaceBox = bestFace
        if let fFP = computeFeaturePrint(pixelBuffer: anchorFrame.buffer, orientation: orient, box: bestFace, mode: "face") {
            initialFaceGallery.append(fFP)
        }
        faceToPersonRel = (
            dx: (seedBox.cx - bestFace.cx) / max(0.02, bestFace.w),
            dy: (seedBox.cy - bestFace.cy) / max(0.02, bestFace.h),
            sx: seedBox.w / max(0.02, bestFace.w),
            sy: seedBox.h / max(0.02, bestFace.h)
        )
    }
}

var initialGallery: [VNFeaturePrintObservation] = []
if let fp = computeFeaturePrint(pixelBuffer: anchorFrame.buffer, orientation: orient, box: seedBox, mode: mode) {
    initialGallery.append(fp)
}

// Forward pass [anchorT, endS]
var fwdState = TrackPassState(
    detBox: seedBox,
    wasVisible: true,
    missStreak: 0,
    velX: 0.0,
    velY: 0.0,
    lastT: nil,
    gallery: initialGallery,
    lastGalleryT: anchorT,
    faceGallery: initialFaceGallery,
    lastFaceBox: initialFaceBox,
    lastFaceGalleryT: anchorT,
    rel: rel,
    faceToPersonRel: faceToPersonRel,
    initiallyDetected: detectedInitial
)
var forwardKeyframes: [KeyframeOut] = []
var fwdCur = anchorT
var firstChunk = true
while fwdCur < endS - 0.005 {
    let chunkEnd = min(endS, fwdCur + 6.0)
    let chunk = readFramesInRange(asset: asset, track: track, startS: fwdCur, endS: chunkEnd, stepS: stepS)
    if chunk.isEmpty { break }
    let kfs = trackChunk(
        frames: chunk,
        mode: mode,
        orientation: orient,
        sampleFps: sampleFps,
        state: &fwdState,
        skipFirstPrimeTrackOutput: firstChunk
    )
    firstChunk = false
    if let lastT = forwardKeyframes.last?.t, let firstK = kfs.first, abs(firstK.t - lastT) < 0.02 {
        forwardKeyframes.append(contentsOf: kfs.dropFirst())
    } else {
        forwardKeyframes.append(contentsOf: kfs)
    }
    fwdCur = (chunk.last?.t ?? chunkEnd) + stepS
}
if forwardKeyframes.isEmpty {
    forwardKeyframes.append(KeyframeOut(t: round3(anchorT), x: round4(anchorUserBox.x), y: round4(anchorUserBox.y), w: round4(anchorUserBox.w), h: round4(anchorUserBox.h), visible: true))
}

// Backward pass [startS, anchorT]
var bwdState = TrackPassState(
    detBox: seedBox,
    wasVisible: true,
    missStreak: 0,
    velX: 0.0,
    velY: 0.0,
    lastT: nil,
    gallery: initialGallery,
    lastGalleryT: anchorT,
    faceGallery: initialFaceGallery,
    lastFaceBox: initialFaceBox,
    lastFaceGalleryT: anchorT,
    rel: rel,
    faceToPersonRel: faceToPersonRel,
    initiallyDetected: detectedInitial
)
var backwardKeyframes: [KeyframeOut] = []
var bwdEnd = anchorT
var bwdFramesProcessed = 0
var firstBwdChunk = true
while bwdEnd > startS + stepS * 0.5 {
    let chunkStart = max(startS, bwdEnd - 6.0)
    let revFrames = readFramesInRange(asset: asset, track: track, startS: chunkStart, endS: bwdEnd, stepS: stepS, fromEnd: true)
    if revFrames.isEmpty { break }
    bwdFramesProcessed += revFrames.count
    let revKfs = trackChunk(
        frames: revFrames,
        mode: mode,
        orientation: orient,
        sampleFps: sampleFps,
        state: &bwdState,
        skipFirstPrimeTrackOutput: firstBwdChunk
    )
    firstBwdChunk = false
    for kf in revKfs where kf.t < anchorT - stepS * 0.4 {
        backwardKeyframes.append(kf)
    }
    bwdEnd = chunkStart - 0.001
}

let allKeyframes = backwardKeyframes.sorted(by: { $0.t < $1.t }) + forwardKeyframes
printTrackResult(TrackResultOut(
    ok: true,
    mode: mode,
    detected_initial: detectedInitial,
    frames_processed: allKeyframes.count + bwdFramesProcessed,
    keyframes: allKeyframes,
    error: nil
))
