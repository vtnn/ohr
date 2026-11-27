// ============================================================================
// Transcriber.swift — SpeechAnalyzer wrapper for file and mic transcription
// Part of ohr — On-device speech-to-text from the command line
// ============================================================================

import Foundation
import Speech
import AVFAudio
import CoreMedia
import OhrCore

// MARK: - Transcription Options & Result

/// Controls how audio preprocessing, SpeechAnalyzer hinting, and N-best rescoring behave.
struct TranscriptionOptions: Sendable {
    var prompt: String? = nil
    var enhanceAudio: Bool = true
    var legacyMode: Bool = false

    init(prompt: String? = nil, enhanceAudio: Bool = true, legacyMode: Bool = false) {
        self.prompt = prompt
        self.enhanceAudio = enhanceAudio
        self.legacyMode = legacyMode
    }
}

/// Result of a file transcription, containing text, segments, and metadata.
struct TranscriptionResult: Sendable {
    let text: String
    let segments: [SubtitleSegment]
    let language: String
    let duration: Double
}

// MARK: - Prompt Parsing & Asset Cache

private struct ParsedPrompt: Sendable {
    let phrases: [String]
    let words: [String]

    init(raw: String?) {
        guard let raw else {
            self.phrases = []
            self.words = []
            return
        }
        let splitChars = CharacterSet(charactersIn: ",;\n\r|")
        var seenPhrases = Set<String>()
        var phraseList: [String] = []
        for piece in raw.components(separatedBy: splitChars) {
            let trimmed = piece.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let key = trimmed.lowercased()
            if seenPhrases.insert(key).inserted {
                phraseList.append(trimmed)
                if phraseList.count >= 100 { break }
            }
        }
        var seenWords = Set<String>()
        var wordList: [String] = []
        for phrase in phraseList {
            for token in phrase.split(whereSeparator: { $0.isWhitespace }) {
                let w = token.trimmingCharacters(in: .punctuationCharacters)
                guard w.count >= 2 else { continue }
                let key = w.lowercased()
                if seenWords.insert(key).inserted {
                    wordList.append(key)
                }
            }
        }
        self.phrases = phraseList
        self.words = wordList
    }

    var isEmpty: Bool { phrases.isEmpty }
}

private actor SpeechAssetCache {
    static let shared = SpeechAssetCache()
    private var cache: [String: (Locale, Bool)] = [:]

    func get(_ key: String) -> (Locale, Bool)? {
        cache[key]
    }

    func set(_ key: String, value: (Locale, Bool)) {
        cache[key] = value
    }
}

// MARK: - Far-Field Voice-Band PCM16 WAV Analysis & Soft-Limited Boost

private struct WavPCMStats {
    let sampleRate: Int
    let samples: [Double]
    let voiceBandActiveDb: Double
    let voiceBandNoiseFloorDb: Double
    let voiceBandRatio: Double
    var voiceBandSnrDb: Double { voiceBandActiveDb - voiceBandNoiseFloorDb }
    var durationSeconds: Double { Double(samples.count) / Double(max(1, sampleRate)) }
}

/// Parse a PCM16 mono WAV dynamically and inspect 300-3400 Hz voice-band energy.
private func analyzePCM16MonoWav(url: URL) -> WavPCMStats? {
    guard let data = try? Data(contentsOf: url), data.count >= 44 else { return nil }
    let bytes = [UInt8](data)
    guard bytes[0] == 0x52 && bytes[1] == 0x49 && bytes[2] == 0x46 && bytes[3] == 0x46, // "RIFF"
          bytes[8] == 0x57 && bytes[9] == 0x41 && bytes[10] == 0x56 && bytes[11] == 0x45 // "WAVE"
    else { return nil }

    func readU16(_ offset: Int) -> Int {
        Int(bytes[offset]) | (Int(bytes[offset + 1]) << 8)
    }
    func readU32(_ offset: Int) -> Int {
        Int(bytes[offset]) | (Int(bytes[offset + 1]) << 8) | (Int(bytes[offset + 2]) << 16) | (Int(bytes[offset + 3]) << 24)
    }

    var offset = 12
    var audioFormat = 0
    var channels = 0
    var sampleRate = 0
    var bitsPerSample = 0
    var dataRange: Range<Int>? = nil

    while offset + 8 <= bytes.count {
        let chunkID = String(bytes: bytes[offset..<(offset + 4)], encoding: .ascii) ?? ""
        let chunkSize = readU32(offset + 4)
        let payloadStart = offset + 8
        let payloadEnd = min(bytes.count, payloadStart + max(0, chunkSize))
        if chunkID == "fmt " && payloadEnd - payloadStart >= 16 {
            audioFormat = readU16(payloadStart)
            channels = readU16(payloadStart + 2)
            sampleRate = readU32(payloadStart + 4)
            bitsPerSample = readU16(payloadStart + 14)
        } else if chunkID == "data" {
            dataRange = payloadStart..<payloadEnd
            break
        }
        let paddedSize = chunkSize + (chunkSize & 1)
        offset = payloadStart + paddedSize
    }

    guard audioFormat == 1, channels == 1, bitsPerSample == 16, sampleRate >= 8000,
          let range = dataRange, range.count >= 64 else {
        return nil
    }

    let n = range.count / 2
    var samples = [Double](repeating: 0, count: n)
    var sum = 0.0
    for i in 0..<n {
        let lo = UInt16(bytes[range.lowerBound + i * 2])
        let hi = UInt16(bytes[range.lowerBound + i * 2 + 1])
        let raw = Int16(bitPattern: lo | (hi << 8))
        let val = Double(raw) / 32768.0
        samples[i] = val
        sum += val
    }
    let mean = sum / Double(n)
    for i in 0..<n { samples[i] -= mean }

    // 1st-order 300-3400 Hz voice bandpass cascade for speech-vs-rumble measurement
    let dt = 1.0 / Double(sampleRate)
    let rcHigh = 1.0 / (2.0 * .pi * 300.0)
    let aHigh = rcHigh / (rcHigh + dt)
    let rcLow = 1.0 / (2.0 * .pi * 3400.0)
    let aLow = dt / (rcLow + dt)

    var bp = [Double](repeating: 0, count: n)
    var prevX = 0.0
    var hpPrev = 0.0
    var lpPrev = 0.0
    var totalEnergy = 0.0
    var bpEnergy = 0.0
    for i in 0..<n {
        let s = samples[i]
        let hp = aHigh * (hpPrev + s - prevX)
        prevX = s
        hpPrev = hp
        let lp = lpPrev + aLow * (hp - lpPrev)
        lpPrev = lp
        bp[i] = lp
        totalEnergy += s * s
        bpEnergy += lp * lp
    }
    let ratio = bpEnergy / max(totalEnergy, 1e-9)

    let frameSize = max(80, sampleRate / 50) // 20ms frames
    var frameRMS: [Double] = []
    frameRMS.reserveCapacity(n / frameSize + 1)
    var idx = 0
    while idx + frameSize <= n {
        var energy = 0.0
        for j in idx..<(idx + frameSize) {
            energy += bp[j] * bp[j]
        }
        frameRMS.append(sqrt(energy / Double(frameSize)))
        idx += frameSize
    }
    guard !frameRMS.isEmpty else { return nil }
    frameRMS.sort(by: >)
    // Drop top 2 frames (40ms) so wake-word / mic pop clicks do not mask speech level.
    let trimmed = frameRMS.count > 6 ? Array(frameRMS.dropFirst(2)) : frameRMS
    let act = trimmed[max(0, trimmed.count / 8)]
    let nflr = trimmed[min(trimmed.count - 1, (trimmed.count * 3) / 4)]
    let actDb = 20.0 * log10(max(act, 1e-7))
    let nflrDb = 20.0 * log10(max(nflr, 1e-7))
    return WavPCMStats(
        sampleRate: sampleRate,
        samples: samples,
        voiceBandActiveDb: actDb,
        voiceBandNoiseFloorDb: nflrDb,
        voiceBandRatio: ratio
    )
}

private func writeSoftLimitedBoostWav(stats: WavPCMStats, to dstURL: URL) throws -> Double {
    // Apply gentle 85 Hz HPF before amplification to strip AC/fan rumble without thinning vowels.
    let dt = 1.0 / Double(stats.sampleRate)
    let rcHigh = 1.0 / (2.0 * .pi * 85.0)
    let aHigh = rcHigh / (rcHigh + dt)

    let targetDb = -17.0
    let neededDb = min(33.0, max(0.0, targetDb - stats.voiceBandActiveDb))
    let gain = pow(10.0, neededDb / 20.0)
    let leadFrames = (stats.sampleRate * 25) / 100 // 250ms leading silence
    let tailFrames = (stats.sampleRate * 50) / 100 // 500ms trailing silence
    let totalFrames = leadFrames + stats.samples.count + tailFrames
    var pcm = [Int16](repeating: 0, count: totalFrames)

    var prevX = 0.0
    var hpPrev = 0.0
    for i in 0..<stats.samples.count {
        let s = stats.samples[i]
        let hp = aHigh * (hpPrev + s - prevX)
        prevX = s
        hpPrev = hp
        let x = hp * gain
        let limited: Double
        if abs(x) <= 0.75 {
            limited = x
        } else {
            let sign = x >= 0 ? 1.0 : -1.0
            limited = sign * (0.75 + 0.24 * tanh((abs(x) - 0.75) / 0.24))
        }
        pcm[leadFrames + i] = Int16(max(-1.0, min(1.0, limited)) * 32767.0)
    }

    var wav = Data()
    let dataBytes = UInt32(totalFrames * 2)
    let riffSize = UInt32(36) + dataBytes
    wav.append("RIFF".data(using: .ascii)!)
    withUnsafeBytes(of: riffSize.littleEndian) { wav.append(contentsOf: $0) }
    wav.append("WAVEfmt ".data(using: .ascii)!)
    withUnsafeBytes(of: UInt32(16).littleEndian) { wav.append(contentsOf: $0) }
    withUnsafeBytes(of: UInt16(1).littleEndian) { wav.append(contentsOf: $0) }
    withUnsafeBytes(of: UInt16(1).littleEndian) { wav.append(contentsOf: $0) }
    withUnsafeBytes(of: UInt32(stats.sampleRate).littleEndian) { wav.append(contentsOf: $0) }
    withUnsafeBytes(of: UInt32(stats.sampleRate * 2).littleEndian) { wav.append(contentsOf: $0) }
    withUnsafeBytes(of: UInt16(2).littleEndian) { wav.append(contentsOf: $0) }
    withUnsafeBytes(of: UInt16(16).littleEndian) { wav.append(contentsOf: $0) }
    wav.append("data".data(using: .ascii)!)
    withUnsafeBytes(of: dataBytes.littleEndian) { wav.append(contentsOf: $0) }
    pcm.withUnsafeBytes { wav.append(contentsOf: $0) }
    try wav.write(to: dstURL)
    return Double(leadFrames) / Double(stats.sampleRate)
}

private let viFoldLocale = Locale(identifier: "vi_VN")

private func tonelessNormalized(_ s: String) -> [Character] {
    let lowered = s.lowercased().replacingOccurrences(of: "đ", with: "d")
    let folded = lowered.folding(options: .diacriticInsensitive, locale: viFoldLocale)
    var out: [Character] = []
    out.reserveCapacity(folded.count)
    var lastWasSpace = true
    for ch in folded {
        if ch.isLetter || ch.isNumber {
            out.append(ch)
            lastWasSpace = false
        } else if !lastWasSpace {
            out.append(" ")
            lastWasSpace = true
        }
    }
    if out.last == " " { out.removeLast() }
    return out
}

private func tonelessSimilarity(_ a: String, _ b: String) -> Double {
    let ca = tonelessNormalized(a)
    let cb = tonelessNormalized(b)
    let la = ca.count
    let lb = cb.count
    if la == 0 && lb == 0 { return 1.0 }
    if la == 0 || lb == 0 { return 0.0 }
    var prev = Array(0...lb)
    for i in 1...la {
        var curr = [Int](repeating: 0, count: lb + 1)
        curr[0] = i
        let ai = ca[i - 1]
        for j in 1...lb {
            let cost = (ai == cb[j - 1]) ? 0 : 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        }
        prev = curr
    }
    return 1.0 - Double(prev[lb]) / Double(max(la, lb))
}

private func wordCount(_ s: String) -> Int {
    s.split(whereSeparator: { $0.isWhitespace || $0.isPunctuation }).count
}

/// Rescore primary + alternatives against domain prompt phrases & words, gated by phonetic similarity.
private func pickBestCandidate(_ primary: String, alternatives: [String], prompt: ParsedPrompt) -> String {
    guard !prompt.isEmpty, !alternatives.isEmpty else { return primary }
    let primaryWords = wordCount(primary)

    func score(_ candidate: String, rank: Int) -> Double {
        let low = candidate.lowercased()
        var phraseScore = 0.0
        for phrase in prompt.phrases {
            if low.contains(phrase.lowercased()) {
                phraseScore += Double(max(1, phrase.split(whereSeparator: { $0.isWhitespace }).count))
            }
        }
        let candWords = Set(
            low.split(whereSeparator: { $0.isWhitespace || $0.isPunctuation }).map { String($0) }
        )
        var wordHits = 0.0
        for w in prompt.words where candWords.contains(w) {
            wordHits += 1.0
        }
        return phraseScore + wordHits * 0.45 - Double(rank) * 0.25
    }

    var best = primary
    let primaryScore = score(primary, rank: 0)
    var bestScore = primaryScore
    for (idx, alt) in alternatives.enumerated() {
        guard wordCount(alt) >= primaryWords,
              tonelessSimilarity(primary, alt) >= 0.55 else {
            continue
        }
        let sc = score(alt, rank: idx + 1)
        if sc >= primaryScore + 0.35 && sc > bestScore {
            bestScore = sc
            best = alt
        }
    }
    return best
}

private struct DecodedOutput {
    let text: String
    let segments: [SubtitleSegment]
    let maxEnd: Double
    let avgConfidence: Double
}

private func extractAverageConfidence(from text: AttributedString) -> Double? {
    var sum = 0.0
    var count = 0
    for run in text.runs {
        if let c = run.transcriptionConfidence {
            sum += c
            count += 1
        }
    }
    return count > 0 ? (sum / Double(count)) : nil
}

// MARK: - File Transcription

/// Transcribe an audio file using SpeechAnalyzer + SpeechTranscriber/DictationTranscriber.
func transcribeFile(
    url fileURL: URL,
    language: String? = nil,
    options: TranscriptionOptions = .init()
) async throws -> TranscriptionResult {
    let locale = language.map { Locale(identifier: $0) } ?? .current
    let (resolved, useDictation) = try await resolveAndInstallSpeechAsset(for: locale)
    let parsedPrompt = ParsedPrompt(raw: options.prompt)

    func decodeOnce(audioURL: URL, timeShift: Double) async throws -> DecodedOutput {
        let audioFile = try AVAudioFile(forReading: audioURL)
        let analysisContext = AnalysisContext()
        if !parsedPrompt.isEmpty {
            analysisContext.contextualStrings[.general] = parsedPrompt.phrases
        }
        let analyzerOptions = SpeechAnalyzer.Options(priority: .userInitiated, modelRetention: .processLifetime)

        var textParts: [String] = []
        var segments: [SubtitleSegment] = []
        var confidences: [Double] = []
        var segmentId = 0
        var maxEnd: Double = 0
        var lastFinalEnd: Double = -1.0

        func appendSegment(text: String, start rawStart: Double, end rawEnd: Double, confidence: Double?) {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return }
            let start = max(0.0, rawStart - timeShift)
            let end = max(start, rawEnd - timeShift)
            textParts.append(trimmed)
            segments.append(SubtitleSegment(id: segmentId, start: start, end: end, text: trimmed))
            if let confidence { confidences.append(confidence) }
            segmentId += 1
            if end > maxEnd { maxEnd = end }
        }

        if useDictation {
            let transcriber: DictationTranscriber
            if options.legacyMode {
                transcriber = DictationTranscriber(locale: resolved, preset: .longDictation)
            } else {
                transcriber = DictationTranscriber(
                    locale: resolved,
                    contentHints: [.farField, .shortForm],
                    transcriptionOptions: [],
                    reportingOptions: [.volatileResults, .frequentFinalization, .alternativeTranscriptions],
                    attributeOptions: [.transcriptionConfidence]
                )
            }

            let _ = try await SpeechAnalyzer(
                inputAudioFile: audioFile,
                modules: [transcriber],
                options: analyzerOptions,
                analysisContext: analysisContext,
                finishAfterFile: true
            )

            var pendingVolatile: (text: String, start: Double, end: Double, conf: Double?)? = nil
            for try await result in transcriber.results {
                let rawText = String(result.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
                let start = CMTimeGetSeconds(result.range.start)
                let end = CMTimeGetSeconds(result.range.end)
                let conf = options.legacyMode ? nil : extractAverageConfidence(from: result.text)

                if options.legacyMode {
                    guard result.isFinal else { continue }
                    appendSegment(text: rawText, start: start, end: end, confidence: nil)
                } else if result.isFinal {
                    let alts = result.alternatives
                        .map { String($0.characters).trimmingCharacters(in: .whitespacesAndNewlines) }
                        .filter { !$0.isEmpty }
                    let chosen = pickBestCandidate(rawText, alternatives: alts, prompt: parsedPrompt)
                    appendSegment(text: chosen, start: start, end: end, confidence: conf)
                    lastFinalEnd = end
                    pendingVolatile = nil
                } else if !rawText.isEmpty {
                    pendingVolatile = (rawText, start, end, conf)
                }
            }
            if !options.legacyMode, let trailing = pendingVolatile, trailing.end > lastFinalEnd + 0.05 {
                appendSegment(text: trailing.text, start: trailing.start, end: trailing.end, confidence: trailing.conf)
            }
        } else {
            let transcriber: SpeechTranscriber
            if options.legacyMode {
                transcriber = SpeechTranscriber(locale: resolved, preset: .timeIndexedTranscriptionWithAlternatives)
            } else {
                transcriber = SpeechTranscriber(
                    locale: resolved,
                    transcriptionOptions: [],
                    reportingOptions: [.alternativeTranscriptions],
                    attributeOptions: [.audioTimeRange, .transcriptionConfidence]
                )
            }
            let _ = try await SpeechAnalyzer(
                inputAudioFile: audioFile,
                modules: [transcriber],
                options: analyzerOptions,
                analysisContext: analysisContext,
                finishAfterFile: true
            )
            for try await result in transcriber.results {
                let rawText = String(result.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
                let start = CMTimeGetSeconds(result.range.start)
                let end = CMTimeGetSeconds(result.range.end)
                let conf = options.legacyMode ? nil : extractAverageConfidence(from: result.text)
                let alts = result.alternatives
                    .map { String($0.characters).trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                let chosen = options.legacyMode ? rawText : pickBestCandidate(rawText, alternatives: alts, prompt: parsedPrompt)
                appendSegment(text: chosen, start: start, end: end, confidence: conf)
            }
        }

        let avgConf = confidences.isEmpty ? -1.0 : (confidences.reduce(0.0, +) / Double(confidences.count))
        return DecodedOutput(
            text: textParts.joined(separator: " "),
            segments: segments,
            maxEnd: maxEnd,
            avgConfidence: avgConf
        )
    }

    // Pass 1: original file (zero latency overhead & zero distortion on clean speech)
    var decoded = try await decodeOnce(audioURL: fileURL, timeShift: 0.0)

    // Pass 2: Smart adaptive rescue on quiet voice-band speech when Pass 1 is empty, truncated, or low-confidence
    if options.enhanceAudio && !options.legacyMode,
       let stats = analyzePCM16MonoWav(url: fileURL),
       stats.voiceBandActiveDb < -32.0 && stats.voiceBandRatio >= 0.34 && stats.voiceBandSnrDb >= 14.0 {
        let p1Words = wordCount(decoded.text)
        let shouldTryPass2 = decoded.text.isEmpty
            || (p1Words <= 2 && stats.durationSeconds >= 1.8)
            || (decoded.avgConfidence >= 0.0 && decoded.avgConfidence < 0.75)

        if shouldTryPass2 {
            let boostURL = FileManager.default.temporaryDirectory
                .appendingPathComponent("ohr-boost-\(UUID().uuidString).wav")
            defer { try? FileManager.default.removeItem(at: boostURL) }
            let leadShift = try writeSoftLimitedBoostWav(stats: stats, to: boostURL)
            let pass2 = try await decodeOnce(audioURL: boostURL, timeShift: leadShift)
            let p2Words = wordCount(pass2.text)

            let confOkForRescue = (pass2.avgConfidence < 0.0 || pass2.avgConfidence >= 0.45)
            if !pass2.text.isEmpty && confOkForRescue {
                let accept: Bool
                if decoded.text.isEmpty {
                    accept = true
                } else if p2Words > p1Words && (pass2.avgConfidence < 0.0 || pass2.avgConfidence >= 0.60) {
                    accept = true
                } else if p2Words >= p1Words && pass2.avgConfidence >= 0.0 && decoded.avgConfidence >= 0.0
                            && pass2.avgConfidence > decoded.avgConfidence + 0.05 {
                    accept = true
                } else {
                    accept = false
                }
                if accept {
                    decoded = pass2
                }
            }
        }
    }

    let detectedLanguage = language ?? locale.language.languageCode?.identifier ?? "en"

    return TranscriptionResult(
        text: decoded.text,
        segments: decoded.segments,
        language: detectedLanguage,
        duration: decoded.maxEnd
    )
}

/// Resolve the requested locale to a supported one (trying SpeechTranscriber first,
/// then DictationTranscriber for locales such as vi_VN), and ensure its speech asset is installed.
func resolveAndInstallSpeechAsset(for requested: Locale) async throws -> (locale: Locale, useDictation: Bool) {
    let cacheKey = canonicalLanguageRegion(requested)
    if let cached = await SpeechAssetCache.shared.get(cacheKey) {
        return cached
    }

    let supported = await SpeechTranscriber.supportedLocales
    if let resolved = resolveSupportedLocale(requested: requested, supported: supported) {
        let target = canonicalLanguageRegion(resolved)
        let installed = await Set(SpeechTranscriber.installedLocales.map { canonicalLanguageRegion($0) })
        if installed.contains(target) {
            await SpeechAssetCache.shared.set(cacheKey, value: (resolved, false))
            return (resolved, false)
        }

        let installer = SpeechTranscriber(locale: resolved, preset: .progressiveTranscription)
        printStderr(styled("Downloading speech model for \(target) (first run only)...", .dim))
        guard let request = try await AssetInventory.assetInstallationRequest(supporting: [installer]) else {
            throw OhrError.transcriptionFailed("speech model for \(target) is not downloadable on this system")
        }
        try await request.downloadAndInstall()
        printStderr(styled("Speech model ready.", .dim))
        await SpeechAssetCache.shared.set(cacheKey, value: (resolved, false))
        return (resolved, false)
    }

    let dictationSupported = await DictationTranscriber.supportedLocales
    guard let resolved = resolveSupportedLocale(requested: requested, supported: dictationSupported) else {
        throw OhrError.unsupportedLanguage(cacheKey)
    }

    let target = canonicalLanguageRegion(resolved)
    let installed = await Set(DictationTranscriber.installedLocales.map { canonicalLanguageRegion($0) })
    if installed.contains(target) {
        await SpeechAssetCache.shared.set(cacheKey, value: (resolved, true))
        return (resolved, true)
    }

    let installer = DictationTranscriber(locale: resolved, preset: .longDictation)
    printStderr(styled("Downloading dictation speech model for \(target) (first run only)...", .dim))
    guard let request = try await AssetInventory.assetInstallationRequest(supporting: [installer]) else {
        throw OhrError.transcriptionFailed("speech model for \(target) is not downloadable on this system")
    }
    try await request.downloadAndInstall()
    printStderr(styled("Speech model ready.", .dim))
    await SpeechAssetCache.shared.set(cacheKey, value: (resolved, true))
    return (resolved, true)
}

// MARK: - Microphone Transcription

/// Stream live transcription from the microphone using SpeechTranscriber or DictationTranscriber.
/// Uses SpeechAnalyzer with a live audio input sequence.
/// - Parameters:
///   - language: Optional BCP-47 language code. Nil = current locale.
///   - onSegment: Callback for each transcribed segment.
func streamMicrophone(language: String? = nil, onSegment: @Sendable @escaping (SubtitleSegment) -> Void) async throws {
    let locale = language.map { Locale(identifier: $0) } ?? .current

    guard SpeechTranscriber.isAvailable else {
        throw OhrError.transcriptionFailed("SpeechTranscriber is not available on this system")
    }

    let (resolved, useDictation) = try await resolveAndInstallSpeechAsset(for: locale)
    let speechModule: (any SpeechModule)? = useDictation ? nil : SpeechTranscriber(locale: resolved, preset: .progressiveTranscription)
    let dictationModule: DictationTranscriber? = useDictation ? DictationTranscriber(locale: resolved, preset: .longDictation) : nil
    let activeModules: [any SpeechModule] = if let m = dictationModule { [m] } else if let m = speechModule { [m] } else { [] }

    // Ask Speech what audio format the transcriber actually wants. Without
    // this, feeding the raw mic format (typically 48 kHz Float32) traps
    // deep inside Speech.framework with SIGTRAP on the cooperative queue.
    guard let analyzerFormat = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: activeModules) else {
        throw OhrError.transcriptionFailed("no compatible audio format for SpeechTranscriber")
    }

    let engine = AVAudioEngine()
    let inputNode = engine.inputNode
    let micFormat = inputNode.outputFormat(forBus: 0)

    // Converter from microphone format to the format Speech expects.
    guard let converter = AVAudioConverter(from: micFormat, to: analyzerFormat) else {
        throw OhrError.transcriptionFailed("cannot convert mic format \(micFormat) to analyzer format \(analyzerFormat)")
    }

    let (bufferStream, bufferContinuation) = AsyncStream<AnalyzerInput>.makeStream()

    inputNode.installTap(onBus: 0, bufferSize: 4096, format: micFormat) { buffer, _ in
        guard let converted = convertBuffer(buffer, with: converter, to: analyzerFormat) else { return }
        bufferContinuation.yield(AnalyzerInput(buffer: converted))
    }

    engine.prepare()
    try engine.start()

    let analyzer = SpeechAnalyzer(modules: activeModules)
    try await analyzer.prepareToAnalyze(in: analyzerFormat)
    try await analyzer.start(inputSequence: bufferStream)

    defer {
        bufferContinuation.finish()
        engine.stop()
        inputNode.removeTap(onBus: 0)
    }

    var segmentId = 0
    if let m = dictationModule {
        for try await result in m.results {
            guard result.isFinal else { continue }
            let text = String(result.text.characters)
            let start = CMTimeGetSeconds(result.range.start)
            let end = CMTimeGetSeconds(result.range.end)
            onSegment(SubtitleSegment(id: segmentId, start: start, end: end, text: text))
            segmentId += 1
        }
    } else if let m = speechModule as? SpeechTranscriber {
        for try await result in m.results {
            let text = String(result.text.characters)
            let start = CMTimeGetSeconds(result.range.start)
            let end = CMTimeGetSeconds(result.range.end)
            onSegment(SubtitleSegment(id: segmentId, start: start, end: end, text: text))
            segmentId += 1
        }
    }
}

// MARK: - Audio Format Conversion

/// Convert a PCM buffer to the target format using the given converter.
/// Returns nil when the conversion fails or produces no frames.
func convertBuffer(
    _ source: AVAudioPCMBuffer,
    with converter: AVAudioConverter,
    to targetFormat: AVAudioFormat
) -> AVAudioPCMBuffer? {
    let ratio = targetFormat.sampleRate / source.format.sampleRate
    let capacity = AVAudioFrameCount(Double(source.frameLength) * ratio + 0.5)
    guard capacity > 0,
          let output = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: capacity) else {
        return nil
    }

    let consumed = UnsafeMutablePointer<Bool>.allocate(capacity: 1)
    consumed.initialize(to: false)
    defer { consumed.deallocate() }

    var error: NSError?
    let status = converter.convert(to: output, error: &error) { _, inputStatus in
        if consumed.pointee {
            inputStatus.pointee = .noDataNow
            return nil
        }
        consumed.pointee = true
        inputStatus.pointee = .haveData
        return source
    }

    guard status != .error, output.frameLength > 0 else { return nil }
    return output
}

// MARK: - Model Info

/// Check if SpeechTranscriber is available on this system.
func isSpeechAvailable() -> Bool {
    SpeechTranscriber.isAvailable
}

/// Get supported locales for speech recognition (SpeechTranscriber + DictationTranscriber).
func speechSupportedLocales() async -> [String] {
    let st = await SpeechTranscriber.supportedLocales.map { $0.identifier }
    let dt = await DictationTranscriber.supportedLocales.map { $0.identifier }
    return Array(Set(st).union(dt)).sorted()
}
