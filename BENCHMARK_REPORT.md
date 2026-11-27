# Báo cáo Khảo sát, Tối ưu 2 Vòng & Benchmark `ohr` (Apple Speech) trên 1,747 mẫu Tiếng Việt

- **Thiết bị & OS**: Apple M4 Pro (24 GB RAM), macOS `27.2.1`, Swift `6.4.2`, Xcode macOS SDK `27.2`.
- **Binary**: `/Users/vutrongnhannghia/Code/02-Voice-AI/ohr/.build/release/ohr`.
- **Database chuẩn hóa**: `/Users/vutrongnhannghia/Code/02-Voice-AI/stt-benchmark/stt_benchmark.db` (**1,747 mẫu**: `nha_minh = 1,673`, `p12312b = 74`).

---

## 1. Tại sao bản `ohr` gốc kém trên `P12312B` trong khi Dictation trên Mac rất tốt?

1. **Chênh lệch mức âm lượng & xung nổ wake-word (`-48..-58 dBFS`)**: Mic Mac qua CoreAudio thu khoảng `-18..-24 dBFS`, trong khi mic vệ tinh `P12312B` thu xa chỉ đạt active RMS `-48..-58 dBFS` nhưng lại có xung pop đầu câu lên `-21 dBFS`. AGC đỉnh thông thường bị xung nổ khóa gain -> tiếng nói bị tụt dưới VAD của Apple (`No speech detected`).
2. **Cấu hình `DictationTranscriber` & bỏ qua `prompt` / `alternatives`**: Bản gốc dùng `.longDictation` và bỏ qua volatile trailing segments + trường OpenAI `prompt`.
3. **Giới hạn SDK macOS `27.2` với Tiếng Việt (`vi_VN`)**: `SpeechTranscriber` chưa có `vi_VN`, và `SFCustomLanguageModelData` trả lỗi `kLSRErrorDomain Code=400` cho `vi_VN`.

---

## 2. Những gì đã tối ưu qua 2 vòng trong [Transcriber.swift](file:///Users/vutrongnhannghia/Code/02-Voice-AI/ohr/Sources/Transcriber.swift)

- **Vòng 1**: Chuyển `DictationTranscriber` sang `[.farField, .shortForm]` + `[.volatileResults, .frequentFinalization, .alternativeTranscriptions]`, giữ trailing volatile segment, `modelRetention: .processLifetime`, cache asset theo locale (`SpeechAssetCache`), và nạp OpenAI `prompt` vào `AnalysisContext.contextualStrings[.general]`.
- **Vòng 2 (Giải quyết triệt để tụt nhiễu + cứu câu rớt/đứt quãng)**:
  1. **Lọc dải giọng nói `300–3,400 Hz` + HPF `85 Hz`**: Chỉ kích hoạt Pass 2 boost (`-17 dBFS` qua `tanh` soft-limiter + pad `250ms`/`500ms`) khi `voiceBandActiveDb < -32 dB`, `voiceBandRatio >= 0.34`, `voiceBandSnrDb >= 14.0 dB` (loại ù quạt/rè < 300 Hz).
  2. **Chấm lọc bằng `transcriptionConfidence`**: Dùng `attributeOptions: [.transcriptionConfidence]` để loại bỏ bịa chữ Pass 2 nếu độ tin cậy `< 0.45`, đồng thời kích hoạt Pass 2 cả khi Pass 1 ngắn bất thường (`<= 2` từ trên audio `>= 1.8s`) hoặc confidence `< 0.75`.
  3. **Phonetic-guarded N-best rescoring**: Chỉ cho phép ứng viên `alternatives` có `prompt` ghi đè `primary` khi `tonelessSimilarity >= 0.55` và số từ `>= primaryWordCount`.

---

## 3. So sánh Vòng 0 → Vòng 2 & `gemini-3.1-flash-lite` / `hynt_150m_int8` (1,747 mẫu)

| Scope & Model | Assist Equiv WER | Strict WER | Exact | Cmd WER | Qry WER | Silence Halluc | Latency p50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`all (1,747)` — `ohr_v2_opt_prompt`** | **18.11%** | 20.01% | 64.61% | 21.35% | 5.75% | **11.8% (8.8% VAD)** | 326.1 ms |
| `all (1,747)` — `gemini-3.1-flash-lite` | 18.32% | **18.93%** | **68.01%** | **21.06%** | 7.85% | 29.4% (21.5% VAD) | 2,132.0 ms |
| `all (1,747)` — `ohr_v2_opt` | 18.32% | 20.20% | 63.97% | 21.64% | **5.64%** | 12.7% | 218.9 ms |
| `all (1,747)` — `ohr_v0_baseline` | 20.72% | 22.38% | 61.67% | 24.01% | 8.18% | 11.8% | 169.2 ms |
| `all (1,747)` — `hynt_150m_int8` | 22.12% | 24.18% | 61.31% | 25.95% | 7.51% | 99.6% (43.9% VAD) | **58.0 ms** |
| `all (1,747)` — `champion_30m_int8` | 26.27% | 28.19% | 55.70% | 30.32% | 10.83% | 68.9% | 41.1 ms |
| **`nha_minh (1,673)` — `ohr_v2_opt_prompt`** | **18.01%** | 19.80% | 65.13% | 21.35% | 5.78% | **12.3% (9.1% VAD)** | 325.4 ms |
| `nha_minh (1,673)` — `gemini-3.1-flash-lite` | 18.41% | **18.95%** | **68.20%** | **21.29%** | 7.90% | 26.9% (18.7% VAD) | 1,982.6 ms |
| `nha_minh (1,673)` — `hynt_150m_int8` | 21.59% | 23.69% | 62.15% | 25.43% | 7.56% | 99.5% | 58.5 ms |
| **`p12312b (74)` — `gemini-3.1-flash-lite`** | **16.11%** | **18.33%** | **63.83%** | **16.67%** | 0.00% | 88.9% | 4,094.0 ms |
| **`p12312b (74)` — `ohr_v2_opt_prompt`** | **20.56%** | 25.00% | 53.19% | 21.26% | 0.00% | **0.0% (0/9)** | 368.8 ms |
| `p12312b (74)` — `ohr_v2_opt` | 23.89% | 28.33% | 48.94% | 24.71% | 0.00% | **0.0% (0/9)** | 260.6 ms |
| `p12312b (74)` — `hynt_150m_int8` | 34.44% | 35.56% | 42.55% | 35.63% | 0.00% | 100.0% (9/9) | 52.8 ms |
| `p12312b (74)` — `ohr_v0_baseline` | 40.00% | 43.33% | 36.17% | 41.38% | 0.00% | **0.0% (0/9)** | 170.8 ms |
