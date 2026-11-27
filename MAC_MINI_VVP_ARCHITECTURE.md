# Kiến trúc Triển khai Mac mini + `ohr` làm STT Cục bộ Siêu tốc cho Viet Voice Pro

Tài liệu thiết kế chuẩn để sau này gắn thêm **Mac mini (Apple Silicon, macOS 26+)** vào hạ tầng Home Assistant (`154 Nguyễn Xí` & `P12312B`), dùng binary [`ohr`](file:///Users/vutrongnhannghia/Code/02-Voice-AI/ohr/.build/release/ohr) đã tối ưu (Apple `SpeechAnalyzer` / `DictationTranscriber` chạy trên Apple Neural Engine) kết hợp bộ sinh prompt tự động theo danh sách thiết bị & phòng từng nhà ([`prompt_generator.py`](file:///Users/vutrongnhannghia/Code/02-Voice-AI/stt-benchmark/prompt_generator.py)).

---

## 1. Tại sao chọn Mac mini + `ohr` v2 làm STT Tier 1?

Số liệu benchmark thực tế trên **1,747 mẫu WAV** ([`stt_benchmark.db`](file:///Users/vutrongnhannghia/Code/02-Voice-AI/stt-benchmark/stt_benchmark.db)):

| Mô hình / Node | Phần cứng | Assist Equiv WER (1,088) | Exact | `p12312b` WER (47) | Silence bịa chữ (228) | Latency p50 | Chi phí |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ohr_v2_opt_prompt`** | Apple Silicon (ANE) | **18.11%** | **64.61%** | **20.56%** | **11.8% (`8.8%` VAD)** | 326.1 ms | **0 đ** |
| `gemini-3.1-flash-lite` | Google Cloud API | 18.32% | **68.01%** | **16.11%** | 29.4% (`21.5%` VAD) | 2,132.0 ms | Quota/API |
| **`hynt_150m_v2_opt`** | CPU 2T (cục bộ mới) | **19.97%** | 64.52% | 28.33% | 28.5% | **55.8 ms** | 0 đ |
| `hynt_150m_int8` (cũ CT 102) | CPU (Intel N100 2T) | 22.12% | 61.31% | 34.44% | 99.6% (`43.9%` VAD) | 58.0 ms (Mac) / ~200 ms (N100) | 0 đ |

**Kết luận kiến trúc:**
- `ohr_v2_opt_prompt` đạt **Assist Equiv WER thấp nhất (`18.11%`)**, nhanh hơn Gemini **6.5×** (`326 ms` vs `2,132 ms`), không lo quota/mất mạng, và giữ Silence Hallucination ở **`0.0% (0/9)`** trên mic thu xa như `P12312B`.
- Với câu đa nghĩa / ồn nặng hoặc chưa phân giải được Intent ở tầng Local, Viet Voice Pro bật sẵn cơ chế **Smart Gemini Rescue (`gemini-3.1-flash-lite`)** để "cứu" riêng những ca đó mà không tốn quota đại trà.

---

## 2. Cấu hình & Dịch vụ `launchd` trên Mac mini

### A. Build & Kiểm thử Binary trên Mac mini

```bash
cd ~/Code/02-Voice-AI/ohr
swift build -c release
swift run ohr-tests   # Xác minh 119/119 unit tests pass
```

Hoặc copy trực tiếp binary release arm64 và tải sẵn bộ model `DictationTranscriber` tiếng Việt (`vi_VN`) một lần:

```bash
./.build/release/ohr --language vi_VN /path/to/sample.wav
```

### B. `LaunchAgent` tự chạy khi khởi động Mac mini

Tạo `~/Library/LaunchAgents/vn.vtnn.ohr-stt.plist` (chạy dưới user session vì `Speech.framework` cần quyền Speech/System session):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>vn.vtnn.ohr-stt</string>
    <key>ProgramArguments</key>
    <array>
        <string>/Users/vutrongnhannghia/Code/02-Voice-AI/ohr/.build/release/ohr</string>
        <string>--serve</string>
        <string>--host</string>
        <string>0.0.0.0</string>
        <string>--port</string>
        <string>18434</string>
        <string>--language</string>
        <string>vi_VN</string>
        <string>--max-concurrent</string>
        <string>4</string>
        <string>--no-origin-check</string>
        <string>--public-health</string>
    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>OHR_TOKEN</key>
        <string>__REPLACE_WITH_LONG_RANDOM_BEARER_TOKEN__</string>
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>/tmp/ohr-stt.out.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/ohr-stt.err.log</string>
</dict>
</plist>
```

> [!IMPORTANT]
> Trong [`Sources/main.swift`](file:///Users/vutrongnhannghia/Code/02-Voice-AI/ohr/Sources/main.swift#L74-L88), các cờ cần lưu ý cho Home Assistant / `cloudflared`:
> - `--host 127.0.0.1` nếu chỉ đi qua `cloudflared` / proxy trên chính Mac mini; `--host 0.0.0.0` nếu HA (`192.168.79.100`) gọi thẳng qua LAN.
> - Bắt buộc đặt `--token` / `OHR_TOKEN` khi lắng nghe `0.0.0.0` hoặc expose qua Tunnel.
> - `--no-origin-check` cần bật cho client non-browser (HA `aiohttp`) hoặc reverse proxy đổi header `Host`.
> - Không dùng `--no-enhance` và `--legacy`: giữ nguyên Pass-2 `300–3,400 Hz` bandpass + `transcriptionConfidence` + N-best phonetic rescoring trong [`Transcriber.swift`](file:///Users/vutrongnhannghia/Code/02-Voice-AI/ohr/Sources/Transcriber.swift).

Kích hoạt:

```bash
launchctl unload ~/Library/LaunchAgents/vn.vtnn.ohr-stt.plist 2>/dev/null || true
launchctl load -w ~/Library/LaunchAgents/vn.vtnn.ohr-stt.plist
curl -s http://127.0.0.1:18434/health
```

---

## 3. Kết nối Home Assistant Đa Nhà & Tiết kiệm Tối đa Quota Cloudflare

- **Nhà đặt cùng LAN với Mac mini (`154 Nguyễn Xí`)**: Home Assistant gọi trực tiếp `http://<MAC_MINI_LAN_IP>:18434/v1/audio/transcriptions` (**0 request Cloudflare**, độ trễ mạng < 1 ms).
- **Nhà từ xa (`P12312B`)**:
  - Chạy `cloudflared` daemon trên Mac mini trỏ thẳng tới `http://127.0.0.1:18434` (ví dụ `https://stt-mac.vtnn.io.vn`).
  - **Cấm proxy luồng âm thanh qua Cloudflare Worker hoặc Durable Object**: `cloudflared` Tunnel không giới hạn số request và băng thông audio, chỉ dùng header `Authorization: Bearer <OHR_TOKEN>` (hoặc chữ ký HMAC stateless kiểm tại local Nginx/Caddy trước `ohr`) -> **0% tốn quota Workers / DO / D1 / R2**.

---

## 4. Đặc tả Cơ chế Tự động Sinh Prompt Theo Thiết bị & Phòng Từng Nhà

Mỗi nhà (ví dụ `nha_minh` vs `p12312b`) có danh sách thiết bị và phòng khác nhau. Apple `Speech.framework` dùng `AnalysisContext.contextualStrings[.general]` (không hỗ trợ `SFCustomLanguageModelData` cho `vi_VN`), và có **4 nguyên tắc vàng đã kiểm chứng** để Prompt đạt hiệu quả cao nhất:

1. **Giới hạn `<= 95` cụm từ, mỗi cụm 1–3 từ** (`<= 4` từ chỉ với tên ghép không tách được như `máy lọc không khí`, `tắt tất cả đèn`): Danh sách quá dài làm loãng trọng số beam decoding của Apple; câu dài cả mệnh đề làm giảm độ khớp.
2. **Thứ tự ưu tiên từ cao xuống thấp**:
   1. **Tên phòng / Khu vực (Areas)** đã chuẩn hóa tiếng nói (`phòng khách`, `phòng ngủ`, `phòng ăn`, `phòng bếp`, `sân thượng`...).
   2. **Tên riêng / Ứng dụng Media / Thiết bị lõi (Core Nouns)** (`Netflix`, `YouTube`, `karaoke`, `loa Miu`, `đèn chùm`, `đèn trần`, `đèn quang`, `đèn tối`, `đèn bàn`, `máy lạnh`, `cửa cuốn`, `rèm vải`...).
   3. **Cụm 2–3 từ `Hành động + Thiết bị lõi`** chỉ sinh theo đúng `domain` có trong nhà đó (`bật/tắt đèn chùm`, `mở/đóng rèm`, `tăng/giảm nhiệt độ`, `mở Netflix` — không sinh `"bật rèm"` hay `"tăng nhiệt độ"` nếu nhà không có rèm/điều hòa).
   4. **Tên thiết bị đầy đủ ghép phòng (2–4 từ)** cho các đèn/công tắc đặc thù (`đèn chùm phòng khách`, `đèn phòng ăn`, `máy lạnh phòng khách`).
   5. **4–5 neo truy vấn phổ biến** (`mấy giờ rồi`, `thời tiết hôm nay`, `giá vàng hôm nay`, `kể chuyện cổ tích`).
3. **Chuẩn hóa cách đọc tự nhiên từ tên HA kỹ thuật**:
   - Mở rộng từ viết tắt hay đặt trong HA: `PK -> phòng khách`, `PN -> phòng ngủ`, `WC -> phòng tắm`, `CB -> công tắc`, `ĐH / AC -> máy lạnh`, `TV -> tivi`.
   - Loại bỏ hậu tố kỹ thuật (`zigbee`, `tuya`, `ble`, `matter`, `switch_1`, mã số `>= 100` như `650` trong `FPT Play 650`), chỉ giữ số tầng/đèn có nghĩa (`tầng 1`, `lầu 1`, `đèn trần 1`).
   - Giữ **chữ thường** cho tiếng Việt (chỉ viết hoa thương hiệu tiếng Anh như `Netflix`, `YouTube`, `FPT`) để tránh Apple `DictationTranscriber` tự viết hoa giữa câu.
4. **Cơ chế Auto-Regen theo Event + Hash (`Zero Overhead` mỗi lần nói)**:
   - Viết thành hàm thuần túy [`compile_ohr_prompt`](file:///Users/vutrongnhannghia/Code/02-Voice-AI/stt-benchmark/prompt_generator.py) & [`catalog_hash`](file:///Users/vutrongnhannghia/Code/02-Voice-AI/stt-benchmark/prompt_generator.py).
   - Trong Home Assistant (`viet_voice_pro`): chỉ gọi lại hàm biên dịch khi:
     - Người dùng bấm **Lưu chọn thiết bị điều khiển** trong `ConfigFlow / OptionsFlow` (chọn `exposed_entities`), HOẶC
     - Nhận event `EVENT_ENTITY_REGISTRY_UPDATED` / `EVENT_AREA_REGISTRY_UPDATED` đối với entity nằm trong danh sách điều khiển.
   - Cache `(catalog_hash, compiled_prompt)` trong `hass.data[DOMAIN]` và đồng bộ ghi `hotwords.txt` (nếu dùng chung `hynt_150m_v2_opt`). Khi thu âm, VVP chỉ đính kèm chuỗi `prompt` sẵn có vào field `prompt` của `multipart/form-data` tới `POST /v1/audio/transcriptions` (**chi phí CPU ~0.0 ms lúc runtime**).

### Kiểm chứng bộ sinh tự động trên 2 nhà thật

Chạy kiểm chứng từ [`prompt_generator.py`](file:///Users/vutrongnhannghia/Code/02-Voice-AI/stt-benchmark/prompt_generator.py):
- [`homes/nha_minh.json`](file:///Users/vutrongnhannghia/Code/02-Voice-AI/stt-benchmark/homes/nha_minh.json) (`50` entity): tạo **95 cụm** (`hash: 6c2ad126606e`), tách gọn `Máy lạnh PK -> máy lạnh` + `phòng khách`, `CB Bếp -> công tắc bếp`, `Đèn WC -> đèn phòng tắm`.
- [`homes/p12312b.json`](file:///Users/vutrongnhannghia/Code/02-Voice-AI/stt-benchmark/homes/p12312b.json) (`13` entity): tạo **73 cụm** (`hash: 87868184db89`), đưa thẳng `đèn chùm`, `đèn quang`, `đèn tối`, `loa center`, `karaoke`, `Netflix`, `phòng ăn` lên nhóm ưu tiên đầu — giải thích vì sao `ohr_v2_opt_prompt` kéo `p12312b` từ `40.00%` (gốc) xuống `20.56%` WER!

---

## 5. Chuỗi STT Đề xuất khi có Mac mini

1. **Tier 1 (Primary)**: Mac mini `ohr --serve` + `prompt` tự động theo nhà (`~326 ms`, `18.11%` Equiv WER, `0%` Silence bịa chữ ở `P12312B`).
2. **Tier 2 (Local Failover)**: CT 102 / LXC 111 `wyoming-vietnamese` (`hynt_150m_v2_opt` đã tối ưu 2 vòng với `bpe.vocab` + per-home `hotwords.txt` + `ys_log_probs` confidence gate) khi Mac mini bảo trì/offline.
3. **Tier 3 (Smart Intent Rescue)**: `gemini-3.1-flash-lite` chỉ kích hoạt trước khi đẩy LLM nếu bản ghi chữ Tier 1/2 chưa rõ nghĩa / không khớp intent cục bộ.
