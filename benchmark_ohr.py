#!/usr/bin/env python3
"""Reproducible performance & accuracy benchmark for Arthur-Ficial/ohr on Apple Silicon."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import statistics
import subprocess
import time
import urllib.error
import urllib.request
import uuid
import wave

OHR_ROOT = Path(__file__).resolve().parent
OHR_BIN = OHR_ROOT / ".build" / "release" / "ohr"
AUDIO_DIR = OHR_ROOT / "benchmark_audio"
SERVER_URL = "http://127.0.0.1:18434/v1/audio/transcriptions"
VI_DIR = Path("/Users/vutrongnhannghia/Code/01-Home-Assistant/viet_voice_pro/work/stt_recordings_2026-11-27/audio/154_Nguyen_Xi")

CLIPS = [
    # 5 short smart-home commands
    {"id": "short_01", "tier": "short", "voice": "Samantha", "text": "Turn off the living room air conditioner."},
    {"id": "short_02", "tier": "short", "voice": "Eddy (English (US))", "text": "Turn on all the kitchen lights."},
    {"id": "short_03", "tier": "short", "voice": "Flo (English (US))", "text": "Set the bedroom temperature to twenty four degrees."},
    {"id": "short_04", "tier": "short", "voice": "Daniel (English (UK))", "text": "Dim the desk lamp to fifty percent."},
    {"id": "short_05", "tier": "short", "voice": "Karen", "text": "Stop playing music on the living room speaker."},
    # 5 medium conversational sentences
    {"id": "med_01", "tier": "medium", "voice": "Samantha", "text": "What is the weather forecast for tomorrow morning in Saigon?"},
    {"id": "med_02", "tier": "medium", "voice": "Eddy (English (US))", "text": "Please check whether the front porch light is still turned on."},
    {"id": "med_03", "tier": "medium", "voice": "Flo (English (US))", "text": "Turn off the chandelier while I finish working on this report."},
    {"id": "med_04", "tier": "medium", "voice": "Daniel (English (UK))", "text": "Play the latest technology news podcast on the office speaker."},
    {"id": "med_05", "tier": "medium", "voice": "Karen", "text": "Open the study curtains halfway and lower the fan speed to two."},
    # 5 longer multi-clause / numeric sentences
    {"id": "long_01", "tier": "long", "voice": "Samantha", "text": "After everyone goes upstairs to sleep at ten thirty, turn off the hallway lights and keep only the night lamp running."},
    {"id": "long_02", "tier": "long", "voice": "Eddy (English (US))", "text": "Apple SpeechAnalyzer runs completely on device without cloud latency, API keys, or external network connections."},
    {"id": "long_03", "tier": "long", "voice": "Flo (English (US))", "text": "Our latency benchmark measures cold startup overhead, warm HTTP throughput, real time factor, and word error rate across fifteen clips."},
    {"id": "long_04", "tier": "long", "voice": "Daniel (English (UK))", "text": "Please remind me at three fifteen PM to inspect server rack number four and backup the database snapshot."},
    {"id": "long_05", "tier": "long", "voice": "Karen", "text": "Notice how punctuation, capitalization, and spoken numbers twenty four or fifty percent are formatted by the local recognizer."},
]


def normalize_words(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    # Normalize common numeric spellings for fair semantic WER comparison
    num_map = {
        "2": "two", "3": "three", "4": "four", "15": "fifteen",
        "24": "twenty four", "30": "thirty", "50": "fifty", "10": "ten",
        "pm": "pm", "p.m.": "pm", "%": " percent",
    }
    for k, v in num_map.items():
        if k == "%":
            text = text.replace("%", " percent")
        elif k == "p.m.":
            text = text.replace("p.m.", "pm")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text)
    out = []
    for tok in cleaned.split():
        if tok in num_map and tok not in ("%", "p.m."):
            out.extend(num_map[tok].split())
        else:
            out.append(tok)
    return out


def wer(ref_words: list[str], hyp_words: list[str]) -> tuple[int, int, float]:
    n, m = len(ref_words), len(hyp_words)
    if n == 0:
        return (m, 0, float(m > 0))
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    edits = dp[m]
    return edits, n, edits / n


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def synthesize_audio() -> list[dict]:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for clip in CLIPS:
        aiff = AUDIO_DIR / f"{clip['id']}.aiff"
        wav = AUDIO_DIR / f"{clip['id']}.wav"
        if not wav.exists():
            subprocess.run(["say", "-v", clip["voice"], "-o", str(aiff), clip["text"]], check=True)
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
                check=True,
            )
            aiff.unlink(missing_ok=True)
        records.append({**clip, "wav": wav, "duration_s": wav_duration(wav)})
    silence_wav = AUDIO_DIR / "silence_2s.wav"
    if not silence_wav.exists():
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "2", "-c:a", "pcm_s16le", str(silence_wav)],
            check=True,
        )
    records.append({"id": "silence_2s", "tier": "silence", "voice": "none", "text": "", "wav": silence_wav, "duration_s": wav_duration(silence_wav)})
    return records


def post_multipart(wav_path: Path, language: str = "en-US") -> tuple[int, str, float]:
    boundary = f"----ohrbench{uuid.uuid4().hex}"
    body = bytearray()
    for name, val in (("model", "apple-speechanalyzer"), ("language", language), ("response_format", "verbose_json")):
        body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode())
    body.extend(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{wav_path.name}\"\r\nContent-Type: audio/wav\r\n\r\n".encode()
    )
    body.extend(wav_path.read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        SERVER_URL,
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode()
            dt = (time.perf_counter() - t0) * 1000.0
            return resp.status, raw, dt
    except urllib.error.HTTPError as err:
        raw = err.read().decode(errors="replace")
        dt = (time.perf_counter() - t0) * 1000.0
        return err.code, raw, dt


def run_cli(wav_path: Path, language: str = "en-US") -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(OHR_BIN), "-l", language, "-o", "json", str(wav_path)],
        capture_output=True, text=True, check=False,
    )
    dt = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip(), dt


def main() -> None:
    clips = synthesize_audio()

    # 1. HTTP cold call (first clip after startup) + warm pass over all 16 clips
    cold_status, cold_raw, cold_ms = post_multipart(clips[0]["wav"], "en-US")
    http_rows = []
    for c in clips:
        status, raw, ms = post_multipart(c["wav"], "en-US")
        payload = json.loads(raw) if status == 200 else {"error": raw}
        hyp = payload.get("text", "")
        ref_w = normalize_words(c["text"])
        hyp_w = normalize_words(hyp)
        edits, ref_n, w = wer(ref_w, hyp_w)
        http_rows.append({
            "id": c["id"],
            "tier": c["tier"],
            "voice": c["voice"],
            "duration_s": round(c["duration_s"], 3),
            "latency_ms": round(ms, 2),
            "rtf": round((ms / 1000.0) / c["duration_s"], 4),
            "status": status,
            "ref": c["text"],
            "hyp": hyp,
            "wer": round(w, 4),
            "edits": edits,
            "ref_words": ref_n,
            "exact": ref_w == hyp_w,
        })

    # 2. HTTP concurrency test (4 workers across the 15 speech clips, total 30 requests = 2 passes)
    speech_clips = [c for c in clips if c["tier"] != "silence"]
    conc_inputs = speech_clips * 2
    t_conc0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        conc_results = list(pool.map(lambda c: (c["duration_s"], *post_multipart(c["wav"], "en-US")), conc_inputs))
    conc_wall_ms = (time.perf_counter() - t_conc0) * 1000.0
    conc_lats = [r[3] for r in conc_results]
    conc_ok = sum(1 for r in conc_results if r[1] == 200)
    conc_audio_s = sum(r[0] for r in conc_results)

    # 3. CLI one-shot timing across all 16 clips
    cli_rows = []
    for c in clips:
        rc, out, err, ms = run_cli(c["wav"], "en-US")
        cli_rows.append({
            "id": c["id"],
            "tier": c["tier"],
            "duration_s": round(c["duration_s"], 3),
            "latency_ms": round(ms, 2),
            "rtf": round((ms / 1000.0) / c["duration_s"], 4),
            "rc": rc,
        })

    # 4. Probe 3 real Vietnamese clips from 154 Nguyen Xi (vi-VN & en-US)
    vi_probes = []
    for wav in sorted(VI_DIR.glob("*.wav"))[:3]:
        s_vi, raw_vi, ms_vi = post_multipart(wav, "vi-VN")
        s_en, raw_en, ms_en = post_multipart(wav, "en-US")
        vi_probes.append({
            "file": wav.name,
            "vi_status": s_vi,
            "vi_body": raw_vi[:240],
            "vi_ms": round(ms_vi, 2),
            "en_status": s_en,
            "en_body": raw_en[:240],
            "en_ms": round(ms_en, 2),
        })

    speech_http = [r for r in http_rows if r["tier"] != "silence"]
    speech_lats = [r["latency_ms"] for r in speech_http]
    speech_rtfs = [r["rtf"] for r in speech_http]
    total_edits = sum(r["edits"] for r in speech_http)
    total_ref_words = sum(r["ref_words"] for r in speech_http)
    exact_matches = sum(1 for r in speech_http if r["exact"])
    silence_row = next(r for r in http_rows if r["tier"] == "silence")
    cli_speech_lats = [r["latency_ms"] for r in cli_rows if r["tier"] != "silence"]

    summary = {
        "cold_http_ms": round(cold_ms, 2),
        "cold_status": cold_status,
        "http_speech_count": len(speech_http),
        "http_p50_ms": round(percentile(speech_lats, 0.50), 2),
        "http_p95_ms": round(percentile(speech_lats, 0.95), 2),
        "http_mean_ms": round(statistics.mean(speech_lats), 2),
        "http_rtf_p50": round(percentile(speech_rtfs, 0.50), 4),
        "http_rtf_mean": round(statistics.mean(speech_rtfs), 4),
        "http_wer_pct": round((total_edits / total_ref_words) * 100.0, 2),
        "http_exact_pct": round((exact_matches / len(speech_http)) * 100.0, 2),
        "silence_hyp": silence_row["hyp"],
        "cli_p50_ms": round(percentile(cli_speech_lats, 0.50), 2),
        "cli_p95_ms": round(percentile(cli_speech_lats, 0.95), 2),
        "cli_mean_ms": round(statistics.mean(cli_speech_lats), 2),
        "conc4_requests": len(conc_results),
        "conc4_ok": conc_ok,
        "conc4_wall_ms": round(conc_wall_ms, 2),
        "conc4_p50_ms": round(percentile(conc_lats, 0.50), 2),
        "conc4_p95_ms": round(percentile(conc_lats, 0.95), 2),
        "conc4_effective_rtf": round((conc_wall_ms / 1000.0) / conc_audio_s, 4),
    }

    out = {"summary": summary, "http_rows": http_rows, "cli_rows": cli_rows, "vi_probes": vi_probes}
    (OHR_ROOT / "benchmark_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n=== BY TIER ===")
    for tier in ("short", "medium", "long"):
        sub = [r for r in speech_http if r["tier"] == tier]
        t_edits = sum(r["edits"] for r in sub)
        t_words = sum(r["ref_words"] for r in sub)
        print(
            f"{tier:6s} | n={len(sub)} | dur_mean={statistics.mean(r['duration_s'] for r in sub):.2f}s"
            f" | http_p50={percentile([r['latency_ms'] for r in sub], 0.5):.1f}ms"
            f" | rtf_p50={percentile([r['rtf'] for r in sub], 0.5):.4f}"
            f" | wer={t_edits/t_words*100:.2f}%"
            f" | exact={sum(r['exact'] for r in sub)}/{len(sub)}"
        )
    print("\n=== VI PROBES ===")
    for p in vi_probes:
        print(p)


if __name__ == "__main__":
    main()
