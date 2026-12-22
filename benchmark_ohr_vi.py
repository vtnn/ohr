#!/usr/bin/env python3
"""Benchmark ohr (Apple DictationTranscriber vi-VN) on all 174 real VVP Vietnamese recordings."""

from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time
import unicodedata
import urllib.request
import uuid
import wave

OHR_ROOT = Path(__file__).resolve().parent
OHR_BIN = OHR_ROOT / ".build" / "release" / "ohr"
VVP_ROOT = Path("/Users/vutrongnhannghia/Code/01-Home-Assistant/viet_voice_pro")
REC_BASE = VVP_ROOT / "work" / "stt_recordings_2026-11-27"
SERVER_URL = "http://127.0.0.1:18434/v1/audio/transcriptions"

SAMPLE_RATE = 16000
VAD_GAIN_MAX_DB = 12.0


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for line in (VVP_ROOT / ".env").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            env[k.strip()] = v.strip().strip("'\"")
    return env


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def apply_agc_wav(src_wav: Path, dst_wav: Path) -> None:
    with wave.open(str(src_wav), "rb") as w:
        raw = w.readframes(w.getnframes())
    pcm = array("h")
    pcm.frombytes(raw)
    if len(pcm) > 0:
        rms = math.sqrt(sum(s * s for s in pcm) / len(pcm)) / 32768.0
        peak = max(abs(s) for s in pcm) / 32768.0
        if rms >= 1e-6 and peak >= 1e-5:
            gain = min(0.08 / rms, 0.90 / peak, 10.0 ** (VAD_GAIN_MAX_DB / 20.0))
            if gain > 1.0:
                pcm = array("h", (max(-32768, min(32767, int(round(s * gain)))) for s in pcm))
    with wave.open(str(dst_wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.tobytes())


def clean_vi(text: str) -> str:
    txt = unicodedata.normalize("NFC", text or "").strip()
    return re.sub(r"\s+", " ", txt).strip().lower()


def words(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())


def strip_accents(text: str) -> str:
    s = unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def lev(a: list | str, b: list | str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return round(s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def post_wav(wav_path: Path, language: str = "vi-VN") -> tuple[int, str, float]:
    boundary = f"----ohrvi{uuid.uuid4().hex}"
    body = bytearray()
    for name, val in (("model", "apple-speechanalyzer"), ("language", language), ("response_format", "verbose_json")):
        body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode())
    body.extend(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{wav_path.name}\"\r\nContent-Type: audio/wav\r\n\r\n".encode()
    )
    body.extend(wav_path.read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        SERVER_URL, data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode()
        dt = (time.perf_counter() - t0) * 1000.0
        payload = json.loads(raw)
        return resp.status, payload.get("text", ""), dt


def judge_intent(apiproxy_base: str, apiproxy_key: str, rows: list[dict], hyps: dict[str, str]) -> dict[str, bool]:
    root_url = apiproxy_base.rstrip("/").removesuffix("/v1")
    url = f"{root_url}/v1beta/models/gemini-3-flash:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": apiproxy_key,
        "Authorization": f"Bearer {apiproxy_key}",
    }
    intent_map: dict[str, bool] = {}
    for i in range(0, len(rows), 20):
        batch = rows[i : i + 20]
        items = [
            {
                "id": r["id"],
                "audio_type": r["audio_type"],
                "reference_text": r["reference_text"],
                "candidate_text": hyps[r["id"]],
            }
            for r in batch
        ]
        prompt = (
            "Đánh giá xem `candidate_text` có giữ đúng ý định/nội dung chính của `reference_text` không.\n"
            "Quy tắc:\n"
            "- audio_type='command' hoặc 'chatter': true nếu giữ đúng hành động/thiết bị/phòng/ý chính (bỏ qua dấu câu, viết hoa); false nếu sai từ khóa làm lệch ý hoặc rỗng.\n"
            "- audio_type='noise_only': true nếu candidate_text rỗng, false nếu bịa chữ.\n"
            "Trả về DUY NHẤT JSON object map `{ \"<id>\": true | false }`.\n"
            f"Dữ liệu:\n{json.dumps(items, ensure_ascii=False)}"
        )
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "low"}, "responseMimeType": "application/json"},
        }
        req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=45) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        parts = payload.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        raw_txt = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        raw_txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_txt, flags=re.DOTALL).strip()
        res_map = json.loads(raw_txt)
        for rid, val in res_map.items():
            intent_map[rid] = bool(val)
    return intent_map


def summarize_dataset(rows: list[dict], preds: dict[str, dict], intents: dict[str, bool]) -> dict:
    lats = [preds[r["id"]]["latency_ms"] for r in rows]
    rtfs = [preds[r["id"]]["rtf"] for r in rows]
    cmds = [r for r in rows if r["audio_type"] == "command"]
    noises = [r for r in rows if r["audio_type"] == "noise_only"]

    cmd_edits = cmd_words = cmd_noacc_edits = cmd_exact = cmd_intent = 0
    for r in cmds:
        ref_w = words(r["reference_text"])
        hyp_w = words(preds[r["id"]]["text"])
        cmd_edits += lev(ref_w, hyp_w)
        cmd_words += len(ref_w)
        cmd_noacc_edits += lev([strip_accents(w) for w in ref_w], [strip_accents(w) for w in hyp_w])
        if ref_w == hyp_w:
            cmd_exact += 1
        if intents.get(r["id"]):
            cmd_intent += 1

    hallucinations = sum(1 for r in noises if clean_vi(preds[r["id"]]["text"]) != "")
    return {
        "clips": len(rows),
        "commands": len(cmds),
        "noise_only": len(noises),
        "latency_p50_ms": pct(lats, 0.50),
        "latency_p95_ms": pct(lats, 0.95),
        "latency_mean_ms": round(statistics.mean(lats), 2),
        "rtf_p50": round(statistics.median(rtfs), 4),
        "cmd_wer_pct": round((cmd_edits / max(1, cmd_words)) * 100.0, 2),
        "cmd_wer_toneless_pct": round((cmd_noacc_edits / max(1, cmd_words)) * 100.0, 2),
        "cmd_exact_pct": round((cmd_exact / max(1, len(cmds))) * 100.0, 2),
        "cmd_exact_cnt": f"{cmd_exact}/{len(cmds)}",
        "cmd_intent_pct": round((cmd_intent / max(1, len(cmds))) * 100.0, 2),
        "cmd_intent_cnt": f"{cmd_intent}/{len(cmds)}",
        "noise_hallucination_cnt": f"{hallucinations}/{len(noises)}",
        "noise_hallucination_pct": round((hallucinations / max(1, len(noises))) * 100.0, 2) if noises else 0.0,
    }


def main() -> None:
    env = load_env()
    meta_by_id = {r["id"]: r for r in json.loads((REC_BASE / "metadata.json").read_text(encoding="utf-8"))}
    refs_all = [json.loads(line) for line in (REC_BASE / "reference_judgements.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    rows_by_home: dict[str, list[dict]] = {"P12312B": [], "154 Nguyen Xi": []}
    for entry in refs_all:
        rid = entry["id"]
        j = entry["judgement"]
        wav_path = REC_BASE / meta_by_id[rid]["local_path"]
        rows_by_home[entry["home_label"]].append({
            "id": rid,
            "wav": wav_path,
            "duration_s": wav_duration(wav_path),
            "audio_type": j["audio_type"],
            "reference_text": j["reference_text"] or "",
        })

    # Warm up once on server
    post_wav(rows_by_home["P12312B"][0]["wav"], "vi-VN")

    runs: dict[str, tuple[list[dict], dict[str, dict], dict[str, bool]]] = {}

    # Run 1: P12312B raw (74)
    p123_raw = {}
    for r in rows_by_home["P12312B"]:
        status, txt, ms = post_wav(r["wav"], "vi-VN")
        p123_raw[r["id"]] = {"status": status, "text": txt, "clean": clean_vi(txt), "latency_ms": ms, "rtf": (ms / 1000.0) / r["duration_s"]}
    p123_raw_intents = judge_intent(env["LLM_BASE_URL"], env["LLM_API_KEY"], rows_by_home["P12312B"], {k: v["clean"] for k, v in p123_raw.items()})
    runs["ohr_p12312b_raw"] = (rows_by_home["P12312B"], p123_raw, p123_raw_intents)

    # Run 2: P12312B +12 dB AGC (74)
    p123_agc = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for r in rows_by_home["P12312B"]:
            agc_wav = tmp_path / f"{r['id']}.wav"
            apply_agc_wav(r["wav"], agc_wav)
            status, txt, ms = post_wav(agc_wav, "vi-VN")
            p123_agc[r["id"]] = {"status": status, "text": txt, "clean": clean_vi(txt), "latency_ms": ms, "rtf": (ms / 1000.0) / r["duration_s"]}
    p123_agc_intents = judge_intent(env["LLM_BASE_URL"], env["LLM_API_KEY"], rows_by_home["P12312B"], {k: v["clean"] for k, v in p123_agc.items()})
    runs["ohr_p12312b_agc12db"] = (rows_by_home["P12312B"], p123_agc, p123_agc_intents)

    # Run 3: 154 Nguyen Xi raw (100)
    nx_raw = {}
    for r in rows_by_home["154 Nguyen Xi"]:
        status, txt, ms = post_wav(r["wav"], "vi-VN")
        nx_raw[r["id"]] = {"status": status, "text": txt, "clean": clean_vi(txt), "latency_ms": ms, "rtf": (ms / 1000.0) / r["duration_s"]}
    nx_raw_intents = judge_intent(env["LLM_BASE_URL"], env["LLM_API_KEY"], rows_by_home["154 Nguyen Xi"], {k: v["clean"] for k, v in nx_raw.items()})
    runs["ohr_154nx_raw"] = (rows_by_home["154 Nguyen Xi"], nx_raw, nx_raw_intents)

    # Run 4: 10-clip CLI one-shot timing
    cli_lats = []
    for r in rows_by_home["P12312B"][:10]:
        t0 = time.perf_counter()
        subprocess.run([str(OHR_BIN), "-l", "vi-VN", "-o", "json", str(r["wav"])], capture_output=True, check=True)
        cli_lats.append((time.perf_counter() - t0) * 1000.0)

    summaries = {name: summarize_dataset(rows, preds, ints) for name, (rows, preds, ints) in runs.items()}
    summaries["cli_10clips"] = {"p50_ms": pct(cli_lats, 0.50), "p95_ms": pct(cli_lats, 0.95), "mean_ms": round(statistics.mean(cli_lats), 2)}

    details = {}
    for name, (rows, preds, ints) in runs.items():
        details[name] = [
            {
                "id": r["id"],
                "audio_type": r["audio_type"],
                "ref": r["reference_text"],
                "hyp": preds[r["id"]]["text"],
                "intent_ok": ints.get(r["id"], False),
                "latency_ms": round(preds[r["id"]]["latency_ms"], 2),
            }
            for r in rows
        ]

    (OHR_ROOT / "benchmark_vi_results.json").write_text(
        json.dumps({"summaries": summaries, "details": details}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
