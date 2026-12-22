#!/usr/bin/env python3
"""Comprehensive benchmark of optimized Apple Speech (`ohr`) across ALL 1,747 clips:
  - Corpus A: 1,296 WAVs from `work/stt_eval` (command/query/ambient/silence + VVP simulation)
  - Corpus B: 451 WAVs from `work/stt_recordings_2026-11-27` (74 P12312B + 377 154 Nguyen Xi)
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
import uuid
import wave

VVP_ROOT = Path("/Users/vutrongnhannghia/Code/01-Home-Assistant/viet_voice_pro")
EVAL_DIR = VVP_ROOT / "work" / "stt_eval"
REC_DIR = VVP_ROOT / "work" / "stt_recordings_2026-11-27"
OHR_ROOT = Path(__file__).resolve().parent
SERVER_URL = "http://127.0.0.1:18434/v1/audio/transcriptions"

sys.path.insert(0, str(EVAL_DIR))
from evaluate_metrics import compute_asr_metrics, norm_strict, norm_equiv, vvp_matches  # type: ignore

SMARTHOME_PROMPT = ", ".join([
    "bật đèn", "tắt đèn", "bật đèn chùm", "tắt đèn chùm", "đèn chùm", "đèn led", "đèn trần",
    "đèn ngủ", "đèn cầu thang", "đèn hành lang", "đèn ban công", "đèn hồ cá", "đèn bếp",
    "đèn tổng", "đèn tối", "đèn trắng", "đèn vàng", "bật máy lạnh", "tắt máy lạnh",
    "máy lạnh", "điều hòa", "tăng nhiệt độ", "giảm nhiệt độ", "nhiệt độ", "chế độ làm mát",
    "phòng khách", "phòng ngủ", "phòng bếp", "phòng tắm", "phòng thờ", "sân thượng",
    "ban công", "lối đi bếp", "cửa cổng", "khóa cổng", "mở cửa", "đóng cửa",
    "mở rèm", "đóng rèm", "rèm vải", "công tắc", "ổ cắm", "quạt phòng ngủ",
    "tivi", "mở tivi", "tắt tivi", "mở Netflix", "mở YouTube", "karaoke", "bật center",
    "phát nhạc", "dừng nhạc", "chuyển bài", "tăng âm lượng", "giảm âm lượng",
    "mấy giờ rồi", "thời tiết hôm nay", "giá vàng hôm nay", "tin tức công nghệ",
    "tắt tất cả đèn", "bật tất cả đèn", "trạng thái máy lạnh", "camera", "loa phòng khách",
    "loa phòng tắm", "CB cầu thang", "CB bếp", "máy lọc không khí"
])


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    env_path = VVP_ROOT / ".env"
    if not env_path.is_file():
        return env
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            env[k.strip()] = v.strip().strip("'\"")
    return env


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return round(s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def clean_vi(text: str) -> str:
    txt = unicodedata.normalize("NFC", text or "").strip()
    return re.sub(r"\s+", " ", txt).strip().lower()


def r2_words(text: str) -> list[str]:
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


def post_wav(
    wav_path: Path,
    *,
    language: str = "vi-VN",
    prompt: str | None = None,
    enhance_audio: bool = True,
    legacy: bool = False,
) -> tuple[str, float]:
    boundary = f"----ohrbench{uuid.uuid4().hex}"
    fields: list[tuple[str, str]] = [
        ("model", "apple-speechanalyzer"),
        ("language", language),
        ("response_format", "json"),
        ("enhance_audio", "true" if enhance_audio else "false"),
        ("legacy", "true" if legacy else "false"),
    ]
    if prompt:
        fields.append(("prompt", prompt))
    body = bytearray()
    for name, val in fields:
        body.extend(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{val}\r\n'.encode("utf-8")
        )
    body.extend(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{wav_path.name}"\r\nContent-Type: audio/wav\r\n\r\n'.encode("utf-8")
    )
    body.extend(wav_path.read_bytes())
    body.extend(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    req = urllib.request.Request(
        SERVER_URL,
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return payload.get("text", ""), dt_ms


def run_batch(
    items: list[tuple[str, Path, float]],
    *,
    prompt: str | None,
    enhance_audio: bool,
    legacy: bool,
    workers: int = 6,
    label: str = "",
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    t_wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                post_wav,
                wp,
                prompt=prompt,
                enhance_audio=enhance_audio,
                legacy=legacy,
            ): (rid, dur)
            for rid, wp, dur in items
        }
        done = 0
        for fut in as_completed(futs):
            rid, dur = futs[fut]
            try:
                txt, ms = fut.result()
            except Exception as e:
                txt, ms = "", 0.0
                print(f"  WARN [{label}] {rid}: {e}", flush=True)
            out[rid] = {
                "text": txt,
                "clean": clean_vi(txt),
                "latency_ms": round(ms, 2),
                "rtf": round((ms / 1000.0) / max(dur, 1e-4), 4),
                "duration_s": dur,
            }
            done += 1
            if done % 300 == 0 or done == len(items):
                elapsed = time.perf_counter() - t_wall0
                print(f"  [{label}] {done}/{len(items)} clips ({elapsed:.1f}s)", flush=True)
    out["_wall_s"] = round(time.perf_counter() - t_wall0, 2)  # type: ignore
    return out


def simulate_vvp_via_node(records: dict[str, dict[str, str]]) -> dict[str, dict]:
    node_code = r"""
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
const [appJsPath, snapPath, inPath] = process.argv.slice(2);
const snap = JSON.parse(readFileSync(snapPath, 'utf8'));
const targets = snap[1].results.map(t => ({
  target_id: t.target_id, name: t.name,
  aliases: (() => { try { return JSON.parse(t.aliases || '[]'); } catch { return []; } })(),
}));
const homeRules = [];
for (const r of snap[2].results) {
  if (r.vocabulary) {
    try { const v = JSON.parse(r.vocabulary); if (v && typeof v === 'object') homeRules.push(v); } catch {}
  } else if (r.target_id && r.source && r.corrected && r.source !== r.corrected) {
    homeRules.push({ kind: 'phrase', source: r.source, corrected: r.corrected, target_id: r.target_id });
  }
}
const globalRules = snap[3].results.map(r => ({
  id: r.id, kind: r.kind, context: r.context, source: r.source, corrected: r.corrected, scope: r.scope,
}));
const code = readFileSync(appJsPath, 'utf8');
const context = vm.createContext({ loadedHomeTargets: targets, loadedHomeRules: homeRules, loadedGlobalRules: globalRules });
const startIdx = code.indexOf('function escapeRegExp(');
const endIdx = code.indexOf('let globalRevision = 0;');
vm.runInContext(code.slice(startIdx, endIdx), context);
const compact = res => ({
  status: res.status || 'unknown', intent: res.intent || null, action: res.action || null,
  target_id: res.target?.target_id || null, targetName: res.targetName || null,
  stationId: res.stationId || null, data: res.data || {}, normalized: res.normalized || '',
});
const input = JSON.parse(readFileSync(inPath, 'utf8'));
const out = {};
for (const [id, modes] of Object.entries(input)) {
  out[id] = {};
  for (const [mode, txt] of Object.entries(modes)) {
    out[id][mode] = compact(context.simulateVVPResolution(txt));
  }
}
process.stdout.write(JSON.stringify(out));
"""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        js_p = td_p / "sim.mjs"
        in_p = td_p / "in.json"
        js_p.write_text(node_code, encoding="utf-8")
        in_p.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run(
            ["node", str(js_p), str(VVP_ROOT / "cloudflare_worker/src/portal/app.js"), str(EVAL_DIR / "d1_snapshot.json"), str(in_p)],
            capture_output=True, text=True, check=True,
        )
        return json.loads(proc.stdout)


def judge_intent_delta(
    apiproxy_base: str,
    apiproxy_key: str,
    rows: list[dict],
    hyps: dict[str, str],
    cached_by_ref_hyp: dict[tuple[str, str, str], bool],
) -> dict[str, bool]:
    intent_map: dict[str, bool] = {}
    need: list[dict] = []
    for r in rows:
        hyp = hyps[r["id"]]
        key = (r["audio_type"], clean_vi(r["reference_text"]), clean_vi(hyp))
        if r["audio_type"] == "noise_only":
            intent_map[r["id"]] = (clean_vi(hyp) == "")
        elif clean_vi(hyp) == "":
            intent_map[r["id"]] = False
        elif clean_vi(hyp) == clean_vi(r["reference_text"]):
            intent_map[r["id"]] = True
        elif key in cached_by_ref_hyp:
            intent_map[r["id"]] = cached_by_ref_hyp[key]
        else:
            need.append(r)

    if not need:
        return intent_map

    root_url = apiproxy_base.rstrip("/").removesuffix("/v1")
    url = f"{root_url}/v1beta/models/gemini-3-flash:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": apiproxy_key,
        "Authorization": f"Bearer {apiproxy_key}",
    }
    print(f"  Judging {len(need)} changed transcripts via Gemini (reused {len(rows) - len(need)} cached/exact)...", flush=True)
    for i in range(0, len(need), 25):
        batch = need[i : i + 25]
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
        req = urllib.request.Request(
            url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        parts = payload.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        raw_txt = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        raw_txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_txt, flags=re.DOTALL).strip()
        res_map = json.loads(raw_txt)
        for r in batch:
            val = bool(res_map.get(r["id"], False))
            intent_map[r["id"]] = val
            key = (r["audio_type"], clean_vi(r["reference_text"]), clean_vi(hyps[r["id"]]))
            cached_by_ref_hyp[key] = val
    return intent_map


def summarize_r2(rows: list[dict], preds: dict[str, dict], intents: dict[str, bool]) -> dict:
    lats = [preds[r["id"]]["latency_ms"] for r in rows]
    rtfs = [preds[r["id"]]["rtf"] for r in rows]
    cmds = [r for r in rows if r["audio_type"] == "command"]
    chats = [r for r in rows if r["audio_type"] == "chatter"]
    noises = [r for r in rows if r["audio_type"] == "noise_only"]

    cmd_edits = cmd_words = cmd_noacc_edits = cmd_exact = cmd_intent = cmd_empty = 0
    for r in cmds:
        ref_w = r2_words(r["reference_text"])
        hyp_w = r2_words(preds[r["id"]]["text"])
        if not hyp_w:
            cmd_empty += 1
        cmd_edits += lev(ref_w, hyp_w)
        cmd_words += len(ref_w)
        cmd_noacc_edits += lev([strip_accents(w) for w in ref_w], [strip_accents(w) for w in hyp_w])
        if ref_w == hyp_w:
            cmd_exact += 1
        if intents.get(r["id"]):
            cmd_intent += 1

    chat_intent = sum(1 for r in chats if intents.get(r["id"]))
    hallucinations = sum(1 for r in noises if clean_vi(preds[r["id"]]["text"]) != "")
    return {
        "clips": len(rows),
        "commands": len(cmds),
        "chatter": len(chats),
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
        "cmd_empty_cnt": cmd_empty,
        "chatter_intent_pct": round((chat_intent / max(1, len(chats))) * 100.0, 2) if chats else 0.0,
        "noise_hallucination_cnt": f"{hallucinations}/{len(noises)}",
        "noise_hallucination_pct": round((hallucinations / max(1, len(noises))) * 100.0, 2) if noises else 0.0,
    }


def main() -> None:
    env = load_env()

    # Load Corpus A (stt_eval: 1,296 WAVs)
    gt_eval = json.loads((EVAL_DIR / "results/ground_truth.json").read_text(encoding="utf-8"))
    preds_eval_existing = json.loads((EVAL_DIR / "results/new_candidates_predictions.json").read_text(encoding="utf-8"))
    vvp_eval_existing = json.loads((EVAL_DIR / "results/new_candidates_vvp.json").read_text(encoding="utf-8"))
    vad_pass_by_id = {p["id"]: bool(p.get("vad_gate_pass", True)) for p in preds_eval_existing}

    eval_items: list[tuple[str, Path, float]] = []
    for p in preds_eval_existing:
        rid = p["id"]
        wp = EVAL_DIR / "wav" / f"{rid}.wav"
        eval_items.append((rid, wp, wav_duration(wp)))
    print(f"Loaded Corpus A (stt_eval): {len(eval_items)} WAVs", flush=True)

    # Warmup
    post_wav(eval_items[0][1], prompt=SMARTHOME_PROMPT, enhance_audio=True, legacy=False)

    # Run sequential 200-clip speed benchmark (matching existing speed scripts)
    seq_items = eval_items[:200]
    seq_lats = []
    seq_audio_s = 0.0
    t_seq0 = time.perf_counter()
    for _, wp, dur in seq_items:
        _, ms = post_wav(wp, prompt=SMARTHOME_PROMPT, enhance_audio=True, legacy=False)
        seq_lats.append(ms)
        seq_audio_s += dur
    seq_wall = time.perf_counter() - t_seq0
    speed_seq_200 = {
        "count": len(seq_items),
        "total_audio_s": round(seq_audio_s, 2),
        "wall_s": round(seq_wall, 3),
        "rtf_wall": round(seq_wall / max(seq_audio_s, 1e-4), 4),
        "p50_ms": pct(seq_lats, 0.50),
        "p95_ms": pct(seq_lats, 0.95),
        "mean_ms": round(statistics.mean(seq_lats), 2),
    }
    print("Sequential 200-clip speed (ohr_opt_prompt):", speed_seq_200, flush=True)

    # Run all 3 configs on 1,296 stt_eval clips (concurrency=6)
    eval_runs: dict[str, dict[str, dict]] = {
        "ohr_baseline": run_batch(eval_items, prompt=None, enhance_audio=False, legacy=True, workers=6, label="stt_eval/baseline"),
        "ohr_opt": run_batch(eval_items, prompt=None, enhance_audio=True, legacy=False, workers=6, label="stt_eval/opt"),
        "ohr_opt_prompt": run_batch(eval_items, prompt=SMARTHOME_PROMPT, enhance_audio=True, legacy=False, workers=6, label="stt_eval/opt+prompt"),
    }

    # Build vad_gate:ohr_opt_prompt (exact same VAD gate drops as existing stt_eval models)
    vad_opt_prompt: dict[str, dict] = {"_wall_s": eval_runs["ohr_opt_prompt"]["_wall_s"]}  # type: ignore
    for rid, _, _ in eval_items:
        row = dict(eval_runs["ohr_opt_prompt"][rid])
        if not vad_pass_by_id.get(rid, True):
            row["text"] = ""
            row["clean"] = ""
        vad_opt_prompt[rid] = row
    eval_runs["vad_gate:ohr_opt_prompt"] = vad_opt_prompt

    # Evaluate ASR & VVP metrics on stt_eval (1,296)
    assistant_ids = [rid for rid, _, _ in eval_items if gt_eval[rid]["speech_type"] in ("command", "query")]
    command_ids = [rid for rid, _, _ in eval_items if gt_eval[rid]["speech_type"] == "command"]
    query_ids = [rid for rid, _, _ in eval_items if gt_eval[rid]["speech_type"] == "query"]
    ambient_ids = [rid for rid, _, _ in eval_items if gt_eval[rid]["speech_type"] == "ambient"]
    all_speech_ids = [rid for rid, _, _ in eval_items if gt_eval[rid]["has_speech"]]
    silence_ids = [rid for rid, _, _ in eval_items if not gt_eval[rid]["has_speech"]]

    subsets_eval = {
        "assistant_speech": assistant_ids,
        "command_only": command_ids,
        "query_only": query_ids,
        "ambient_only": ambient_ids,
        "all_speech": all_speech_ids,
    }

    vvp_input: dict[str, dict[str, str]] = {}
    for rid in assistant_ids:
        vvp_input[rid] = {k: eval_runs[k][rid]["text"] for k in eval_runs}
    vvp_sims = simulate_vvp_via_node(vvp_input)

    vvp_actionable_ids = [
        rid for rid in assistant_ids
        if vvp_eval_existing[rid]["ground_truth"]["status"] in ("resolved", "requires_ha_context")
    ]
    vvp_resolved_ids = [
        rid for rid in assistant_ids
        if vvp_eval_existing[rid]["ground_truth"]["status"] == "resolved"
    ]

    eval_summary: dict[str, dict] = {}
    for cfg_name, preds in eval_runs.items():
        cfg_metrics: dict[str, dict] = {"wall_s": preds["_wall_s"]}  # type: ignore
        for sub_name, id_list in subsets_eval.items():
            pairs = [(gt_eval[rid]["transcript"], preds[rid]["text"]) for rid in id_list]
            cfg_metrics[sub_name] = compute_asr_metrics(pairs)
        sil_hal = [norm_strict(preds[rid]["text"]) for rid in silence_ids if norm_strict(preds[rid]["text"])]
        cfg_metrics["silence"] = {
            "count": len(silence_ids),
            "hallucination_count": len(sil_hal),
            "hallucination_pct": round(100.0 * len(sil_hal) / max(1, len(silence_ids)), 2),
        }
        outcomes = Counter()
        for rid in vvp_actionable_ids:
            gt_s = vvp_eval_existing[rid]["ground_truth"]
            pr_s = vvp_sims[rid][cfg_name]
            ok, reason = vvp_matches(gt_s, pr_s)
            outcomes["matched" if ok else reason] += 1
        res_ok = sum(1 for rid in vvp_resolved_ids if vvp_matches(vvp_eval_existing[rid]["ground_truth"], vvp_sims[rid][cfg_name])[0])
        res_wrong = sum(
            1 for rid in vvp_resolved_ids
            if vvp_sims[rid][cfg_name]["status"] == "resolved"
            and not vvp_matches(vvp_eval_existing[rid]["ground_truth"], vvp_sims[rid][cfg_name])[0]
        )
        cfg_metrics["vvp"] = {
            "actionable_total": len(vvp_actionable_ids),
            "matched": outcomes["matched"],
            "match_pct": round(100.0 * outcomes["matched"] / max(1, len(vvp_actionable_ids)), 2),
            "resolved_only_total": len(vvp_resolved_ids),
            "resolved_only_match_pct": round(100.0 * res_ok / max(1, len(vvp_resolved_ids)), 2),
            "resolved_wrong_target_count": res_wrong,
        }
        eval_summary[cfg_name] = cfg_metrics

    # =========================================================================
    # Corpus B: 451 WAVs from work/stt_recordings_2026-11-27
    # =========================================================================
    meta_r2 = json.loads((REC_DIR / "metadata.json").read_text(encoding="utf-8"))
    meta_by_id = {r["id"]: r for r in meta_r2}
    refs_r2 = [
        json.loads(line)
        for line in (REC_DIR / "reference_judgements.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    r2_judged_rows: dict[str, list[dict]] = {"P12312B": [], "154 Nguyen Xi": []}
    for entry in refs_r2:
        rid = entry["id"]
        j = entry["judgement"]
        wp = REC_DIR / meta_by_id[rid]["local_path"]
        r2_judged_rows[entry["home_label"]].append({
            "id": rid,
            "wav": wp,
            "duration_s": wav_duration(wp),
            "audio_type": j["audio_type"],
            "reference_text": j["reference_text"] or "",
        })

    # Cache existing baseline intent_ok judgements from benchmark_vi_results.json
    prev_vi = json.loads((OHR_ROOT / "benchmark_vi_results.json").read_text(encoding="utf-8"))
    cached_intent: dict[tuple[str, str, str], bool] = {}
    for prev_key in ("ohr_p12312b_raw", "ohr_154nx_raw"):
        for d in prev_vi.get("details", {}).get(prev_key, []):
            cached_intent[(d["audio_type"], clean_vi(d["ref"]), clean_vi(d["hyp"]))] = bool(d["intent_ok"])

    # Run baseline, opt, opt+prompt on 174 judged clips + opt+prompt on remaining 277 clips (all 451)
    judged_ids_set = {r["id"] for rows in r2_judged_rows.values() for r in rows}
    judged_items = [(r["id"], r["wav"], r["duration_s"]) for rows in r2_judged_rows.values() for r in rows]
    remaining_items = [
        (r["id"], REC_DIR / r["local_path"], wav_duration(REC_DIR / r["local_path"]))
        for r in meta_r2
        if r["id"] not in judged_ids_set
    ]
    print(f"Loaded Corpus B (R2): {len(judged_items)} judged + {len(remaining_items)} remaining = {len(meta_r2)} WAVs", flush=True)

    r2_runs = {
        "ohr_baseline": run_batch(judged_items, prompt=None, enhance_audio=False, legacy=True, workers=6, label="r2_174/baseline"),
        "ohr_opt": run_batch(judged_items, prompt=None, enhance_audio=True, legacy=False, workers=6, label="r2_174/opt"),
        "ohr_opt_prompt_all451": run_batch(judged_items + remaining_items, prompt=SMARTHOME_PROMPT, enhance_audio=True, legacy=False, workers=6, label="r2_451/opt+prompt"),
    }

    r2_summaries: dict[str, dict] = {}
    for home_key, short_name in (("P12312B", "p12312b_74"), ("154 Nguyen Xi", "154nx_100")):
        rows = r2_judged_rows[home_key]
        for cfg_name, preds in r2_runs.items():
            hyps = {r["id"]: preds[r["id"]]["clean"] for r in rows}
            intents = judge_intent_delta(env["LLM_BASE_URL"], env["LLM_API_KEY"], rows, hyps, cached_intent)
            r2_summaries[f"{short_name}_{cfg_name}"] = summarize_r2(rows, preds, intents)

    # All 451 R2 summary (stats + agreement with CT102 wyoming transcript in metadata)
    all451_preds = r2_runs["ohr_opt_prompt_all451"]
    all451_lats = [all451_preds[r["id"]]["latency_ms"] for r in meta_r2]
    all451_rtfs = [all451_preds[r["id"]]["rtf"] for r in meta_r2]
    all451_empty = sum(1 for r in meta_r2 if all451_preds[r["id"]]["clean"] == "")
    all451_agree_strict = sum(
        1 for r in meta_r2
        if clean_vi(all451_preds[r["id"]]["text"]) == clean_vi(r.get("transcript", ""))
    )
    nx_377_rows = [r for r in meta_r2 if r["home_label"] == "154 Nguyen Xi"]
    nx_377_lats = [all451_preds[r["id"]]["latency_ms"] for r in nx_377_rows]
    r2_all451_stats = {
        "total_clips": len(meta_r2),
        "p12312b_clips": sum(1 for r in meta_r2 if r["home_label"] == "P12312B"),
        "nguyen_xi_clips": len(nx_377_rows),
        "latency_p50_ms": pct(all451_lats, 0.50),
        "latency_p95_ms": pct(all451_lats, 0.95),
        "latency_mean_ms": round(statistics.mean(all451_lats), 2),
        "rtf_p50": round(statistics.median(all451_rtfs), 4),
        "nx377_latency_p50_ms": pct(nx_377_lats, 0.50),
        "nx377_latency_p95_ms": pct(nx_377_lats, 0.95),
        "empty_count": all451_empty,
        "empty_pct": round(100.0 * all451_empty / len(meta_r2), 2),
        "agree_ct102_wyoming_strict_cnt": f"{all451_agree_strict}/{len(meta_r2)}",
        "agree_ct102_wyoming_strict_pct": round(100.0 * all451_agree_strict / len(meta_r2), 2),
        "wall_s": all451_preds["_wall_s"],
    }

    report = {
        "total_unique_wavs_benchmarked": len(eval_items) + len(meta_r2),
        "speed_sequential_200": speed_seq_200,
        "corpus_a_stt_eval_1296": eval_summary,
        "corpus_b_r2_judged_summaries": r2_summaries,
        "corpus_b_r2_all451_stats": r2_all451_stats,
    }
    out_path = OHR_ROOT / "benchmark_full_1747_results.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSAVED -> {out_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
