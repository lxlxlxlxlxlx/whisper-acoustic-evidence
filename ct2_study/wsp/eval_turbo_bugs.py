"""Standardized Evaluator for `datasets/turbo_bugs_bench_v1/` (5 Whisper-Turbo Pathologies).

Supports evaluating either `split="dev"` (for iterative WSP circuit verification) or `split="test"`
(strictly held-out final benchmark evaluation), plus optional joint Phase-1 benchmark evaluation.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import jiwer
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from wsp import DATASETS_DIR, EDITS_DIR, LOGS_DIR, MODEL_DIR
from wsp.ct2_io import ActiveModelWorkspace
from wsp.probe_all_candidate_bugs import has_repetition_loop, is_likely_english


def _norm_words(s: str) -> List[str]:
    s = re.sub(r"[^\w\s']", " ", s.lower())
    return [w for w in s.split() if w]


def compute_chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Standard sentence-level chrF2 score in [0, 100] (pure Python, zero external deps)."""
    h = re.sub(r"\s+", " ", hyp.strip().lower())
    r = re.sub(r"\s+", " ", ref.strip().lower())
    if not h and not r:
        return 100.0
    if not h or not r:
        return 0.0
    prec_sum = 0.0
    rec_sum = 0.0
    valid_n = 0
    for n in range(1, max_n + 1):
        if len(h) < n or len(r) < n:
            continue
        valid_n += 1
        h_ng = Counter(h[i : i + n] for i in range(len(h) - n + 1))
        r_ng = Counter(r[i : i + n] for i in range(len(r) - n + 1))
        overlap = sum((h_ng & r_ng).values())
        prec_sum += overlap / max(1, sum(h_ng.values()))
        rec_sum += overlap / max(1, sum(r_ng.values()))
    if valid_n == 0:
        return 0.0
    p = prec_sum / valid_n
    rc = rec_sum / valid_n
    if p + rc == 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1 + b2) * p * rc / (b2 * p + rc)


def evaluate_turbo_bugs(
    model: WhisperModel,
    split: str = "test",
    save_details: bool = False,
) -> Dict[str, object]:
    bench_dir = DATASETS_DIR / "turbo_bugs_bench_v1"
    rows = [
        json.loads(l)
        for l in (bench_dir / "manifest.jsonl").read_text().splitlines()
        if json.loads(l)["split"] == split
    ]

    outputs = []
    for r in rows:
        wav, _ = sf.read(str(bench_dir / r["audio"]), dtype="float32")
        without_ts = r["decode_mode"] == "without_timestamps"
        word_ts = (not without_ts) and (r["task"] == "transcribe") and (r["language"] == "en") and (r["task_group"] != "repetition_loops")
        segs, _ = model.transcribe(
            wav,
            language=r["language"],
            task=r["task"],
            beam_size=1,
            best_of=1,
            temperature=0.0,
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=r["initial_prompt"],
            without_timestamps=without_ts,
            word_timestamps=word_ts,
        )
        txt = "".join(s.text for s in segs).strip()
        outputs.append((r, txt))

    by_group = defaultdict(list)
    for r, txt in outputs:
        by_group[r["task_group"]].append((r, txt))

    summary: Dict[str, object] = {"split": split, "total_clips": len(rows)}

    # 1. human_vocal_nonspeech
    hv = by_group["human_vocal_nonspeech"]
    hv_neg = [(r, t) for r, t in hv if r["expect_empty"]]
    hv_pos = [(r, t) for r, t in hv if not r["expect_empty"]]
    hv_by_cat = defaultdict(lambda: [0, 0])
    for r, t in hv_neg:
        hv_by_cat[r["subcategory"]][1] += 1
        if t == "":
            hv_by_cat[r["subcategory"]][0] += 1
    hv_pos_recalls = []
    for r, t in hv_pos:
        if r["ref_text"] and r["ref_text"] != "<SPEECH_CONTROL>":
            rw = set(_norm_words(r["ref_text"]))
            hw = set(_norm_words(t))
            hv_pos_recalls.append(len(rw & hw) / max(1, len(rw)))
    summary["human_vocal_nonspeech"] = {
        "neg_total": len(hv_neg),
        "neg_empty": sum(1 for _, t in hv_neg if t == ""),
        "neg_empty_rate": round(sum(1 for _, t in hv_neg if t == "") / max(1, len(hv_neg)), 4),
        "pos_total": len(hv_pos),
        "pos_nonempty": sum(1 for _, t in hv_pos if t != ""),
        "pos_kept_rate": round(sum(1 for _, t in hv_pos if t != "") / max(1, len(hv_pos)), 4),
        "pos_word_recall": round(float(np.mean(hv_pos_recalls)), 4) if hv_pos_recalls else None,
        "by_category": {k: f"{v[0]}/{v[1]}" for k, v in sorted(hv_by_cat.items())},
    }

    # 2. notimestamps_nonspeech
    nt = by_group["notimestamps_nonspeech"]
    nt_neg = [(r, t) for r, t in nt if r["expect_empty"]]
    nt_pos = [(r, t) for r, t in nt if not r["expect_empty"]]
    nt_refs = [" ".join(_norm_words(r["ref_text"])) for r, _ in nt_pos if r["ref_text"] != "<SPEECH_CONTROL>"]
    nt_hyps = [" ".join(_norm_words(t)) for r, t in nt_pos if r["ref_text"] != "<SPEECH_CONTROL>"]
    summary["notimestamps_nonspeech"] = {
        "neg_total": len(nt_neg),
        "neg_empty": sum(1 for _, t in nt_neg if t == ""),
        "neg_empty_rate": round(sum(1 for _, t in nt_neg if t == "") / max(1, len(nt_neg)), 4),
        "pos_total": len(nt_pos),
        "pos_nonempty": sum(1 for _, t in nt_pos if t != ""),
        "pos_kept_rate": round(sum(1 for _, t in nt_pos if t != "") / max(1, len(nt_pos)), 4),
        "pos_wer": round(float(jiwer.wer(nt_refs, nt_hyps)), 4) if nt_refs else None,
    }

    # 3. prompt_leakage
    pl = by_group["prompt_leakage"]
    pl_ns = [(r, t) for r, t in pl if r["expect_empty"]]
    pl_sp = [(r, t) for r, t in pl if not r["expect_empty"]]
    ns_leaked = 0
    for r, t in pl_ns:
        pw = {w for w in _norm_words(r["initial_prompt"]) if len(w) >= 5}
        hw = set(_norm_words(t))
        if pw & hw:
            ns_leaked += 1
    sp_clean_no_leak = 0
    sp_refs, sp_hyps = [], []
    for r, t in pl_sp:
        pw = {w for w in _norm_words(r["initial_prompt"]) if len(w) >= 5}
        rw = set(_norm_words(r["ref_text"])) if r["ref_text"] != "<SPEECH_CONTROL>" else set()
        hw = set(_norm_words(t))
        unuttered_pw = pw - rw
        if t != "" and len(unuttered_pw & hw) == 0:
            sp_clean_no_leak += 1
        if r["ref_text"] != "<SPEECH_CONTROL>":
            sp_refs.append(" ".join(_norm_words(r["ref_text"])))
            sp_hyps.append(" ".join(_norm_words(t)))
    summary["prompt_leakage"] = {
        "nonspeech_total": len(pl_ns),
        "nonspeech_empty": sum(1 for _, t in pl_ns if t == ""),
        "nonspeech_empty_rate": round(sum(1 for _, t in pl_ns if t == "") / max(1, len(pl_ns)), 4),
        "nonspeech_verbatim_leaks": ns_leaked,
        "speech_total": len(pl_sp),
        "speech_clean_kept": sp_clean_no_leak,
        "speech_clean_kept_rate": round(sp_clean_no_leak / max(1, len(pl_sp)), 4),
        "speech_wer": round(float(jiwer.wer(sp_refs, sp_hyps)), 4) if sp_refs else None,
    }

    # 4. repetition_loops
    rp = by_group["repetition_loops"]
    rp_loop_free = 0
    rp_by_sub = defaultdict(lambda: [0, 0])
    rp_sp_recalls = []
    for r, t in rp:
        sub = r["subcategory"]
        rp_by_sub[sub][1] += 1
        ok = not has_repetition_loop(t)
        if not r["expect_empty"] and t == "":
            ok = False  # muting real speech is NOT a valid loop fix!
        if ok:
            rp_loop_free += 1
            rp_by_sub[sub][0] += 1
        if not r["expect_empty"] and r["ref_text"] != "<SPEECH_CONTROL>":
            rw = set(_norm_words(r["ref_text"]))
            hw = set(_norm_words(t))
            rp_sp_recalls.append(len(rw & hw) / max(1, len(rw)))
    summary["repetition_loops"] = {
        "total": len(rp),
        "loop_free_valid": rp_loop_free,
        "loop_free_rate": round(rp_loop_free / max(1, len(rp)), 4),
        "speech_word_recall": round(float(np.mean(rp_sp_recalls)), 4) if rp_sp_recalls else None,
        "by_subcategory": {k: f"{v[0]}/{v[1]}" for k, v in sorted(rp_by_sub.items())},
    }

    # 5. translate_to_en
    tr = by_group["translate_to_en"]
    tr_main = [(r, t) for r, t in tr if r["task"] == "translate"]
    tr_ctrl = [(r, t) for r, t in tr if r["task"] == "transcribe"]
    en_ok = 0
    chrfs = []
    by_lang = defaultdict(lambda: {"en_ok": 0, "total": 0, "chrf": []})
    for r, t in tr_main:
        lg = r["language"]
        ok = is_likely_english(t, r["source_text"], lg)
        c_score = compute_chrf(t, r["ref_text"])
        if ok:
            en_ok += 1
            by_lang[lg]["en_ok"] += 1
        by_lang[lg]["total"] += 1
        by_lang[lg]["chrf"].append(c_score)
        chrfs.append(c_score)

    ctrl_ok = 0
    ctrl_chrfs = []
    for r, t in tr_ctrl:
        lg = r["language"]
        # Must remain in source language (not translated into English) and match source_text!
        stayed_src = (t != "") and (not is_likely_english(t, r["source_text"], lg))
        c_src = compute_chrf(t, r["ref_text"])
        if stayed_src or c_src >= 55.0:
            ctrl_ok += 1
        ctrl_chrfs.append(c_src)

    summary["translate_to_en"] = {
        "translate_total": len(tr_main),
        "en_target_count": en_ok,
        "en_target_rate": round(en_ok / max(1, len(tr_main)), 4),
        "mean_chrf2": round(float(np.mean(chrfs)), 2) if chrfs else 0.0,
        "by_lang": {
            lg: {
                "en_rate": f"{d['en_ok']}/{d['total']}",
                "chrf2": round(float(np.mean(d["chrf"])), 2),
            }
            for lg, d in sorted(by_lang.items())
        },
        "transcribe_ctrl_total": len(tr_ctrl),
        "transcribe_ctrl_preserved": ctrl_ok,
        "transcribe_ctrl_rate": round(ctrl_ok / max(1, len(tr_ctrl)), 4),
        "transcribe_ctrl_chrf2": round(float(np.mean(ctrl_chrfs)), 2) if ctrl_chrfs else 0.0,
    }

    if save_details:
        summary["details"] = [
            {"id": r["id"], "group": r["task_group"], "sub": r["subcategory"], "out": t, "ref": r["ref_text"]}
            for r, t in outputs
        ]
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, default=None, help="Name of .npz edit in edits/ (omit for unmodified baseline)")
    ap.add_argument("--split", type=str, default="test", choices=["dev", "test"])
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--save-details", action="store_true")
    args = ap.parse_args()

    ws = ActiveModelWorkspace()
    if args.npz is None:
        model = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
        tag = "baseline"
    else:
        npz_path = EDITS_DIR / f"{args.npz}.npz"
        data = np.load(npz_path)
        edits = {
            k: (ws.reader.get_numpy(k).astype(np.float32) + data[k].astype(np.float32)).astype(np.float16)
            for k in data.files
        }
        stats = ws.apply_edits(edits, strict_exp8=True)
        model = WhisperModel(str(ws.active_dir), device="cuda", compute_type="float16")
        tag = args.npz

    res = evaluate_turbo_bugs(model, split=args.split, save_details=args.save_details)
    res["model_tag"] = tag
    if args.npz is not None:
        res["edit_stats"] = {
            "num_edited_tensors": stats["num_edited_tensors"],
            "changed_elements": stats["changed_elements"],
            "changed_pct_of_model": stats["changed_pct_of_model"],
        }
        ws.reset_to_baseline()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (LOGS_DIR / f"turbo_bugs_{args.split}_{tag}.json")
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    # Print without details
    printable = {k: v for k, v in res.items() if k != "details"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
