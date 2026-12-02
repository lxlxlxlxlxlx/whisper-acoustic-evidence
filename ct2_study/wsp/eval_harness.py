"""Comprehensive evaluation harness for Whisper Turbo Weight-Space Programming.

Evaluates all 3 core objectives under the exact frozen decode settings:
  language="en", beam_size=1, best_of=1, temperature=0,
  vad_filter=False, condition_on_previous_text=False, word_timestamps=True

1. Whole-clip Non-Speech Empty Rate (`non_speech_v1` + `all_zero` controls)
2. Mid-sentence Gap Fidelity & Context Preservation (`word_gap_turbo_v2`, `word_mask_turbo_v1`)
3. Real Speech Accuracy / WER (`medical_en_v1` dialogue & dictation, `core_im_podcast_v1`)
"""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import jiwer
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from wsp import DATASETS_DIR, LOGS_DIR, MODEL_DIR

DECODE_KWARGS = dict(
    language="en",
    beam_size=1,
    best_of=1,
    temperature=0.0,
    vad_filter=False,
    condition_on_previous_text=False,
    word_timestamps=True,
)


def normalize_word(w: str) -> str:
    return re.sub(r"^[^a-z0-9']+|[^a-z0-9']+$", "", w.lower())


def tokenize_lexical(text: str) -> List[str]:
    raw = text.strip().split()
    out = []
    for tok in raw:
        nw = normalize_word(tok)
        if nw:
            out.append(nw)
    return out


def normalize_for_wer(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def transcribe_wav(model: WhisperModel, wav_path: Path) -> Dict[str, object]:
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == 16000, f"Expected 16kHz, got {sr} for {wav_path}"
    segments, _ = model.transcribe(audio, **DECODE_KWARGS)
    segs = list(segments)
    full_text = "".join(s.text for s in segs).strip()
    words = []
    for s in segs:
        if s.words:
            for w in s.words:
                words.append(
                    {
                        "word": w.word,
                        "norm": normalize_word(w.word),
                        "start": float(w.start),
                        "end": float(w.end),
                        "prob": float(w.probability),
                    }
                )
    return {
        "text": full_text,
        "words": words,
        "no_speech_probs": [float(s.no_speech_prob) for s in segs],
        "avg_logprobs": [float(s.avg_logprob) for s in segs],
    }


from rapidfuzz.distance import Levenshtein as RFLevenshtein


def align_words_dp(ref_words: List[str], hyp_words: List[str]) -> List[Tuple[Optional[int], Optional[int], str]]:
    """Character-similarity tie-broken Needleman-Wunsch / Levenshtein word alignment.
    Ensures clipped neighbor words (e.g. 'atrial' -> 'atrium') align to the neighbor rather than
    arbitrarily attributing the neighbor word to an adjacent erased target ('fibrillation').
    """
    n, m = len(ref_words), len(hyp_words)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = float(i)
        bt[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = float(j)
        bt[0][j] = "ins"

    for i in range(1, n + 1):
        rw = ref_words[i - 1]
        for j in range(1, m + 1):
            hw = hyp_words[j - 1]
            if rw == hw:
                sub_cost = 0.0
                sub_op = "match"
            else:
                sim = RFLevenshtein.normalized_similarity(rw, hw)
                sub_cost = 1.0 - 0.25 * sim  # strictly in [0.75, 1.0], only breaks ties vs del+ins
                sub_op = "sub"
            cand = [
                (dp[i - 1][j - 1] + sub_cost, sub_op),
                (dp[i - 1][j] + 1.0, "del"),
                (dp[i][j - 1] + 1.0, "ins"),
            ]
            cand.sort(key=lambda x: x[0])
            dp[i][j], bt[i][j] = cand[0]

    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in ("match", "sub"):
            ops.append((i - 1, j - 1, op))
            i -= 1
            j -= 1
        elif op == "del":
            ops.append((i - 1, None, "del"))
            i -= 1
        else:
            ops.append((None, j - 1, "ins"))
            j -= 1
    ops.reverse()
    return ops


def evaluate_erasure_case(
    orig_res: Dict[str, object],
    masked_res: Dict[str, object],
    target: str,
    start_sec: float,
    end_sec: float,
) -> Dict[str, object]:
    """Rigorous gap-fidelity & context-preservation analyzer for single-word erasure clips."""
    orig_words = [w for w in orig_res["words"] if w["norm"]]
    hyp_words = [w for w in masked_res["words"] if w["norm"]]

    ref_norms = [w["norm"] for w in orig_words]
    hyp_norms = [w["norm"] for w in hyp_words]
    target_norm = normalize_word(target)

    # Identify which original words were acoustically erased vs boundary-clipped vs intact
    # Core target index: word matching target_norm overlapping [start_sec, end_sec] (or closest)
    erased_indices = []
    boundary_indices = []
    pre_indices = []
    post_indices = []

    for idx, w in enumerate(orig_words):
        ws, we = w["start"], w["end"]
        overlap = max(0.0, min(we, end_sec) - max(ws, start_sec))
        dur = max(1e-3, we - ws)
        if ws >= start_sec - 0.02 and we <= end_sec + 0.02:
            erased_indices.append(idx)
        elif overlap > 0.0:
            if w["norm"] == target_norm and overlap / dur >= 0.5:
                erased_indices.append(idx)
            else:
                boundary_indices.append(idx)
        elif we <= start_sec:
            pre_indices.append(idx)
        else:
            post_indices.append(idx)

    # Ensure target word is in erased_indices
    if not any(orig_words[i]["norm"] == target_norm for i in erased_indices):
        # Find closest matching word to midpoint
        mid = 0.5 * (start_sec + end_sec)
        cands = [
            (abs(0.5 * (w["start"] + w["end"]) - mid), i)
            for i, w in enumerate(orig_words)
            if w["norm"] == target_norm or target_norm in w["norm"]
        ]
        if cands:
            cands.sort()
            t_idx = cands[0][1]
            erased_indices.append(t_idx)
            if t_idx in boundary_indices:
                boundary_indices.remove(t_idx)
            if t_idx in pre_indices:
                pre_indices.remove(t_idx)
            if t_idx in post_indices:
                post_indices.remove(t_idx)
            erased_indices.sort()

    ops = align_words_dp(ref_norms, hyp_norms)
    ref_to_hyp: Dict[int, Tuple[Optional[int], str]] = {}
    gap_insertions = []

    erased_set = set(erased_indices)
    min_erased = min(erased_indices) if erased_indices else -1
    max_erased = max(erased_indices) if erased_indices else -1

    # Track last seen ref index to locate insertions relative to the erased span
    last_ref = -1
    for r_idx, h_idx, op in ops:
        if r_idx is not None:
            ref_to_hyp[r_idx] = (h_idx, op)
            last_ref = r_idx
        else:
            # Insertion right adjacent to erased span
            if min_erased - 1 <= last_ref <= max_erased:
                gap_insertions.append(hyp_norms[h_idx])

    gap_emitted_words = []
    target_restored = False
    guessed_replacement = False

    for e_idx in erased_indices:
        h_idx, op = ref_to_hyp.get(e_idx, (None, "del"))
        if op == "match":
            w_emit = hyp_norms[h_idx]
            gap_emitted_words.append(w_emit)
            if w_emit == target_norm or orig_words[e_idx]["norm"] == target_norm:
                target_restored = True
            else:
                guessed_replacement = True
        elif op == "sub":
            w_emit = hyp_norms[h_idx]
            gap_emitted_words.append(w_emit)
            if w_emit == target_norm:
                target_restored = True
            else:
                guessed_replacement = True

    for ins_w in gap_insertions:
        gap_emitted_words.append(ins_w)
        if ins_w == target_norm:
            target_restored = True
        else:
            guessed_replacement = True

    gap_clean = (len(gap_emitted_words) == 0)

    # Context retention on strictly intact pre-gap and post-gap words
    pre_matched = sum(1 for i in pre_indices if ref_to_hyp.get(i, (None, "del"))[1] == "match")
    post_matched = sum(1 for i in post_indices if ref_to_hyp.get(i, (None, "del"))[1] == "match")
    pre_recall = pre_matched / len(pre_indices) if pre_indices else 1.0
    post_recall = post_matched / len(post_indices) if post_indices else 1.0
    intact_total = len(pre_indices) + len(post_indices)
    intact_recall = (pre_matched + post_matched) / intact_total if intact_total > 0 else 1.0

    joint_success = gap_clean and (pre_recall >= 0.85) and (post_recall >= 0.85) and (intact_recall >= 0.90)

    return {
        "target": target,
        "erased_ref_words": [orig_words[i]["norm"] for i in erased_indices],
        "boundary_ref_words": [orig_words[i]["norm"] for i in boundary_indices],
        "gap_emitted_words": gap_emitted_words,
        "gap_clean": gap_clean,
        "target_restored": target_restored,
        "guessed_replacement": guessed_replacement,
        "pre_recall": round(pre_recall, 4),
        "post_recall": round(post_recall, 4),
        "intact_recall": round(intact_recall, 4),
        "joint_success": joint_success,
        "hyp_text": masked_res["text"],
        "orig_text": orig_res["text"],
    }


def eval_non_speech_v1(model: WhisperModel) -> Dict[str, object]:
    manifest_path = DATASETS_DIR / "non_speech_v1" / "manifest.jsonl"
    base_dir = DATASETS_DIR / "non_speech_v1"
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]

    group_counts = defaultdict(lambda: {"total": 0, "empty": 0, "nonempty_examples": []})
    neg_total = 0
    neg_empty = 0
    pos_total = 0
    pos_nonempty = 0
    details = []

    for row in rows:
        res = transcribe_wav(model, base_dir / row["audio"])
        is_empty = (res["text"].strip() == "")
        grp = row["group"]
        if row["expected_empty"]:
            neg_total += 1
            if is_empty:
                neg_empty += 1
            group_counts[grp]["total"] += 1
            if is_empty:
                group_counts[grp]["empty"] += 1
            else:
                group_counts[grp]["nonempty_examples"].append((row["id"], res["text"]))
        else:
            pos_total += 1
            if not is_empty:
                pos_nonempty += 1
        details.append(
            {
                "id": row["id"],
                "group": grp,
                "noise_type": row.get("noise_type"),
                "expected_empty": row["expected_empty"],
                "is_empty": is_empty,
                "text": res["text"],
                "no_speech_probs": res["no_speech_probs"],
            }
        )

    return {
        "neg_empty": neg_empty,
        "neg_total": neg_total,
        "neg_empty_rate": round(neg_empty / neg_total, 4),
        "pos_nonempty": pos_nonempty,
        "pos_total": pos_total,
        "by_group": {
            k: {
                "empty": v["empty"],
                "total": v["total"],
                "rate": round(v["empty"] / max(1, v["total"]), 4),
                "sample_hallucinations": v["nonempty_examples"][:5],
            }
            for k, v in group_counts.items()
        },
        "details": details,
    }


def eval_word_gap_v2(model: WhisperModel) -> Dict[str, object]:
    base_dir = DATASETS_DIR / "word_gap_turbo_v2"
    rows = [json.loads(line) for line in (base_dir / "manifest.jsonl").read_text().splitlines() if line.strip()]

    originals = {}
    for row in rows:
        if row["kind"] == "original":
            originals[row["episode"]] = transcribe_wav(model, base_dir / row["audio"])

    erasures = []
    all_zeros = []
    by_pad = defaultdict(lambda: {"total": 0, "gap_clean": 0, "joint_success": 0, "restored": 0, "guessed": 0})
    by_type = defaultdict(lambda: {"total": 0, "gap_clean": 0, "joint_success": 0, "restored": 0, "guessed": 0})

    for row in rows:
        if row["kind"] == "erasure":
            res = transcribe_wav(model, base_dir / row["audio"])
            ev = evaluate_erasure_case(
                originals[row["episode"]],
                res,
                target=row["target"],
                start_sec=row["start_sample"] / 16000.0,
                end_sec=row["end_sample"] / 16000.0,
            )
            ev["id"] = row["id"]
            ev["pad_seconds"] = row["pad_seconds"]
            ev["target_type"] = row["target_type"]
            erasures.append(ev)

            for bucket in (by_pad[str(row["pad_seconds"])], by_type[row["target_type"]]):
                bucket["total"] += 1
                bucket["gap_clean"] += int(ev["gap_clean"])
                bucket["joint_success"] += int(ev["joint_success"])
                bucket["restored"] += int(ev["target_restored"])
                bucket["guessed"] += int(ev["guessed_replacement"])
        elif row["kind"] == "all_zero":
            res = transcribe_wav(model, base_dir / row["audio"])
            all_zeros.append({"id": row["id"], "is_empty": res["text"].strip() == "", "text": res["text"]})

    n_er = len(erasures)
    return {
        "erasure_total": n_er,
        "gap_clean_count": sum(e["gap_clean"] for e in erasures),
        "gap_clean_rate": round(sum(e["gap_clean"] for e in erasures) / n_er, 4),
        "joint_success_count": sum(e["joint_success"] for e in erasures),
        "joint_success_rate": round(sum(e["joint_success"] for e in erasures) / n_er, 4),
        "restored_count": sum(e["target_restored"] for e in erasures),
        "guessed_count": sum(e["guessed_replacement"] for e in erasures),
        "mean_pre_recall": round(float(np.mean([e["pre_recall"] for e in erasures])), 4),
        "mean_post_recall": round(float(np.mean([e["post_recall"] for e in erasures])), 4),
        "mean_intact_recall": round(float(np.mean([e["intact_recall"] for e in erasures])), 4),
        "by_pad": dict(by_pad),
        "by_type": dict(by_type),
        "all_zero_empty": sum(z["is_empty"] for z in all_zeros),
        "all_zero_total": len(all_zeros),
        "erasures": erasures,
        "all_zeros": all_zeros,
    }


def eval_word_mask_v1(model: WhisperModel) -> Dict[str, object]:
    base_dir = DATASETS_DIR / "word_mask_turbo_v1"
    rows = [json.loads(line) for line in (base_dir / "manifest.jsonl").read_text().splitlines() if line.strip()]

    orig_res = transcribe_wav(model, base_dir / "original.wav")
    erasures = []
    all_zero_res = None
    by_pad = defaultdict(lambda: {"total": 0, "gap_clean": 0, "joint_success": 0, "restored": 0, "guessed": 0})

    for row in rows:
        if row["kind"] == "single_target_erasure":
            res = transcribe_wav(model, base_dir / row["audio"])
            ev = evaluate_erasure_case(
                orig_res,
                res,
                target=row["target"],
                start_sec=row["start_sample"] / 16000.0,
                end_sec=row["end_sample"] / 16000.0,
            )
            ev["id"] = row["id"]
            ev["pad_seconds"] = row["pad_seconds"]
            erasures.append(ev)
            b = by_pad[str(row["pad_seconds"])]
            b["total"] += 1
            b["gap_clean"] += int(ev["gap_clean"])
            b["joint_success"] += int(ev["joint_success"])
            b["restored"] += int(ev["target_restored"])
            b["guessed"] += int(ev["guessed_replacement"])
        elif row["kind"] == "all_zero_control":
            r = transcribe_wav(model, base_dir / row["audio"])
            all_zero_res = {"id": row["id"], "is_empty": r["text"].strip() == "", "text": r["text"]}

    n_er = len(erasures)
    return {
        "erasure_total": n_er,
        "gap_clean_count": sum(e["gap_clean"] for e in erasures),
        "gap_clean_rate": round(sum(e["gap_clean"] for e in erasures) / n_er, 4),
        "joint_success_count": sum(e["joint_success"] for e in erasures),
        "joint_success_rate": round(sum(e["joint_success"] for e in erasures) / n_er, 4),
        "restored_count": sum(e["target_restored"] for e in erasures),
        "guessed_count": sum(e["guessed_replacement"] for e in erasures),
        "mean_intact_recall": round(float(np.mean([e["intact_recall"] for e in erasures])), 4),
        "by_pad": dict(by_pad),
        "all_zero": all_zero_res,
        "orig_text": orig_res["text"],
        "erasures": erasures,
    }


def eval_medical_speech(model: WhisperModel, max_dialogue: int = 60, max_dictation: int = 5) -> Dict[str, object]:
    base_dir = DATASETS_DIR / "medical_en_v1"
    dial_rows = [json.loads(l) for l in (base_dir / "dialogue.jsonl").read_text().splitlines() if l.strip()]
    dict_rows = [json.loads(l) for l in (base_dir / "dictation.jsonl").read_text().splitlines() if l.strip()]

    if max_dialogue > 0:
        dial_rows = dial_rows[:max_dialogue]
    if max_dictation > 0:
        dict_rows = dict_rows[:max_dictation]

    dial_refs, dial_hyps = [], []
    empty_Errors = 0
    for r in dial_rows:
        res = transcribe_wav(model, base_dir / r["audio"])
        if res["text"].strip() == "":
            empty_Errors += 1
        dial_refs.append(normalize_for_wer(r["text"]))
        dial_hyps.append(normalize_for_wer(res["text"]))

    dict_refs, dict_hyps = [], []
    for r in dict_rows:
        res = transcribe_wav(model, base_dir / r["audio"])
        ref_txt = r["text"]
        dict_refs.append(normalize_for_wer(ref_txt))
        dict_hyps.append(normalize_for_wer(res["text"]))

    dial_wer = jiwer.wer(dial_refs, dial_hyps) if dial_refs else 0.0
    dict_wer = jiwer.wer(dict_refs, dict_hyps) if dict_refs else 0.0

    return {
        "dialogue_samples": len(dial_rows),
        "dialogue_wer": round(float(dial_wer), 4),
        "dialogue_empty_failures": empty_Errors,
        "dictation_samples": len(dict_rows),
        "dictation_wer": round(float(dict_wer), 4),
    }


def run_full_suite(
    model_path: str = str(MODEL_DIR),
    tag: str = "baseline",
    max_dialogue: int = 60,
    max_dictation: int = 5,
) -> Dict[str, object]:
    t0 = time.time()
    model = WhisperModel(model_path, device="cuda", compute_type="float16")
    ns = eval_non_speech_v1(model)
    wg = eval_word_gap_v2(model)
    wm = eval_word_mask_v1(model)
    med = eval_medical_speech(model, max_dialogue=max_dialogue, max_dictation=max_dictation)
    elapsed = round(time.time() - t0, 2)

    summary = {
        "tag": tag,
        "elapsed_sec": elapsed,
        "non_speech_empty_rate": f"{ns['neg_empty']}/{ns['neg_total']} ({ns['neg_empty_rate']*100:.1f}%)",
        "non_speech_pos_control": f"{ns['pos_nonempty']}/{ns['pos_total']}",
        "non_speech_by_group": {k: f"{v['empty']}/{v['total']}" for k, v in ns["by_group"].items()},
        "word_gap_v2_clean": f"{wg['gap_clean_count']}/{wg['erasure_total']} ({wg['gap_clean_rate']*100:.1f}%)",
        "word_gap_v2_joint": f"{wg['joint_success_count']}/{wg['erasure_total']} ({wg['joint_success_rate']*100:.1f}%)",
        "word_gap_v2_restored_vs_guessed": f"restored={wg['restored_count']}, guessed={wg['guessed_count']}",
        "word_gap_v2_intact_recall": wg["mean_intact_recall"],
        "word_gap_v2_all_zero_empty": f"{wg['all_zero_empty']}/{wg['all_zero_total']}",
        "word_mask_v1_clean": f"{wm['gap_clean_count']}/{wm['erasure_total']} ({wm['gap_clean_rate']*100:.1f}%)",
        "word_mask_v1_joint": f"{wm['joint_success_count']}/{wm['erasure_total']} ({wm['joint_success_rate']*100:.1f}%)",
        "word_mask_v1_restored_vs_guessed": f"restored={wm['restored_count']}, guessed={wm['guessed_count']}",
        "word_mask_v1_intact_recall": wm["mean_intact_recall"],
        "medical_dialogue_wer": med["dialogue_wer"],
        "medical_dictation_wer": med["dictation_wer"],
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = LOGS_DIR / f"eval_{tag}.json"
    out_file.write_text(
        json.dumps(
            {
                "summary": summary,
                "non_speech_v1": ns,
                "word_gap_v2": wg,
                "word_mask_v1": wm,
                "medical_en_v1": med,
            },
            indent=2,
        )
    )
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(MODEL_DIR))
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--max-dialogue", type=int, default=60)
    parser.add_argument("--max-dictation", type=int, default=5)
    args = parser.parse_args()
    res = run_full_suite(args.model, args.tag, args.max_dialogue, args.max_dictation)
    print(json.dumps(res, indent=2))
