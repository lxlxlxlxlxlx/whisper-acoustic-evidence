"""Master Held-Out Evaluation Suite across BOTH Phase-1 and Phase-2 Benchmarks.

Evaluates:
  1. Each of the 5 Standalone WSP Fixes (`single_p1_human_vocal`, `single_p2_notimestamps`,
     `single_p3_prompt_leakage`, `single_p4_repetition_loops`, `single_p5_translate_to_en`)
     on the Held-Out `test` split (`270` clips) of `turbo_bugs_bench_v1` + `medical_en_v1` (60 dialogue + 8 dictation).
  2. The Unified Multi-Problem WSP Patch (`wsp_unified_all`) on:
     - `turbo_bugs_bench_v1` Held-Out `test` (`270` clips across all 5 new pathologies), AND
     - Full Phase-1 Held-Out Suite (`non_speech_v1` 84 clips, `word_gap_turbo_v2` 42 clips,
       `word_mask_turbo_v1` 19 clips, and ALL `330` dialogue + `24` dictation clips of `medical_en_v1`!).
Leaves `wsp_unified_all` applied in `work/active_model` at completion.
"""
from __future__ import annotations

import json
import numpy as np
from faster_whisper import WhisperModel

from wsp import EDITS_DIR, LOGS_DIR
from wsp.ct2_io import ActiveModelWorkspace
from wsp.eval_harness import run_full_suite
from wsp.eval_turbo_bugs import evaluate_turbo_bugs


def load_patch_dict(ws: ActiveModelWorkspace, name: str) -> dict[str, np.ndarray]:
    data = np.load(EDITS_DIR / f"{name}.npz")
    return {
        k: (ws.reader.get_numpy(k, copy=False).astype(np.float32) + data[k].astype(np.float32)).astype(np.float16)
        for k in data.files
    }


def main():
    ws = ActiveModelWorkspace()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    single_patches = [
        "single_p1_human_vocal",
        "single_p2_notimestamps",
        "single_p3_prompt_leakage",
        "single_p4_repetition_loops",
        "single_p5_translate_to_en",
    ]

    all_results = {}

    for name in single_patches:
        cached_p = LOGS_DIR / f"heldout_{name}.json"
        if cached_p.exists():
            all_results[name] = json.loads(cached_p.read_text())
            print(f"[Cached] {name}")
            continue
        print(f"\n==================== HELD-OUT TEST: {name} ====================")
        edits = load_patch_dict(ws, name)
        stats = ws.apply_edits(edits, strict_exp8=True)
        model = WhisperModel(str(ws.active_dir), device="cuda", compute_type="float16")
        p2_test = evaluate_turbo_bugs(model, split="test", save_details=False)
        del model
        p1_sub = run_full_suite(
            model_path=str(ws.active_dir),
            tag=f"{name}_p1check",
            max_dialogue=60,
            max_dictation=8,
        )
        entry = {
            "edit_stats": {
                "num_edited_tensors": stats["num_edited_tensors"],
                "changed_elements": stats["changed_elements"],
                "changed_pct_of_model": stats["changed_pct_of_model"],
            },
            "turbo_bugs_test": p2_test,
            "phase1_check": p1_sub,
        }
        all_results[name] = entry
        cached_p.write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n")
        print(f"[{name}] params={stats['changed_elements']} ({stats['changed_pct_of_model']:.4f}%) | med_dial_wer={p1_sub['medical_dialogue_wer']:.4f}")
        ws.reset_to_baseline()

    # Finally evaluate `wsp_unified_all` across ALL 270 Phase-2 Test clips + ALL 499 Phase-1 clips (354 medical)!
    print("\n==================== FULL 769-CLIP HELD-OUT TEST: wsp_unified_all ====================")
    u_edits = load_patch_dict(ws, "wsp_unified_all")
    u_stats = ws.apply_edits(u_edits, strict_exp8=True)
    u_model = WhisperModel(str(ws.active_dir), device="cuda", compute_type="float16")
    u_p2_test = evaluate_turbo_bugs(u_model, split="test", save_details=True)
    del u_model

    u_p1_full = run_full_suite(
        model_path=str(ws.active_dir),
        tag="wsp_unified_all_full354",
        max_dialogue=0,
        max_dictation=0,
    )
    u_entry = {
        "edit_stats": {
            "num_edited_tensors": u_stats["num_edited_tensors"],
            "changed_elements": u_stats["changed_elements"],
            "changed_pct_of_model": u_stats["changed_pct_of_model"],
        },
        "turbo_bugs_test": {k: v for k, v in u_p2_test.items() if k != "details"},
        "phase1_full354": u_p1_full,
    }
    all_results["wsp_unified_all"] = u_entry
    (LOGS_DIR / "turbo_bugs_test_wsp_unified_all.json").write_text(json.dumps(u_p2_test, indent=2, ensure_ascii=False) + "\n")
    (LOGS_DIR / "phase2_master_summary.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n")
    print("\n=== MASTER HELD-OUT SUMMARY FOR wsp_unified_all ===")
    print(json.dumps(u_entry, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
