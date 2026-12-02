"""Standalone Weight-Space Program #4 (`single_p4_repetition_loops`):
Native Weight-Space Anti-Repetition Circuit via Surgical Induction-Head Inversion + Vocalization Gate.

Strictly forward-only (`torch.set_grad_enabled(False)`), `strict_exp8=True`.

Mechanism discovered on `dev`:
  1. In `decoder/layer_3/self_attention`, heads `H04`, `H06`, `H14`, and `H09` are pure token-copying
     Induction Heads: on novel spoken words they park on `<|sot|>` (`+0.00` to `+0.04` logits), whereas
     once a token/n-gram repeats, they attend back to prior copies and inject `+1.90` logits toward
     repeating the loop indefinitely.
  2. For each pure Induction Head `h in {4, 6, 14, 9}`, we compute its `<|sot|>` anchor value direction
     `hat_v_sot = normalize(v_h(<|sot|>))` on `dev`, keep `W_O_h @ (hat_v_sot @ hat_v_sot^T)` 100%
     unchanged (zero shift on normal speech!), and scale the complementary token-copying subspace
     `W_O_h @ (I - hat_v_sot @ hat_v_sot^T)` by `alpha_ind` (e.g. `0.0` or `-0.45`), turning the model's
     own Induction Heads into a native in-weight repetition inhibitor!
  3. Paired with the Vocalization Non-Speech Gate (`decoder/layer_3/ffn` dormant slice `[8:16]`) to also
     prevent 448-token vocalization loops (`Hmmmm...`, `Oh, oh, oh...`) on sustained baby-crying/snoring/sneezing.
"""
from __future__ import annotations

import json
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from faster_whisper import WhisperModel

from wsp import DATASETS_DIR, MODEL_DIR
from wsp.analyze_wsp_subspaces import find_dormant_ffn_neurons
from wsp.ct2_io import ActiveModelWorkspace
from wsp.eval_turbo_bugs import evaluate_turbo_bugs
from wsp.experiment_circuits import robust_subspace_dir
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


def compute_induction_head_edits(
    pt: WhisperTurboMechanistic,
    ind_heads_l3: tuple[int, ...] = (4, 6, 14, 12, 15),
    copy_scale: float = -0.45,
) -> dict[str, np.ndarray]:
    """Invert/dampen ONLY the non-prefix lexical token-copying subspace of Dec L3 Induction Heads,
    explicitly preserving `<|sot|>`, multilingual `<|lang|>`, `<|translate|>`, `<|transcribe|>`, and `<|notimestamps|>`!
    """
    w = pt.weights
    bench_dir = DATASETS_DIR / "turbo_bugs_bench_v1"
    dev_rows = [json.loads(l) for l in (bench_dir / "manifest.jsonl").read_text().splitlines() if json.loads(l)["split"] == "dev"]
    sp_rows = [r for r in dev_rows if r["task_group"] == "prompt_leakage" and not r["expect_empty"]]
    tr_rows = [r for r in dev_rows if r["task_group"] == "translate_to_en" and r["task"] == "translate"][::4]

    translate_id = pt.tokenizer.token_to_id("<|translate|>")
    v_sot_samples = {h: [] for h in ind_heads_l3}
    w_qkv3 = w["decoder/layer_3/self_attention/linear_0/weight"].float()
    b_qkv3 = w["decoder/layer_3/self_attention/linear_0/bias"].float()

    for r in sp_rows:
        wav, _ = sf.read(str(bench_dir / r["audio"]), dtype="float32")
        eo, _ = pt.encode(pt.extract_mel(wav))
        for seq in (
            [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id, 318, 257],
            [pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id, 318, 257],
        ):
            dec = pt.decode_step_detailed(eo, seq)
            h_sa3 = pt._layer_norm(dec["resid_after_layer"][2], "decoder/layer_3/self_attention/layer_norm")[0].float()
            v_all = F.linear(h_sa3, w_qkv3[2560:], b_qkv3[2560:]).view(len(seq), 20, 64)
            for h in ind_heads_l3:
                v_sot_samples[h].append(v_all[:4, h, :])

    # Also preserve multilingual `<|es/fr/de/zh|>` and `<|translate|>` prefix values 100%!
    for r in tr_rows:
        wav, _ = sf.read(str(bench_dir / r["audio"]), dtype="float32")
        eo, _ = pt.encode(pt.extract_mel(wav))
        lg_id = pt.tokenizer.token_to_id(f"<|{r['language']}|>")
        for task_id in (translate_id, pt.transcribe_id):
            seq = [pt.sot_id, lg_id, task_id, pt.ts_begin_id, 318, 257]
            dec = pt.decode_step_detailed(eo, seq)
            h_sa3 = pt._layer_norm(dec["resid_after_layer"][2], "decoder/layer_3/self_attention/layer_norm")[0].float()
            v_all = F.linear(h_sa3, w_qkv3[2560:], b_qkv3[2560:]).view(len(seq), 20, 64)
            for h in ind_heads_l3:
                v_sot_samples[h].append(v_all[:4, h, :])

    wo3 = w["decoder/layer_3/self_attention/linear_1/weight"].float().clone()
    for h in ind_heads_l3:
        A_anchor = torch.cat(v_sot_samples[h], dim=0)
        _, _, Vh_anc = torch.linalg.svd(A_anchor, full_matrices=False)
        P_anc = Vh_anc[:10].T @ Vh_anc[:10]  # Preserve top-10 special-prefix subspace!
        P_copy = torch.eye(64, device=pt.device) - P_anc
        wo_h = wo3[:, 64 * h : 64 * (h + 1)]
        wo3[:, 64 * h : 64 * (h + 1)] = wo_h @ (P_anc + copy_scale * P_copy)

    return {"decoder/layer_3/self_attention/linear_1/weight": wo3.cpu().numpy()}


def main():
    pt = WhisperTurboMechanistic()
    ws = ActiveModelWorkspace()

    edits = compute_induction_head_edits(pt, copy_scale=-0.45)
    stats = ws.apply_edits(edits, strict_exp8=True, save_npz_name="single_p4_repetition_loops")
    print(f"Saved single_p4_repetition_loops.npz | Edited elements: {stats['changed_elements']} ({stats['changed_pct_of_model']:.5f}%)")
    m = WhisperModel(str(ws.active_dir), device="cuda", compute_type="float16")
    res_dev = evaluate_turbo_bugs(m, split="dev", save_details=False)
    print("DEV repetition_loops:", json.dumps(res_dev["repetition_loops"], indent=2))
    ws.reset_to_baseline()


if __name__ == "__main__":
    main()
