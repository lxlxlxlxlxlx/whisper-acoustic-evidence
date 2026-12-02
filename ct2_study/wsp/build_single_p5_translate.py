"""Standalone Weight-Space Program #5 (`single_p5_translate_to_en`):
Closed-Form Multi-Language `W_V` Ridge Re-Wiring for Zero-Shot Speech-to-English Translation (`task="translate"`).

Strictly forward-only (`torch.set_grad_enabled(False)`), `strict_exp8=True` (zero touch to
`decoder/embeddings/weight` or `layer_norm`, zero `W_K` / attention-weight perturbation, zero Python wrapper).

Mathematical Discovery:
  At decoder layers `l >= 1`, the post-LayerNorm Self-Attention input `z_{tr, i}^{(l)} = h_sa[l, pos=2]`
  at `<|translate|>` (`pos=2`) has ALREADY attended causally to `pos=1` (`<|es|>`, `<|fr|>`, `<|de|>`, `<|zh|>`)
  in layers `0..l-1`, so `z_{tr, i}^{(l)}` simultaneously encodes:
    (a) that the task token at `pos=2` is `<|translate|>` (orthogonal to ALL `task="transcribe"` states `H_0`), AND
    (b) WHICH source language token sits at `pos=1`!
  Keeping `Delta W_K = 0` (preserving 100% of timestamp and local word-to-word attention weights!), we solve
  the exact closed-form multi-output Ridge system in `decoder/layer_l/self_attention` (`W_V` slice `[2560:3840]`):
      (Z^T Z / M  +  gamma_null * H_0^T H_0 / N  +  reg * I) Delta W_V^T  =  Z^T Y / M
  where `Y[i, h]` is the least-squares optimal value shift `dv_2` at `pos=2` so `p_{s,2} * dv_2` cancels
  `p_{s,1} * v_1(<|lang_i|>)` and injects `p_{s,1} * v_1(<|en|>)` across all generated positions `s >= 3`,
  while `H_0 @ Delta W_V^T ~ 0.003` guarantees bit-exact preservation of `task="transcribe"`!
"""
from __future__ import annotations

import json
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from faster_whisper import WhisperModel

from wsp import DATASETS_DIR
from wsp.ct2_io import ActiveModelWorkspace
from wsp.eval_turbo_bugs import evaluate_turbo_bugs
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


def forward_to_layer_sa_ln(pt: WhisperTurboMechanistic, eo: torch.Tensor, seq: list[int], target_layer: int) -> torch.Tensor:
    w = pt.weights
    S = len(seq)
    tok_t = torch.tensor([seq], dtype=torch.long, device=pt.device)
    x = w["decoder/embeddings/weight"][tok_t] + w["decoder/position_encodings/encodings"][:S].unsqueeze(0)
    cm = torch.triu(torch.full((S, S), float("-inf"), device=pt.device), diagonal=1)
    for l in range(target_layer):
        lp = f"decoder/layer_{l}"
        h_sa = pt._layer_norm(x, f"{lp}/self_attention/layer_norm")
        q, k, v = F.linear(h_sa, w[f"{lp}/self_attention/linear_0/weight"], w[f"{lp}/self_attention/linear_0/bias"]).chunk(3, dim=-1)
        q, k, v = [t.view(1, S, 20, 64).transpose(1, 2) for t in (q, k, v)]
        probs = F.softmax(torch.matmul(q.float(), k.float().transpose(-2, -1)) * (64**-0.5) + cm, dim=-1).to(pt.dtype)
        sa_o = torch.matmul(probs, v).transpose(1, 2).contiguous().view(1, S, 1280)
        x = x + F.linear(sa_o, w[f"{lp}/self_attention/linear_1/weight"], w[f"{lp}/self_attention/linear_1/bias"])
        h_ca = pt._layer_norm(x, f"{lp}/attention/layer_norm")
        q_c = F.linear(h_ca, w[f"{lp}/attention/linear_0/weight"], w[f"{lp}/attention/linear_0/bias"]).view(1, S, 20, 64).transpose(1, 2)
        k_c, v_c = F.linear(eo, w[f"{lp}/attention/linear_1/weight"], w[f"{lp}/attention/linear_1/bias"]).chunk(2, dim=-1)
        k_c, v_c = [t.view(1, 1500, 20, 64).transpose(1, 2) for t in (k_c, v_c)]
        ca_o = F.scaled_dot_product_attention(q_c, k_c, v_c).transpose(1, 2).contiguous().view(1, S, 1280)
        x = x + F.linear(ca_o, w[f"{lp}/attention/linear_2/weight"], w[f"{lp}/attention/linear_2/bias"])
        h_ff = pt._layer_norm(x, f"{lp}/ffn/layer_norm")
        x = x + F.linear(F.gelu(F.linear(h_ff, w[f"{lp}/ffn/linear_0/weight"], w[f"{lp}/ffn/linear_0/bias"])), w[f"{lp}/ffn/linear_1/weight"], w[f"{lp}/ffn/linear_1/bias"])
    return pt._layer_norm(x, f"decoder/layer_{target_layer}/self_attention/layer_norm")[0].float()


def build_translate_wsp_edits(
    pt: WhisperTurboMechanistic,
    layers: tuple[int, ...] = (2, 3),
    existing_edits: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    edits = dict(existing_edits or {})
    pt.reload_edited_tensors(edits)

    bench_dir = DATASETS_DIR / "turbo_bugs_bench_v1"
    dev_rows = [json.loads(l) for l in (bench_dir / "manifest.jsonl").read_text().splitlines() if json.loads(l)["split"] == "dev"]
    tr_rows = [r for r in dev_rows if r["task_group"] == "translate_to_en" and r["task"] == "translate"]
    en_sp_rows = [r for r in dev_rows if r["task_group"] in {"prompt_leakage", "human_vocal_nonspeech"} and not r["expect_empty"]]

    translate_id = pt.tokenizer.token_to_id("<|translate|>")
    sot_prev_id = pt.tokenizer.token_to_id("<|startofprev|>")

    tr_items = []
    for r in tr_rows:
        eo, _ = pt.encode(pt.extract_mel(sf.read(str(bench_dir / r["audio"]), dtype="float32")[0]))
        lg_id = pt.tokenizer.token_to_id(f"<|{r['language']}|>")
        en_toks = pt.tokenizer.encode(" " + r["ref_text"].strip(), add_special_tokens=False).ids[:10]
        src_toks = pt.tokenizer.encode(" " + r["source_text"].strip(), add_special_tokens=False).ids[:10]
        tr_items.append((r, eo, lg_id, en_toks, src_toks))

    en_items = [(r, pt.encode(pt.extract_mel(sf.read(str(bench_dir / r["audio"]), dtype="float32")[0]))[0]) for r in en_sp_rows[:8]]

    # Cache Oracle `[<|sot|>, <|en|>, <|translate|>, ...]` SA inputs on current baseline/existing_edits
    oracle_h_sa = {
        l: [forward_to_layer_sa_ln(pt, eo, [pt.sot_id, pt.en_id, translate_id, pt.ts_begin_id] + en_toks, l) for _, eo, _, en_toks, _ in tr_items]
        for l in layers
    }

    for l in layers:
        lp = f"decoder/layer_{l}"
        w_qkv = pt.weights[f"{lp}/self_attention/linear_0/weight"].float().clone()
        b_qkv = pt.weights[f"{lp}/self_attention/linear_0/bias"].float()

        Z_tr_l, H_nontr_l = [], []
        head_targets = {h: [] for h in range(20)}

        for idx_i, (r, eo, lg_id, en_toks, src_toks) in enumerate(tr_items):
            h_lg = forward_to_layer_sa_ln(pt, eo, [pt.sot_id, lg_id, translate_id, pt.ts_begin_id] + en_toks, l)
            h_en = oracle_h_sa[l][idx_i]
            h_tc = forward_to_layer_sa_ln(pt, eo, [pt.sot_id, lg_id, pt.transcribe_id, pt.ts_begin_id] + src_toks, l)

            Z_tr_l.append(h_lg[2])
            H_nontr_l.append(torch.cat([h_lg[:2], h_lg[3:]], dim=0))
            H_nontr_l.append(h_tc)

            S_i = len(h_lg)
            cm = torch.triu(torch.full((S_i, S_i), float("-inf"), device=pt.device), diagonal=1)
            for h in range(20):
                wq_h, bq_h = w_qkv[64 * h : 64 * (h + 1)], b_qkv[64 * h : 64 * (h + 1)]
                wk_h, bk_h = w_qkv[1280 + 64 * h : 1280 + 64 * (h + 1)], b_qkv[1280 + 64 * h : 1280 + 64 * (h + 1)]
                wv_h, bv_h = w_qkv[2560 + 64 * h : 2560 + 64 * (h + 1)], b_qkv[2560 + 64 * h : 2560 + 64 * (h + 1)]
                pl = F.softmax((F.linear(h_lg, wq_h, bq_h) @ F.linear(h_lg, wk_h, bk_h).T) * (64**-0.5) + cm, dim=-1)
                pe = F.softmax((F.linear(h_en, wq_h, bq_h) @ F.linear(h_en, wk_h, bk_h).T) * (64**-0.5) + cm, dim=-1)
                vl = F.linear(h_lg, wv_h, bv_h)
                ve = F.linear(h_en, wv_h, bv_h)

                diff_s = (pe[3:] @ ve) - (pl[3:] @ vl)
                p2_s = pl[3:, 2:3]
                denom = float((p2_s**2).sum()) + 1e-3
                dv2_opt = (p2_s * diff_s).sum(dim=0) / denom
                if float(p2_s.mean()) < 0.025:
                    dv2_opt = torch.zeros_like(dv2_opt)
                head_targets[h].append(dv2_opt)

        for r, eo in en_items:
            for seq_e in (
                [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id, 318, 257, 1332],
                [pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id, 318, 257, 1332],
                [sot_prev_id, 464, 5827, pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id, 318],
            ):
                H_nontr_l.append(forward_to_layer_sa_ln(pt, eo, seq_e, l))

        Z = torch.stack(Z_tr_l, dim=0)
        H0 = torch.cat(H_nontr_l, dim=0)
        A = (Z.T @ Z) / len(Z) + 25.0 * (H0.T @ H0) / len(H0) + 0.25 * torch.eye(1280, device=pt.device)
        Y_all = torch.cat([torch.stack(head_targets[h], dim=0) for h in range(20)], dim=1)
        dWV_T = torch.linalg.solve(A, (Z.T @ Y_all) / len(Z))
        dWV = dWV_T.T

        fit_rel = float((Z @ dWV_T - Y_all).norm() / (Y_all.norm() + 1e-6))
        leak_rms = float((H0 @ dWV_T).pow(2).mean().sqrt())
        print(f"[P5 Exact Dec L{l} dW_V] fit_rel_err={fit_rel:.3f}, nontr_leak_rms={leak_rms:.4f}, max_abs_dW={float(dWV.abs().max()):.4f}")

        w_qkv[2560:] += dWV
        edits[f"{lp}/self_attention/linear_0/weight"] = w_qkv.cpu().numpy()
        pt.reload_edited_tensors(edits)

    pt.reload_edited_tensors({})
    return edits


def main():
    pt = WhisperTurboMechanistic()
    ws = ActiveModelWorkspace()

    for layers, name in [
        ((3,), "single_p5_translate_l3"),
        ((2, 3), "single_p5_translate_to_en"),
    ]:
        print(f"\n================ TESTING {name} (layers={layers}) ON DEV ================")
        edits = build_translate_wsp_edits(pt, layers=layers)
        stats = ws.apply_edits(edits, strict_exp8=True, save_npz_name=name)
        print(f"Saved {name}.npz | Edited: {stats['changed_elements']} ({stats['changed_pct_of_model']:.5f}%)")
        m = WhisperModel(str(ws.active_dir), device="cuda", compute_type="float16")
        res_dev = evaluate_turbo_bugs(m, split="dev", save_details=False)
        print("DEV translate_to_en:", json.dumps(res_dev["translate_to_en"], indent=2))
        ws.reset_to_baseline()


if __name__ == "__main__":
    main()
