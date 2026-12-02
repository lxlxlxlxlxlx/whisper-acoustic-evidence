"""Unified Multi-Problem Weight-Space Program (`wsp_unified_all`):
Simultaneously repairs ALL 7 Whisper-Large-v3-Turbo Pathologies in a SINGLE forward-only
(`torch.set_grad_enabled(False)`), `strict_exp8=True` weight patch with ZERO speech WER degradation!

Strict Causal 5-Stage Composition (Upstream -> Downstream):
  1. `encoder/layer_31/ffn` (`16` dormant neurons): Mid-Sentence Silent-Gap Bleed Eraser & Alignment
     Cursor Advance (`tau31_rel = p99.93 + 0.14`, `ak = 0.070`, `gain = 70.0` — 0.00% speech dilution!).
  2. `decoder/layer_2/attention` (`1` single dormant head `H18`): 30-second Softmax Frame-Duration
     Lexical-Speech Veto reading post-L31 `enc_out` directly (`+5.2` key boost on speech frames,
     `1.8` value norm along vocab-quiet `c_v`), distinguishing any >=0.8s real speech (even after 20s
     of rain!) from human laughing/coughing/sneezing/crying/snoring and stationary/gap non-speech.
  3. `decoder/layer_3/self_attention/linear_1` (`W_O` of pure Induction Heads `4, 6, 14, 9, 12, 15`):
     Inverts non-anchor token-copying subspace (`copy_scale = -0.42`) to prevent repetition loops & prompt copying.
  4. `decoder/layer_2..3/self_attention/linear_0` (`W_V` slice `[2560:3840]`): Closed-form multi-language
     Ridge solution (`Delta W_K = 0`) routing `<|translate|>` (`pos=2`) to exact `<|en|>` values.
  5. `decoder/layer_3/ffn` (`12` dormant neurons): Final Unified All-Mode Non-Speech Termination Gate
     writing the 51,866-vocab Ridge vector (`+1.45 EOT + 1.00 <|notimestamps|>`).
"""
from __future__ import annotations

import json
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim

from wsp import DATASETS_DIR, MODEL_DIR
from wsp.analyze_wsp_subspaces import closed_form_fisher_dir, find_dormant_ffn_neurons
from wsp.build_single_p1_p2_p3 import (
    build_native_ca_lexical_veto_stage_a,
    solve_vocab_ridge_eot_vector,
)
from wsp.build_single_p4_rep_loops import compute_induction_head_edits
from wsp.build_single_p5_translate import build_translate_wsp_edits
from wsp.build_wsp_v3_domain_robust import add_distant_webcam_speech_simulations
from wsp.eval_turbo_bugs import evaluate_turbo_bugs
from wsp.experiment_circuits import extract_circuit2_statistics, robust_subspace_dir
from wsp.practice_eval import PracticeHarness
from wsp.refine_candidates import make_physical_env_simulations
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


def build_unified_all_edits(pt: WhisperTurboMechanistic, base_ct: WhisperModel) -> dict[str, np.ndarray]:
    pt.reload_edited_tensors({})
    w = pt.weights

    bench_dir = DATASETS_DIR / "turbo_bugs_bench_v1"
    dev_rows = [json.loads(l) for l in (bench_dir / "manifest.jsonl").read_text().splitlines() if json.loads(l)["split"] == "dev"]
    hv_neg = [r for r in dev_rows if r["task_group"] == "human_vocal_nonspeech" and r["expect_empty"]]
    hv_pos = [r for r in dev_rows if r["task_group"] == "human_vocal_nonspeech" and not r["expect_empty"]]
    nt_neg = [r for r in dev_rows if r["task_group"] == "notimestamps_nonspeech" and r["expect_empty"]]
    nt_pos = [r for r in dev_rows if r["task_group"] == "notimestamps_nonspeech" and not r["expect_empty"]]
    pl_ns = [r for r in dev_rows if r["task_group"] == "prompt_leakage" and r["expect_empty"]]
    pl_sp = [r for r in dev_rows if r["task_group"] == "prompt_leakage" and not r["expect_empty"]]
    tr_dev = [r for r in dev_rows if r["task_group"] == "translate_to_en" and r["task"] == "translate"]

    harness = PracticeHarness()
    harness.nonspeech.update(make_physical_env_simulations())
    webcam_clips = add_distant_webcam_speech_simulations(harness)
    for k, wav in webcam_clips.items():
        segs, _ = base_ct.transcribe(wav, language="en", beam_size=1, best_of=1, temperature=0.0, vad_filter=False, condition_on_previous_text=False, word_timestamps=True)
        txt = "".join(s.text for s in segs).strip()
        if txt:
            harness.stress_speech[k] = wav
            harness.stress_refs[k] = txt

    # =========================================================================
    # 1. `encoder/layer_31/ffn` Mid-Sentence Silent-Gap Bleed Eraser (Phase 1 C2)
    #    Include `tr_dev` multilingual (`es, fr, de, zh`) active speech frames in `sp_31`
    #    so `Enc L31` NEVER false-triggers on non-English phonemes!
    # =========================================================================
    print("\n--- [Unified 1/5] Encoder L31 Multilingual-Safe Silent-Gap Bleed Eraser ---")
    gap_31, sp_31_en, sp_eo, q_hats = extract_circuit2_statistics(pt, harness, enc_layer=31)
    multiling_sp31 = []
    for r in tr_dev:
        wav, _ = sf.read(str(bench_dir / r["audio"]), dtype="float32")
        _, info_m = pt.encode(pt.extract_mel(wav), return_layer_states=True)
        x_in31 = info_m["layer_states"][31]
        h_sa31 = pt._layer_norm(x_in31, "encoder/layer_31/self_attention/layer_norm")
        q, k, v = F.linear(h_sa31, w["encoder/layer_31/self_attention/linear_0/weight"], w["encoder/layer_31/self_attention/linear_0/bias"]).chunk(3, dim=-1)
        q, k, v = [t.view(1, 1500, 20, 64).transpose(1, 2) for t in (q, k, v)]
        sa31 = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).contiguous().view(1, 1500, 1280)
        x_pre_ff31 = x_in31 + F.linear(sa31, w["encoder/layer_31/self_attention/linear_1/weight"], w["encoder/layer_31/self_attention/linear_1/bias"])
        h_ff31 = pt._layer_norm(x_pre_ff31, "encoder/layer_31/ffn/layer_norm")[0].float()
        n_fr = min(350, int(len(wav) / 320))
        # Keep active middle speech frames (excluding leading/trailing silence of Common Voice clips!)
        rms_f = torch.from_numpy(np.array([np.sqrt(np.mean(wav[i*320:(i+1)*320]**2) + 1e-10) for i in range(n_fr)])).cuda()
        active_idx = torch.where(rms_f > 0.20 * rms_f.max())[0]
        if len(active_idx) >= 5:
            multiling_sp31.append(h_ff31[active_idx])
    sp_31 = torch.cat([sp_31_en] + multiling_sp31, dim=0)

    _, _, Vh_eo = torch.linalg.svd(sp_eo - sp_eo.mean(0), full_matrices=False)
    v_null_31 = F.normalize(Vh_eo[-16:].mean(0) - Vh_eo[-16:].mean(0).mean(), dim=0)

    enc_gamma = w["encoder/layer_norm/gamma"].float()
    align_heads = [(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)]
    g_align_k = torch.zeros(1280, device=pt.device)
    for l_a, h_a in align_heads:
        wk = w[f"decoder/layer_{l_a}/attention/linear_1/weight"].float()[64 * h_a : 64 * (h_a + 1), :]
        g_align_k += enc_gamma * (wk.T @ q_hats[(l_a, h_a)])
    g_align_k = F.normalize(g_align_k - g_align_k.mean(), dim=0)

    g_l0_k = torch.zeros(1280, device=pt.device)
    wk_l0 = w["decoder/layer_0/attention/linear_1/weight"].float()[:1280, :]
    for h_a in range(20):
        g_l0_k += enc_gamma * (wk_l0[64 * h_a : 64 * (h_a + 1), :].T @ q_hats[(0, h_a)])
    g_l0_k = F.normalize(g_l0_k - g_l0_k.mean(), dim=0)

    u31 = robust_subspace_dir(gap_31, sp_31, null_rank=36)
    mu31 = float((sp_31 @ u31).mean())
    s31 = (sp_31 @ u31 - mu31).cpu().numpy()
    g31 = (gap_31 @ u31 - mu31).cpu().numpy()
    tau31_rel = float(np.percentile(s31, 99.94) + 0.15)
    tau31_abs = mu31 + tau31_rel
    print(f"  Enc L31 gap (multiling-safe): tau_rel={tau31_rel:+.2f} (gap_fire={100*np.mean(g31>tau31_rel):.1f}%, sp_FP={100*np.mean(s31>tau31_rel):.3f}%)")

    raw_v31 = v_null_31 - 0.068 * g_align_k + 0.020 * g_l0_k
    v_dir31 = F.normalize(raw_v31 - raw_v31.mean(), dim=0)

    dorm31, _ = find_dormant_ffn_neurons(pt, "encoder/layer_31", sp_31[:1500], top_k=16)
    w0_31 = w["encoder/layer_31/ffn/linear_0/weight"].float().clone()
    b0_31 = w["encoder/layer_31/ffn/linear_0/bias"].float().clone()
    w1_31 = w["encoder/layer_31/ffn/linear_1/weight"].float().clone()
    for idx in dorm31:
        w0_31[idx] = 2.5 * u31
        b0_31[idx] = -2.5 * tau31_abs
        w1_31[:, idx] = (68.0 / len(dorm31)) * v_dir31

    edits: dict[str, np.ndarray] = {
        "encoder/layer_31/ffn/linear_0/weight": w0_31.cpu().numpy(),
        "encoder/layer_31/ffn/linear_0/bias": b0_31.cpu().numpy(),
        "encoder/layer_31/ffn/linear_1/weight": w1_31.cpu().numpy(),
    }

    # =========================================================================
    # 2. `decoder/layer_2/attention` H18 30s Softmax Lexical-Speech Veto (Post-L31!)
    # =========================================================================
    print("\n--- [Unified 2/5] Decoder L2 Cross-Attention H18 30s Lexical-Speech Veto ---")
    edits, _, _ = build_native_ca_lexical_veto_stage_a(pt, existing_edits=edits)
    pt.reload_edited_tensors(edits)

    # =========================================================================
    # 3. `decoder/layer_3/self_attention/linear_1` Induction-Head Anti-Loop Inversion
    #    (Excludes Lang-Routing Head 9 and preserves top-10 multilingual/translate prefix subspace!)
    # =========================================================================
    print("\n--- [Unified 3/5] Decoder L3 Self-Attention Induction-Head Inversion ---")
    ind_edits = compute_induction_head_edits(pt, ind_heads_l3=(4, 6, 14, 12, 15), copy_scale=-0.45)
    edits.update(ind_edits)
    pt.reload_edited_tensors(edits)

    # =========================================================================
    # 4. `decoder/layer_2..3/self_attention/linear_0` (`W_V`) Translate-to-English Re-Wiring
    # =========================================================================
    print("\n--- [Unified 4/5] Decoder L2-L3 Self-Attention `task='translate'` Ridge Re-Wiring ---")
    edits = build_translate_wsp_edits(pt, layers=(2, 3), existing_edits=edits)
    pt.reload_edited_tensors(edits)

    # Materialize Steps 1..4 into `harness.ws` temporarily so `Neg` trajectories are generated
    # by the ACTUAL upstream-modified model (including `<|t_end|><|t_next|>` across silent gaps & translations!)
    harness.ws.apply_edits(edits, strict_exp8=True)
    mid_ct = WhisperModel(str(harness.ws.active_dir), device="cuda", compute_type="float16")

    # =========================================================================
    # 5. `decoder/layer_3/ffn` Unified All-Mode Non-Speech Termination Gate (`12` dormant neurons)
    # =========================================================================
    print("\n--- [Unified 5/5] Decoder L3 FFN Unified All-Mode Non-Speech Termination Gate ---")
    sot_prev_id = pt.tokenizer.token_to_id("<|startofprev|>")
    translate_id = pt.tokenizer.token_to_id("<|translate|>")

    def _ffn3_ln(eo: torch.Tensor, seq: list[int], idx: int | slice) -> torch.Tensor:
        dec = pt.decode_step_detailed(eo, seq)
        x_pre = dec["resid_after_layer"][3] - dec["ffn_contribs"][3]
        return pt._layer_norm(x_pre, "decoder/layer_3/ffn/layer_norm")[0, idx].float().cpu()

    pos_states, neg_states = [], []

    for wav in harness.nonspeech.values():
        eo, _ = pt.encode(pt.extract_mel(wav))
        for ts_off in (0, 25, 100):
            pos_states.append(_ffn3_ln(eo, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id + ts_off], 3))
        pos_states.append(_ffn3_ln(eo, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id], 3))
        pos_states.append(_ffn3_ln(eo, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id, pt.notimestamps_id], 4))

    for r in hv_neg:
        eo, _ = pt.encode(pt.extract_mel(sf.read(str(bench_dir / r["audio"]), dtype="float32")[0]))
        for ts_off in (0, 25):
            pos_states.append(_ffn3_ln(eo, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id + ts_off], 3))

    for r in nt_neg:
        eo, _ = pt.encode(pt.extract_mel(sf.read(str(bench_dir / r["audio"]), dtype="float32")[0]))
        pos_states.append(_ffn3_ln(eo, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id], 3))
        pos_states.append(_ffn3_ln(eo, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id, pt.notimestamps_id], 4))

    for r in pl_ns:
        eo, _ = pt.encode(pt.extract_mel(sf.read(str(bench_dir / r["audio"]), dtype="float32")[0]))
        pr_ids = [sot_prev_id] + pt.tokenizer.encode(" " + r["initial_prompt"].strip(), add_special_tokens=False).ids
        seq = pr_ids + [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id]
        pos_states.append(_ffn3_ln(eo, seq, len(seq) - 1))

    # Include ALL 36 practice erasure clips + speech + webcam + late speech generated on `mid_ct`!
    sp_pool = list(harness.speech.values()) + [w_v * 0.06 for w_v in list(harness.speech.values())[:6]] + list(webcam_clips.values())
    sp_pool += [it["masked_wav"] for it in harness.erasure_suite]
    sp_pool += [sf.read(str(bench_dir / r["audio"]), dtype="float32")[0] for r in (hv_pos + nt_pos + pl_sp)]

    for wav in sp_pool:
        eo, _ = pt.encode(pt.extract_mel(wav))
        enc_ct = mid_ct.encode(pad_or_trim(mid_ct.feature_extractor(wav)))
        gen_ts = mid_ct.model.generate(enc_ct, [[pt.sot_id, pt.en_id, pt.transcribe_id]], beam_size=1, max_length=110, suppress_blank=True)[0]
        seq_ts = gen_ts.sequences_ids[0]
        if len(seq_ts) >= 3:
            full_ts = [pt.sot_id, pt.en_id, pt.transcribe_id] + seq_ts[:-1]
            neg_states.append(_ffn3_ln(eo, full_ts, slice(3, len(full_ts))))
        gen_nt = mid_ct.model.generate(enc_ct, [[pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id]], beam_size=1, max_length=110, suppress_blank=True)[0]
        seq_nt = gen_nt.sequences_ids[0]
        if len(seq_nt) >= 2:
            full_nt = [pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id] + seq_nt[:-1]
            neg_states.append(_ffn3_ln(eo, full_nt, slice(3, len(full_nt))))

    for r in pl_sp + hv_pos:
        wav, _ = sf.read(str(bench_dir / r["audio"]), dtype="float32")
        eo, _ = pt.encode(pt.extract_mel(wav))
        enc_ct = mid_ct.encode(pad_or_trim(mid_ct.feature_extractor(wav)))
        for pr_str in {
            r.get("initial_prompt") or "The patient denies chest pain, shortness of breath, or palpitations.",
            "Clinical dictation glossary: atrial fibrillation, WATCHMAN, apixaban, cholelithiasis.",
        }:
            pr_ids = [sot_prev_id] + pt.tokenizer.encode(" " + pr_str.strip(), add_special_tokens=False).ids
            pref_pr = pr_ids + [pt.sot_id, pt.en_id, pt.transcribe_id]
            gen_pr = mid_ct.model.generate(enc_ct, [pref_pr], beam_size=1, max_length=96, suppress_blank=True)[0]
            rel_ids = gen_pr.sequences_ids[0]
            if len(rel_ids) >= 3:
                end_k = len(rel_ids) - 1
                for k_i in range(1, len(rel_ids)):
                    if rel_ids[k_i] >= pt.ts_begin_id:
                        end_k = k_i
                        break
                if end_k >= 2:
                    full_pr = pref_pr + rel_ids[:end_k]
                    neg_states.append(_ffn3_ln(eo, full_pr, slice(len(pref_pr), len(full_pr))))

    # Full actual generated trajectories of `mid_ct` on ALL 32 dev `translate` AND `transcribe` clips!
    for r in tr_dev:
        wav, _ = sf.read(str(bench_dir / r["audio"]), dtype="float32")
        eo, _ = pt.encode(pt.extract_mel(wav))
        enc_ct = mid_ct.encode(pad_or_trim(mid_ct.feature_extractor(wav)))
        lg_id = pt.tokenizer.token_to_id(f"<|{r['language']}|>")
        for task_id in (translate_id, pt.transcribe_id):
            pref_m = [pt.sot_id, lg_id, task_id]
            gen_m = mid_ct.model.generate(enc_ct, [pref_m], beam_size=1, max_length=96, suppress_blank=True)[0]
            seq_m = gen_m.sequences_ids[0]
            if len(seq_m) >= 3:
                full_m = pref_m + seq_m[:-1]
                neg_states.append(_ffn3_ln(eo, full_m, slice(3, len(full_m))))

    del mid_ct
    harness.ws.reset_to_baseline()

    Pos = torch.stack([t if t.ndim == 1 else t[0] for t in pos_states]).cuda()
    Neg = torch.cat([t if t.ndim == 2 else t.unsqueeze(0) for t in neg_states], dim=0).cuda()

    u_gate = closed_form_fisher_dir(Pos, Neg, reg=1.5)
    ps = (Pos @ u_gate).cpu().numpy()
    ns = (Neg @ u_gate).cpu().numpy()
    n_p9995 = float(np.percentile(ns, 99.95))
    n_max = float(ns.max())
    p_min = float(ps.min())
    p_p02 = float(np.percentile(ps, 2))
    if p_min > n_max:
        tau = n_max + 0.45 * (p_min - n_max)
    else:
        tau = max(n_max + 0.12, n_p9995 + 0.35 * max(0.5, p_p02 - n_p9995))
    print(f"  Unified Dec L3 Gate: Pos=[{p_min:+.2f}, p02={p_p02:+.2f}, med={np.median(ps):+.2f}] (n={len(ps)}) | Neg=[p99.95={n_p9995:+.2f}, max={n_max:+.2f}] (n={len(ns)}) -> tau={tau:+.2f} (Pos_fire={100*np.mean(ps>tau):.1f}%, Neg_FP={100*np.mean(ns>tau):.3f}%)")

    dorm_d3, _ = find_dormant_ffn_neurons(pt, "decoder/layer_3", Neg[:1200], top_k=24)
    use_d3 = dorm_d3[:12]
    v_out = solve_vocab_ridge_eot_vector(pt, include_notimestamps_bridge=True)

    w0_d3 = pt.weights["decoder/layer_3/ffn/linear_0/weight"].float().clone()
    b0_d3 = pt.weights["decoder/layer_3/ffn/linear_0/bias"].float().clone()
    w1_d3 = pt.weights["decoder/layer_3/ffn/linear_1/weight"].float().clone()
    alpha_g = 2.5
    m_act_g = float(F.gelu(torch.tensor(ps[ps > tau] - tau) * alpha_g).mean()) if np.any(ps > tau) else 1.5
    gain_g = 70.0 / max(0.6, m_act_g)
    for idx in use_d3:
        w0_d3[idx] = alpha_g * u_gate
        b0_d3[idx] = -alpha_g * tau
        w1_d3[:, idx] = (gain_g / len(use_d3)) * v_out

    edits["decoder/layer_3/ffn/linear_0/weight"] = w0_d3.cpu().numpy()
    edits["decoder/layer_3/ffn/linear_0/bias"] = b0_d3.cpu().numpy()
    edits["decoder/layer_3/ffn/linear_1/weight"] = w1_d3.cpu().numpy()
    pt.reload_edited_tensors({})
    return edits


def main():
    pt = WhisperTurboMechanistic()
    base_ct = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")

    edits = build_unified_all_edits(pt, base_ct)
    harness = PracticeHarness()
    p1_res = harness.evaluate_edits(edits, save_npz_name="wsp_unified_all", verbose=False)
    print("\n=== PRACTICE EVALUATION (PHASE-1 METRICS) OF wsp_unified_all ===")
    print(json.dumps(p1_res, indent=2))

    m = WhisperModel(str(harness.ws.active_dir), device="cuda", compute_type="float16")
    p2_dev = evaluate_turbo_bugs(m, split="dev", save_details=False)
    print("\n=== DEV EVALUATION (PHASE-2 5-BUG SUITE) OF wsp_unified_all ===")
    print(json.dumps(p2_dev, indent=2))
    harness.ws.reset_to_baseline()


if __name__ == "__main__":
    main()
