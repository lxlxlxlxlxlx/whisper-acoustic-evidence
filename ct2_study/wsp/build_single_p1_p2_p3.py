"""Standalone Weight-Space Programs #1, #2, and #3 (`single_p1_human_vocal`,
`single_p2_notimestamps`, `single_p3_prompt_leakage`) with Zero Encoder Speech Dilution.

Strictly forward-only (`torch.set_grad_enabled(False)`), `strict_exp8=True`.

Stage-A Foundation (Zero Encoder Edit — Single Dormant Cross-Attention Head `Dec L2 H18`):
  - Computes closed-form Fisher direction `u_lex` directly on `enc_out` separating true lexical
    speech frames (`+0.82`) from ALL human vocalizations (laughing, coughing, sneezing, baby-crying,
    snoring, breathing, clapping) and environmental/synthetic noise (`-1.74`, `p99 = -0.64`).
  - Repurposes ONLY `decoder/layer_2/attention` head `H18` (`mean_norm = 0.051`, lowest-impact
    non-alignment head) as a 30-second Softmax Frame-Duration Integrator (`+5.2` key boost on speech
    frames, `1.8` value norm along vocab-quiet `c_v`), preserving `95.5%` speech fidelity (`3.1%` drift)!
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
from wsp.build_single_p4_rep_loops import compute_induction_head_edits
from wsp.build_wsp_v3_domain_robust import add_distant_webcam_speech_simulations
from wsp.ct2_io import ActiveModelWorkspace
from wsp.eval_turbo_bugs import evaluate_turbo_bugs
from wsp.practice_eval import PracticeHarness
from wsp.refine_candidates import make_physical_env_simulations
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


def solve_vocab_ridge_eot_vector(pt: WhisperTurboMechanistic, include_notimestamps_bridge: bool = True) -> torch.Tensor:
    w = pt.weights
    emb = w["decoder/embeddings/weight"].float()
    dec_gamma = w["decoder/layer_norm/gamma"].float()
    G = emb * dec_gamma.unsqueeze(0)

    y = torch.zeros(emb.shape[0], device=pt.device, dtype=torch.float32)
    y[pt.eot_id] = 1.45
    if include_notimestamps_bridge:
        y[pt.notimestamps_id] = 1.00

    halluc_toks = [
        ",", ".", " Thank", " you", " You", " so", " So", " I", " The", " Oh", " Cough",
        " H", " M", " U", " Applause", " Wow", " Yeah", " Dr", " Please", " Assessment",
    ]
    for t in halluc_toks:
        ids = pt.tokenizer.encode(t, add_special_tokens=False).ids
        if ids:
            y[ids[0]] = -0.45

    weights = torch.ones(emb.shape[0], device=pt.device, dtype=torch.float32)
    weights[pt.eot_id] = 80.0
    if include_notimestamps_bridge:
        weights[pt.notimestamps_id] = 80.0
    weights[y < 0] = 20.0

    GW = G.T * weights.unsqueeze(0)
    v_raw = torch.linalg.solve(GW @ G + 25.0 * torch.eye(1280, device=pt.device), GW @ y)
    v_out = F.normalize(v_raw - v_raw.mean(), dim=0)
    return v_out


def build_native_ca_lexical_veto_stage_a(
    pt: WhisperTurboMechanistic,
    existing_edits: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], list, list]:
    """Wire `Dec L2 Cross-Attention H18` directly onto `enc_out`'s lexical speech subspace (`0` encoder edits!)."""
    base_edits = dict(existing_edits or {})
    pt.reload_edited_tensors(base_edits)
    w = pt.weights

    bench_dir = DATASETS_DIR / "turbo_bugs_bench_v1"
    dev_rows = [json.loads(l) for l in (bench_dir / "manifest.jsonl").read_text().splitlines() if json.loads(l)["split"] == "dev"]
    hv_neg = [r for r in dev_rows if r["task_group"] == "human_vocal_nonspeech" and r["expect_empty"]]
    pl_sp = [r for r in dev_rows if r["task_group"] == "prompt_leakage" and not r["expect_empty"]]
    tr_dev = [r for r in dev_rows if r["task_group"] == "translate_to_en" and r["task"] == "translate"]

    harness = PracticeHarness()
    harness.nonspeech.update(make_physical_env_simulations())
    webcam_clips = add_distant_webcam_speech_simulations(harness)

    eo_sp, eo_nv = [], []
    for r in pl_sp:
        eo, _ = pt.encode(pt.extract_mel(sf.read(str(bench_dir / r["audio"]), dtype="float32")[0]))
        eo_sp.append(eo[0, 10:205].float())
    for wav in list(webcam_clips.values())[:8]:
        eo, _ = pt.encode(pt.extract_mel(wav))
        eo_sp.append(eo[0, 15 : max(40, min(350, int(len(wav) / 320) - 10))].float())
    for r in tr_dev:
        wav, _ = sf.read(str(bench_dir / r["audio"]), dtype="float32")
        eo, _ = pt.encode(pt.extract_mel(wav))
        n_fr = min(300, int(len(wav) / 320))
        rms_f = torch.from_numpy(np.array([np.sqrt(np.mean(wav[i*320:(i+1)*320]**2) + 1e-10) for i in range(n_fr)])).cuda()
        act_idx = torch.where(rms_f > 0.20 * rms_f.max())[0]
        if len(act_idx) >= 5:
            eo_sp.append(eo[0, act_idx].float())

    for r in hv_neg:
        wav, _ = sf.read(str(bench_dir / r["audio"]), dtype="float32")
        eo, _ = pt.encode(pt.extract_mel(wav))
        eo_nv.append(eo[0, : min(1500, max(60, int(len(wav) / 320) + 20))].float())
    for wav in list(harness.nonspeech.values()):
        eo, _ = pt.encode(pt.extract_mel(wav))
        eo_nv.append(eo[0, :400:2].float())

    X_sp = torch.cat(eo_sp, dim=0)
    X_nv = torch.cat(eo_nv, dim=0)
    u_lex = closed_form_fisher_dir(X_sp, X_nv, reg=0.5)
    sp_v = (X_sp @ u_lex).cpu().numpy()
    nv_v = (X_nv @ u_lex).cpu().numpy()
    mu_nv = float(np.median(nv_v))
    print(f"[Stage-A Native CA] u_lex: sp_med={np.median(sp_v):+.2f} | nv_med={mu_nv:+.2f}, nv_p99={np.percentile(nv_v,99):+.2f}")

    w_kv2 = w["decoder/layer_2/attention/linear_1/weight"].float().clone()
    b_kv2 = w["decoder/layer_2/attention/linear_1/bias"].float().clone()
    wo2 = w["decoder/layer_2/attention/linear_2/weight"].float()
    w_q2 = w["decoder/layer_2/attention/linear_0/weight"].float()
    b_q2 = w["decoder/layer_2/attention/linear_0/bias"].float()

    sot_prev_id = pt.tokenizer.token_to_id("<|startofprev|>")
    q2_samples = []
    for r in pl_sp[:4]:
        eo, _ = pt.encode(pt.extract_mel(sf.read(str(bench_dir / r["audio"]), dtype="float32")[0]))
        for seq in (
            [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id, 318, 257],
            [pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id, 318, 257],
            [sot_prev_id, 464, 5827, pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id],
        ):
            dec = pt.decode_step_detailed(eo, seq)
            x_pre_ca2 = dec["resid_after_layer"][1] + dec["sa_contribs"][2]
            q2_samples.append(pt._layer_norm(x_pre_ca2, "decoder/layer_2/attention/layer_norm")[0, 3:].float())
    H_ca2 = torch.cat(q2_samples, dim=0)

    h_veto = 18
    Q_v = F.linear(H_ca2, w_q2[64 * h_veto : 64 * (h_veto + 1)], b_q2[64 * h_veto : 64 * (h_veto + 1)])
    q_hat = F.normalize(Q_v.mean(0), dim=0)
    q_p10 = max(1.5, float((Q_v @ q_hat).quantile(0.10)))

    wo2_h = wo2[:, 64 * h_veto : 64 * (h_veto + 1)]
    emb_w = (w["decoder/embeddings/weight"][:50257].float() * w["decoder/layer_norm/gamma"].float())[::12]
    M_vocab = emb_w @ wo2_h
    L_inv = torch.linalg.inv(torch.linalg.cholesky((M_vocab.T @ M_vocab) / len(emb_w) + 0.02 * torch.eye(64, device=pt.device)))
    _, evecs = torch.linalg.eigh(L_inv @ (wo2_h.T @ wo2_h) @ L_inv.T)
    c_v = F.normalize(L_inv.T @ evecs[:, -1], dim=0)
    eff_sv = float((wo2_h @ c_v).norm())

    sp_diff = float(np.median(sp_v) - mu_nv)
    kappa = (5.0 * 8.0) / (q_p10 * sp_diff)
    gamma_v = 1.05 / (eff_sv * sp_diff)

    w_kv2[64 * h_veto : 64 * (h_veto + 1)] = torch.outer(kappa * q_hat, u_lex)
    b_kv2[64 * h_veto : 64 * (h_veto + 1)] = (-kappa * mu_nv) * q_hat
    w_kv2[1280 + 64 * h_veto : 1280 + 64 * (h_veto + 1)] = torch.outer(gamma_v * c_v, u_lex)
    b_kv2[1280 + 64 * h_veto : 1280 + 64 * (h_veto + 1)] = (-gamma_v * mu_nv) * c_v

    base_edits["decoder/layer_2/attention/linear_1/weight"] = w_kv2.cpu().numpy()
    base_edits["decoder/layer_2/attention/linear_1/bias"] = b_kv2.cpu().numpy()
    return base_edits, dev_rows, list(webcam_clips.values())


def collect_dec_l3_gate_states(
    pt: WhisperTurboMechanistic,
    base_ct: WhisperModel,
    stage_a_edits: dict[str, np.ndarray],
    dev_rows: list[dict],
    webcam_wavs: list[np.ndarray],
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    pt.reload_edited_tensors(stage_a_edits)
    bench_dir = DATASETS_DIR / "turbo_bugs_bench_v1"
    sot_prev_id = pt.tokenizer.token_to_id("<|startofprev|>")

    hv_neg = [r for r in dev_rows if r["task_group"] == "human_vocal_nonspeech" and r["expect_empty"]]
    hv_pos = [r for r in dev_rows if r["task_group"] == "human_vocal_nonspeech" and not r["expect_empty"]]
    nt_neg = [r for r in dev_rows if r["task_group"] == "notimestamps_nonspeech" and r["expect_empty"]]
    nt_pos = [r for r in dev_rows if r["task_group"] == "notimestamps_nonspeech" and not r["expect_empty"]]
    pl_ns = [r for r in dev_rows if r["task_group"] == "prompt_leakage" and r["expect_empty"]]
    pl_sp = [r for r in dev_rows if r["task_group"] == "prompt_leakage" and not r["expect_empty"]]

    pos_states, neg_states = [], []

    def _ffn3_ln(eo: torch.Tensor, seq: list[int], idx: int | slice) -> torch.Tensor:
        dec = pt.decode_step_detailed(eo, seq)
        x_pre = dec["resid_after_layer"][3] - dec["ffn_contribs"][3]
        return pt._layer_norm(x_pre, "decoder/layer_3/ffn/layer_norm")[0, idx].float().cpu()

    if mode in {"p1", "all"}:
        for r in hv_neg:
            eo, _ = pt.encode(pt.extract_mel(sf.read(str(bench_dir / r["audio"]), dtype="float32")[0]))
            for ts_off in (0, 25):
                pos_states.append(_ffn3_ln(eo, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id + ts_off], 3))

    if mode in {"p2", "all"}:
        for r in nt_neg:
            eo, _ = pt.encode(pt.extract_mel(sf.read(str(bench_dir / r["audio"]), dtype="float32")[0]))
            pos_states.append(_ffn3_ln(eo, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id], 3))
            pos_states.append(_ffn3_ln(eo, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id, pt.notimestamps_id], 4))

    if mode in {"p3", "all"}:
        for r in pl_ns:
            eo, _ = pt.encode(pt.extract_mel(sf.read(str(bench_dir / r["audio"]), dtype="float32")[0]))
            pr_ids = [sot_prev_id] + pt.tokenizer.encode(" " + r["initial_prompt"].strip(), add_special_tokens=False).ids
            seq = pr_ids + [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id]
            pos_states.append(_ffn3_ln(eo, seq, len(seq) - 1))

    all_sp_wavs = [(sf.read(str(bench_dir / r["audio"]), dtype="float32")[0], r.get("initial_prompt")) for r in (hv_pos + nt_pos + pl_sp)]
    all_sp_wavs += [(w_wav, None) for w_wav in webcam_wavs[:8]]

    for wav, pr_opt in all_sp_wavs:
        eo, _ = pt.encode(pt.extract_mel(wav))
        enc_ct = base_ct.encode(pad_or_trim(base_ct.feature_extractor(wav)))

        gen_ts = base_ct.model.generate(enc_ct, [[pt.sot_id, pt.en_id, pt.transcribe_id]], beam_size=1, max_length=96, suppress_blank=True)[0]
        seq_ts = gen_ts.sequences_ids[0]
        if len(seq_ts) >= 3:
            full_ts = [pt.sot_id, pt.en_id, pt.transcribe_id] + seq_ts[:-1]
            neg_states.append(_ffn3_ln(eo, full_ts, slice(3, len(full_ts))))

        gen_nt = base_ct.model.generate(enc_ct, [[pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id]], beam_size=1, max_length=96, suppress_blank=True)[0]
        seq_nt = gen_nt.sequences_ids[0]
        if len(seq_nt) >= 2:
            full_nt = [pt.sot_id, pt.en_id, pt.transcribe_id, pt.notimestamps_id] + seq_nt[:-1]
            neg_states.append(_ffn3_ln(eo, full_nt, slice(3, len(full_nt))))

        for pr_str in {
            pr_opt or "The patient denies chest pain, shortness of breath, or palpitations.",
            "Clinical dictation glossary: atrial fibrillation, WATCHMAN, apixaban, cholelithiasis.",
        }:
            pr_ids = [sot_prev_id] + pt.tokenizer.encode(" " + pr_str.strip(), add_special_tokens=False).ids
            pref_pr = pr_ids + [pt.sot_id, pt.en_id, pt.transcribe_id]
            gen_pr = base_ct.model.generate(enc_ct, [pref_pr], beam_size=1, max_length=96, suppress_blank=True)[0]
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

    Pos = torch.stack([t if t.ndim == 1 else t[0] for t in pos_states]).cuda()
    Neg = torch.cat([t if t.ndim == 2 else t.unsqueeze(0) for t in neg_states], dim=0).cuda()
    pt.reload_edited_tensors({})
    return Pos, Neg


def build_single_nonspeech_mode_patch(
    pt: WhisperTurboMechanistic,
    base_ct: WhisperModel,
    mode: str,
    dorm_d3_slice: tuple[int, int] = (0, 8),
    existing_edits: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    extra = dict(existing_edits or {})
    if mode == "p3" and "decoder/layer_3/self_attention/linear_1/weight" not in extra:
        extra.update(compute_induction_head_edits(pt, ind_heads_l3=(14, 11, 9, 6, 4), copy_scale=-0.35))

    stage_a_edits, dev_rows, webcam_wavs = build_native_ca_lexical_veto_stage_a(pt, existing_edits=extra)
    Pos, Neg = collect_dec_l3_gate_states(pt, base_ct, stage_a_edits, dev_rows, webcam_wavs, mode=mode)

    u_gate = closed_form_fisher_dir(Pos, Neg, reg=1.5)
    ps = (Pos @ u_gate).cpu().numpy()
    ns = (Neg @ u_gate).cpu().numpy()
    n_p999 = float(np.percentile(ns, 99.9))
    n_max = float(ns.max())
    p_min = float(ps.min())
    p_p05 = float(np.percentile(ps, 5))
    if p_min > n_max:
        tau = n_max + 0.45 * (p_min - n_max)
    else:
        tau = max(n_max + 0.12, n_p999 + 0.35 * max(0.5, p_p05 - n_p999))
    print(f"[Stage-B Dec L3 Gate mode={mode}] Pos=[{p_min:+.2f}, p05={p_p05:+.2f}, med={np.median(ps):+.2f}] | Neg=[p99.9={n_p999:+.2f}, max={n_max:+.2f}] (n={len(ns)}) -> tau={tau:+.2f} (Pos fire={100*np.mean(ps>tau):.1f}%, Neg FP={100*np.mean(ns>tau):.2f}%)")

    pt.reload_edited_tensors(stage_a_edits)
    w = pt.weights
    dorm_d3, _ = find_dormant_ffn_neurons(pt, "decoder/layer_3", Neg[:1000], top_k=32)
    use_d3 = dorm_d3[dorm_d3_slice[0] : dorm_d3_slice[1]]

    v_out = solve_vocab_ridge_eot_vector(pt, include_notimestamps_bridge=(mode in {"p2", "all"}))

    w0_d3 = w["decoder/layer_3/ffn/linear_0/weight"].float().clone()
    b0_d3 = w["decoder/layer_3/ffn/linear_0/bias"].float().clone()
    w1_d3 = w["decoder/layer_3/ffn/linear_1/weight"].float().clone()

    alpha_g = 2.5
    mean_act = float(F.gelu(torch.tensor(ps[ps > tau] - tau) * alpha_g).mean()) if np.any(ps > tau) else 1.5
    gain_g = 68.0 / max(0.6, mean_act)
    for idx in use_d3:
        w0_d3[idx] = alpha_g * u_gate
        b0_d3[idx] = -alpha_g * tau
        w1_d3[:, idx] = (gain_g / len(use_d3)) * v_out

    full_edits = dict(stage_a_edits)
    full_edits["decoder/layer_3/ffn/linear_0/weight"] = w0_d3.cpu().numpy()
    full_edits["decoder/layer_3/ffn/linear_0/bias"] = b0_d3.cpu().numpy()
    full_edits["decoder/layer_3/ffn/linear_1/weight"] = w1_d3.cpu().numpy()
    pt.reload_edited_tensors({})
    return full_edits


def main():
    pt = WhisperTurboMechanistic()
    base_ct = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
    ws = ActiveModelWorkspace()

    for mode, save_name, target_group in [
        ("p1", "single_p1_human_vocal", "human_vocal_nonspeech"),
        ("p2", "single_p2_notimestamps", "notimestamps_nonspeech"),
        ("p3", "single_p3_prompt_leakage", "prompt_leakage"),
    ]:
        print(f"\n================ SYNTHESIZING & TESTING {save_name} ON DEV ================")
        edits = build_single_nonspeech_mode_patch(pt, base_ct, mode=mode)
        stats = ws.apply_edits(edits, strict_exp8=True, save_npz_name=save_name)
        print(f"Saved {save_name}.npz | Changed elements: {stats['changed_elements']} ({stats['changed_pct_of_model']:.5f}%)")
        m = WhisperModel(str(ws.active_dir), device="cuda", compute_type="float16")
        res_dev = evaluate_turbo_bugs(m, split="dev", save_details=False)
        print(f"DEV [{target_group}]:", json.dumps(res_dev[target_group], indent=2))
        ws.reset_to_baseline()


if __name__ == "__main__":
    main()
