"""Phase 1 Mechanistic Introspection on Whisper-Large-v3-Turbo (Strictly Disjoint Practice Probes).

Uses ONLY:
  - Fresh synthetic non-speech probes (seed=2026: silence, near-silence, white, pink, hum, speech-band,
    AM-modulated noise, brownian/rumble noise, rain-like filtered clicks)
  - Disjoint podcast speech from `core_im_podcast_v1` episodes 04, 08, 10 (never used in word_gap_v2 or word_mask_v1!)

Strictly forward-only (`torch.set_grad_enabled(False)`). Zero gradient descent.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.signal as signal
import soundfile as sf
import torch
import torch.nn.functional as F
from wsp import MODEL_DIR
from faster_whisper import WhisperModel

from wsp import DATASETS_DIR, WORK_DIR
from wsp.eval_harness import DECODE_KWARGS
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


def make_synthetic_nonspeech_probes(sr: int = 16000) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(2026)
    probes = {}
    # 1. Digital silence (3s, 8s, 25s)
    for dur in (3.0, 8.0, 25.0):
        probes[f"sil_{int(dur)}s"] = np.zeros(int(dur * sr), dtype=np.float32)

    # 2. Near silence (-75dB, -55dB)
    for db in (-75, -55):
        n = rng.standard_normal(8 * sr).astype(np.float32)
        n = n / (np.sqrt(np.mean(n**2)) + 1e-12) * (10 ** (db / 20.0))
        probes[f"nearsil_{abs(db)}db"] = np.clip(n, -1.0, 1.0)

    # 3. White noise (-35dB, -18dB, -8dB)
    for db in (-35, -18, -8):
        n = rng.standard_normal(8 * sr).astype(np.float32)
        n = n / np.sqrt(np.mean(n**2)) * (10 ** (db / 20.0))
        probes[f"white_{abs(db)}db"] = np.clip(n, -1.0, 1.0)

    # 4. Pink / 1/f noise (-30dB, -15dB)
    for db in (-30, -15):
        w = rng.standard_normal(8 * sr)
        freqs = np.fft.rfftfreq(len(w), d=1.0 / sr)
        scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
        scale[0] = 0.0
        p = np.fft.irfft(np.fft.rfft(w) * scale, n=len(w)).astype(np.float32)
        p = p / np.sqrt(np.mean(p**2)) * (10 ** (db / 20.0))
        probes[f"pink_{abs(db)}db"] = np.clip(p, -1.0, 1.0)

    # 5. Speech-band noise 300-3400Hz (-25dB, -12dB) + AM modulated speech-band noise (mimics wind/washing machine!)
    sos = signal.butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos")
    for db in (-25, -12):
        sb = signal.sosfilt(sos, rng.standard_normal(8 * sr)).astype(np.float32)
        sb = sb / np.sqrt(np.mean(sb**2)) * (10 ** (db / 20.0))
        probes[f"speechband_{abs(db)}db"] = np.clip(sb, -1.0, 1.0)

    # AM-modulated broadband noise (2Hz modulation, mimics rhythmic machine/washing/engine)
    t = np.arange(8 * sr, dtype=np.float32) / sr
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 1.8 * t)
    am = (rng.standard_normal(8 * sr).astype(np.float32) * env)
    sos_low = signal.butter(3, 1800, btype="lowpass", fs=sr, output="sos")
    am = signal.sosfilt(sos_low, am).astype(np.float32)
    am = am / np.sqrt(np.mean(am**2)) * (10 ** (-18 / 20.0))
    probes["machine_am_18db"] = np.clip(am, -1.0, 1.0)

    # 6. 60Hz hum + harmonics & sparse impulses/droplets
    hum = (np.sin(2 * np.pi * 60 * t) + 0.5 * np.sin(2 * np.pi * 120 * t) + 0.25 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    hum = hum / np.sqrt(np.mean(hum**2)) * (10 ** (-22 / 20.0))
    probes["hum60_22db"] = hum

    imp = np.zeros(8 * sr, dtype=np.float32)
    idx = rng.choice(8 * sr, size=60, replace=False)
    imp[idx] = rng.uniform(-0.7, 0.7, size=60).astype(np.float32)
    probes["impulses_8s"] = imp

    return probes


def load_disjoint_speech_clips(sr: int = 16000) -> Dict[str, np.ndarray]:
    """Load 10s-15s excerpts from episodes 04, 08, 10 (strictly disjoint from word_gap_v2 & word_mask_v1)."""
    ep_dirs = {
        "ep04_a": ("04_updates-in-triglycerides/body.wav", 15.0, 27.0),
        "ep04_b": ("04_updates-in-triglycerides/body.wav", 60.0, 72.0),
        "ep08_a": ("08_gallbladder-biliary-testing-5-pearls-segment/body.wav", 10.0, 22.0),
        "ep08_b": ("08_gallbladder-biliary-testing-5-pearls-segment/body.wav", 50.0, 62.0),
        "ep10_a": ("10_top-10-highlights-on-the-new-lipid-guidelines/body.wav", 12.0, 24.0),
        "ep10_b": ("10_top-10-highlights-on-the-new-lipid-guidelines/body.wav", 45.0, 57.0),
    }
    clips = {}
    base = DATASETS_DIR / "core_im_podcast_v1"
    for name, (rel, s0, s1) in ep_dirs.items():
        path = base / rel
        start_frame = int(s0 * sr)
        n_frames = int((s1 - s0) * sr)
        wav, file_sr = sf.read(str(path), start=start_frame, frames=n_frames, dtype="float32")
        assert file_sr == sr
        clips[name] = wav
    return clips


def run_introspection():
    pt = WhisperTurboMechanistic()
    ct = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")

    nonspeech = make_synthetic_nonspeech_probes()
    speech = load_disjoint_speech_clips()

    print("=== 1. PRACTICE NON-SPEECH BASELINE CHECK ===")
    ns_encs = {}
    for k, wav in nonspeech.items():
        segs, _ = ct.transcribe(wav, **DECODE_KWARGS)
        txt = "".join(s.text for s in segs).strip()
        mel = pt.extract_mel(wav)
        enc, info = pt.encode(mel, return_layer_states=True)
        ns_encs[k] = (enc[0].float().cpu(), [s[0].float().cpu() for s in info["layer_states"]])
        print(f"  {k:20s} -> {txt!r}")

    print("\n=== 2. PRACTICE SPEECH & SYNTHETIC WORD-ERASURE CHECK ===")
    sp_encs = {}
    sp_words = {}
    for k, wav in speech.items():
        segs, _ = ct.transcribe(wav, **DECODE_KWARGS)
        segs = list(segs)
        words = [w for s in segs if s.words for w in s.words]
        sp_words[k] = words
        mel = pt.extract_mel(wav)
        enc, info = pt.encode(mel, return_layer_states=True)
        sp_encs[k] = (enc[0].float().cpu(), [s[0].float().cpu() for s in info["layer_states"]], len(wav) / 16000.0)
        print(f"  {k}: {''.join(s.text for s in segs).strip()[:110]!r}")

    # Collect frame embeddings: active speech frames vs non-speech active-duration frames vs padding frames
    speech_frames_by_layer = [[] for _ in range(33)]
    nonspeech_frames_by_layer = [[] for _ in range(33)]

    for k, (enc_final, l_states, dur) in sp_encs.items():
        words = sp_words[k]
        # Mark frames strictly inside high-confidence words
        mask = np.zeros(1500, dtype=bool)
        for w in words:
            f0 = int((w.start + 0.04) * 50)
            f1 = int((w.end - 0.04) * 50)
            if f1 > f0:
                mask[f0:f1] = True
        idx = np.where(mask)[0]
        for l in range(33):
            speech_frames_by_layer[l].append(l_states[l][idx])
        speech_frames_by_layer.append if False else None

    # Also final norm enc_out
    speech_enc_final = []
    for k, (enc_final, _, dur) in sp_encs.items():
        mask = np.zeros(1500, dtype=bool)
        for w in sp_words[k]:
            f0, f1 = int((w.start + 0.04) * 50), int((w.end - 0.04) * 50)
            if f1 > f0:
                mask[f0:f1] = True
        speech_enc_final.append(enc_final[mask])
    speech_enc_final = torch.cat(speech_enc_final, dim=0)

    nonspeech_enc_final = []
    for k, (enc_final, l_states) in ns_encs.items():
        # Take first 400 frames (8s) excluding frame 0/1499 sink check
        nonspeech_enc_final.append(enc_final[2:390])
        for l in range(33):
            nonspeech_frames_by_layer[l].append(l_states[l][2:390])
    nonspeech_enc_final = torch.cat(nonspeech_enc_final, dim=0)

    print(f"\nCollected {len(speech_enc_final)} speech frames and {len(nonspeech_enc_final)} non-speech frames.")

    # Check Encoder Sink Frames! (e.g. norms at t=0, 1, ..., content_end, 1499)
    print("\n=== 3. ENCODER FRAME NORM & ATTENTION SINK ANALYSIS ===")
    for k in ["sil_8s", "white_18db", "speechband_12db", "ep04_a"]:
        ef = ns_encs[k][0] if k in ns_encs else sp_encs[k][0]
        norms = ef.norm(dim=-1)
        topv, topi = norms.topk(6)
        print(f"  {k:18s}: mean_norm={norms.mean():.2f}, min_norm={norms.min():.2f}, top6_frames={list(zip(topi.tolist(), [round(x,1) for x in topv.tolist()]))}")

    # Linear separability (pure mean-difference direction, NO training/SGD!) between speech frames and non-speech frames across layers!
    print("\n=== 4. SPEECH VS NON-SPEECH SUBSPACE ACROSS ENCODER LAYERS (MEAN-DIFF PROBE, NO SGD) ===")
    for l in [0, 2, 4, 8, 12, 16, 20, 24, 28, 31, 32]:
        sp_X = torch.cat(speech_frames_by_layer[l], dim=0)
        ns_X = torch.cat(nonspeech_frames_by_layer[l], dim=0)
        # Subtract mean or normalize
        mu_sp = sp_X.mean(dim=0)
        mu_ns = ns_X.mean(dim=0)
        u = F.normalize(mu_sp - mu_ns, dim=0)
        proj_sp = (sp_X @ u)
        proj_ns = (ns_X @ u)
        # Compute AUROC-like separation (overlap between 5th pct of speech and 95th pct of nonspeech)
        sp_p05, sp_p50 = np.percentile(proj_sp.numpy(), [5, 50])
        ns_p50, ns_p95, ns_p99 = np.percentile(proj_ns.numpy(), [50, 95, 99])
        print(f"  Layer {l:2d}: sp_p05={sp_p05:7.2f}, sp_p50={sp_p50:7.2f} | ns_p50={ns_p50:7.2f}, ns_p95={ns_p95:7.2f}, ns_p99={ns_p99:7.2f} | gap(sp05-ns95)={sp_p05 - ns_p95:7.2f}")

    # Also check on final normalized enc_out:
    u_final = F.normalize(speech_enc_final.mean(0) - nonspeech_enc_final.mean(0), dim=0)
    psp = speech_enc_final @ u_final
    pns = nonspeech_enc_final @ u_final
    sp_p05, sp_p50 = np.percentile(psp.numpy(), [5, 50])
    ns_p50, ns_p95, ns_p99 = np.percentile(pns.numpy(), [50, 95, 99])
    print(f"  enc_out : sp_p05={sp_p05:7.2f}, sp_p50={sp_p50:7.2f} | ns_p50={ns_p50:7.2f}, ns_p95={ns_p95:7.2f}, ns_p99={ns_p99:7.2f} | gap(sp05-ns95)={sp_p05 - ns_p95:7.2f}")

    # 5. Now test MID-SENTENCE SILENT GAP frames on ep04_a!
    print("\n=== 5. MID-SENTENCE GAP FRAMES: DO ENCODER LAYERS BLEED SPEECH INTO THE GAP? ===")
    wav04 = speech["ep04_a"].copy()
    words04 = sp_words["ep04_a"]
    # Pick a word near the middle (around 4-7s)
    mid_words = [w for w in words04 if 3.5 <= w.start <= 8.0]
    for target_w in mid_words[:4]:
        s_samp = max(0, int((target_w.start - 0.12) * 16000))
        e_samp = min(len(wav04), int((target_w.end + 0.12) * 16000))
        wav_masked = wav04.copy()
        wav_masked[s_samp:e_samp] = 0.0
        segs_m, _ = ct.transcribe(wav_masked, **DECODE_KWARGS)
        txt_m = "".join(s.text for s in segs_m).strip()

        mel_m = pt.extract_mel(wav_masked)
        enc_m, info_m = pt.encode(mel_m, return_layer_states=True)
        enc_m_cpu = enc_m[0].float().cpu()
        f_mid = int(0.5 * (target_w.start + target_w.end) * 50)
        f_span = slice(max(0, int(target_w.start * 50)), min(1500, int(target_w.end * 50) + 1))

        # Project gap frames onto u_final vs surrounding speech frames!
        gap_proj_final = (enc_m_cpu[f_span] @ u_final).mean().item()
        # Also check early encoder layer 2 vs layer 16 vs layer 32
        u_l2 = F.normalize(torch.cat(speech_frames_by_layer[2]).mean(0) - torch.cat(nonspeech_frames_by_layer[2]).mean(0), dim=0)
        u_l16 = F.normalize(torch.cat(speech_frames_by_layer[16]).mean(0) - torch.cat(nonspeech_frames_by_layer[16]).mean(0), dim=0)
        gap_proj_l2 = (info_m["layer_states"][2][0].float().cpu()[f_span] @ u_l2).mean().item()
        gap_proj_l16 = (info_m["layer_states"][16][0].float().cpu()[f_span] @ u_l16).mean().item()
        print(f"  Erased {target_w.word!r} [{target_w.start:.2f}-{target_w.end:.2f}s]:")
        print(f"    Gap speech-score: L2={gap_proj_l2:.2f}, L16={gap_proj_l16:.2f}, enc_out={gap_proj_final:.2f}")
        print(f"    Masked transcript: {txt_m!r}")

    # 6. Direct Logit Attribution at pos=3 ([sot, en, transcribe, <|0.00|>]) on Non-Speech vs Speech!
    print("\n=== 6. DECODER DIRECT LOGIT ATTRIBUTION AT POS=3 (AFTER <|0.00|>) ===")
    emb = pt.weights["decoder/embeddings/weight"].float()
    eot_w = emb[pt.eot_id]
    thank_id = pt.tokenizer.token_to_id("ĠThank")
    so_id = pt.tokenizer.token_to_id("Ġso")
    thank_w = emb[thank_id]

    for k in ["sil_8s", "white_18db", "speechband_12db", "machine_am_18db", "ep04_a"]:
        wav = nonspeech[k] if k in nonspeech else speech[k]
        mel = pt.extract_mel(wav)
        enc, _ = pt.encode(mel)
        dec = pt.decode_step_detailed(enc, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id])
        # Check where cross-attention attends at pos=3 across all 4 layers!
        ca = dec["cross_attns"][:, 0, :, 3, :].float()  # [4, 20, 1500]
        # Top attended frame for each layer averaged over heads
        print(f"  [{k}] EOT logit={dec['logits'][0,3,pt.eot_id].item():.2f}, Thank logit={dec['logits'][0,3,thank_id].item():.2f}, so logit={dec['logits'][0,3,so_id].item():.2f}")
        for l in range(4):
            ca_mean = ca[l].mean(dim=0)  # [1500]
            topf_v, topf_i = ca_mean.topk(4)
            # Contribution of SA[l], CA[l], FFN[l] along (eot_w - thank_w)
            sa_c = (dec["sa_contribs"][l, 0, 3].float() @ (eot_w - thank_w)).item()
            ca_c = (dec["cross_head_contribs"][l, 0, :, 3, :].float().sum(0) @ (eot_w - thank_w)).item()
            ff_c = (dec["ffn_contribs"][l, 0, 3].float() @ (eot_w - thank_w)).item()
            print(f"    Dec L{l}: top_frames={list(zip(topf_i.tolist(), [round(x,3) for x in topf_v.tolist()]))} | d(EOT-Thank): SA={sa_c:+.1f}, CA={ca_c:+.1f}, FFN={ff_c:+.1f}")


if __name__ == "__main__":
    run_introspection()
