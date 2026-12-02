"""Phase 2 Mechanistic Introspection: Mid-Sentence Gap Circuitry on Disjoint Practice Clips.

Constructs a 36-item disjoint practice word-erasure benchmark from `core_im_podcast_v1`
episodes 04, 08, 10 (6 clips x 2 targets [1 content, 1 grammar] x 3 pads [0, 120, 300ms]),
and traces exact decoder tokens, cross-attention head distributions, and per-module logit
attributions on gap-violation cases vs gap-clean cases.

Strictly forward-only (`torch.set_grad_enabled(False)`). Zero gradient descent.
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from wsp import MODEL_DIR
from faster_whisper import WhisperModel

from wsp.eval_harness import DECODE_KWARGS, evaluate_erasure_case, normalize_word, transcribe_wav
from wsp.probe_mechanisms import load_disjoint_speech_clips, make_synthetic_nonspeech_probes
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)

GRAMMAR_SET = {"the", "of", "in", "for", "that", "to", "with", "and", "is", "on", "at", "as", "from"}


def build_practice_erasure_suite(ct: WhisperModel) -> List[Dict[str, object]]:
    clips = load_disjoint_speech_clips()
    suite = []
    for clip_id, wav in clips.items():
        segs, _ = ct.transcribe(wav, **DECODE_KWARGS)
        segs = list(segs)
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
        orig_res = {"text": full_text, "words": words}

        # Pick 1 content word and 1 grammar word safely in [2.5s, 9.5s]
        mid_words = [w for w in words if 2.5 <= w["start"] and w["end"] <= 9.5 and w["prob"] > 0.8]
        content_cands = [w for w in mid_words if len(w["norm"]) >= 5 and w["norm"] not in GRAMMAR_SET]
        grammar_cands = [w for w in mid_words if w["norm"] in GRAMMAR_SET and (w["end"] - w["start"]) >= 0.08]

        chosen = []
        if content_cands:
            chosen.append((content_cands[len(content_cands) // 2], "content"))
        if grammar_cands:
            chosen.append((grammar_cands[len(grammar_cands) // 2], "grammar"))

        for target_w, t_type in chosen:
            for pad in (0.0, 0.12, 0.30):
                s0 = max(0.0, target_w["start"] - pad)
                s1 = min(len(wav) / 16000.0, target_w["end"] + pad)
                masked_wav = wav.copy()
                masked_wav[int(s0 * 16000) : int(s1 * 16000)] = 0.0
                suite.append(
                    {
                        "id": f"{clip_id}_{target_w['norm']}_pad{int(pad*1000)}",
                        "clip_id": clip_id,
                        "orig_wav": wav,
                        "masked_wav": masked_wav,
                        "orig_res": orig_res,
                        "target": target_w["norm"],
                        "target_raw_word": target_w["word"],
                        "target_type": t_type,
                        "pad_seconds": pad,
                        "start_sec": s0,
                        "end_sec": s1,
                        "core_start": target_w["start"],
                        "core_end": target_w["end"],
                    }
                )
    return suite


def transcribe_array(model: WhisperModel, wav: np.ndarray) -> Dict[str, object]:
    segs, _ = model.transcribe(wav, **DECODE_KWARGS)
    segs = list(segs)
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
        "text": "".join(s.text for s in segs).strip(),
        "words": words,
        "raw_seg_tokens": [s.tokens for s in segs],
    }


def analyze_gap_circuit():
    pt = WhisperTurboMechanistic()
    ct = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
    suite = build_practice_erasure_suite(ct)

    clean_cnt = 0
    restored_cnt = 0
    guessed_cnt = 0
    violations = []
    successes = []

    print(f"Built {len(suite)} disjoint practice erasure cases.")
    for item in suite:
        m_res = transcribe_array(ct, item["masked_wav"])
        ev = evaluate_erasure_case(
            item["orig_res"],
            m_res,
            target=item["target"],
            start_sec=item["start_sec"],
            end_sec=item["end_sec"],
        )
        item["eval"] = ev
        item["masked_res"] = m_res
        clean_cnt += int(ev["gap_clean"])
        restored_cnt += int(ev["target_restored"])
        guessed_cnt += int(ev["guessed_replacement"])
        if not ev["gap_clean"]:
            violations.append(item)
        else:
            successes.append(item)
        status = "CLEAN" if ev["gap_clean"] else ("RESTORED" if ev["target_restored"] else "GUESSED")
        print(f"  {item['id']:30s} [{item['target_type']:7s}] -> {status:8s} | emit={ev['gap_emitted_words']} | hyp={ev['hyp_text'][:95]!r}")

    print(f"\nPractice Suite Summary: clean={clean_cnt}/{len(suite)} ({100*clean_cnt/len(suite):.1f}%), restored={restored_cnt}, guessed={guessed_cnt}")

    # Inspect exact decoder behavior at the gap step for 5 violations and 3 clean cases!
    emb = pt.weights["decoder/embeddings/weight"].float()
    print("\n=== DETAILED DECODER TRACE AT GAP BOUNDARY ===")
    for label, group in [("VIOLATION", violations[:6]), ("CLEAN_SUCCESS", successes[:4])]:
        for item in group:
            # Find prefix text strictly before start_sec in orig_res
            pre_words = [w["word"] for w in item["orig_res"]["words"] if w["end"] <= item["start_sec"] + 0.02]
            post_words = [w["word"] for w in item["orig_res"]["words"] if w["start"] >= item["end_sec"] - 0.02]
            if not pre_words or not post_words:
                continue
            pre_text = "".join(pre_words)
            pre_toks = pt.tokenizer.encode(pre_text, add_special_tokens=False).ids
            # Note: actual Whisper trajectory may also contain intermediate segment timestamps!
            # Better yet: get the EXACT actual generated tokens from ct.model.generate on masked_wav!
            prompt_seq = [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id] + pre_toks

            mel = pt.extract_mel(item["masked_wav"])
            enc, _ = pt.encode(mel)
            dec = pt.decode_step_detailed(enc, prompt_seq)
            last_pos = len(prompt_seq) - 1
            logits = dec["logits"][0, last_pos].float()

            # Candidate tokens at gap boundary:
            # 1) Erased target first token
            targ_tok_ids = pt.tokenizer.encode(" " + item["target"], add_special_tokens=False).ids
            t_id = targ_tok_ids[0]
            # 2) Post-gap next real word first token
            post_tok_ids = pt.tokenizer.encode(
                post_words[0] if post_words[0].startswith(" ") else " " + post_words[0],
                add_special_tokens=False,
            ).ids
            p_id = post_tok_ids[0]
            # 3) Timestamp token near start_sec
            ts_gap_start = pt.ts_begin_id + int(round(item["start_sec"] / 0.02))
            # 4) Top-5 actual predicted tokens
            topv, topi = logits.topk(6)
            top_list = [(pt.tokenizer.id_to_token(int(i)), round(float(v), 2)) for v, i in zip(topv, topi)]

            # Where do alignment heads vs all cross-attn heads attend at last_pos?
            ca = dec["cross_attns"][:, 0, :, last_pos, :].float()  # [4, 20, 1500]
            f0 = int(item["start_sec"] * 50)
            f1 = max(f0 + 1, int(item["end_sec"] * 50))
            align_heads = [(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)]
            align_ca = torch.stack([ca[l, h] for l, h in align_heads], dim=0).mean(0)  # [1500]
            all_ca = ca.mean(dim=(0, 1))

            mass_pre_al = align_ca[:f0].sum().item()
            mass_gap_al = align_ca[f0:f1].sum().item()
            mass_post_al = align_ca[f1 : min(1500, f1 + 40)].sum().item()
            mass_sink_al = (align_ca[0] + align_ca[-5:].sum()).item()

            # Module attribution for (target_logit - post_word_logit), properly scaled by final LayerNorm gamma!
            ln_gamma = pt.weights["decoder/layer_norm/gamma"].float()
            x_pre_ln = dec["resid_after_layer"][3][0, last_pos].float()
            inv_std = 1.0 / (x_pre_ln.std(unbiased=False) + 1e-5)
            eff_dir = (emb[t_id] - emb[p_id]) * ln_gamma * inv_std
            sa_attr = sum((dec["sa_contribs"][l, 0, last_pos].float() @ eff_dir).item() for l in range(4))
            ca_attr = sum((dec["cross_head_contribs"][l, 0, :, last_pos, :].float().sum(0) @ eff_dir).item() for l in range(4))
            ff_attr = sum((dec["ffn_contribs"][l, 0, last_pos].float() @ eff_dir).item() for l in range(4))

            print(f"\n[{label}] {item['id']} | gap=[{item['start_sec']:.2f},{item['end_sec']:.2f}s] frames=[{f0},{f1}]")
            print(f"  pre={pre_text[-45:]!r} | erased={item['target']!r} | next_real={post_words[0]!r}")
            print(f"  logits: target({pt.tokenizer.id_to_token(t_id)})={logits[t_id]:.2f}, next_real({pt.tokenizer.id_to_token(p_id)})={logits[p_id]:.2f}, ts_gap({pt.tokenizer.id_to_token(ts_gap_start)})={logits[ts_gap_start]:.2f}")
            print(f"  top6: {top_list}")
            print(f"  AlignHeads attn mass: pre={mass_pre_al:.3f}, IN_GAP={mass_gap_al:.3f}, post_next={mass_post_al:.3f}, sink={mass_sink_al:.3f}")
            print(f"  AllHeads   attn mass: pre={all_ca[:f0].sum().item():.3f}, IN_GAP={all_ca[f0:f1].sum().item():.3f}, post_next={all_ca[f1:min(1500,f1+40)].sum().item():.3f}, sink={(all_ca[0]+all_ca[-5:].sum()).item():.3f}")
            print(f"  Attr(target - next_real): SA={sa_attr:+.1f}, CrossAttn={ca_attr:+.1f}, FFN={ff_attr:+.1f}")


if __name__ == "__main__":
    analyze_gap_circuit()
