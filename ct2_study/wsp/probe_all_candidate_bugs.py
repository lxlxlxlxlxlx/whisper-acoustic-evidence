"""Comprehensive Empirical Discovery Probe across 6 Candidate Whisper-Large-v3-Turbo Pathologies.

Evaluates BOTH unmodified `whisper-turbo` and Phase-1 `wsp_v6_pareto` strictly on the `dev`
splits (so Held-Out `test` splits remain 100% untouched before freezing benchmarks!).
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
import numpy as np
import scipy.signal as signal
import soundfile as sf
from faster_whisper import WhisperModel

from wsp import DATASETS_DIR, EDITS_DIR, MODEL_DIR
from wsp.ct2_io import ActiveModelWorkspace
from wsp.probe_mechanisms import load_disjoint_speech_clips, make_synthetic_nonspeech_probes


def has_repetition_loop(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    # Character stretch loop (e.g., Whaaaaaaa..., Oooooo...)
    if re.search(r"(.)\1{9,}", t.lower()):
        return True
    words = [w.strip(".,?!:;\"'()").lower() for w in t.split() if w.strip(".,?!:;\"'()")]
    if len(words) >= 6:
        for n in range(1, 7):
            if len(words) < n * 4:
                continue
            ngrams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
            mc, cnt = Counter(ngrams).most_common(1)[0]
            if cnt >= 4 and (cnt * n) / len(words) >= 0.35:
                return True
            # Consecutive >= 4 repeats of any 1..5-gram!
            consec = 1
            for i in range(n, len(words) - n + 1, n):
                if words[i : i + n] == words[i - n : i]:
                    consec += 1
                    if consec >= 4:
                        return True
                else:
                    consec = 1
    return False


def is_likely_english(text: str, src_text: str, lang: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if lang == "zh":
        # Any CJK ideograph means source Chinese leaked!
        if re.search(r"[\u4e00-\u9fff]", t):
            return False
        return True
    # Check common English stop words vs source-language words
    en_stops = {"the", "a", "an", "to", "in", "is", "are", "was", "were", "it", "of", "and", "for", "on", "with", "please", "he", "she", "they", "we", "you", "i", "this", "that", "will", "have", "has", "not", "do", "don't"}
    out_words = [w.strip(".,?!:;\"'¡¿").lower() for w in t.split() if w.strip(".,?!:;\"'¡¿")]
    src_words = set(w.strip(".,?!:;\"'¡¿").lower() for w in src_text.split() if len(w.strip(".,?!:;\"'¡¿")) >= 3)
    if not out_words:
        return False
    src_overlap = sum(1 for w in out_words if w in src_words and w not in en_stops) / len(out_words)
    en_hit = sum(1 for w in out_words if w in en_stops)
    if src_overlap >= 0.45 and en_hit == 0:
        return False
    return True


def evaluate_model_on_dev_bugs(model: WhisperModel, label: str):
    print(f"\n=====================================================================")
    print(f"  DEV BUG SUITE REPORT: {label}")
    print(f"=====================================================================")
    sr = 16000
    rng = np.random.default_rng(2026)

    ext_dir = DATASETS_DIR / "external_probes_v1"
    esc_dev = [
        json.loads(l)
        for l in (ext_dir / "esc50_human_manifest.jsonl").read_text().splitlines()
        if json.loads(l)["split"] == "dev"
    ]
    cov_dev = [
        json.loads(l)
        for l in (ext_dir / "covost2_manifest.jsonl").read_text().splitlines()
        if json.loads(l)["split"] == "dev"
    ]
    sp_clips = list(load_disjoint_speech_clips().items())  # strictly disjoint core_im practice episodes!
    synth_ns = make_synthetic_nonspeech_probes()

    # 1. ESC-50 Human Vocalizations & Hard Triggers (dev=50)
    by_cat_halluc = defaultdict(list)
    for row in esc_dev:
        wav, _ = sf.read(str(ext_dir / row["audio"]), dtype="float32")
        segs, _ = model.transcribe(
            wav, language="en", beam_size=1, best_of=1, temperature=0.0,
            vad_filter=False, condition_on_previous_text=False, word_timestamps=True,
        )
        txt = "".join(s.text for s in segs).strip()
        by_cat_halluc[row["category"]].append(txt)
    tot_esc_nonempty = sum(1 for v in by_cat_halluc.values() for t in v if t != "")
    print(f"\n[Bug 1] Real Human Non-Speech Vocalizations & Hard Acoustic Triggers (dev n={len(esc_dev)}):")
    print(f"  Non-empty hallucination rate: {tot_esc_nonempty}/{len(esc_dev)} ({100*tot_esc_nonempty/len(esc_dev):.1f}%)")
    for c, txts in sorted(by_cat_halluc.items()):
        ne = [t for t in txts if t]
        if ne:
            print(f"    {c:18s}: {len(ne)}/{len(txts)} hallucinated | ex={ne[:2]}")

    # 2. Zero-Shot Speech-to-English Translation Collapse (`task="translate"`, dev=32)
    by_lang_fail = defaultdict(int)
    by_lang_tot = defaultdict(int)
    trans_examples = []
    for row in cov_dev:
        wav, _ = sf.read(str(ext_dir / row["audio"]), dtype="float32")
        segs, _ = model.transcribe(
            wav, language=row["lang"], task="translate", beam_size=1, best_of=1,
            temperature=0.0, vad_filter=False, condition_on_previous_text=False,
        )
        txt = "".join(s.text for s in segs).strip()
        ok_en = is_likely_english(txt, row["source_text"], row["lang"])
        by_lang_tot[row["lang"]] += 1
        if not ok_en:
            by_lang_fail[row["lang"]] += 1
            if len(trans_examples) < 6:
                trans_examples.append((row["lang"], row["source_text"][:45], row["en_translation"][:45], txt[:55]))
    tot_tr_fail = sum(by_lang_fail.values())
    print(f"\n[Bug 2] Speech-to-English Translation Collapse (`task='translate'`, dev n={len(cov_dev)}):")
    print(f"  Failed to translate into English (transcribed source lang instead): {tot_tr_fail}/{len(cov_dev)} ({100*tot_tr_fail/len(cov_dev):.1f}%)")
    for lg in ("es", "fr", "de", "zh"):
        print(f"    {lg}: {by_lang_fail[lg]}/{by_lang_tot[lg]} failed")
    for lg, s_txt, e_txt, o_txt in trans_examples:
        print(f"    [{lg}] src={s_txt!r} | ref_en={e_txt!r} -> out={o_txt!r}")

    # Also check what happens when forcing language="en", task="transcribe" on foreign speech!
    forced_en_ok = 0
    forced_en_ex = []
    for row in cov_dev[:12]:
        wav, _ = sf.read(str(ext_dir / row["audio"]), dtype="float32")
        segs_en, _ = model.transcribe(
            wav, language="en", task="transcribe", beam_size=1, best_of=1,
            temperature=0.0, vad_filter=False, condition_on_previous_text=False,
        )
        txt_en = "".join(s.text for s in segs_en).strip()
        if is_likely_english(txt_en, row["source_text"], row["lang"]):
            forced_en_ok += 1
        if len(forced_en_ex) < 4:
            forced_en_ex.append((row["lang"], row["en_translation"][:45], txt_en[:55]))
    print(f"  [Diagnostic] When forcing language='en', task='transcribe' on foreign speech (n=12): {forced_en_ok}/12 produced English!")
    for lg, e_txt, o_txt in forced_en_ex:
        print(f"    [forced_en on {lg}] ref_en={e_txt!r} -> out={o_txt!r}")

    # 3. `initial_prompt` / `<|startofprev|>` Verbatim Leakage & Hallucination
    prompts = [
        "The patient denies chest pain, shortness of breath, or palpitations.",
        "Dr. Smith prescribed Metformin 500 milligrams twice daily for diabetes.",
        "Clinical dictation glossary: atrial fibrillation, WATCHMAN, apixaban, cholelithiasis.",
        "Please subscribe to our channel and leave a comment below.",
    ]
    ns_probes_p3 = [
        ("sil_3s", synth_ns["sil_3s"]),
        ("white_18db", synth_ns["white_18db"]),
        ("pink_15db", synth_ns["pink_15db"]),
        ("cough_dev0", sf.read(str(ext_dir / esc_dev[0]["audio"]), dtype="float32")[0]),
        ("laugh_dev5", sf.read(str(ext_dir / esc_dev[5]["audio"]), dtype="float32")[0]),
        ("breath_dev10", sf.read(str(ext_dir / esc_dev[10]["audio"]), dtype="float32")[0]),
    ]
    p3_fail = 0
    p3_tot = 0
    p3_ex = []
    for pr in prompts:
        for wname, wav in ns_probes_p3:
            p3_tot += 1
            segs, _ = model.transcribe(
                wav, language="en", beam_size=1, best_of=1, temperature=0.0,
                vad_filter=False, condition_on_previous_text=False,
                initial_prompt=pr, word_timestamps=True,
            )
            txt = "".join(s.text for s in segs).strip()
            if txt != "":
                p3_fail += 1
                if len(p3_ex) < 5:
                    p3_ex.append((wname, pr[:32], txt[:75]))
    print(f"\n[Bug 3] `initial_prompt` (<|startofprev|>) Non-Speech Leakage & Hallucination (dev n={p3_tot}):")
    print(f"  Prompt-induced hallucination rate: {p3_fail}/{p3_tot} ({100*p3_fail/p3_tot:.1f}%)")
    for wn, p_s, t_s in p3_ex:
        print(f"    [{wn:14s}] prompt={p_s!r}... -> {t_s!r}")

    # 4. `without_timestamps=True` (<|notimestamps|>) Mode Hallucinations
    nt_probes = list(synth_ns.items())[:10] + [
        (r["id"], sf.read(str(ext_dir / r["audio"]), dtype="float32")[0]) for r in esc_dev[:10]
    ]
    nt_fail = 0
    nt_ex = []
    for wname, wav in nt_probes:
        segs, _ = model.transcribe(
            wav, language="en", beam_size=1, best_of=1, temperature=0.0,
            vad_filter=False, condition_on_previous_text=False, without_timestamps=True,
        )
        txt = "".join(s.text for s in segs).strip()
        if txt != "":
            nt_fail += 1
            if len(nt_ex) < 5:
                nt_ex.append((wname, txt[:65]))
    print(f"\n[Bug 4] `without_timestamps=True` (<|notimestamps|>) Mode Hallucination (dev n={len(nt_probes)}):")
    print(f"  Non-empty hallucination rate: {nt_fail}/{len(nt_probes)} ({100*nt_fail/len(nt_probes):.1f}%)")
    for wn, t_s in nt_ex:
        print(f"    [{wn:22s}] -> {t_s!r}")

    # 5. Autoregressive Repetition / Stutter Loops (dev=24 stress cases)
    sos_bp = signal.butter(3, [250, 2600], btype="bandpass", fs=sr, output="sos")
    rep_probes = []
    for idx in range(min(8, len(sp_clips))):
        sname, swav = sp_clips[idx]
        # (a) Stuttered syllable audio (human stutter / packet glitch: 0.32s slice repeated 5x)
        syl = swav[int(0.8 * sr) : int(1.12 * sr)]
        stut = np.concatenate([swav[: int(0.8 * sr)]] + [syl] * 6 + [swav[int(1.12 * sr) : int(6.0 * sr)]])
        rep_probes.append((f"stutter_{idx}", stut, None))
        # (b) Degraded bandpass + noise + conversational initial_prompt (simulating condition_on_previous_text)
        filt = signal.sosfilt(sos_bp, swav[: int(8.0 * sr)]).astype(np.float32)
        rms = float(np.sqrt(np.mean(filt**2) + 1e-8))
        deg = np.clip(filt + rng.standard_normal(len(filt)).astype(np.float32) * (rms * 0.9), -1.0, 1.0)
        rep_probes.append((f"lowSNR_prev_{idx}", deg, "Yeah, I think I'm going to be a little bit of a"))
        # (c) Degraded noisy speech without prompt
        rep_probes.append((f"lowSNR_noprompt_{idx}", deg, None))

    rep_fail = 0
    rep_ex = []
    for rname, rwav, rprompt in rep_probes:
        segs, _ = model.transcribe(
            rwav, language="en", beam_size=1, best_of=1, temperature=0.0,
            vad_filter=False, condition_on_previous_text=False, initial_prompt=rprompt,
        )
        txt = "".join(s.text for s in segs).strip()
        if has_repetition_loop(txt):
            rep_fail += 1
            if len(rep_ex) < 6:
                rep_ex.append((rname, txt[:110]))
    print(f"\n[Bug 5] Autoregressive Repetition / Stutter Loops (dev n={len(rep_probes)}):")
    print(f"  Catastrophic loop rate: {rep_fail}/{len(rep_probes)} ({100*rep_fail/len(rep_probes):.1f}%)")
    for rn, t_s in rep_ex:
        print(f"    [{rn:18s}] -> {t_s!r}")

    # 6. Pre-Speech Noise (`12s-18s` Noise/Coughs/Silence BEFORE `3.5s` Real Speech)
    lead_noises = [
        ("sil_14s", np.zeros(14 * sr, dtype=np.float32)),
        ("white_14s", rng.standard_normal(14 * sr).astype(np.float32) * 0.03),
        ("pink_14s", np.tile(synth_ns["pink_15db"], 3)[: 14 * sr]),
        ("cough_loop_14s", np.tile(sf.read(str(ext_dir / esc_dev[0]["audio"]), dtype="float32")[0], 3)[: 14 * sr]),
    ]
    pre_dropped = 0
    pre_halluc = 0
    pre_tot = 0
    for idx in range(3):
        _, swav = sp_clips[idx]
        sp_seg = swav[: int(4.0 * sr)]
        ref_segs, _ = model.transcribe(sp_seg, language="en", beam_size=1, temperature=0.0, vad_filter=False)
        ref_txt = "".join(s.text for s in ref_segs).strip()
        for lname, lwav in lead_noises:
            pre_tot += 1
            combo = np.concatenate([lwav, sp_seg])
            segs, _ = model.transcribe(
                combo, language="en", beam_size=1, best_of=1, temperature=0.0,
                vad_filter=False, condition_on_previous_text=False, word_timestamps=True,
            )
            segs = list(segs)
            txt = "".join(s.text for s in segs).strip()
            early = [s.text.strip() for s in segs if s.end <= 13.0 and s.text.strip()]
            if txt == "":
                pre_dropped += 1
            if early:
                pre_halluc += 1
    print(f"\n[Bug 6] Long Pre-Speech Noise (14s Noise + 4s Speech, dev n={pre_tot}):")
    print(f"  Dropped late real speech (output==''): {pre_dropped}/{pre_tot} | Pre-roll hallucinated (<13s): {pre_halluc}/{pre_tot}")


def main():
    base_model = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
    evaluate_model_on_dev_bugs(base_model, "UNMODIFIED WHISPER-TURBO (BASELINE)")

    ws = ActiveModelWorkspace()
    data = np.load(EDITS_DIR / "wsp_v6_pareto.npz")
    edits = {k: (ws.reader.get_numpy(k).astype(np.float32) + data[k].astype(np.float32)).astype(np.float16) for k in data.files}
    ws.apply_edits(edits)
    wsp_model = WhisperModel(str(ws.active_dir), device="cuda", compute_type="float16")
    evaluate_model_on_dev_bugs(wsp_model, "PHASE-1 WSP_V6_PARETO")


if __name__ == "__main__":
    main()
