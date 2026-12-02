# Weight edits across seven Whisper behaviors

This study uses two stages of weight-space programming on the FP16 CTranslate2 conversion of Whisper large-v3-turbo. It addresses silence and internal word erasures first, then adds five other decoding behaviors. The archive contains the phase-one candidate, five standalone edits, and the combined candidate. Every patch applies independently to the same original CTranslate2 checkpoint.

## Reconstruct a model and replay the examples

From the repository root, use Python 3.12. The patch application needs NumPy and enough disk space for one new 1.62 GB model. Audio comparison uses faster-whisper on a CUDA GPU. The recorded comparison ran with CTranslate2 4.9.0 and faster-whisper 1.2.1.

```bash
python -m pip install numpy==2.5.5 faster-whisper==1.2.1 ctranslate2==4.9.0
CT2_SOURCE=/path/to/original/ct2-whisper-turbo
python ct2_study/apply_patch.py --source "$CT2_SOURCE" --output checkpoints/ct2-unified
python examples/compare.py --source "$CT2_SOURCE" --edited checkpoints/ct2-unified
```

The source directory must contain the five files listed in the manifest. The program verifies their hashes, applies the FP16 deltas to a temporary copy, and checks the final model hash before moving it to the requested new directory. Use `--patch wsp_v6_pareto` for phase one or select a standalone edit with `--help`. The unified reconstruction changes 3,659,939 stored numerical values in 11 tensors. [Manifest and checksums](manifest.json) · [Expected demo outputs](../evidence/audio-examples.json)

**Starting with Hugging Face weights.** The original CT2 conversion used revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` with CTranslate2 4.8.5, Transformers 5.22.1 and PyTorch 2.9.1+cu128. In that conversion environment, supply the local Hugging Face snapshot as `HF_SOURCE` and choose a new directory for `CT2_SOURCE`. Use the versions above for replay after conversion. [Original snapshot](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9)

```bash
ct2-transformers-converter --model "$HF_SOURCE" --output_dir "$CT2_SOURCE" \
  --copy_files tokenizer.json preprocessor_config.json --quantization float16
```

## What the edits change

**Phase one.** The `wsp_v6_pareto` candidate repurposes eight feed-forward units in the last decoder layer to favor termination on non-speech. It uses 16 feed-forward units in the last encoder layer to intervene on silent-gap representations. This candidate changes 61,461 numerical values. The original V2 timestamp-protected edit elsewhere in the repository acts on a different matrix. [Phase-one construction](wsp/build_wsp_v6_pareto.py) · [V2 study](../docs/weight-edit.md)

**Phase two.** One edit uses decoder layer 2 cross-attention head 18 to supply information about speech elsewhere in the window. Another fits an end-token direction that also acts under no-timestamp decoding. For prompt leakage and loops, the study modifies selected self-attention output directions in the last decoder layer. For translation, it modifies self-attention value projections conditioned on the source-language and task tokens. The unified candidate constructs these changes jointly. Comparing its behavior with the standalone patches tests how they interact. [Unified construction](wsp/build_unified_wsp_all.py) · [Translation edit](wsp/build_single_p5_translate.py) · [Standalone and combined results](../evidence/ct2-benchmark.json)

## Results and tradeoffs

The five-task suite contains 178 development and 270 test inputs. Test denominators below depend on the endpoint. For example, the human-vocalization task has 70 non-speech inputs and eight controls with real speech after a long lead-in. Some tasks reuse underlying sources or apply different decoding conditions to related audio.

| Endpoint | Original Turbo | Phase one | Unified |
|---|---:|---:|---:|
| Strictly empty, 70 human vocalizations and environmental sounds | 1/70 | 60/70 | 70/70 |
| Nonempty, 8 late-onset speech controls | 8/8 | 8/8 | 6/8 |
| Strictly empty without timestamps | 0/36 | 0/36 | 36/36 |
| Strictly empty on prompted non-speech | 0/36 | 25/36 | 36/36 |
| Loop-free by the repetition scorer | 29/36 | 30/36 | 33/36 |
| Translation outputs passing the English-language heuristic | 10/48 | 10/48 | 40/48 |
| Mean translation chrF2, project scorer | 19.58 | 19.98 | 35.22 |
| Clean gaps in the earlier word-erasure suite | 13/36 | 29/36 | 30/36 |
| Medical dialogue WER, all 330 recordings | 16.55% | 18.81% | 17.11% |
| Medical dictation WER, all 24 recordings | 16.24% | 16.60% | 19.19% |

The translation heuristic checks overlap with source words and, for Mandarin, the presence of Chinese characters. A passing output can still mistranslate the sentence. The project also scored character n-gram overlap against reference translations. For the 36 internal gaps, 28 unified outputs met **both** the clean-gap and context-preservation criteria. The five standalone edits used reduced medical regression sets of 60 dialogue and eight dictation recordings. [Evaluator](wsp/eval_turbo_bugs.py) · [Aggregate outcomes](../evidence/ct2-benchmark.json)

### Independent replay of the five-task suite

For this release, both checkpoints decoded all 270 test inputs again. Text matched the archived runs on 268/270 original and 266/270 unified outputs. The differences were confined to multilingual translation or transcription controls. The English-language heuristic again counted 10/48 versus 40/48, and the four other task summaries matched. Unified translation chrF2 was 35.77 on replay versus 35.22 in the archive. The unified multilingual transcription control passed on 14/16 replayed inputs versus 15/16 archived. The table above preserves the archived scores. [Release replay totals](../evidence/ct2-replay.json)

## Reproducing the benchmark pipeline

The included research modules cover construction, calibration, decoding and scoring. The original evaluation also used Core IM and medical speech collections, stored split manifests and generated erasures. The public distribution includes aggregate scores. Full-cohort reruns require the corresponding local corpora and manifests. All five audio demos run independently of those corpora.

Run the modules from `ct2_study/` in the research environment. Use `WSP_MODEL_DIR` for the original CT2 source, `WSP_DATASETS_DIR` for the corpus root and `WSP_WORK_DIR` for scratch model copies. Set `WSP_EDITS_DIR` to a separate directory for newly learned deltas. The suite writes per-item results under `WSP_LOGS_DIR`; use a fresh directory for each run to avoid reusing cached results. Dependencies used by the research modules are listed in [requirements-research.txt](requirements-research.txt).

```bash
cd ct2_study
export WSP_MODEL_DIR="$CT2_SOURCE"
export WSP_DATASETS_DIR=/path/to/benchmark-datasets
python -m wsp.build_turbo_bugs_benchmark
python -m wsp.run_full_heldout_suite
```

The first command assembles the five-task benchmark from the expected source layout; it writes into the specified datasets directory. The second evaluates the released deltas. Each archive is a compressed numeric NumPy delta. Source recordings and full model copies stay outside the release.
