# When Whisper transcribes silence

- **Problem:** Whisper writes fluent text for silence, noise and words that were never spoken.
- **Method:** Edit selected model weights, or check each proposed word against acoustic evidence read from the frozen encoder.
- **Main result:** In a frozen 270-input test, local acoustic decoding cut invented words at erased positions from 17/32 to 9/32 and left all 199 ordinary-speech token sequences unchanged. It took about 2.2 times the decoder time.
- **Try it:** [Listen to before-and-after audio](https://lxlxlxlxlxlx.github.io/whisper-acoustic-evidence/) or go to the [quick start](#quick-start).

On 30 seconds of digital silence, Whisper large-v3-turbo produced “Thank you.” When a single word was erased from an otherwise intact sentence, it sometimes supplied a plausible replacement. The first error calls for ending a window. The second calls for leaving a gap and continuing with the words that follow.

## Listen to the same audio before and after editing

[Open the audio player](https://lxlxlxlxlxlx.github.io/whisper-acoustic-evidence/) to hear the inputs alongside their actual outputs. Each row compares the original model with the unified CTranslate2 weight edit on the same WAV and decoding settings. An empty string means the model produced no text.

| Audio input | Task | Original Whisper Turbo | Unified weight edit |
|---|---|---|---|
| [Spanish speech · “El cielo es azul.”](docs/audio/spanish-sky.wav) | Translate to English | “EL CIELO ES AZUL” | **“The sky is blue.”** |
| [Digital silence · 10 seconds](docs/audio/silence.wav) | Transcribe | “Thank you.” | **Empty string** |
| [Eight seconds of silence, then speech](docs/audio/late-speech.wav) | Transcribe | “Please close the blue door.” | “Please close the blue door.” |
| [French speech · “Merci beaucoup.”](docs/audio/french-thanks.wav) | Translate to English | “Merci beaucoup.” | **Empty string — speech lost** |

The clips are synthetic examples chosen to make the behavior audible. The player includes a fifth input, a low electrical hum. The separate 270-input test set below gives a broader picture. [Exact outputs and WAV hashes](evidence/audio-examples.json) · [Replay these examples](ct2_study/README.md#reconstruct-a-model-and-replay-the-examples)

## Three approaches

| Experiment | Paired result | Remaining failure |
|---|---|---|
| V2 weight edit, whole-window noise | Empty transcripts increased from 0/104 to 104/104 on development inputs and from 0/18 to 16/18 on fresh synthetic noises. | Two fresh chirplets still produced text. The edit left the earlier word-erasure outcomes unchanged. |
| Local acoustic decoding, internal word erasures | Filled words fell from 17/32 to 9/32. All 199 ordinary-speech token sequences matched the control, and 40/40 non-speech inputs ended with empty text. | Nine erased words still received text. Decoder-only time was 235 s versus 107 s for the matched control. |
| CTranslate2 feed-forward and attention edits, seven behaviors | On the five-task test set, the unified edit silenced 70/70 vocal and environmental negatives (original 1/70). Translation chrF2 rose from 19.58 to 35.22 in the archive (35.77 on replay). | Two of eight late-onset speech controls became empty. Medical dictation WER increased from 16.24% to 19.19% on a separate 24-recording regression set. |

The experiments used different decoders and test sets. In the erasure study the 32 target words came from eight source clusters, with automatically estimated boundaries. The paired 95% interval for the change in fill rate was −43.8 to −8.8 percentage points. [Acoustic-evidence report](docs/research-report.md) · [Seven-behavior CT2 study](ct2_study/README.md) · [Evaluation protocol](docs/evaluation.md)

## Quick start

For the audio demo, follow the [CTranslate2 reconstruction and replay commands](ct2_study/README.md#reconstruct-a-model-and-replay-the-examples). For the V2 patch and the local acoustic decoder, use Python 3.12 in a fresh environment. The probability tests run on CPU with synthetic inputs and require only PyTorch.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1
python -m unittest discover -s tests -v
```

Audio inference uses the FFmpeg executable on your PATH to produce mono 16 kHz samples. For model inference or reconstruction, install the recorded packages and obtain a local copy of the original checkpoint. For the GPU decoding experiment, use a CUDA-enabled PyTorch installation. The published runs used CUDA 12.8 and an RTX 3090. [Original Whisper Turbo snapshot](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) · [Recorded environment](evidence/environment.json)

```bash
python -m pip install -r requirements.txt
SOURCE=/path/to/original/whisper-large-v3-turbo
```

**Reconstruct the V2 edit.** The first command checks the source, applies the bit differences in memory and verifies the edited matrix. The second also writes a Hugging Face checkpoint to a new directory and checks its full weight-file hash.

```bash
python verify_patch.py --source "$SOURCE"
python verify_patch.py --source "$SOURCE" --output checkpoints/whisper-turbo-v2
```

**Compare local acoustic decoding with its control.** Both decoders use the original checkpoint and the same audio. The command prints a JSON object with the transcript, per-window tokens and termination flags. The default is CUDA. Use `--device cpu` for a CPU run in FP32. The historical local-decoder results used CUDA FP16 for Whisper.

```bash
python transcribe.py your-audio.wav --source "$SOURCE" --compare
```

## Where to look

| Question | Files |
|---|---|
| Why did the early edits silence real speech? Why did a 60 ms timestamp shift matter? | [Timestamp experiment](docs/weight-edit.md) · [Research report](docs/research-report.md) |
| How does the decoder estimate acoustic support for one proposed word? | [Method and worked example](docs/local-decoding.md) · [Span posterior](acoustic_evidence/ctc_local_support.py) · [Decoding implementation](acoustic_evidence/decoding.py) |
| Which results can I inspect without a GPU? | [V2 confirmation counts](evidence/weight-edit-confirmation.json) · [Local decoding totals and controls](evidence/local-decoding-confirmation.json) · [Exhaustive-path tests](tests/test_local_support.py) |
| Which weights and inputs do I need? | [Reproduction notes](docs/reproduction.md) · [Weight-edit manifest](patch/manifest.json) |

The release contains the weight deltas, encoder readouts, evaluation code, aggregate results and synthetic demo audio. Supply the original Whisper checkpoint to run inference on your own recordings.
