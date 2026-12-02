# Leaving a gap and continuing

Whisper's encoder supplies one valid representation approximately every 20 ms. The decoder attends to the entire window. Two small heads read the same encoder output. A 1,280 → 512 → GELU → 29 character head estimates connectionist temporal classification (CTC) probabilities. A linear voice activity detection (VAD) head estimates the probability of speech. The inference path consumes the complete waveform in contiguous 30-second windows.

## A candidate word

For current text prefix `y` and proposed extension `z`, the scorer sums the probabilities of CTC paths whose collapsed sequence begins with `z`. Repeated characters need an intervening blank. Blank frames let time pass without adding a character.

For each valid frame, compute the probability that the frame lies between the arrival of the previous prefix's last character and the new prefix's last character. Both arrival distributions are conditioned on the **same proposed prefix**. Extending a word can change the likely alignment of its earlier characters. Using two different conditioning events could yield negative span probabilities.

The expected speech support `s` is the VAD probability averaged over that span, weighted by frame occupancy. In a synthetic eight-frame example, A arrives at frame 1 and B at frame 6. If only those two frames contain speech, the inferred span contains six frames and its mean speech support is 2/6. The exhaustive-path tests also cover embedded spaces, repeated letters and numerical stability over 1,500 frames. [Implementation](../acoustic_evidence/ctc_local_support.py) · [Tests](../tests/test_local_support.py)

## Decoding rule

On valid frames, nonblank CTC probabilities are multiplied by `0.02 + 0.98 × VAD` and the distribution is renormalized. For a lexical proposal, let Δ be the change in CTC prefix log probability and m the number of added normalized characters (minimum one). The hard-gated candidate uses

```text
adjusted score = Whisper score + 0.1 × I(s < 0.8) × min(0, Δ + 2m)
```

The decoder considers the top 16 allowed lexical tokens and the end-of-transcript token (EOT). EOT uses the difference between complete-sequence and prefix evidence. A window can immediately end when every frame's most likely CTC symbol is blank and the peak moving-average VAD probability is below 0.5. The next audio window still runs. [Decoding implementation](../acoustic_evidence/decoding.py)

## What the controls showed

On fresh inputs, the whole-window gate plus EOT evidence silenced 40/40 non-speech inputs but left filling at 17/32. Adding aligned local scoring reduced filling to 9/32. Shifting just the local VAD by one second raised it to 14/32. Surviving-word errors stayed at 14/933 and post-gap errors at 8/439 for the matched and local decoders. These comparisons separate the contribution of window rejection from the timing of lexical support. [Per-condition totals](../evidence/local-decoding-confirmation.json)
