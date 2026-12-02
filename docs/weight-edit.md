# Protecting timestamps while editing a Whisper attention head

*English edition of the fourth-round experiment, November 2026.*

The first acoustic patch (V1) left two development noises with nonempty transcripts. Increasing its strength silenced both. It also caused a long dictation to lose 33 more words' worth of accuracy. V2 tested whether the edit could suppress the residual noise while protecting the timestamp decisions that determine where the next window starts.

## A 60 ms change

In a 743-word dictation, the first changed end timestamp moved from 29.20 s to 29.14 s. The next window started at a different point. Word errors rose from 117 to 150. Repeating V1, the stronger edit and V1 again in the same process reproduced the difference. Forcing only the new window start back to V1's position recovered the entire V1 transcript and all 33 extra errors disappeared. On another recording, the same intervention did not restore four omitted formatting words.

The next ablation fixed the input direction, attention head, decoding configuration and 1% update norm. Both candidate directions silenced the two residual noises. Removing 16 timestamp-related directions from the output side kept the first-window tokens identical to V1 and the dictation at 117 errors. The unprotected direction produced 150. The fixed-start intervention was used only for this diagnostic.

## Constructing the edit

The target was `model.decoder.layers.3.encoder_attn.v_proj.weight`, head 5, rows 320–383. V2 adds two outer products in sequence. The first is the V1 update, with a norm equal to 4% of the original value matrix's Frobenius norm. The second has a norm of 1%.

1. Collect 15,719 attention-pooled encoder vectors at actual decoder positions in 159 windows from 24 previously evaluated long recordings. Combine them with the 216 original protected positions.
2. Project the two residual noises' mean acoustic vector away from the 512 leading speech directions of the uncentered second-moment matrix, then away from V1's input direction. Normalize the remainder.
3. Center the 1,501 timestamp embeddings and map them through the final normalization scale and the head's output projection. Remove the leading 16 right singular directions from V1's output direction. Normalization retains a direction with about 87.9% of the original pre-normalization norm.
4. Apply the two updates in the recorded FP16 order. The real-valued construction has rank at most two. Rounding changes the exact matrix difference. The final relative Frobenius change is 4.1232%.

The storage audit found 81,618 numerical changes and one signed-zero bit change outside the selected rows. On the 104 development negatives, all 114 decoded windows had zero raw lexical tokens and zero no-speech skips. [Public bit-difference patch and hashes](../patch/manifest.json)

## Confirmation and regression

Each of 40 LibriSpeech speakers contributed two fresh utterances. Each utterance was tested clean, 30 dB quieter, with white noise at 0 dB SNR, and with ten seconds of silence on each side. Each row below has 80 inputs and 1,592 reference words.

| Condition | Original WER | V1 WER | V2 WER |
|---|---:|---:|---:|
| Clean | 1.696% | 1.696% | 1.696% |
| Quiet | 2.010% | 2.010% | 2.010% |
| Noisy | 12.940% | 12.940% | 12.940% |
| Silence-padded | 5.151% | 2.827% | 2.827% |

All 320 V2 transcripts matched V1. Relative to the original, the 37 fewer errors were all insertions in the silence-padded group. Across conditions, the difference was −0.581 WER percentage points, with a 95% paired speaker-bootstrap interval of −0.761 to −0.383 (5,000 resamples). On previously exposed data, V2 omitted four spoken instances of “hyphen” relative to V1 and introduced no new whole-speech empties. Medical-dictation WER was 7.969% for the original, 7.879% for V1 and 7.924% for V2. [Confirmation counts](../evidence/weight-edit-confirmation.json)

## Failure cases

V1 and V2 each silenced 16/18 fresh synthetic noises. Both still transcribed a 17-second chirplet and a 43-second chirplet at −15 dB as “What” or repeated “What?”. Nine synthetic noise files and two noisy speech files had floating-point peaks above unity and were evaluated without clipping. The original 36 in-sentence erasure cases still showed 13 retained words and 14 replacements; protected-neighbor errors remained 5/673. Word boundaries came from automatic timestamps.

Other routes failed for different reasons. Increasing V1 strength to 4.5%, 5% or 6% raised medical WER by about 0.40–0.42 percentage points. Protecting the input direction alone still permitted the timestamp cascade. A change in attention concentration improved pilot gap behavior but raised medical WER by 1.236 percentage points in full regression. These results motivated the separate local-decoding experiment. [Local acoustic scoring](local-decoding.md)
