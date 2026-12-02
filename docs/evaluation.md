# Evaluation protocol

A transcription can be wrong in two opposite ways. It can invent speech in an empty interval, or skip a quiet word that was present. Each experiment paired a suppression metric with a speech-preservation check.

| Input | Primary outcome | Companion check |
|---|---|---|
| Whole-window non-speech | Strict empty transcript after trimming whitespace. Punctuation counts as output. | Where token traces exist, verify normal termination and report token-limit failures. |
| Ordinary or quiet speech | Micro word error rate, summed over reference words. | Count newly empty recordings, compare tokens and inspect the largest per-recording regressions. |
| A known erased interval within a sentence | Count erased words retained or replaced. Either outcome fills the gap. | Count errors on surviving words, then on the surviving suffix; the suffix is a subset. Track unassigned insertions separately. |

## Baseline and isolation

The Turbo weight-edit experiments used English, greedy FP16 CTranslate2 decoding, beam size 1, temperature zero, VAD filtering off, and no preceding-window text. Native no-speech and log-probability thresholds stayed active. Word timestamps were enabled for the gap track. The later local-decoding experiment used PyTorch and a matched control with the same English decoding restrictions.

Development recordings guided the choice of candidates. After freezing a candidate, fresh source recordings or held-out noise families tested it. Several rounds reused earlier confirmation sets as regression sets. Transformed clips can share an underlying utterance. Confidence intervals use paired resampling at the reported source or speaker level.

## Two failure checks worth inspecting

- The first weight edit silenced all 18 fresh synthetic noises. It also emptied 12/32 speech stress clips and increased medical-dictation errors from 709 to 2,425 over 8,897 words.
- A later Whisper Tiny edit silenced all 55 confirmation negatives and introduced zero new whole-speech empties. Four speech recordings nevertheless exceeded the predeclared individual error limit. One acquired 22 extra word errors. The candidate failed confirmation.

For V2, the 320 fresh speech inputs came from 80 utterances and 40 speakers. All 37 net errors removed relative to the original were insertions on speech padded with long silence. For local decoding, some speakers recurred across rounds, word boundaries were estimated automatically, and the gap effect came from eight source clusters. These details limit how far the measured gains can be generalized. [Detailed results](research-report.md)
