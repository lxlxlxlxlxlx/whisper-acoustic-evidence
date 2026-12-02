import itertools
import unittest
import torch
from acoustic_evidence.alphabet import CHAR_TO_ID, VOCAB
from acoustic_evidence.ctc_evidence import CTCPrefixScorer
from acoustic_evidence.ctc_local_support import arrival_posterior, local_support


class LocalSupportTests(unittest.TestCase):
    def test_arrival_matches_exhaustive_paths_including_spaces_and_repeats(self):
        torch.manual_seed(812)
        alphabet = [0, CHAR_TO_ID["A"], CHAR_TO_ID[" "]]
        p = torch.full((5, len(VOCAB)), 1e-30, dtype=torch.float64)
        p[:, alphabet] = torch.rand(5, 3, dtype=torch.float64) + 0.1
        lp = p.log().log_softmax(-1)
        scorer = CTCPrefixScorer(lp)
        for target in ["A", "AA", "A A", "A AA"]:
            mass = 0.0
            arrivals = torch.zeros(len(target), 5, dtype=torch.float64)
            for path in itertools.product(alphabet, repeat=5):
                labels, times, previous = [], [], None
                for t, c in enumerate(path):
                    if c and c != previous:
                        labels.append(VOCAB[c])
                        times.append(t)
                    previous = c
                if "".join(labels).startswith(target):
                    value = float(torch.exp(sum(lp[t, c] for t, c in enumerate(path))))
                    mass += value
                    for j, t in enumerate(times[: len(target)]):
                        arrivals[j, t] += value
            self.assertGreater(mass, 0)
            for index in range(len(target)):
                first, last = arrival_posterior(scorer, target, index)
                torch.testing.assert_close(
                    first, arrivals[index] / mass, rtol=1e-8, atol=1e-8
                )
                torch.testing.assert_close(
                    last, arrivals[-1] / mass, rtol=1e-8, atol=1e-8
                )

    def test_span_includes_silence_between_supported_characters(self):
        p = torch.full((8, len(VOCAB)), 1e-20, dtype=torch.float64)
        p[:, 0] = 1.0
        p[1, 0] = 1e-20
        p[1, CHAR_TO_ID["A"]] = 1.0
        p[6, 0] = 1e-20
        p[6, CHAR_TO_ID["B"]] = 1.0
        scorer = CTCPrefixScorer(p.log().log_softmax(-1))
        vad = torch.zeros(8)
        vad[1] = vad[6] = 1.0
        stats = local_support(scorer, "A", "AB", vad)
        self.assertAlmostEqual(stats["expected_span_frames"], 6.0, places=6)
        self.assertAlmostEqual(stats["speech_support"], 2 / 6, places=6)
        self.assertAlmostEqual(
            local_support(scorer, "A", "AB", torch.ones(8))["speech_support"],
            1.0,
            places=6,
        )
        self.assertAlmostEqual(
            local_support(scorer, "A", "AB", torch.zeros(8))["speech_support"],
            0.0,
            places=6,
        )

    def test_long_prefix_arrival_normalization_and_valid_frame_extent(self):
        torch.manual_seed(13)
        scorer = CTCPrefixScorer(torch.randn(1500, len(VOCAB)).log_softmax(-1))
        text = "THIS IS A LONG TEST WITH REPEATED LETTERS AND A SPACE"
        first, last = arrival_posterior(scorer, text, len(text) - 9)
        self.assertAlmostEqual(float(first.sum()), 1.0, places=7)
        self.assertAlmostEqual(float(last.sum()), 1.0, places=7)
        stats = local_support(scorer, text[:-8], text, torch.full((1500,), 0.7))
        self.assertAlmostEqual(stats["speech_support"], 0.7, places=6)
        self.assertGreaterEqual(stats["last_seconds"], stats["first_seconds"])
        self.assertLessEqual(stats["last_seconds"], 29.98)


if __name__ == "__main__":
    unittest.main()
