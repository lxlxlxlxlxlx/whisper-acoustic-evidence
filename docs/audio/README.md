# Listening examples

All five recordings were synthesized for this release. Each WAV contains one 16 kHz mono PCM16 channel. They were selected after listening and decoding. For evaluation across sources, use the separate [benchmark summary](../../ct2_study/README.md#results-and-tradeoffs).

| File | Source signal | Intended content or English translation |
|---|---|---|
| [spanish-sky.wav](spanish-sky.wav) | eSpeak NG Spanish voice, “El cielo es azul.” | “The sky is blue.” |
| [silence.wav](silence.wav) | Ten seconds of zero-valued samples | Empty |
| [late-speech.wav](late-speech.wav) | Eight seconds of zeros followed by the Flite SLT voice | “Please close the blue door.” |
| [french-thanks.wav](french-thanks.wav) | eSpeak NG French voice, “Merci beaucoup.” | “Thank you very much.” |
| [hum.wav](hum.wav) | Six seconds of a 120 Hz sinusoid plus a 240 Hz harmonic at one quarter of its amplitude | Empty |

The Spanish and French clips were synthesized with the default rate and voices in espeakng-loader 0.2.4, then resampled to 16 kHz with FFmpeg. The other three can be regenerated with [generate_audio.py](generate_audio.py) using NumPy and FFmpeg built with Flite. The replay command reads the stored PCM samples directly. [Model settings, clip hashes and decoded text](../../evidence/audio-examples.json) · [Comparison script](../../examples/compare.py)
