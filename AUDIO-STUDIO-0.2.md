# Intelligence Studio Audio 0.2

## Engine decisions
- English: Kokoro 0.9.4, approved based on the original listening test.
- Arabic: MOSS-TTS-Nano rejected on listening quality, despite passing technical tests. SILMA v1 is experimental until an authorized reference-voice test is approved.
- No automatic substitution with an unapproved Arabic engine.

## English prototype
The JSON scene has stable character IDs, explicit voice presets, spoken text, pacing and delivery notes. The renderer generates a 48 kHz dialogue master, individual clips, a scene timeline, SRT subtitles and RMS-based mouth-opening cues for animation. Delivery notes are metadata only; Kokoro does not interpret emotion directions here. Mouth cues are amplitude-based, not phoneme-level lip sync.

Run with Python 3.12, CPU PyTorch, kokoro==0.9.4, soundfile, scipy, and espeak-ng installed:

    python audio_studio/render.py examples/platform-nine.json output

Optionally add a locally authorized ambience WAV using --ambience. The public example is original fiction and contains no private recording. The separate SILMA test reads its reference from the existing repository secret, never from public files, and encrypts all resulting audio and diagnostics. Only use reference voices with the speaker's permission.

The GitHub workflows are development benchmarks, not a general-purpose rendering service.
