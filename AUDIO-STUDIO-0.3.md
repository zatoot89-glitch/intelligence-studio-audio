# Audio Studio 0.3: Emotion Director and sound-design benchmark

English remains the approved production language. Kokoro 0.9.4 is the default engine. Arabic experiments are paused; the earlier SILMA research job can only run via manual dispatch.

## What this milestone tests
- One voice, seven directed performances of the identical words: "There is someone behind the door."
- Stable voice ID (af_bella), with relative speech rate, clause pauses, punctuation, spectral tilt, gain and mild saturation. Emotion names are directions, not native Kokoro emotion control. Pitch is not shifted.
- Platform Nine: the same directed five-line dialogue in two equal-length stereo versions. Version A is centered dry speech; version B adds character position, short reflections, procedural station atmosphere, sound events, and dialogue-driven ducking.
- Separate dialogue, ambience and Foley stems, timeline, SRT and amplitude-driven mouth animation cues.
- Original procedural wind/hum, train rumble, metal-door, footsteps and clock-tick sounds. No third-party recordings or music are used.
- Unit checks and WAV validation; the benchmark also tests the sum of the separate stems against the enhanced master.

## Run locally
Install Python 3.12, CPU PyTorch, kokoro==0.9.4, numpy, scipy, soundfile, espeak-ng, libsndfile and ffmpeg. Then run:

    python audio_studio/benchmark_03.py audio-output

The report records measured processing time, durations, performance settings, event positions and the mix settings. The A/B versions share a common peak-control gain, not independent loudness normalization. The benchmark is intentionally short; subjective emotional delivery and Foley realism require listening approval. Static stereo positioning is not a full 3D acoustics engine. 
