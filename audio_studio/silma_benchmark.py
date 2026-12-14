"""Private, opt-in SILMA Arabic quality benchmark. Output stays under a private runner temp dir."""
import json
import math
import os
import time
from pathlib import Path

def main():
    import torch
    import numpy as np
    import soundfile as sf
    from silma_tts.api import SilmaTTS
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    root = Path(os.environ["RUNNER_TEMP"]) / "silma-voice-test"
    reference = root / "reference.wav"
    plain = root / "plain"
    model_start = time.perf_counter()
    model = SilmaTTS(device="cpu", enable_normalizer=False, force_tashkeel=True)
    report = {"engine":"SILMA TTS v1", "device":"cpu", "model_initialization_seconds":time.perf_counter()-model_start,
              "reference_transcription":"automatic", "clips":{}}
    narration = "لم تكن الحكاية قد انتهت بعد. في تلك الليلة، أضاء الفانوس طريقا لم يره أحد."
    dialogue = "انتظر، لا تفتح الباب الآن. هناك شيء أريد أن أخبرك به."
    tests = [
        ("clone-arabic",narration,16),
        ("clone-arabic-hq",narration,32),
        ("clone-dialogue",dialogue,32),
    ]
    for name,text,steps in tests:
        started = time.perf_counter()
        path = plain / f"{name}.wav"
        # Empty string, not None: the pinned implementation calls ref_text.strip().
        wav,sr,_ = model.infer(ref_file=str(reference), ref_text="", gen_text=text,
            nfe_step=steps, seed=42, speed=1.0, file_wave=str(path),
            normalize_numbers=False, force_tashkeel=True)
        elapsed = time.perf_counter()-started
        samples, sample_rate = sf.read(path)
        if not len(samples) or not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-5:
            raise RuntimeError("Invalid or silent audio")
        duration = len(samples)/sample_rate
        report["clips"][name] = {"duration_seconds":duration,"sample_rate_hz":sample_rate,
             "channels":1 if samples.ndim==1 else samples.shape[1],
             "generation_seconds":elapsed,"real_time_factor":elapsed/duration,
             "diffusion_steps":steps}
        (plain/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")

if __name__ == "__main__":
    main()
