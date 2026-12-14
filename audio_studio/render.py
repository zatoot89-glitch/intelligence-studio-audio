"""Audio Studio 0.2: script-to-dialogue rendering with stable character voice IDs.

CLI: python audio_studio/render.py examples/scene.json output
Only the approved English backend is enabled. No silent fallback for Arabic.
"""
import argparse
import json
import math
import re
from pathlib import Path

RATE = 48000
FPS = 30
VERSION = "0.3.0"

def read_scene(path):
    scene = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(scene.get("characters"), dict) or not scene["characters"]:
        raise ValueError("characters must be a nonempty object")
    lines = scene.get("lines")
    if not isinstance(lines, list) or not lines:
        raise ValueError("lines must be a nonempty list")
    for key, c in scene["characters"].items():
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", key):
            raise ValueError(f"Invalid character ID: {key}")
        if c.get("language") != "en" or c.get("engine") != "kokoro":
            raise ValueError(f"No approved backend for {key}: {c.get('language')}/{c.get('engine')}")
        if not re.fullmatch(r"[ab][fm]_[a-z0-9]+", c.get("voice", "")):
            raise ValueError(f"Invalid Kokoro voice ID: {key}")
        if not 0.65 <= float(c.get("speed", 1)) <= 1.5:
            raise ValueError(f"Voice speed out of range: {key}")
    ids = set()
    for line in lines:
        ident = line.get("id", "")
        if not re.fullmatch(r"[a-z0-9_-]{1,40}", ident) or ident in ids:
            raise ValueError("Each line needs a unique safe ID")
        ids.add(ident)
        if line.get("character") not in scene["characters"]:
            raise ValueError(f"Unknown character: {line.get('character')}")
        if not isinstance(line.get("text"), str) or not line["text"].strip():
            raise ValueError(f"Empty line: {ident}")
        if re.search(r"[\u0600-\u06ff]", line["text"]):
            raise ValueError(f"Arabic requires an approved Arabic backend: {ident}")
        if not 0 <= float(line.get("pause_after", 0.35)) <= 10:
            raise ValueError(f"Invalid pause: {ident}")
    return scene

def srt_time(seconds):
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

class KokoroBackend:
    def __init__(self):
        self.pipelines = {}
    def speak(self, text, profile):
        import numpy as np
        from kokoro import KPipeline
        lang = profile["voice"][0]
        if lang not in self.pipelines:
            self.pipelines[lang] = KPipeline(lang_code=lang, device="cpu")
        segments = []
        for _, _, audio in self.pipelines[lang](text, voice=profile["voice"], speed=float(profile.get("speed", 1))):
            if audio is not None:
                segments.append(audio.detach().cpu().numpy().astype(np.float32))
        if not segments:
            raise RuntimeError("No audio returned by Kokoro")
        return np.concatenate(segments), 24000

def render(scene, output, backend, ambience=None):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    clips = output / "clips"
    clips.mkdir(exist_ok=True)
    pieces, timeline, subtitles, cues = [], [], [], []
    cursor = 0
    for number, line in enumerate(scene["lines"], 1):
        cid = line["character"]
        profile = dict(scene["characters"][cid], performance=line.get("performance", "neutral"))
        wav, sample_rate = backend.speak(line["text"], profile)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if not len(wav) or not np.isfinite(wav).all() or float(np.max(np.abs(wav))) < 1e-5:
            raise RuntimeError(f"Empty, silent or invalid signal: {line['id']}")
        gcd = math.gcd(RATE, sample_rate)
        wav = resample_poly(wav, RATE//gcd, sample_rate//gcd).astype(np.float32)
        peak = float(np.max(np.abs(wav)))
        if peak > 0.85:
            wav *= 0.85 / peak
        start = cursor / RATE
        end = (cursor + len(wav)) / RATE
        rel = f"clips/{line['id']}.wav"
        sf.write(output / rel, wav, RATE, subtype="PCM_16")
        timeline.append({"id":line["id"], "character":cid, "voice":profile["voice"],
                         "engine":"kokoro", "start_seconds":start, "end_seconds":end,
                         "duration_seconds":len(wav)/RATE, "text":line["text"],
                         "audio":rel, "performance":profile["performance"], "delivery_note":line.get("delivery_note","")})
        subtitles.append(f"{number}\n{srt_time(start)} --> {srt_time(end)}\n{profile.get('name',cid)}: {line['text']}")
        # RMS-driven mouth opening at 30 fps. This is not phoneme/viseme alignment.
        frame_size = RATE // FPS
        rms = np.array([np.sqrt(np.mean(wav[i:i+frame_size]**2)) for i in range(0,len(wav),frame_size)])
        scale = max(float(np.percentile(rms,95)), 0.025)
        openness = np.clip(rms / scale, 0, 1)
        cues.append({"character":cid, "line":line["id"], "start_seconds":start,
                     "fps":FPS, "mouth_open":[round(float(x),3) for x in openness]})
        pieces.append(wav)
        pause = int(round(float(line.get("pause_after",0.35))*RATE))
        if pause:
            pieces.append(np.zeros(pause,dtype=np.float32))
        cursor += len(wav) + pause
    dialogue = np.concatenate(pieces)
    sf.write(output/"dialogue.wav",dialogue,RATE,subtype="PCM_16")
    mix = dialogue.copy()
    if ambience is not None:
        bed, sr = sf.read(ambience, dtype="float32", always_2d=True)
        bed = bed.mean(axis=1)
        if not len(bed) or not np.isfinite(bed).all():
            raise ValueError("Invalid ambience track")
        gcd = math.gcd(RATE,sr)
        bed = resample_poly(bed,RATE//gcd,sr//gcd)
        bed = np.tile(bed,math.ceil(len(mix)/len(bed)))[:len(mix)]
        bed *= 0.06 / max(float(np.max(np.abs(bed))), 0.06)
        fade = min(RATE//2,len(bed)//2)
        if fade:
            bed[:fade] *= np.linspace(0,1,fade)
            bed[-fade:] *= np.linspace(1,0,fade)
        mix += bed
    peak = float(np.max(np.abs(mix)))
    if peak > 0:
        mix *= (10**(-1/20))/peak
    sf.write(output/"master.wav",mix,RATE,subtype="PCM_16")
    (output/"timeline.json").write_text(json.dumps({"schema_version":VERSION,
        "title":scene.get("title","Untitled"), "sample_rate":RATE,
        "duration_seconds":len(mix)/RATE,"characters":scene["characters"],"lines":timeline},
        ensure_ascii=False,indent=2),encoding="utf-8")
    (output/"mouth-cues.json").write_text(json.dumps({"method":"rms_envelope_not_visemes",
        "fps":FPS,"tracks":cues},indent=2),encoding="utf-8")
    (output/"subtitles.srt").write_text("\n\n".join(subtitles)+"\n",encoding="utf-8")
    print(json.dumps({"version":VERSION,"lines":len(timeline),"characters":len({t["character"] for t in timeline}),
                      "duration_seconds":len(mix)/RATE,"sample_rate":RATE,"peak":float(np.max(np.abs(mix)))},indent=2))
    return timeline

def main():
    p=argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("output")
    p.add_argument("--ambience",help="Optional locally licensed sound bed")
    args=p.parse_args()
    render(read_scene(args.scene),args.output,KokoroBackend(),args.ambience)

if __name__ == "__main__":
    main()
