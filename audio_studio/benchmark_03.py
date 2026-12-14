"""Run the English-only Audio Studio 0.3 benchmark."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from render import read_scene,render,KokoroBackend
from director import DirectedBackend,PROFILES,TAKES
from sound_design import mix_scene

def main(output):
    started=time.perf_counter()
    output=Path(output)
    emotions=output/"emotions";emotions.mkdir(parents=True,exist_ok=True)
    scene_dir=output/"scene";scene_dir.mkdir(parents=True,exist_ok=True)
    base=KokoroBackend(); director=DirectedBackend(base)
    profile={"voice":"af_bella","speed":1.0}
    report={"version":"0.3","engine":"Kokoro 0.9.4","voice":"af_bella",
            "spoken_sentence":"There is someone behind the door.","takes":{}}
    reel=[];cursor=0.0
    for name,settings in PROFILES.items():
        start=time.perf_counter()
        wav,rate=director.speak(TAKES[name],dict(profile,performance=name))
        if rate!=24000 or not len(wav) or not np.isfinite(wav).all() or np.max(np.abs(wav))<1e-5:
            raise RuntimeError(f"Invalid output: {name}")
        sf.write(emotions/f"{name}.wav",wav,rate,subtype="PCM_16")
        report["takes"][name]={"duration_seconds":len(wav)/rate,"generation_seconds":time.perf_counter()-start,
            "reel_start_seconds":cursor,"reel_end_seconds":cursor+len(wav)/rate,
            "rms_dbfs":20*np.log10(max(float(np.sqrt(np.mean(wav**2))),1e-9)),
            "spoken_text":TAKES[name].replace("|",""),"settings":settings}
        reel.append(wav);reel.append(np.zeros(round(rate*0.65),dtype=np.float32))
        cursor+=len(wav)/rate+0.65
    sf.write(emotions/"all-seven.wav",np.concatenate(reel),24000,subtype="PCM_16")
    scene=read_scene("examples/platform-nine-03.json")
    render(scene,scene_dir,director)
    manifest=json.loads((scene_dir/"timeline.json").read_text(encoding="utf-8"))
    design=json.loads(Path("examples/platform-nine-sound.json").read_text(encoding="utf-8"))
    report["scene"]=mix_scene(scene_dir/"dialogue.wav",manifest,design,scene_dir)
    report["elapsed_seconds"]=time.perf_counter()-started
    (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "audio-output")
