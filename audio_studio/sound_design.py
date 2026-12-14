"""Deterministic scene-aware sound design: original procedural assets, stereo stems, and ducking."""
import math
import numpy as np
from scipy.signal import butter,sosfilt,fftconvolve
from scipy.ndimage import gaussian_filter1d
import soundfile as sf
from pathlib import Path

SR=48000

def noise(rng,n,lo,hi):
    return sosfilt(butter(2,[lo,hi],fs=SR,btype="bandpass",output="sos"),rng.standard_normal(n))

def normalize(x,target):
    return np.asarray(x * (target/max(float(np.max(np.abs(x))),1e-9)),dtype=np.float32)

def spatial(x,pan,distance=1.0,obstructed=False):
    if not -1<=pan<=1 or distance<=0:
        raise ValueError("Invalid source position")
    if obstructed:
        x=sosfilt(butter(2,1100,fs=SR,output="sos"),x)*0.40
    x=x/max(1.0,distance)
    angle=(pan+1)*math.pi/4
    return np.column_stack((x*math.cos(angle),x*math.sin(angle))).astype(np.float32)

def envelope(n,attack,release):
    e=np.ones(n,dtype=np.float32)
    a=min(n,round(attack*SR))
    b=min(n,round(release*SR))
    if a: e[:a]*=np.linspace(0,1,a)
    if b: e[-b:]*=np.linspace(1,0,b)
    return e

def effect(kind,rng):
    if kind=="train_rumble":
        n=round(3.0*SR); t=np.arange(n)/SR
        x=(0.5*np.sin(2*np.pi*(51*t+1.2*t*t))+
           0.18*np.sin(2*np.pi*103*t)+0.35*noise(rng,n,35,300))
        x*=envelope(n,0.35,0.75)
    elif kind=="metal_door":
        n=round(0.95*SR);t=np.arange(n)/SR
        x=0.28*noise(rng,n,250,2500)*envelope(n,0.10,0.35)
        hit=np.maximum(t-0.54,0); gate=(t>=0.54)
        x+=gate*np.exp(-hit*15)*(0.5*np.sin(2*np.pi*410*hit)+0.27*np.sin(2*np.pi*721*hit))
        x*=envelope(n,0.008,0.12)
    elif kind=="footstep":
        n=round(0.32*SR);t=np.arange(n)/SR
        x=(0.9*noise(rng,n,65,250)+0.18*noise(rng,n,1100,5000))*np.exp(-t*18)
        x+=0.28*np.sin(2*np.pi*85*t)*np.exp(-t*24)
        x*=envelope(n,0.008,0.08)
    elif kind=="clock_tick":
        n=round(0.13*SR);t=np.arange(n)/SR
        x=(noise(rng,n,1000,5200)+0.1*np.sin(2*np.pi*1500*t))*np.exp(-t*65)
        x*=envelope(n,0.002,0.015)
    else:
        raise ValueError(f"Unknown effect {kind}")
    return normalize(x,1.0)

def put(stem,x,start):
    start=round(start*SR)
    if start<0 or start>=len(stem): return
    n=min(len(x),len(stem)-start)
    stem[start:start+n]+=x[:n]

def mix_scene(dialogue_path,manifest,design,output):
    """Produce dry and enhanced versions using the exact same dialogue audio."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    mono,rate=sf.read(dialogue_path,dtype="float32")
    if rate!=SR or mono.ndim!=1 or not np.isfinite(mono).all():
        raise ValueError("Expected validated 48 kHz mono dialogue")
    n=len(mono);t=np.arange(n)/SR
    rng=np.random.default_rng(2026)
    dry=np.column_stack([mono,mono]).astype(np.float32)*0.70710678
    # Place each speaker in the listener's stereo field. Narrator remains centered and dry.
    voices=np.zeros_like(dry)
    for line in manifest["lines"]:
        lo=round(line["start_seconds"]*SR);hi=round(line["end_seconds"]*SR)
        pan=float(design["characters"].get(line["character"],{}).get("pan",0.0))
        distance=float(design["characters"].get(line["character"],{}).get("distance",1.0))
        put(voices,spatial(mono[lo:hi],pan,distance),lo/SR)
    # Short room reflections on the stereo field; no long washed-out reverb.
    wet=np.zeros_like(voices)
    for ch in range(2):
        ir=np.zeros(round(0.35*SR),dtype=np.float32)
        for delay,amp in [(0.033,0.16),(0.067,0.095),(0.103,0.06),(0.169,0.035),(0.243,0.018)]:
            k=round((delay+ch*0.004)*SR);ir[k]=amp
        wet[:,ch]=fftconvolve(voices[:,ch],ir,mode="full")[:n]
    voices+=wet*0.36
    # Station ambience: low wind and distant mechanical vibration with stereo variation.
    env=np.zeros_like(dry)
    for ch in range(2):
        air=normalize(noise(rng,n,90,750),0.034)
        hum=(0.014*np.sin(2*np.pi*(57+ch)*t)+0.008*np.sin(2*np.pi*114*t))
        env[:,ch]=(air+hum)*envelope(n,0.35,0.45)
    foley=np.zeros_like(dry)
    events=[]
    line_map={x["id"]:x for x in manifest["lines"]}
    for event in design["events"]:
        anchor=line_map[event["line"]]
        start=anchor[event["anchor"]+"_seconds"]+float(event.get("offset",0))
        pan=float(event.get("pan",0));distance=float(event.get("distance",1));gain_db=float(event.get("gain_db",-15))
        if not 0<=start<n/SR:
            raise ValueError(f"Event outside scene: {event}")
        raw=effect(event["kind"],rng)
        put(foley,spatial(raw,pan,distance,event.get("obstructed",False))*10**(gain_db/20),start)
        events.append(dict(event,start_seconds=start,duration_seconds=min(len(raw)/SR,n/SR-start),source="original procedural synthesis"))
    # Duck ambience and effects during speech, using the actual speech envelope.
    chunk=480
    blocks=np.array([np.sqrt(np.mean(mono[i:i+chunk]**2)) for i in range(0,n,chunk)])
    active=gaussian_filter1d((blocks>0.008).astype(float),sigma=5.5)
    duck=np.interp(np.arange(n),np.arange(len(active))*chunk,active)
    env*= (1-0.55*duck[:,None]).astype(np.float32)
    foley*= (1-0.35*duck[:,None]).astype(np.float32)
    combined=voices+env+foley
    # One common linear gain for A/B and stems, so comparison is not biased by peak normalization.
    peak=max(float(np.max(np.abs(combined))),float(np.max(np.abs(dry))),1e-9)
    gain=min(1.0,10**(-1/20)/peak)
    stems={"dialogue-stem":voices,"ambience-stem":env,"foley-stem":foley,
           "scene-A-dry":dry,"scene-B-enhanced":combined}
    for name,track in stems.items():
        if not np.isfinite(track).all(): raise RuntimeError(f"Invalid stem: {name}")
        sf.write(output/f"{name}.wav",track*gain,SR,subtype="PCM_16")
    return {"sample_rate":SR,"channels":2,"duration_seconds":n/SR,
            "master_peak":float(np.max(np.abs(combined*gain))),"common_gain":gain,
            "events":events,"ducking":{"ambience_max_reduction_db":20*math.log10(.45),
            "foley_max_reduction_db":20*math.log10(.65)},
            "assets":"Original synthetic sounds. No external sound library or music.",
            "spatial_model":"Static stereo pan, inverse-distance attenuation, low-pass obstruction, short room reflections"}
