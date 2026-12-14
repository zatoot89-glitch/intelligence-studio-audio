"""Kokoro performance direction v0.3. These are heuristic presets, not emotion-conditioned synthesis."""
import numpy as np
from scipy.signal import butter, sosfilt
from render import KokoroBackend

# Relative speed, clause pause seconds, gain dB, high-frequency accent gain, dynamics.
PROFILES = {
    "neutral":    {"speed":1.00,"pause":0.12,"gain_db":0.0,"brightness":0.00,"compression":0.00},
    "sad":        {"speed":0.85,"pause":0.42,"gain_db":-3.0,"brightness":-0.23,"compression":0.05},
    "angry":      {"speed":1.12,"pause":0.06,"gain_db":2.0,"brightness":0.25,"compression":0.32},
    "afraid":     {"speed":1.13,"pause":0.34,"gain_db":-1.5,"brightness":0.12,"compression":0.08},
    "mysterious": {"speed":0.88,"pause":0.37,"gain_db":-2.0,"brightness":-0.16,"compression":0.14},
    "excited":    {"speed":1.18,"pause":0.07,"gain_db":1.8,"brightness":0.20,"compression":0.23},
    "exhausted":  {"speed":0.80,"pause":0.54,"gain_db":-4.0,"brightness":-0.30,"compression":0.08},
}
# Identical words, varied punctuation/phrasing. "|" is an explicit silent break, never spoken.
TAKES = {
    "neutral":"There is someone behind the door.",
    "sad":"There is someone... | behind the door.",
    "angry":"There is someone behind the door!",
    "afraid":"There is... | someone behind the door!",
    "mysterious":"There is someone... | behind the door.",
    "excited":"There is someone behind the door!",
    "exhausted":"There is... | someone behind the door.",
}

def polish(wav, sr, params):
    x = np.asarray(wav, dtype=np.float32).copy()
    # A small spectral tilt and soft saturation; preserve pitch and voice ID.
    high = sosfilt(butter(2, 2300, fs=sr, btype="highpass", output="sos"), x)
    x = (x + params["brightness"] * high).astype(np.float32)
    if params["compression"]:
        drive = 2.0
        soft = np.tanh(drive*x)/drive
        x = x*(1-params["compression"])+soft*params["compression"]
    x *= 10**(params["gain_db"]/20)
    peak=float(np.max(np.abs(x)))
    if peak>0.85:
        x *= 0.85/peak
    return x.astype(np.float32)

def trim_join_edges(wav, sr):
    """Remove only excess low-energy edges, keeping 45 ms of safety at both ends."""
    x=np.asarray(wav,dtype=np.float32)
    threshold=max(0.0005, float(np.max(np.abs(x)))*0.008)
    hits=np.flatnonzero(np.abs(x)>threshold)
    if not len(hits): return x
    pad=round(sr*0.045)
    x=x[max(0,int(hits[0])-pad):min(len(x),int(hits[-1])+pad+1)].copy()
    fade=min(round(sr*0.007),len(x)//2)
    if fade:
        x[:fade]*=np.linspace(0,1,fade,dtype=np.float32)
        x[-fade:]*=np.linspace(1,0,fade,dtype=np.float32)
    return x

class DirectedBackend:
    def __init__(self, base=None):
        self.base=base or KokoroBackend()
    def speak(self, text, profile):
        emotion=profile.get("performance","neutral")
        if emotion not in PROFILES:
            raise ValueError(f"Unknown performance profile: {emotion}")
        params=PROFILES[emotion]
        adjusted=dict(profile, speed=min(1.5,max(0.65,float(profile.get("speed",1))*params["speed"])))
        parts=[p.strip() for p in text.split("|") if p.strip()]
        if not parts:
            raise ValueError("Performance text is empty")
        chunks=[]
        sr=None
        for part in parts:
            wav, rate=self.base.speak(part,adjusted)
            if sr is not None and sr!=rate:
                raise ValueError("Inconsistent sample rate")
            sr=rate
            if chunks:
                chunks.append(np.zeros(round(sr*params["pause"]),dtype=np.float32))
            chunks.append(trim_join_edges(wav,sr))
        return polish(np.concatenate(chunks),sr,params),sr
