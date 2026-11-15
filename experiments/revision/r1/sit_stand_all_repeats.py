"""Original numerical helpers, extracted without changing function bodies."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter,sosfiltfilt
from csi import read_dat,unwrap_ftm
MAX_GAP_S=0.1
def resample_with_gaps(times: np.ndarray, values: np.ndarray, grid: np.ndarray,
                       max_gap_s: float = MAX_GAP_S) -> np.ndarray:
    """Linear interpolation on real seconds; no extrapolation or long-gap bridge."""
    t, v, g = np.asarray(times, float), np.asarray(values, float), np.asarray(grid, float)
    if (t.ndim != 1 or len(t) < 2 or v.ndim != 3 or len(v) != len(t)
            or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0)
            or g.ndim != 1 or not np.all(np.isfinite(g)) or np.any(np.diff(g) <= 0)
            or max_gap_s <= 0):
        raise ValueError('Invalid time series or interpolation grid.')
    right = np.searchsorted(t, g, side='left').clip(0, len(t) - 1)
    left = (right - 1).clip(0, len(t) - 1)
    exact = np.isclose(g, t[right], rtol=0, atol=1e-10)
    intervals = t[right] - t[left]
    valid = ((g >= t[0]) & (g <= t[-1])
             & (exact | (intervals <= max_gap_s + 1e-12)))
    weight = np.divide(g - t[left], intervals, out=np.zeros_like(g), where=intervals > 0)
    out = v[left] + weight[:, None, None] * (v[right] - v[left])
    out[exact] = v[right[exact]]
    out[~valid] = np.nan
    return out
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def process(amp,times,common):
    grid=np.arange(int(np.floor(times[-1]*100))+1,dtype=float)/100
    values=resample_with_gaps(times,amp[:,:,common],grid,max_gap_s=.1)
    baseline=np.median(amp[:,:,common],axis=0)
    if np.any(baseline<=1e-6):raise ValueError('Nonpositive full-window carrier baseline')
    relative=values/baseline
    # Filter finite runs separately; do not bridge dropped-packet gaps.
    valid=np.isfinite(relative).all(axis=(1,2))
    edges=np.diff(np.r_[False,valid,False].astype(np.int8))
    curve=np.full((len(grid),2),np.nan)
    segments=[]
    sos=butter(4,8,fs=100,output='sos')
    for start,stop in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        start,stop=int(start),int(stop)
        if stop-start<=15:
            segments.append({'start':start,'stop':stop,'status':'too_short_to_filter'})
            continue
        filtered=sosfiltfilt(sos,relative[start:stop],axis=0,padlen=15)
        mean=uniform_filter1d(filtered,51,axis=0,mode='nearest')
        local=np.sqrt(np.maximum(0,uniform_filter1d(filtered**2,51,axis=0,mode='nearest')-mean**2))
        curve[start:stop]=np.median(local,axis=2)
        segments.append({'start':start,'stop':stop,'status':'ok'})
    return grid,curve,segments
