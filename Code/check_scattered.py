"""Kiểm tra các đầu vào scattered: vị trí mất, và dữ liệu ngoài T khớp với tín hiệu thật nào."""
import os, sys, warnings
import numpy as np
from scipy.io import wavfile

warnings.filterwarnings("ignore")
ROOT = sys.argv[1]


def rd(p, scale=1.0):
    return wavfile.read(p)[1].astype(np.float64) / scale


def lowpass(v, K):
    V = np.fft.rfft(v); V[K + 1:] = 0
    return np.fft.irfft(V, len(v))


def parse(p):
    out = {}
    lines = open(p, encoding="utf-8").read().splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith(("within", "beyond")):
            out[ln.split(":")[0]] = np.array(lines[i + 1].split(":")[1].split(), int)
    return out


cases = {
    "Test 1": dict(origin=os.path.join(ROOT, "Test 1/Input/D5_origin.wav"),
                   filt=os.path.join(ROOT, "Test 1/Input/D5_filtered.wav"), K=14167,
                   gaps=os.path.join(ROOT, "inputs_test1_scattered/gaps_scattered.txt"),
                   files={("filtered", "within"): "Test 1/Input/D5_filtered_scattered_within.wav",
                          ("filtered", "beyond"): "Test 1/Input/D5_filtered_scattered_beyond.wav",
                          ("unfiltered", "within"): "inputs_test1_scattered/D5_unfiltered_scattered_within.wav",
                          ("unfiltered", "beyond"): "inputs_test1_scattered/D5_unfiltered_scattered_beyond.wav"}),
    "Test 2": dict(origin=os.path.join(ROOT, "Test 2/D_notes_origin.wav"),
                   filt=os.path.join(ROOT, "Test 2/D_notes_filtered B3019.wav"), K=25760,
                   gaps=os.path.join(ROOT, "inputs_test2_scattered/gaps_scattered.txt"),
                   files={("filtered", "within"): "Test 2/Seed1/Input/D_notes_filtered_scattered_within.wav",
                          ("filtered", "beyond"): "Test 2/Seed1/Input/D_notes_filtered_scattered_beyond.wav",
                          ("unfiltered", "within"): "inputs_test2_scattered/damaged_unfiltered_scattered_within.wav",
                          ("unfiltered", "beyond"): "inputs_test2_scattered/D_notes_unfiltered_scattered_beyond.wav"}),
}
for name, c in cases.items():
    xo = rd(c["origin"], 2**31)
    xf = rd(c["filt"])
    xo_c = xo - xo.mean()
    xf_c = lowpass(xo_c, c["K"])
    g = parse(c["gaps"])
    print(name, "origin mean", xo.mean())
    for (kind, reg), f in c["files"].items():
        r = rd(os.path.join(ROOT, f))
        T = g[reg]
        out = np.ones(len(r), bool); out[T] = False
        zeros_at_T = np.all(r[T] == 0)
        cands = {"origin": xo, "origin-mean": xo_c, "filtered file": xf, "lowpass(origin-mean)": xf_c}
        errs = {k: np.max(np.abs(r[out] - v[out])) for k, v in cands.items()}
        best = min(errs, key=errs.get)
        print(f"  {kind:10s} {reg:6s} N_t={len(T):2d} zeros@T={zeros_at_T} "
              + " ".join(f"{k}={v:.1e}" for k, v in errs.items()) + f"  -> {best}")
