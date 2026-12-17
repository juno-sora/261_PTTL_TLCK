"""Kiểm tra nhanh cấu trúc các tệp WAV và vị trí đoạn mất."""
import sys, glob, os
import numpy as np
from scipy.io import wavfile

root = sys.argv[1]
files = sorted(glob.glob(os.path.join(root, "**", "*.wav"), recursive=True))
data = {}
for f in files:
    fs, x = wavfile.read(f)
    data[f] = x
    print(os.path.relpath(f, root), fs, x.dtype, x.shape, float(np.max(np.abs(x.astype(float)))))


def cmp(a, b):
    x, y = data[a].astype(float), data[b].astype(float)
    n = min(len(x), len(y))
    d = np.abs(x[:n] - y[:n])
    idx = np.nonzero(d > 1e-9)[0]
    print("  cmp", os.path.relpath(a, root), "vs", os.path.basename(b), "len", len(x), len(y),
          "ndiff", len(idx), (int(idx.min()), int(idx.max())) if len(idx) else None)
    z = np.nonzero(x == 0)[0]
    if len(z):
        runs = np.split(z, np.nonzero(np.diff(z) != 1)[0] + 1)
        runs = [(int(r[0]), len(r)) for r in runs if len(r) >= 3 and 1000 < r[0] < len(x) - 1000]
        print("    zero runs:", runs[:10])


t1 = os.path.join(root, "Test 1", "Input")
for k in ["filtered_within", "filtered_beyond", "unfiltered_within", "unfiltered_beyond"]:
    cmp(os.path.join(t1, f"D5_{k}.wav"), os.path.join(t1, "D5_filtered.wav"))
for s in [1, 2, 3]:
    d = os.path.join(root, "Test 2", f"Seed{s}", "Input")
    for k in ["filtered_within", "filtered_beyond", "unfiltered_within"]:
        cmp(os.path.join(d, f"D_notes_{k}.wav"), os.path.join(root, "Test 2", "D_notes_filtered B3019.wav"))
