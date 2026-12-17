import sys, os
import numpy as np
from scipy.io import wavfile
import warnings
warnings.filterwarnings("ignore")

root = sys.argv[1]
cases = [
    (os.path.join(root, "Test 1", "Input", "D5_origin.wav"), os.path.join(root, "Test 1", "Input", "D5_filtered.wav")),
    (os.path.join(root, "Test 2", "D_notes_origin.wav"), os.path.join(root, "Test 2", "D_notes_filtered B3019.wav")),
]
for fo, ff in cases:
    fs, xo = wavfile.read(fo); xo = xo.astype(np.float64) / 2**31
    _, xf = wavfile.read(ff); xf = xf.astype(np.float64)
    N = len(xf)
    F = np.fft.rfft(xf)
    mag = np.abs(F)
    nz = np.nonzero(mag > 1e-6 * mag.max())[0]
    K = nz.max()
    print(os.path.basename(ff), "N", N, "max nonzero bin", K, "freq", K * fs / N, "N_w", 2 * K + 1, "N/N_w", N / (2 * K + 1))
    print("  mag at K-1..K+3", mag[K - 1:K + 4] / mag.max())
    Fo = np.fft.rfft(xo); Fo[K + 1:] = 0
    xp = np.fft.irfft(Fo, N)
    print("  ||filtered - P_W origin||/||filtered||", np.linalg.norm(xf - xp) / np.linalg.norm(xf))
    print("  out-of-band energy frac of origin", 1 - np.linalg.norm(xp) ** 2 / np.linalg.norm(xo) ** 2)
    # unfiltered input == origin?
