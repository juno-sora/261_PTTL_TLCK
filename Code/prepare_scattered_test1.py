"""
Prepare inputs only (no restoration): scattered gaps.
T = isolated single samples at random positions (no two adjacent),
total size N_t within or beyond the Theorem 4 limit N/N_w.
Outputs (OUTPUT_DIR): damaged_<mode>_scattered_<gap>.wav, gaps_scattered.txt
"""
import os
import numpy as np
import soundfile as sf

# ================================ CONFIG ================================
INPUT_FILE = "Flute_D5s.wav"
OUTPUT_DIR = "inputs_test1_scattered"
B_HZ = 3018.643465909091  # exact cutoff used for Test 1 (2.5 x 1207.457 Hz)
GAP_WITHIN_RATIO = 0.75     # within: rho = N_t*N_w/N = this value (< 1)
GAP_BEYOND_MS = 1.0         # beyond: total missing duration in ms (same N_t as the contiguous case)
GAP_REGION_S = (1.0, 3.7)   # missing samples are drawn inside this range (s)
MIN_SPACING = 2             # minimum distance between two missing samples (2 = never adjacent)
SEED = 2026
# ========================================================================


def lowpass(v, K):
    V = np.fft.rfft(v)
    V[K + 1:] = 0.0
    return np.fft.irfft(V, n=len(v))


os.makedirs(OUTPUT_DIR, exist_ok=True)
rng = np.random.default_rng(SEED)

x, fs = sf.read(INPUT_FILE, dtype="float64", always_2d=True)
x = x.mean(axis=1)
x = x - x.mean()
N = len(x)
K = int(np.floor(B_HZ * N / fs))
N_w = 2 * K + 1
s = lowpass(x, K)
limit = N / N_w
print(f"{INPUT_FILE}: fs={fs} Hz, N={N}, B={B_HZ} Hz, K={K}, N_w={N_w}, limit={limit:.2f} samples")

lo, hi = int(GAP_REGION_S[0] * fs), int(GAP_REGION_S[1] * fs)
grid = np.arange(lo, hi, MIN_SPACING)                    # candidate positions, spaced apart
sizes = {"within": max(1, int(np.floor(GAP_WITHIN_RATIO * limit))),
         "beyond": int(round(GAP_BEYOND_MS * fs / 1000))}

with open(os.path.join(OUTPUT_DIR, "gaps_scattered.txt"), "w") as f:
    f.write(f"file={INPUT_FILE} fs={fs} N={N} B={B_HZ} K={K} N_w={N_w} limit_samples={limit:.4f} "
            f"region={GAP_REGION_S} min_spacing={MIN_SPACING} seed={SEED}\n")
    for gap, n_t in sizes.items():
        idx = np.sort(rng.choice(grid, size=n_t, replace=False))
        T = np.zeros(N, dtype=bool)
        T[idx] = True
        rho = n_t * N_w / N
        f.write(f"{gap}: N_t={n_t} total_ms={1000*n_t/fs:.4f} rho={rho:.4f}\n")
        f.write(f"  samples: {' '.join(map(str, idx))}\n")
        f.write(f"  times_s: {' '.join(f'{i/fs:.6f}' for i in idx)}\n")
        print(f"{gap}: N_t={n_t}, rho={rho:.4f}, first positions (s): "
              f"{', '.join(f'{i/fs:.3f}' for i in idx[:5])}{' ...' if n_t > 5 else ''}")
        for mode, sig in {"unfiltered": x, "filtered": s}.items():
            r = sig * (~T)
            sf.write(os.path.join(OUTPUT_DIR, f"damaged_{mode}_scattered_{gap}.wav"),
                     r.astype(np.float32), fs, subtype="FLOAT")
print(f"Saved to {OUTPUT_DIR}/")
