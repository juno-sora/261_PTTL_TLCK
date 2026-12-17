"""
Thử nghiệm thuật toán Mục 4 (Donoho & Stark 1989): điền đoạn tín hiệu bị mất
bằng chiếu luân phiên  s^(0) = r,  s^(n) = r + P_T P_W s^(n-1).

Dùng:  python Code/run_section4.py "<thư mục TLCK>"

Đầu ra:
  Test 1/Output/, Test 2/SeedX/Output/ : tệp WAV đã khôi phục + results.csv
  Report/figures/                       : các hình cho tiểu luận
  Report/results_section4.csv           : bảng kết quả tổng hợp
"""
import os, sys, csv, time, json, warnings
import numpy as np
from scipy.io import wavfile

warnings.filterwarnings("ignore", category=wavfile.WavFileWarning)

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "Report", "figures")
os.makedirs(FIG, exist_ok=True)

N_ITER = 2000          # số vòng lặp FFT tối đa của thuật toán (đúng công thức lặp)
TOL = 1e-10            # dừng khi ||s^(n)-s^(n-1)|| <= TOL * ||r||
N_LONG = 10**6         # số vòng lặp chạy thêm ở dạng thu gọn (chỉ trên T) để xem xu hướng dài hạn


# ----------------------------------------------------------------------------
def read(path, int_scale=False):
    fs, x = wavfile.read(path)
    x = x.astype(np.float64)
    if int_scale:
        x = x / 2**31
    return fs, x


def P_W(x, K):
    """Lọc lý tưởng: giữ các tần số DFT |k| <= K (N_w = 2K+1)."""
    X = np.fft.rfft(x)
    X[K + 1:] = 0
    return np.fft.irfft(X, len(x))


def gap_matrix(t, N, K):
    """Ma trận A = (P_T P_W P_T) thu gọn trên T (N_t x N_t): nhân Dirichlet."""
    d = (t[:, None] - t[None, :]).astype(np.float64)
    Nw = 2 * K + 1
    with np.errstate(invalid="ignore", divide="ignore"):
        A = np.sin(np.pi * Nw * d / N) / (N * np.sin(np.pi * d / N))
    A[d == 0] = Nw / N
    return A


def snr_db(ref, est):
    e = np.linalg.norm(ref - est)
    return np.inf if e == 0 else 20 * np.log10(np.linalg.norm(ref) / e)


def alt_proj(r, t, K, n_iter=N_ITER, tol=TOL, truth_T=None):
    """Thuật toán chiếu luân phiên đúng như (eq:iter), dùng FFT trên toàn tín hiệu."""
    s = r.copy()
    nr = np.linalg.norm(r)
    errs = []
    it_conv = None
    for n in range(1, n_iter + 1):
        s_new = r.copy()
        s_new[t] += P_W(s, K)[t]          # r + P_T P_W s^(n-1)
        step = np.linalg.norm(s_new[t] - s[t])
        s = s_new
        if truth_T is not None:
            errs.append(np.linalg.norm(s[t] - truth_T))
        if step <= tol * nr:
            it_conv = n
            break
    return s, n, it_conv, np.array(errs)


def reduced_iter(b, A, z0, n_iter, truth_T, record):
    """Cùng phép lặp, viết thu gọn trên T: z <- b + A z  (b = (P_W r)_T)."""
    z = z0.copy()
    out = {}
    for n in range(1, n_iter + 1):
        z = b + A @ z
        if n in record:
            out[n] = (np.linalg.norm(z - truth_T), z.copy())
    return out


def linear_interp(r, t):
    """Nội suy tuyến tính từ các mẫu đã biết kề mỗi chỗ mất (dùng được cho cả đoạn liền và mẫu rải rác)."""
    known = np.ones(len(r), bool); known[t] = False
    idx = np.nonzero(known)[0]
    y = r.copy()
    y[t] = np.interp(t, idx, r[idx])
    return y


# ----------------------------------------------------------------------------
def gap_from_zero_run(x, approx_len):
    z = np.nonzero(x == 0)[0]
    runs = np.split(z, np.nonzero(np.diff(z) != 1)[0] + 1)
    runs = [r for r in runs if len(r) == approx_len and 1000 < r[0] < len(x) - 1000]
    assert len(runs) == 1, runs
    return runs[0]


def parse_scattered(path):
    """Đọc gaps_scattered.txt: trả về {'within': mảng vị trí, 'beyond': mảng vị trí}."""
    out = {}
    lines = open(path, encoding="utf-8").read().splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith(("within", "beyond")):
            out[ln.split(":")[0]] = np.array(lines[i + 1].split(":", 1)[1].split(), dtype=int)
    return out


# Đầu vào mất mẫu rải rác (scattered): tạo bởi prepare_scattered_test{1,2}.py, seed 2026.
# Bản filtered nằm trong thư mục Input của bài test, bản unfiltered nằm trong inputs_test*_scattered.
SCATTERED = {
    "Test 1": dict(gaps="inputs_test1_scattered/gaps_scattered.txt", out="Test 1/Output", files={
        ("filtered", "within"): "Test 1/Input/D5_filtered_scattered_within.wav",
        ("filtered", "beyond"): "Test 1/Input/D5_filtered_scattered_beyond.wav",
        ("unfiltered", "within"): "inputs_test1_scattered/D5_unfiltered_scattered_within.wav",
        ("unfiltered", "beyond"): "inputs_test1_scattered/D5_unfiltered_scattered_beyond.wav"}),
    "Test 2": dict(gaps="inputs_test2_scattered/gaps_scattered.txt", out="Test 2/Seed1/Output", files={
        ("filtered", "within"): "Test 2/Seed1/Input/D_notes_filtered_scattered_within.wav",
        ("filtered", "beyond"): "Test 2/Seed1/Input/D_notes_filtered_scattered_beyond.wav",
        ("unfiltered", "within"): "inputs_test2_scattered/damaged_unfiltered_scattered_within.wav",
        ("unfiltered", "beyond"): "inputs_test2_scattered/D_notes_unfiltered_scattered_beyond.wav"}),
}


def build_cases():
    cases = []
    # Test 1: một nốt D5, không có gaps.txt -> vị trí đoạn mất lấy từ dãy số 0 trong tệp
    d1 = os.path.join(ROOT, "Test 1")
    fs, xf = read(os.path.join(d1, "Input", "D5_filtered.wav"))
    _, xo = read(os.path.join(d1, "Input", "D5_origin.wav"), int_scale=True)
    xo = xo - xo.mean()   # các tệp unfiltered được tạo từ bản gốc đã trừ trung bình
    for kind in ["filtered", "unfiltered"]:
        for reg, L in [("within", 5), ("beyond", 48)]:
            p = os.path.join(d1, "Input", f"D5_{kind}_{reg}.wav")
            cases.append(dict(test="Test 1", seed="-", shape="contiguous", kind=kind, reg=reg, path=p, L=L,
                              xf=xf, xo=xo, out=os.path.join(d1, "Output")))
    # Test 2: chuỗi nốt, 3 seed
    d2 = os.path.join(ROOT, "Test 2")
    _, xf2 = read(os.path.join(d2, "D_notes_filtered B3019.wav"))
    _, xo2 = read(os.path.join(d2, "D_notes_origin.wav"), int_scale=True)
    xo2 = xo2 - xo2.mean()
    # Mất mẫu rải rác
    for test, xfx, xox in [("Test 1", xf, xo), ("Test 2", xf2, xo2)]:
        sc = SCATTERED[test]
        pos = parse_scattered(os.path.join(ROOT, sc["gaps"]))
        for (kind, reg), f in sc["files"].items():
            cases.append(dict(test=test, seed="2026", shape="scattered", kind=kind, reg=reg,
                              path=os.path.join(ROOT, f), T=pos[reg], xf=xfx, xo=xox,
                              out=os.path.join(ROOT, sc["out"])))
    for s in [1, 2, 3]:
        ds = os.path.join(d2, f"Seed{s}")
        info = {}
        for line in open(os.path.join(ds, "Input", "gaps.txt"), encoding="utf-8"):
            if ":" in line:
                k, rest = line.split(":", 1)
                kv = dict(p.split("=") for p in rest.split())
                info[k.strip()] = (int(kv["start_sample"]), int(kv["length"]))
        for kind in ["filtered", "unfiltered"]:
            for reg in ["within", "beyond"]:
                p = os.path.join(ds, "Input", f"D_notes_{kind}_{reg}.wav")
                cases.append(dict(test="Test 2", seed=str(s), shape="contiguous", kind=kind, reg=reg, path=p,
                                  L=info[reg][1], start=info[reg][0],
                                  xf=xf2, xo=xo2, out=os.path.join(ds, "Output")))
    return fs, cases


def find_K(xf):
    mag = np.abs(np.fft.rfft(xf))
    return int(np.nonzero(mag > 1e-6 * mag.max())[0].max())


# ----------------------------------------------------------------------------
def main():
    fs, cases = build_cases()
    K_cache = {}
    rows, curves, snapshots = [], {}, {}
    for c in cases:
        _, r = read(c["path"])
        N = len(r)
        key = c["test"]
        if key not in K_cache:
            K_cache[key] = find_K(c["xf"])
        K = K_cache[key]
        Nw = 2 * K + 1
        if c["shape"] == "scattered":
            t = np.sort(c["T"])
            assert np.all(r[t] == 0), "dữ liệu tại vị trí mất phải bằng 0"
        else:
            t = gap_from_zero_run(r, c["L"])
            if "start" in c:
                assert t[0] == c["start"], (t[0], c["start"])
        Nt = len(t)
        rho = Nt * Nw / N

        # Chân lý: bản filtered (đã giới hạn dải); với unfiltered so với bản gốc (đã trừ trung bình).
        x_true = c["xf"] if c["kind"] == "filtered" else c["xo"]
        # thành phần s trong B2(W) (kể cả bản filtered float32 cũng còn rò rỉ ~1e-8 ngoài W)
        s_band = P_W(x_true, K)
        # Kiểm tra dữ liệu ngoài T đúng là tín hiệu chân lý
        out_T = np.ones(N, bool); out_T[t] = False
        mism = np.max(np.abs(r[out_T] - x_true[out_T]))

        # Đại lượng lý thuyết
        A = gap_matrix(t, N, K)
        lam = np.linalg.eigvalsh(A)
        lam_max = lam[-1]
        q = np.sqrt(lam_max)                     # ||P_T P_W||
        C_q = 1 / (1 - q)                        # hệ số ổn định thật từ chứng minh
        C_th = 1 / (1 - np.sqrt(rho)) if rho < 1 else np.nan  # chặn của Định lý 4

        # Thuật toán (FFT, đúng công thức lặp)
        t0 = time.time()
        s_hat, n_run, it_conv, errs = alt_proj(r, t, K, truth_T=x_true[t])
        dt = time.time() - t0

        # Điểm bất động chính xác Qr: z = (I - A)^{-1} (P_W r)_T
        b = P_W(r, K)[t]
        z_star = np.linalg.solve(np.eye(Nt) - A, b)
        s_star = r.copy(); s_star[t] = z_star

        # Kiểm tra dạng thu gọn trùng với dạng FFT
        chk = reduced_iter(b, A, r[t], n_run, x_true[t], {n_run})
        eq_diff = np.max(np.abs(chk[n_run][1] - s_hat[t]))

        # Chạy dài ở dạng thu gọn để xem xu hướng
        rec = sorted(set(np.unique(np.logspace(0, np.log10(N_LONG), 400).astype(int))))
        long = reduced_iter(b, A, r[t], N_LONG, x_true[t], set(rec))
        curve_n = np.array(rec)
        curve_e = np.array([long[n][0] for n in rec]) / np.linalg.norm(x_true[t])

        # Sai số và kiểm chứng chặn ổn định (Định lý 4): ||s - Qr|| <= C ||n||
        noise = np.zeros(N); noise[out_T] = r[out_T] - s_band[out_T]
        lhs = np.linalg.norm(s_band - s_star)
        rhs_q = C_q * np.linalg.norm(noise)

        row = dict(
            test=c["test"], seed=c["seed"], shape=c["shape"], kind=c["kind"], reg=c["reg"],
            N=N, K=K, N_w=Nw, N_t=Nt, gap_start=int(t[0]), gap_ms=1000 * Nt / fs,
            rho=rho, norm_PTPW=q, lam_max=lam_max, one_minus_lam=1 - lam_max,
            C_theorem=C_th, C_q=C_q,
            iters=n_run, converged=it_conv is not None, runtime_s=dt,
            snr_zero=snr_db(x_true[t], np.zeros(Nt)),
            snr_lin=snr_db(x_true[t], linear_interp(r, t)[t]),
            snr_alt=snr_db(x_true[t], s_hat[t]),
            snr_exact=snr_db(x_true[t], z_star),
            snr_alt_1e6=snr_db(x_true[t], long[N_LONG][1]),
            relerr_alt=np.linalg.norm(s_hat[t] - x_true[t]) / np.linalg.norm(x_true[t]),
            noise_norm=np.linalg.norm(noise), err_s_Qr=lhs, bound_Cq_n=rhs_q,
            bound_ok=lhs <= rhs_q * (1 + 1e-9), data_mismatch=mism, fft_vs_reduced=eq_diff,
            band_leak=np.linalg.norm(c["xf"] - P_W(c["xf"], K)) / np.linalg.norm(c["xf"]),
            # chẩn đoán thêm
            snr_alt_band=snr_db(s_band[t], s_hat[t]),        # so với phần giới hạn dải s = P_W x
            snr_band_vs_x=snr_db(x_true[t], s_band[t]),      # s đã khác x bao nhiêu trên T
            rms_T_over_global=np.sqrt(np.mean(x_true[t] ** 2) / np.mean(x_true ** 2)),
            n_eig_gt_half=int(np.sum(lam > 0.5)),
            top_eigs=";".join(f"{v:.10f}" for v in lam[::-1][:8]),
        )
        rows.append(row)
        tag = f'{c["test"].replace(" ", "")}_s{c["seed"]}_{c["kind"]}_{c["reg"]}'.replace("s-", "s0")
        if c["shape"] == "scattered":
            tag = f'{c["test"].replace(" ", "")}_scat_{c["kind"]}_{c["reg"]}'
        curves[tag] = (curve_n, curve_e, errs / np.linalg.norm(x_true[t]))
        snapshots[tag] = dict(t=t, r=r, x=x_true, s_hat=s_hat, s_star=s_star, lin=linear_interp(r, t), fs=fs,
                              lam=lam)

        os.makedirs(c["out"], exist_ok=True)
        base = os.path.splitext(os.path.basename(c["path"]))[0]
        if base.startswith("damaged_"):          # tên tệp chưa đổi trong inputs_test2_scattered
            base = "D_notes_" + base[len("damaged_"):]
        wavfile.write(os.path.join(c["out"], base + "_recovered.wav"), fs, s_hat.astype(np.float32))
        print(f'{tag:40s} rho={rho:6.3f} q={q:.6f} 1-lam={1-lam_max:.2e} it={n_run:5d} conv={it_conv} '
              f'SNR zero/lin/alt/exact/1e6 = {row["snr_zero"]:.1f}/{row["snr_lin"]:.1f}/{row["snr_alt"]:.1f}/'
              f'{row["snr_exact"]:.1f}/{row["snr_alt_1e6"]:.1f} dB  bound {lhs:.2e}<= {rhs_q:.2e} '
              f'mism={mism:.1e} eq={eq_diff:.1e} leak={row["band_leak"]:.1e} {dt:.1f}s\n'
              f'{"":40s} SNR vs s={row["snr_alt_band"]:.1f} dB, s vs x on T={row["snr_band_vs_x"]:.1f} dB, '
              f'rmsT/rms={row["rms_T_over_global"]:.3f}, #eig>0.5={row["n_eig_gt_half"]}, top={row["top_eigs"][:60]}')

    # Ghi CSV
    keys = list(rows[0].keys())
    with open(os.path.join(ROOT, "Report", "results_section4.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    for out in sorted(set(c["out"] for c in cases)):
        sub = [r for r, c in zip(rows, cases) if c["out"] == out]
        with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(sub)

    np.savez_compressed(os.path.join(ROOT, "Code", "_curves.npz"),
                        **{k + "__n": v[0] for k, v in curves.items()},
                        **{k + "__e": v[1] for k, v in curves.items()},
                        **{k + "__fft": v[2] for k, v in curves.items()})
    make_figures(rows, curves, snapshots)


# ----------------------------------------------------------------------------
def make_figures(rows, curves, snaps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 2,
    })

    # Hình 1: hội tụ — sai số tương đối trên T theo số vòng lặp (Test 1 và Test 2 seed 1)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, (ttl, pre) in zip(axes, [("Test 1 (nốt D5)", "Test1_s0"), ("Test 2, seed 1 (chuỗi nốt)", "Test2_s1")]):
        for (kind, reg), col, ls, lab in [
            (("filtered", "within"), BLUE, "-", "filtered, within"),
            (("unfiltered", "within"), ORANGE, "--", "unfiltered, within"),
            (("filtered", "beyond"), AQUA, "-", "filtered, beyond"),
            (("unfiltered", "beyond"), YELLOW, "--", "unfiltered, beyond"),
        ]:
            n, e, _ = curves[f"{pre}_{kind}_{reg}"]
            ax.loglog(n, np.maximum(e, 1e-16), color=col, ls=ls, label=lab)
        ax.axvline(N_ITER, color=INK2, lw=0.8, ls=":")
        ax.set_title(ttl, fontsize=9, color=INK)
        ax.set_xlabel("số vòng lặp n")
    axes[0].set_ylabel(r"$\|s^{(n)}-x\|_T\,/\,\|x\|_T$")
    axes[1].legend(loc="center right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "convergence.pdf")); fig.savefig(os.path.join(FIG, "convergence.png"), dpi=200)
    plt.close(fig)

    # Hình 2: dạng sóng quanh đoạn mất (Test 2 seed 1)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
    for ax, tag, ttl in [
        (axes[0, 0], "Test2_s1_filtered_within", "filtered, within ($N_t=5$)"),
        (axes[0, 1], "Test2_s1_filtered_beyond", "filtered, beyond ($N_t=48$)"),
        (axes[1, 0], "Test2_s1_unfiltered_within", "unfiltered, within ($N_t=5$)"),
        (axes[1, 1], "Test2_s1_unfiltered_beyond", "unfiltered, beyond ($N_t=48$)"),
    ]:
        S = snaps[tag]; t = S["t"]; fs = S["fs"]
        pad = 60 if len(t) > 10 else 30
        idx = np.arange(t[0] - pad, t[-1] + pad + 1)
        ms = 1000 * (idx - t[0]) / fs
        ax.axvspan(0, 1000 * (len(t) - 1) / fs, color="#efefef", lw=0)
        ax.plot(ms, S["x"][idx], color=INK2, lw=1.2, label="tín hiệu thật")
        ax.plot(ms, S["lin"][idx], color=ORANGE, lw=1.2, ls=":", label="nội suy tuyến tính")
        ax.plot(ms, S["s_hat"][idx], color=BLUE, lw=1.6, ls="--", label=f"chiếu luân phiên ({N_ITER} vòng)")
        ax.set_title(ttl, fontsize=9, color=INK)
        ax.set_xlabel("thời gian từ đầu đoạn mất (ms)")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "waveform_gap.pdf")); fig.savefig(os.path.join(FIG, "waveform_gap.png"), dpi=200)
    plt.close(fig)

    # Hình 3: phổ trị riêng của P_T P_W P_T (Test 2 seed 1), dạng 1 - lambda_k
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for tag, col, mk, lab in [("Test2_s1_filtered_within", BLUE, "o", r"within: $N_t=5$, $\rho=0{,}63$"),
                              ("Test2_s1_filtered_beyond", ORANGE, "s", r"beyond: $N_t=48$, $\rho=6{,}04$")]:
        lam = snaps[tag]["lam"][::-1]
        k = np.arange(1, len(lam) + 1)
        ax.semilogy(k, 1 - lam, color=col, marker=mk, ms=4, lw=1.2, label=lab)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel(r"chỉ số $k$ (trị riêng giảm dần)")
    ax.set_ylabel(r"$1-\lambda_k$")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "eigenvalues.pdf")); fig.savefig(os.path.join(FIG, "eigenvalues.png"), dpi=200)
    plt.close(fig)

    # Hình 4: mất liền so với mất rải rác (Test 2, filtered)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    for tag, col, mk, lab in [("Test2_s1_filtered_beyond", BLUE, "s", "48 mẫu liền"),
                              ("Test2_scat_filtered_beyond", ORANGE, "o", "48 mẫu rải rác")]:
        lam = snaps[tag]["lam"][::-1]
        ax.plot(np.arange(1, len(lam) + 1), lam, color=col, marker=mk, ms=3.5, lw=1.2, label=lab)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel(r"chỉ số $k$ (trị riêng giảm dần)")
    ax.set_ylabel(r"$\lambda_k$ của $P_TP_WP_T$")
    ax.set_title("(a) Trị riêng, beyond", fontsize=9, color=INK)
    ax.legend(fontsize=7.5, loc="upper right")
    ax = axes[1]
    for tag, col, ls, lab in [("Test2_s1_filtered_within", BLUE, "--", "5 mẫu liền"),
                              ("Test2_s1_filtered_beyond", BLUE, "-", "48 mẫu liền"),
                              ("Test2_scat_filtered_within", ORANGE, "--", "5 mẫu rải rác"),
                              ("Test2_scat_filtered_beyond", ORANGE, "-", "48 mẫu rải rác")]:
        n, e, _ = curves[tag]
        ax.loglog(n, np.maximum(e, 1e-16), color=col, ls=ls, label=lab)
    ax.axvline(N_ITER, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("số vòng lặp n")
    ax.set_ylabel(r"$\|s^{(n)}-x\|_T\,/\,\|x\|_T$")
    ax.set_title("(b) Hội tụ, filtered", fontsize=9, color=INK)
    ax.legend(fontsize=7.5, loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "scattered.pdf")); fig.savefig(os.path.join(FIG, "scattered.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
