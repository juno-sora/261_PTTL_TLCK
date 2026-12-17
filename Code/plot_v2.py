"""
Hình cho bản rút gọn thứ hai (Report/tieuluan_rutgon2.tex).

Dùng:  python Code/plot_v2.py "<thư mục TLCK>"
Cần chạy run_section4.py trước (tệp *_recovered.wav, results_section4.csv, Code/_curves.npz).

Đầu ra (Report/figures/):
  wave_contig_Test2          dạng sóng đầy đủ của Test 2 (vị trí đoạn mất thứ nhất), không ghi seed  -> phụ lục
  v2_wave_contig             dạng sóng gọn, đoạn mất liền: 2 bài test x 4 trường hợp                -> thân bài
  v2_wave_scat               dạng sóng gọn, mẫu mất rải rác: 2 bài test x 4 trường hợp               -> thân bài
  v2_theory                  (a) trị riêng của P_T P_W P_T, (b)-(c) hội tụ (Test 1)                  -> thân bài
Nhãn trường hợp dùng tiếng Anh (within/beyond, filtered/unfiltered, contiguous/scattered),
tên phương pháp dùng tiếng Việt (chiếu luân phiên, nội suy tuyến tính), thống nhất với bài viết.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_section4 as rs
import plot_waveforms as pw

FIG = rs.FIG
BLUE, ORANGE, AQUA, YELLOW = pw.BLUE, pw.ORANGE, pw.AQUA, "#f2a600"
INK, INK2, SHADE = pw.INK, pw.INK2, pw.SHADE
CASES = [("filtered", "within"), ("filtered", "beyond"), ("unfiltered", "within"), ("unfiltered", "beyond")]
TESTS = [("Test 1", "-", "Test 1\n(nốt D5)"), ("Test 2", "1", "Test 2\n(chuỗi nốt)")]


def res(test, seed, shape, kind, reg):
    return pw.RES[(test, seed, shape, kind, reg)]


def snr_badge(ax, r):
    """Hai số SNR_T màu: xanh = chiếu luân phiên, cam = nội suy tuyến tính."""
    ax.text(0.02, 0.97, f"{pw.vn(r['snr_alt'])} dB", transform=ax.transAxes, ha="left", va="top",
            fontsize=7, color=BLUE, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.text(0.98, 0.97, f"{pw.vn(r['snr_lin'])} dB", transform=ax.transAxes, ha="right", va="top",
            fontsize=7, color=ORANGE, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=200)
    plt.close(fig)


def legend_items(scattered=False):
    if scattered:
        return [Line2D([], [], color=INK2, lw=1.1, marker=".", ms=3, label="tín hiệu thật $x$"),
                Line2D([], [], color=AQUA, lw=0.9, ls="-.", label=r"$P_Wx$ (unfiltered)"),
                Line2D([], [], ls="none", marker="o", mfc="none", color=INK, label="giá trị thật tại mẫu mất"),
                Line2D([], [], ls="none", marker="^", color=ORANGE, label="nội suy tuyến tính"),
                Line2D([], [], ls="none", marker="x", mew=1.6, color=BLUE, label="chiếu luân phiên")]
    return [Line2D([], [], color=INK2, lw=1.3, label="tín hiệu thật $x$"),
            Line2D([], [], color=AQUA, lw=1.0, ls="-.", label=r"$P_Wx$ (unfiltered)"),
            Line2D([], [], color=ORANGE, lw=1.2, ls=":", label="nội suy tuyến tính"),
            Line2D([], [], color=BLUE, lw=1.5, ls="--", label="chiếu luân phiên (khi dừng)")]


# ----------------------------------------------------------------------------
def fig_contig_compact(cases, Kmap, fs):
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.45))
    for i, (test, seed, lab) in enumerate(TESTS):
        sub = {(c["kind"], c["reg"]): c for c in cases
               if c["test"] == test and c["seed"] == seed and c["shape"] == "contiguous"}
        for j, (kind, reg) in enumerate(CASES):
            ax = axes[i, j]
            S = pw.load_case(sub[(kind, reg)], Kmap[test]); t = S["t"]
            pad = 50 if len(t) > 10 else 16
            idx = np.arange(t[0] - pad, t[-1] + pad + 1)
            ms = 1000 * (idx - t[0]) / fs
            ax.axvspan(-500 / fs, 1000 * (len(t) - 0.5) / fs, color=SHADE, lw=0)
            ax.plot(ms, S["x"][idx], color=INK2, lw=1.2)
            if S["s_band"] is not None:
                ax.plot(ms, S["s_band"][idx], color=AQUA, lw=0.9, ls="-.")
            ax.plot(ms, S["lin"][idx], color=ORANGE, lw=1.1, ls=":")
            ax.plot(ms, S["s_hat"][idx], color=BLUE, lw=1.4, ls="--")
            ax.tick_params(labelsize=6.5)
            pw.sci_y(ax, 6)
            snr_badge(ax, res(test, seed, "contiguous", kind, reg))
            if i == 0:
                ax.set_title(f"{kind}, {reg}\n($N_t={len(t)}$)", fontsize=7.5)
            if i == 1:
                ax.set_xlabel("ms từ đầu đoạn mất", fontsize=7, labelpad=1)
            if j == 0:
                ax.set_ylabel(lab, fontsize=7.5)
    fig.legend(handles=legend_items(), loc="lower center", ncol=4, fontsize=6.8, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.89, bottom=0.18, hspace=0.32, wspace=0.42)
    save(fig, "v2_wave_contig")


def fig_scat_compact(cases, Kmap, fs, half=10):
    """Mỗi ô: ±half mẫu quanh một mẫu mất đại diện = mẫu có sai số của chiếu luân phiên ở mức trung vị."""
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.45))
    for i, (test, _, lab) in enumerate(TESTS):
        sub = {(c["kind"], c["reg"]): c for c in cases if c["test"] == test and c["shape"] == "scattered"}
        for j, (kind, reg) in enumerate(CASES):
            ax = axes[i, j]
            S = pw.load_case(sub[(kind, reg)], Kmap[test]); t = S["t"]
            err = np.abs(S["s_hat"][t] - S["x"][t])
            k = int(np.argsort(err)[len(err) // 2])
            p = t[k]
            idx = np.arange(p - half, p + half + 1); rel = idx - p
            ax.axvspan(-0.5, 0.5, color=SHADE, lw=0)
            ax.plot(rel, S["x"][idx], color=INK2, lw=1.0, marker=".", ms=2.5)
            if S["s_band"] is not None:
                ax.plot(rel, S["s_band"][idx], color=AQUA, lw=0.9, ls="-.")
            ax.plot([0], [S["lin"][p]], ls="none", marker="^", ms=5, color=ORANGE)
            ax.plot([0], [S["s_hat"][p]], ls="none", marker="x", ms=6, mew=1.6, color=BLUE)
            ax.plot([0], [S["x"][p]], ls="none", marker="o", ms=5.5, mfc="none", mew=1.1, color=INK)
            ax.set_xlim(-half, half); ax.set_xticks([-10, 0, 10])
            ax.tick_params(labelsize=6.5)
            pw.sci_y(ax, 6)
            snr_badge(ax, res(test, "2026", "scattered", kind, reg))
            if i == 0:
                ax.set_title(f"{kind}, {reg}\n$N_t={len(t)}$; mẫu {pw.thin(p)}", fontsize=7.5)
            else:
                ax.set_title(f"mẫu {pw.thin(p)}", fontsize=6.8, color=INK2, loc="right")
            if i == 1:
                ax.set_xlabel("mẫu, tính từ mẫu mất", fontsize=7, labelpad=1)
            if j == 0:
                ax.set_ylabel(lab, fontsize=7.5)
    fig.legend(handles=legend_items(True), loc="lower center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.18, hspace=0.42, wspace=0.42)
    save(fig, "v2_wave_scat")


def fig_theory(cases, Kmap):
    """(a) trị riêng; (b) hội tụ filtered; (c) hội tụ unfiltered. Test 1. Xanh = contiguous, cam = scattered;
    nét đứt = within, nét liền = beyond."""
    cur = np.load(os.path.join(rs.ROOT, "Code", "_curves.npz"))
    K = Kmap["Test 1"]
    sty = {("contiguous", "within"): (BLUE, "--", "o"), ("contiguous", "beyond"): (BLUE, "-", "s"),
           ("scattered", "within"): (ORANGE, "--", "o"), ("scattered", "beyond"): (ORANGE, "-", "s")}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
    ax = axes[0]
    for c in cases:
        if c["test"] != "Test 1" or c["kind"] != "filtered":
            continue
        _, r = rs.read(c["path"])
        t = np.sort(c["T"]) if c["shape"] == "scattered" else rs.gap_from_zero_run(r, c["L"])
        lam = np.linalg.eigvalsh(rs.gap_matrix(t, len(r), K))[::-1]
        col, ls, mk = sty[(c["shape"], c["reg"])]
        ax.plot(np.arange(1, len(lam) + 1), lam, color=col, ls=ls, lw=1.0, marker=mk, ms=2.8,
                label=f"{c['shape']}, {c['reg']}")
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel(r"chỉ số $k$", fontsize=7.5)
    ax.set_title(r"(a) trị riêng $\lambda_k$ của $A$", fontsize=8)
    ax.legend(fontsize=6.3, loc="center right")
    for ax, kind, ttl in [(axes[1], "filtered", "(b) hội tụ, filtered"),
                          (axes[2], "unfiltered", "(c) hội tụ, unfiltered")]:
        for (shape, reg), (col, ls, _) in sty.items():
            tag = f"Test1_scat_{kind}_{reg}" if shape == "scattered" else f"Test1_s0_{kind}_{reg}"
            n, e = cur[tag + "__n"], cur[tag + "__e"]
            ax.loglog(n, np.maximum(e, 1e-16), color=col, ls=ls, lw=1.4)
        ax.axvline(rs.N_ITER, color=INK2, lw=0.8, ls=":")
        ax.set_xlabel("số vòng lặp $n$", fontsize=7.5)
        ax.set_title(ttl, fontsize=8)
    axes[1].set_ylabel(r"$\|s^{(n)}-x\|_T\,/\,\|x\|_T$", fontsize=7.5)
    for ax in axes:
        ax.tick_params(labelsize=6.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, "v2_theory")


def main():
    fs, cases = rs.build_cases()
    Kmap = {}
    for c in cases:
        if c["test"] not in Kmap:
            Kmap[c["test"]] = rs.find_K(c["xf"])
    pw.fig_contiguous(cases, Kmap, fs, "Test 2", "1", "wave_contig_Test2", "Test 2 (chuỗi nốt)")
    fig_contig_compact(cases, Kmap, fs)
    fig_scat_compact(cases, Kmap, fs)
    fig_theory(cases, Kmap)
    print("done")


if __name__ == "__main__":
    main()
