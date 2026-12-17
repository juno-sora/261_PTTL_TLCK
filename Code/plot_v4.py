"""
Hình hội tụ cho bản rút gọn thứ tư (Report/tieuluan_rutgon4.tex).

Dùng:  python Code/plot_v4.py "<thư mục TLCK>"
Cần chạy run_section4.py trước (tệp Code/_curves.npz).

Đầu ra (Report/figures/):
  v4_convergence   (a) hội tụ, filtered; (b) hội tụ, unfiltered (Test 1)  -> thân bài
Khác v2_theory: bỏ ô phổ trị riêng của P_T P_W P_T, chú giải chuyển sang ô (a).
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_section4 as rs
import plot_waveforms as pw   # dùng lại màu và rcParams


def fig_convergence():
    cur = np.load(os.path.join(rs.ROOT, "Code", "_curves.npz"))
    sty = {("contiguous", "within"): (pw.BLUE, "--"), ("contiguous", "beyond"): (pw.BLUE, "-"),
           ("scattered", "within"): (pw.ORANGE, "--"), ("scattered", "beyond"): (pw.ORANGE, "-")}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    for ax, kind, ttl in [(axes[0], "filtered", "(a) hội tụ, filtered"),
                          (axes[1], "unfiltered", "(b) hội tụ, unfiltered")]:
        for (shape, reg), (col, ls) in sty.items():
            tag = f"Test1_scat_{kind}_{reg}" if shape == "scattered" else f"Test1_s0_{kind}_{reg}"
            n, e = cur[tag + "__n"], cur[tag + "__e"]
            ax.loglog(n, np.maximum(e, 1e-16), color=col, ls=ls, lw=1.4, label=f"{shape}, {reg}")
        ax.axvline(rs.N_ITER, color=pw.INK2, lw=0.8, ls=":")
        ax.set_xlabel("số vòng lặp $n$", fontsize=7.5)
        ax.set_title(ttl, fontsize=8)
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel(r"$\|s^{(n)}-x\|_T\,/\,\|x\|_T$", fontsize=7.5)
    axes[0].legend(fontsize=6.3, loc="center right")
    fig.tight_layout(w_pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(rs.FIG, f"v4_convergence.{ext}"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_convergence()
    print("done")
