"""
Vẽ dạng sóng cho TẤT CẢ các trường hợp thử nghiệm (24 đầu vào).

Dùng:  python Code/plot_waveforms.py "<thư mục TLCK>"
Cần chạy run_section4.py trước: tín hiệu khôi phục được đọc từ các tệp *_recovered.wav trong Output,
SNR ghi trên hình lấy từ Report/results_section4.csv (cùng số liệu với các bảng trong tiểu luận).

Đầu ra (Report/figures/):
  wave_contig_Test1, wave_contig_Test2_s1, wave_contig_Test2_s2, wave_contig_Test2_s3  (.pdf/.png)
  wave_scat_Test1, wave_scat_Test2                                                       (.pdf/.png)
"""
import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_section4 as rs   # dùng lại cách đọc dữ liệu, bộ lọc P_W, nội suy tuyến tính

ROOT, FIG = rs.ROOT, rs.FIG

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#ececec"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.titlesize": 8.5,
})

RES = {}
with open(os.path.join(ROOT, "Report", "results_section4.csv"), encoding="utf-8") as _f:
    for _r in csv.DictReader(_f):
        RES[(_r["test"], _r["seed"], _r["shape"], _r["kind"], _r["reg"])] = _r


def vn(v):
    return f"{float(v):.1f}".replace(".", ",")


def snr_text(c):
    r = RES[(c["test"], c["seed"], c["shape"], c["kind"], c["reg"])]
    return f"SNR: lặp {vn(r['snr_alt'])} dB ({r['iters']} vòng), nội suy {vn(r['snr_lin'])} dB"


def thin(n):
    return f"{n:,}".replace(",", " ")


def recovered_path(c):
    base = os.path.splitext(os.path.basename(c["path"]))[0]
    if base.startswith("damaged_"):
        base = "D_notes_" + base[len("damaged_"):]
    return os.path.join(c["out"], base + "_recovered.wav")


def load_case(c, K):
    _, r = rs.read(c["path"])
    _, s_hat = rs.read(recovered_path(c))
    t = np.sort(c["T"]) if c["shape"] == "scattered" else rs.gap_from_zero_run(r, c["L"])
    x = c["xf"] if c["kind"] == "filtered" else c["xo"]
    return dict(t=t, r=r, x=x, s_hat=s_hat, lin=rs.linear_interp(r, t),
                s_band=rs.P_W(x, K) if c["kind"] == "unfiltered" else None)


def overview(ax, x, fs, marks, title):
    """Toàn bộ bản ghi (bao hình biên độ) và vị trí các chỗ mất."""
    n = len(x); step = 400
    m = n // step
    xx = x[:m * step].reshape(m, step)
    tt = (np.arange(m) * step + step / 2) / fs
    ax.fill_between(tt, xx.min(1), xx.max(1), color="#b9b9b9", lw=0)
    ymax = np.abs(x).max()
    for pos, col in marks:
        for p in np.atleast_1d(pos):
            ax.axvline(p / fs, color=col, lw=0.9)
    ax.set_ylim(-1.05 * ymax, 1.05 * ymax)
    ax.set_xlim(0, n / fs)
    ax.set_xlabel("thời gian (s)", labelpad=1)
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.grid(False)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def sci_y(ax, size=7):
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.yaxis.get_offset_text().set_fontsize(size)


# ----------------------------------------------------------------------------
def fig_contiguous(cases, Kmap, fs, test, seed, fname, title):
    sub = {(c["kind"], c["reg"]): c for c in cases
           if c["test"] == test and c["seed"] == seed and c["shape"] == "contiguous"}
    D = {k: load_case(c, Kmap[test]) for k, c in sub.items()}
    fig = plt.figure(figsize=(7.2, 6.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.45, 1, 1], hspace=0.72, wspace=0.2)
    ax0 = fig.add_subplot(gs[0, :])
    tw, tb = D[("filtered", "within")]["t"], D[("filtered", "beyond")]["t"]
    overview(ax0, sub[("filtered", "within")]["xf"], fs, [(tw[0], ORANGE), (tb[0], BLUE)],
             f"{title}: toàn bộ bản ghi. Cam: đoạn within (mẫu {thin(tw[0])}); "
             f"xanh: đoạn beyond (mẫu {thin(tb[0])})")
    for i, kind in enumerate(["filtered", "unfiltered"]):
        for j, reg in enumerate(["within", "beyond"]):
            ax = fig.add_subplot(gs[1 + i, j])
            S = D[(kind, reg)]; t = S["t"]
            pad = 60 if len(t) > 10 else 20
            idx = np.arange(t[0] - pad, t[-1] + pad + 1)
            ms = 1000 * (idx - t[0]) / fs
            ax.axvspan(-500 / fs, 1000 * (len(t) - 0.5) / fs, color=SHADE, lw=0)
            ax.plot(ms, S["x"][idx], color=INK2, lw=1.3)
            if S["s_band"] is not None:
                ax.plot(ms, S["s_band"][idx], color=AQUA, lw=1.0, ls="-.")
            ax.plot(ms, S["lin"][idx], color=ORANGE, lw=1.2, ls=":")
            ax.plot(ms, S["s_hat"][idx], color=BLUE, lw=1.5, ls="--")
            ax.set_title(f"{kind}, {reg} ($N_t={len(t)}$)\n{snr_text(sub[(kind, reg)])}", fontsize=8)
            ax.set_xlabel("thời gian từ đầu đoạn mất (ms)", labelpad=1)
            sci_y(ax)
    leg = [Line2D([], [], color=INK2, lw=1.3, label="tín hiệu thật $x$"),
           Line2D([], [], color=AQUA, lw=1.0, ls="-.", label=r"phần giới hạn dải $P_Wx$ (unfiltered)"),
           Line2D([], [], color=ORANGE, lw=1.2, ls=":", label="nội suy tuyến tính"),
           Line2D([], [], color=BLUE, lw=1.5, ls="--", label="chiếu luân phiên (khi dừng)")]
    fig.legend(handles=leg, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.955, bottom=0.1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{fname}.{ext}"), dpi=200)
    plt.close(fig)


def pick(t, k):
    """Chọn k mẫu mất cách đều nhau theo thứ tự (within: dùng cả 5)."""
    if len(t) <= k:
        return list(range(len(t)))
    return list(np.round(np.linspace(0, len(t) - 1, k)).astype(int))


def fig_scattered(cases, Kmap, fs, test, fname, title, ncol=5, half=12):
    sub = {(c["kind"], c["reg"]): c for c in cases if c["test"] == test and c["shape"] == "scattered"}
    D = {k: load_case(c, Kmap[test]) for k, c in sub.items()}
    fig = plt.figure(figsize=(7.2, 9.4))
    sfs = fig.subfigures(6, 1, height_ratios=[0.78, 1, 1, 1, 1, 0.22], hspace=0.0)
    ax0 = sfs[0].subplots()
    tw, tb = D[("filtered", "within")]["t"], D[("filtered", "beyond")]["t"]
    overview(ax0, sub[("filtered", "within")]["xf"], fs, [(tb, BLUE), (tw, ORANGE)],
             f"{title}: toàn bộ bản ghi. Vạch cam: 5 mẫu mất within; vạch xanh: 48 mẫu mất beyond")
    sfs[0].subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.3)
    for i, (kind, reg) in enumerate([("filtered", "within"), ("filtered", "beyond"),
                                     ("unfiltered", "within"), ("unfiltered", "beyond")]):
        sf = sfs[1 + i]
        S = D[(kind, reg)]; t = S["t"]
        sel = pick(t, ncol)
        axs = sf.subplots(1, ncol)
        sf.suptitle(f"{kind}, {reg} ($N_t={len(t)}$).  {snr_text(sub[(kind, reg)])} (tính trên cả $T$)",
                    fontsize=8.5, color=INK, y=0.995)
        for ax, k in zip(axs, sel):
            p = t[k]
            idx = np.arange(p - half, p + half + 1)
            rel = idx - p
            ax.axvspan(-0.5, 0.5, color=SHADE, lw=0)
            ax.plot(rel, S["x"][idx], color=INK2, lw=1.1, marker=".", ms=2.5)
            if S["s_band"] is not None:
                ax.plot(rel, S["s_band"][idx], color=AQUA, lw=0.9, ls="-.")
            ax.plot([0], [S["lin"][p]], ls="none", marker="^", ms=5, color=ORANGE)
            ax.plot([0], [S["s_hat"][p]], ls="none", marker="x", ms=6, mew=1.6, color=BLUE)
            ax.plot([0], [S["x"][p]], ls="none", marker="o", ms=5, mfc="none", mew=1.1, color=INK)
            ax.set_xlim(-half, half)
            ax.set_xticks([-10, 0, 10])
            ax.tick_params(labelsize=6.5)
            sci_y(ax, 6)
            ax.set_title(f"mẫu {thin(p)} ({k + 1}/{len(t)})", fontsize=7, color=INK2)
        sf.subplots_adjust(left=0.08, right=0.98, top=0.73, bottom=0.12, wspace=0.42)
    leg = [Line2D([], [], color=INK2, lw=1.1, marker=".", ms=3, label="tín hiệu thật $x$"),
           Line2D([], [], color=AQUA, lw=0.9, ls="-.", label=r"$P_Wx$ (unfiltered)"),
           Line2D([], [], ls="none", marker="o", mfc="none", color=INK, label="giá trị thật tại mẫu mất"),
           Line2D([], [], ls="none", marker="^", color=ORANGE, label="nội suy tuyến tính"),
           Line2D([], [], ls="none", marker="x", mew=1.6, color=BLUE, label="chiếu luân phiên")]
    sfs[5].legend(handles=leg, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    sfs[5].text(0.5, 0.75, "trục hoành: chỉ số mẫu tính từ mẫu bị mất (0 = mẫu mất, vùng xám)",
                ha="center", fontsize=7.5, color=INK2)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{fname}.{ext}"), dpi=200)
    plt.close(fig)


def main():
    fs, cases = rs.build_cases()
    Kmap = {}
    for c in cases:
        if c["test"] not in Kmap:
            Kmap[c["test"]] = rs.find_K(c["xf"])
    fig_contiguous(cases, Kmap, fs, "Test 1", "-", "wave_contig_Test1", "Test 1 (nốt D5)")
    for s in ["1", "2", "3"]:
        fig_contiguous(cases, Kmap, fs, "Test 2", s, f"wave_contig_Test2_s{s}", f"Test 2, seed {s}")
    fig_scattered(cases, Kmap, fs, "Test 1", "wave_scat_Test1", "Test 1 (nốt D5)")
    fig_scattered(cases, Kmap, fs, "Test 2", "wave_scat_Test2", "Test 2 (chuỗi nốt)")
    print("done")


if __name__ == "__main__":
    main()
