"""Clinical figures: actual vs predicted with glycaemic bands, and Clarke grids."""
import os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HYPO, HYPER = 70.0, 180.0
HORIZONS = (15, 30, 45, 60, 90, 120)

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def _bands(ax, ymax):
    ax.axhspan(0, HYPO, color="#fff3a6", zorder=0, lw=0)
    ax.axhspan(HYPER, ymax, color="#f9b4b4", zorder=0, lw=0)
    for v in (HYPO, HYPER):
        ax.axhline(v, color="#777", lw=0.6, ls=":", zorder=1)


def _pick_window(y, width, kind):
    """Index of the window richest in the requested phenomenon."""
    n = len(y)
    if n <= width:
        return 0, n
    best, best_i = -1, 0
    for i in range(0, n - width, max(1, width // 6)):
        w = y[i:i + width]
        if kind == "hypo":
            score = (w < HYPO).sum()
        elif kind == "hyper":
            score = (w > HYPER).sum()
        else:
            score = np.abs(np.diff(w)).sum()
        if score > best:
            best, best_i = score, i
    return best_i, best_i + width


def clinical_panel(pred_dir, model, dataset, out_path, step_min=5, hours=12):
    """One row per scenario, one column per horizon."""
    files = sorted(glob.glob(os.path.join(pred_dir, f"{model}_*.npz")))
    if not files:
        return None
    width = max(12, hours * 60 // step_min)
    scenarios = [("hypo", "Hypoglycaemia"), ("hyper", "Hyperglycaemia"), ("rapid", "Rapid change")]

    # choose, per scenario, the patient whose series shows it most
    chosen = {}
    for key, _ in scenarios:
        best, pick = -1, None
        for f in files:
            z = np.load(f)
            y = z["y"][:, 3] if z["y"].shape[1] > 3 else z["y"][:, 0]
            s = ((y < HYPO).sum() if key == "hypo"
                 else (y > HYPER).sum() if key == "hyper"
                 else np.abs(np.diff(y)).sum())
            if s > best:
                best, pick = s, f
        chosen[key] = pick

    fig, axes = plt.subplots(len(scenarios), len(HORIZONS),
                             figsize=(13.5, 6.2), sharey=True)
    ymax = 360
    for r, (key, label) in enumerate(scenarios):
        z = np.load(chosen[key])
        pid = os.path.basename(chosen[key]).rsplit("_", 1)[1].replace(".npz", "")
        for c, h in enumerate(HORIZONS):
            ax = axes[r, c]
            y, p = z["y"][:, c], z["pred"][:, c]
            i0, i1 = _pick_window(y, width, key)
            t = np.arange(i1 - i0) * step_min / 60.0
            _bands(ax, ymax)
            ax.plot(t, y[i0:i1], color="#1f3fff", lw=1.2, zorder=3)
            ax.plot(t, p[i0:i1], color="black", lw=1.0, ls="-", zorder=4)
            ax.set_ylim(0, ymax)
            ax.set_xlim(t.min(), t.max())
            if r == 0:
                ax.set_title(f"PH = {h} min", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{label}\npatient {pid}\nGlucose (mg/dL)", fontsize=8)
            if r == len(scenarios) - 1:
                ax.set_xlabel("Hours", fontsize=8)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[
        Line2D([], [], color="#1f3fff", lw=1.5, label="Actual CGM"),
        Line2D([], [], color="black", lw=1.5, label=f"Predicted ({model})"),
        Patch(color="#f9b4b4", label="Hyperglycaemia > 180 mg/dL"),
        Patch(color="white", ec="#999", label="Target range 70-180"),
        Patch(color="#fff3a6", label="Hypoglycaemia < 70 mg/dL")],
        loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(f"{dataset}: {model} forecasts across six horizons", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def clarke_zones(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    z = np.full(len(y), "B", dtype="<U1")
    A = (np.abs(p - y) <= 0.2 * y) | ((y < 70) & (p < 70))
    E = ((y >= 180) & (p <= 70)) | ((y <= 70) & (p >= 180))
    C = ((y >= 70) & (y <= 290) & (p >= y + 110)) | ((y >= 130) & (y <= 180) & (p <= (7/5)*y - 182))
    D = ((y >= 240) & (p >= 70) & (p <= 180)) | ((y <= 175/3) & (p >= 70) & (p <= 180)) | \
        ((y >= 175/3) & (y <= 70) & (p >= (6/5)*y))
    z[D] = "D"; z[C] = "C"; z[E] = "E"; z[A] = "A"
    return z


def _grid(ax):
    k = dict(color="black", lw=0.5)
    ax.plot([0, 400], [0, 400], ls=":", **k)
    ax.plot([0, 175/3], [70, 70], **k); ax.plot([175/3, 400/1.2], [70, 400], **k)
    ax.plot([70, 70], [84, 400], **k); ax.plot([0, 70], [180, 180], **k)
    ax.plot([70, 290], [180, 400], **k); ax.plot([70, 70], [0, 56], **k)
    ax.plot([70, 400], [56, 320], **k); ax.plot([180, 180], [0, 70], **k)
    ax.plot([180, 400], [70, 70], **k); ax.plot([240, 240], [70, 180], **k)
    ax.plot([240, 400], [180, 180], **k); ax.plot([130, 180], [0, 70], **k)
    ax.set_xlim(0, 400); ax.set_ylim(0, 400); ax.set_aspect("equal")


def clarke_panel(pred_dir, model, dataset, out_path):
    files = sorted(glob.glob(os.path.join(pred_dir, f"{model}_*.npz")))
    if not files:
        return None
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
    for ax, (j, h) in zip(axes.flat, enumerate(HORIZONS)):
        Y = np.concatenate([np.load(f)["y"][:, j] for f in files])
        P = np.concatenate([np.load(f)["pred"][:, j] for f in files])
        ok = np.isfinite(Y) & np.isfinite(P)
        Y, P = Y[ok], P[ok]
        z = clarke_zones(Y, P)
        ax.scatter(Y, P, s=1, lw=0, alpha=0.3, rasterized=True,
                   c=np.where(z == "A", "#257de0", np.where(z == "B", "#f47230", "#d62728")))
        _grid(ax)
        ax.set_title(f"PH {h} min   A+B {100*np.isin(z, ['A','B']).mean():.1f}%", fontsize=8)
        ax.tick_params(labelsize=6)
    fig.supxlabel("Reference CGM (mg/dL)", fontsize=9)
    fig.supylabel("Predicted (mg/dL)", fontsize=9)
    fig.suptitle(f"{dataset}: Clarke error grid, {model}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
