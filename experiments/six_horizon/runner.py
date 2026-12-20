
"""Six-horizon, per-patient benchmark on OhioT1DM and ShanghaiT1DM."""
import os, glob, math, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn
import sys
# the repository root, two levels up from experiments/six_horizon/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
torch.set_num_threads(2)

from research_config import HORIZONS_MIN, horizon_steps
from hybrid_models_v2 import (HorizonAwareResidualHybrid, TCNBranch, GRUBranch,
                              TransformerBranch, SinusoidalPositionalEncoding)
from tft_model import TemporalFusionTransformer
from clinical_losses import ClinicalMultiHorizonLoss, ClinicalLossConfig
import phase2_sequence_utils as seq
from clinical_metrics import full_metrics_row, time_lag_minutes

COHORT_2018 = {"559","563","570","575","588","591"}
OHIO_COMMON = ["Glucose","carbs_last_60min","bolus_last_60min","basal_rate"]
OHIO_MULTI  = OHIO_COMMON + ["HeartRate","Steps","accel_mean","accel_std","wearable_available"]
SH_COMMON   = ["glucose","carbs_event","insulin_bolus","insulin_basal"]

# ----------------------------------------------------------------- models
class SimpleRNN(nn.Module):
    def __init__(self, input_dim, cell="gru", hidden=56, layers=2, n_h=6, dropout=0.1):
        super().__init__()
        bi = cell == "bilstm"
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(input_dim, hidden, layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0, bidirectional=bi)
        self.head = nn.Linear(hidden * (2 if bi else 1), n_h)
    def forward(self, x):
        o, _ = self.rnn(x); return self.head(o[:, -1])

class TCNOnly(nn.Module):
    def __init__(self, input_dim, d=56, levels=3, n_h=6, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(input_dim, d)
        self.branch = TCNBranch(d, levels=levels, dropout=dropout)
        self.head = nn.Linear(d, n_h)
    def forward(self, x):
        # TCNBranch already pools to (B, d_model)
        return self.head(self.branch(self.proj(x)))

class TransformerOnly(nn.Module):
    def __init__(self, input_dim, d=56, heads=2, layers=1, n_h=6, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(input_dim, d)
        self.branch = TransformerBranch(d, heads=heads, layers=layers, dropout=dropout)
        self.head = nn.Linear(d, n_h)
    def forward(self, x):
        # TransformerBranch already attention-pools to (B, d_model)
        return self.head(self.branch(self.proj(x)))

class CRNN(nn.Module):
    """Li et al. 2020b, Table V: 1x4 convs 8/16/32 + maxpool 2, LSTM 64,
    dense 256/32, residual output (network predicts the change)."""
    def __init__(self, input_dim, n_h=6, dropout=0.1):
        super().__init__()
        layers, c = [], input_dim
        for f in (8, 16, 32):
            layers += [nn.Conv1d(c, f, 4, padding="same"), nn.ReLU(), nn.MaxPool1d(2, ceil_mode=True)]
            c = f
        self.cnn = nn.Sequential(*layers)
        self.rnn = nn.LSTM(c, 64, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, n_h))
    def forward(self, x):
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        o, _ = self.rnn(h)
        return x[:, -1:, 0] + self.fc(self.drop(o[:, -1]))

class CausalConv1d(nn.Conv1d):
    def __init__(self, ci, co, k, d=1):
        super().__init__(ci, co, k, dilation=d); self.pad = (k - 1) * d
    def forward(self, x):
        return super().forward(nn.functional.pad(x, (self.pad, 0)))

class GluNet(nn.Module):
    """Li et al. 2020a: 5 gated dilated causal layers 32/32/32/64/64,
    256-class label transform of the glucose change on a fixed 1.8 mg/dL grid."""
    is_classifier = True
    def __init__(self, input_dim, n_h=6, chans=(32,32,32,64,64), skip=64, bins=256):
        super().__init__()
        self.bins, self.n_h = bins, n_h
        self.inp = nn.Conv1d(input_dim, chans[0], 1)
        self.f, self.g, self.r, self.s, self.p = (nn.ModuleList() for _ in range(5))
        cin = chans[0]
        for i, c in enumerate(chans):
            self.f.append(CausalConv1d(cin, c, 2, 2**i)); self.g.append(CausalConv1d(cin, c, 2, 2**i))
            self.r.append(nn.Conv1d(c, c, 1)); self.s.append(nn.Conv1d(c, skip, 1))
            self.p.append(nn.Conv1d(cin, c, 1) if cin != c else nn.Identity()); cin = c
        self.out = nn.Sequential(nn.ReLU(), nn.Conv1d(skip, skip, 1), nn.ReLU(),
                                 nn.Conv1d(skip, n_h * bins, 1))
        self.register_buffer("grid_half", torch.ones(1))
    def set_grid(self, g_sd, bin_mgdl=1.8):
        self.grid_half.fill_((self.bins // 2) * bin_mgdl / g_sd)
    def logits(self, x):
        h = self.inp(x.transpose(1, 2)); sk = 0
        for f, g, r, s, p in zip(self.f, self.g, self.r, self.s, self.p):
            z = torch.tanh(f(h)) * torch.sigmoid(g(h)); sk = sk + s(z); h = p(h) + r(z)
        return self.out(sk)[:, :, -1].view(-1, self.n_h, self.bins)
    def centres(self):
        return torch.linspace(-1, 1, self.bins, device=self.grid_half.device) * self.grid_half
    def to_bins(self, d):
        return (((d / self.grid_half).clamp(-1, 1) + 1) / 2 * (self.bins - 1)).round().long()
    def forward(self, x):
        p = self.logits(x).softmax(-1)
        return x[:, -1:, 0] + (p * self.centres()[None, None]).sum(-1)


class WithGlucoseSkip(nn.Module):
    """Predict the CHANGE from the current glucose value instead of the level.

    CRNN and GluNet do this by construction (both papers), while the hybrid,
    TCN, Transformer, TFT and the plain RNNs predict the level. Comparing them
    directly confounds architecture with output parameterisation, so every
    level-predicting model is also run with this skip. Feature 0 is glucose and
    the target uses the same mean and SD, so the addition is valid in
    standardised space.
    """
    def __init__(self, inner):
        super().__init__(); self.inner = inner
    def forward(self, x):
        return x[:, -1:, 0] + self.inner(x)

def build(name, input_dim, n_h):
    if name == "LSTM":        return SimpleRNN(input_dim, "lstm", n_h=n_h)
    if name == "GRU":         return SimpleRNN(input_dim, "gru", n_h=n_h)
    if name == "BiLSTM":      return SimpleRNN(input_dim, "bilstm", n_h=n_h)
    if name == "TCN":         return TCNOnly(input_dim, n_h=n_h)
    if name == "Transformer": return TransformerOnly(input_dim, n_h=n_h)
    if name == "CRNN":        return CRNN(input_dim, n_h=n_h)
    if name == "GluNet":      return GluNet(input_dim, n_h=n_h)
    if name == "TFT":         return TemporalFusionTransformer(input_dim, d_model=56, heads=4,
                                                               horizons=HORIZONS_MIN)
    if name == "Hybrid":      return HorizonAwareResidualHybrid(input_dim, horizons=HORIZONS_MIN)
    if name.endswith("+skip"):
        return WithGlucoseSkip(build(name[:-5], input_dim, n_h))
    raise ValueError(name)

MODELS = ["Persistence","LSTM","GRU","BiLSTM","TCN","Transformer","CRNN","GluNet","TFT","Hybrid"]
SKIP_VARIANTS = [m + "+skip" for m in ["LSTM","GRU","BiLSTM","TCN","Transformer","TFT","Hybrid"]]
ALL_MODELS = MODELS + SKIP_VARIANTS


# ----------------------------------------------------------------- data
FEAT = os.environ.get("CGM_OHIO_FEATURES", "data/ohio_features")
SH_DIR = os.environ.get("CGM_SHANGHAI_DIR", "data/Shanghai_T1DM")

def ohio_patient(pid, cols):
    tr = pd.read_csv(f"{FEAT}/{pid}_training.csv", parse_dates=["Timestamp"])
    te = pd.read_csv(f"{FEAT}/{pid}_testing.csv", parse_dates=["Timestamp"])
    for d in (tr, te):
        d.rename(columns={"Timestamp": "timestamp"}, inplace=True)
    cut = int(len(tr) * 0.85)
    return tr.iloc[:cut].copy(), tr.iloc[cut:].copy(), te, "Glucose"

LONG_ACTING = ("glargine","detemir","degludec","lantus","levemir","tresiba","甘精","地特","德谷")

def _dose(v):
    if pd.isna(v): return 0.0
    if isinstance(v, (int, float, np.floating)): return float(v)
    import re
    m = re.findall(r"(\d+(?:\.\d+)?)", str(v))
    return float(sum(map(float, m))) if m else 0.0

def shanghai_patient(pid, cols):
    files = sorted(glob.glob(f"{SH_DIR}/{pid}_*.xls*"))
    frames = []
    for f in files:
        raw = pd.read_excel(f)
        raw.columns = [str(c).strip() for c in raw.columns]
        ts = pd.to_datetime(raw[raw.columns[0]], errors="coerce")
        cgm = pd.to_numeric(raw[raw.columns[1]], errors="coerce")
        d = pd.DataFrame({"timestamp": ts, "glucose": cgm}).dropna()
        d = d[(d.glucose >= 20) & (d.glucose <= 600)]
        d = d.drop_duplicates("timestamp").set_index("timestamp").sort_index()
        grid = pd.date_range(d.index.min(), d.index.max(), freq="15min")
        d = d.reindex(grid)
        def col(*keys):
            for c in raw.columns:
                lc = c.lower().replace(" ", "")
                if all(k in lc for k in keys): return c
            return None
        meal = col("dietary") or col("饮食")
        sc   = col("insulin", "s.c")
        cb   = col("csii", "bolus")
        cr   = col("csii", "basal")
        n = len(grid)
        carbs = np.zeros(n); bolus = np.zeros(n); basal = np.zeros(n)
        src = raw.copy(); src.index = ts.dt.round("15min")
        src = src[~src.index.duplicated()].reindex(grid)
        if meal is not None:
            carbs = src[meal].map(lambda v: 1.0 if isinstance(v, str) and v.strip() not in ("","nan","/","-") else 0.0).to_numpy()
        if sc is not None:
            for i, v in enumerate(src[sc].to_numpy()):
                dose = _dose(v)
                if dose <= 0: continue
                if isinstance(v, str) and any(k in v.lower() for k in LONG_ACTING):
                    basal[i:i+96] += dose / 96.0
                else:
                    bolus[i] += dose
        if cb is not None: bolus += src[cb].map(_dose).to_numpy()
        if cr is not None: basal += src[cr].map(_dose).to_numpy() * 15.0 / 60.0
        d["carbs_event"], d["insulin_bolus"], d["insulin_basal"] = carbs, bolus, basal
        d = d.reset_index().rename(columns={"index": "timestamp"})
        frames.append(d.dropna(subset=["glucose"]))
    df = pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy(), "glucose"


# ----------------------------------------------------------------- training
def sequences(df, cols, target, lookback, hsteps, step_min):
    return seq.build_sequences(df, cols, target, lookback, hsteps, step_min, "timestamp")

def fit_predict(name, Xtr, ytr, Xva, yva, Xte, mu, sd, g_mu, g_sd, loss_cfg=None,
                max_epochs=40, patience=7, bs=128, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    n_h = ytr.shape[1]
    if name == "Persistence":
        return np.repeat(Xte[:, -1:, 0] * g_sd + g_mu, n_h, axis=1)
    model = build(name, Xtr.shape[2], n_h)
    is_cls = getattr(model, "is_classifier", False)
    if is_cls: model.set_grid(g_sd)
    opt = (torch.optim.RMSprop(model.parameters(), lr=1e-3) if name == "CRNN"
           else torch.optim.Adam(model.parameters(), lr=1e-3))
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
    Xva_t, yva_t = torch.tensor(Xva), torch.tensor(yva)
    clinical = (ClinicalMultiHorizonLoss(g_mu, g_sd, loss_cfg) if loss_cfg is not None else None)
    best, best_state, bad = np.inf, None, 0
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), bs):
            j = perm[i:i+bs]
            opt.zero_grad()
            xb, yb = Xtr_t[j], ytr_t[j]
            if is_cls:
                logits = model.logits(xb)
                tgt = model.to_bins(yb - xb[:, -1:, 0])
                loss = nn.functional.cross_entropy(logits.flatten(0, 1), tgt.flatten())
            elif clinical is not None:
                loss = clinical(model(xb), yb, last_observed=xb[:, -1, 0])
            elif name == "CRNN":
                loss = (model(xb) - yb).abs().mean()
            else:
                loss = ((model(xb) - yb) ** 2).mean()
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = float(((model(Xva_t) - yva_t) ** 2).mean())
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xte), 1024):
            out.append(model(torch.tensor(Xte[i:i+1024])).numpy())
    return np.concatenate(out) * g_sd + g_mu


# ----------------------------------------------------------------- driver
def run_dataset(dataset, config, models=None, out_dir=None, loss_cfg=None, tag=None,
                patients=None, max_epochs=40):
    models = models or MODELS
    step_min = 5 if dataset == "OhioT1DM" else 15
    lookback = 24 if dataset == "OhioT1DM" else 12
    hsteps = horizon_steps(step_min)
    if dataset == "OhioT1DM":
        cols = OHIO_COMMON if config == "common" else OHIO_MULTI
        pats = patients or ["540","544","552","559","563","567","570","575","584","588","591","596"]
        loader = ohio_patient
    else:
        cols = SH_COMMON
        pats = patients or [str(p) for p in range(1001, 1013)]
        loader = shanghai_patient
    out_dir = out_dir or os.path.join(os.environ.get("CGM_RUNS_DIR", "runs"),
                                      f"{dataset}_{config}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "preds"), exist_ok=True)

    rows = []
    for pid in pats:
        t0 = time.time()
        tr, va, te, target = loader(pid, cols)
        Xtr, ytr, _ = sequences(tr, cols, target, lookback, hsteps, step_min)
        Xva, yva, _ = sequences(va, cols, target, lookback, hsteps, step_min)
        Xte, yte, mte = sequences(te, cols, target, lookback, hsteps, step_min)
        if min(len(Xtr), len(Xva), len(Xte)) < 30:
            print(f"  {pid}: too few windows ({len(Xtr)}/{len(Xva)}/{len(Xte)}), skipped", flush=True)
            continue
        mu = Xtr.reshape(-1, Xtr.shape[2]).mean(0); sd = Xtr.reshape(-1, Xtr.shape[2]).std(0)
        sd[sd < 1e-6] = 1.0
        g_mu, g_sd = float(mu[0]), float(sd[0])
        nz = lambda A: ((A - mu) / sd).astype(np.float32)
        Xtr_n, Xva_n, Xte_n = nz(Xtr), nz(Xva), nz(Xte)
        ytr_n = ((ytr - g_mu) / g_sd).astype(np.float32)
        yva_n = ((yva - g_mu) / g_sd).astype(np.float32)
        for name in models:
            pred = fit_predict(name, Xtr_n, ytr_n, Xva_n, yva_n, Xte_n,
                               mu, sd, g_mu, g_sd, loss_cfg=loss_cfg, max_epochs=max_epochs)
            label = name if tag is None else f"{name}__{tag}"
            np.savez_compressed(os.path.join(out_dir, "preds", f"{label}_{pid}.npz"),
                                y=yte.astype(np.float32), pred=pred.astype(np.float32),
                                t=mte["target_times"][:, 0].astype("datetime64[ns]").astype("int64")
                                   if isinstance(mte, dict) and "target_times" in mte else np.zeros(len(yte)))
            for j, h in enumerate(HORIZONS_MIN):
                yt, yp = yte[:, j], pred[:, j]
                ok = np.isfinite(yt) & np.isfinite(yp)
                if ok.sum() < 10: continue
                row = {"dataset": dataset, "feature_config": config, "model": label,
                       "patient": pid, "horizon": h, "n": int(ok.sum()),
                       "RMSE": float(np.sqrt(np.mean((yt[ok]-yp[ok])**2))),
                       "MAE": float(np.mean(np.abs(yt[ok]-yp[ok])))}
                row["MARD"] = float(100*np.mean(np.abs(yt[ok]-yp[ok])/yt[ok]))
                row["TimeLag_min"] = time_lag_minutes(yt[ok], yp[ok], step_min,
                                                      max_lag_samples=2*hsteps[j])
                from clinical_metrics import clarke_error_grid_distribution as ceg
                row.update({f"CEG_{k}": v for k, v in ceg(yt[ok], yp[ok]).items()})
                rows.append(row)
        print(f"  {pid}: {len(models)} models in {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    path = os.path.join(out_dir, "patientwise.csv")
    df.to_csv(path, index=False)
    print(f"{dataset}/{config}: {len(df)} rows -> {path}", flush=True)
    return df


# ----------------------------------------------------------------- CLI
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="Six-horizon, per-patient CGM forecasting benchmark.")
    ap.add_argument("--dataset", required=True, choices=["OhioT1DM", "ShanghaiT1DM"])
    ap.add_argument("--config", default="common", choices=["common", "multimodal"])
    ap.add_argument("--models", nargs="*", default=None,
                    help=f"subset of: {', '.join(sorted(ALL_MODELS))}")
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--loss", default=None,
                    help="clinical loss ablation key, e.g. shape_only")
    a = ap.parse_args(argv)

    loss_cfg, tag = None, None
    if a.loss:
        from clinical_losses import ABLATION_CONFIGS
        if a.loss not in ABLATION_CONFIGS:
            ap.error(f"unknown loss {a.loss!r}; choose from {sorted(ABLATION_CONFIGS)}")
        loss_cfg, tag = ABLATION_CONFIGS[a.loss], a.loss

    df = run_dataset(a.dataset, a.config, models=a.models, out_dir=a.out_dir,
                     loss_cfg=loss_cfg, tag=tag, patients=a.patients,
                     max_epochs=a.max_epochs)
    return 0 if len(df) else 1


if __name__ == "__main__":
    raise SystemExit(main())
