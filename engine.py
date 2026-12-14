"""
engine.py: forecasters + regime-conditioned conformal calibration + continual (walk-forward) learning.

OnlineSystem.step(df, t) is the ONLY place where time moves forward. The same call is used by:
  - the historical walk-forward backtest (run_experiment.py)
  - the live daily loop (live.py)
so what you evaluate in the paper is exactly what runs live.

What "keeps learning" means here (two mechanisms):
  1. Every `retrain_every` days the forecaster is re-fit on an EXPANDING window of labelled data
     (torch backend: warm-started fine-tune), and regime thresholds are re-fit on that window.
  2. Every day, each prediction whose 5-day outcome has just become known adds its nonconformity score
     to the calibration buffer of its regime, so the intervals adapt immediately between retrains.

Calibration data is never used to train the model (chronological train -> embargo -> calibration).
"""
from collections import deque
import numpy as np
import pandas as pd
from scipy.stats import norm
from data_pipeline import apply_regimes, fit_regime_thresholds

FEATS = ["ret", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5", "rv20", "other_ret", "other_rv20", "corr60"]
QS = (0.1, 0.5, 0.9)


# ------------------------------------------------------------------ forecasters
class GBMForecaster:
    """Quantile gradient boosting. Fast, CPU-only: used for tests and as a strong tabular baseline."""
    min_pos = 0

    def fit(self, df, pos):
        from sklearn.ensemble import HistGradientBoostingRegressor as H
        X, y = df[FEATS].iloc[pos].values, df["y"].iloc[pos].values * 100
        self.m = {q: H(loss="quantile", quantile=q, max_iter=150, learning_rate=0.05, max_depth=3,
                       min_samples_leaf=40, random_state=0).fit(X, y) for q in QS}

    def predict(self, df, pos, regimes=None):
        X = df[FEATS].iloc[pos].values
        return np.sort(np.column_stack([self.m[q].predict(X) for q in QS]) / 100, axis=1)


class TorchForecaster:
    """Neural quantile forecaster (P10/P50/P90, pinball loss, warm-start on retrain).
    arch="cnn_tf": CNN + shallow Transformer.  arch="lstm": single-layer LSTM."""
    CH = ["ret", "other_ret", "rv20", "other_rv20", "corr60"]

    def __init__(self, arch="cnn_tf", L=30, epochs=25, ft_epochs=6, lr=1e-3, d=32, seed=0):
        self.arch, self.L, self.epochs, self.ft_epochs = arch, L, epochs, ft_epochs
        self.lr, self.d, self.seed = lr, d, seed
        self.net, self.min_pos = None, L - 1

    def _x(self, df, pos):
        arr = ((df[self.CH].values - self.mu) / self.sd).astype(np.float32)
        return np.stack([arr[p - self.L + 1:p + 1] for p in pos])

    def _build(self, nn):
        C, d, arch = len(self.CH), self.d, self.arch

        class CNNTF(nn.Module):
            def __init__(s):
                super().__init__()
                s.conv = nn.Sequential(nn.Conv1d(C, d, 3, padding=1), nn.GELU(), nn.Conv1d(d, d, 3, padding=1), nn.GELU())
                s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 2, 64, 0.1, batch_first=True), 1)
                s.head = nn.Linear(d, 3)

            def forward(s, x):
                z = s.conv(x.transpose(1, 2)).transpose(1, 2)
                return s.head(s.enc(z).mean(1))

        class LSTMNet(nn.Module):
            def __init__(s):
                super().__init__()
                s.rnn = nn.LSTM(C, d, batch_first=True)
                s.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, 3))

            def forward(s, x):
                o, _ = s.rnn(x)
                return s.head(o[:, -1])
        return CNNTF() if arch == "cnn_tf" else LSTMNet()

    def fit(self, df, pos):
        import torch, torch.nn as nn
        torch.manual_seed(self.seed)
        first = self.net is None
        if first:
            self.mu, self.sd = df[self.CH].iloc[pos].mean().values, df[self.CH].iloc[pos].std().values + 1e-9
            self.net = self._build(nn)
        X = torch.tensor(self._x(df, pos))
        Y = torch.tensor((df["y"].iloc[pos].values * 100).astype(np.float32))
        qs = torch.tensor(QS, dtype=torch.float32)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr if first else self.lr / 3)
        self.net.train()
        for _ in range(self.epochs if first else self.ft_epochs):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), 64):
                b = perm[i:i + 64]
                e = Y[b].unsqueeze(1) - self.net(X[b])
                loss = torch.maximum(qs * e, (qs - 1) * e).mean()
                opt.zero_grad(); loss.backward(); opt.step()

    def predict(self, df, pos, regimes=None):
        import torch
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor(self._x(df, pos))).numpy() / 100
        return np.sort(out, axis=1)


class GARCHForecaster:
    """GARCH(1,1) with Student-t innovations on the target market's daily returns (classical econometric
    baseline; ignores cross-market features). Quantiles of the h-day cumulative return come from simulation.
    Parameters are re-estimated on retrain; the conditional variance is filtered forward with fixed params."""
    min_pos = 0

    def __init__(self, h=5, sims=400):
        self.h, self.sims = h, sims

    def fit(self, df, pos):
        from arch import arch_model
        r = df["ret"].values[pos] * 100
        self.res = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", update_freq=0)
        self.params = self.res.params

    def predict(self, df, pos, regimes=None):
        from arch import arch_model
        pos = np.asarray(pos)
        lo, hi = int(pos.min()), int(pos.max())
        r = df["ret"].values[:hi + 1] * 100
        m = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(self.params)
        rs, nu = np.random.RandomState(12345), float(self.params["nu"])
        rng = lambda size: rs.standard_t(nu, size) * np.sqrt((nu - 2) / nu)   # standardised Student-t, fixed seed
        fc = m.forecast(horizon=self.h, start=lo, method="simulation", simulations=self.sims, reindex=False, rng=rng)
        cum = fc.simulations.values.sum(axis=2) / 100            # (origins, sims) cumulative h-day return
        q = np.quantile(cum, QS, axis=1).T                         # (origins, 3)
        return np.sort(q[pos - lo], axis=1)


class EnsembleForecaster:
    """Role-aware ensemble. Quantiles are combined level-by-level with weights that
      (a) start from each member's pinball loss on the held-out calibration window, and
      (b) keep updating online as each 5-day outcome resolves,
      (c) are tracked PER VOLATILITY REGIME (shrunk 50/50 toward the global weights when a regime has few samples),
    so e.g. GARCH can dominate in high volatility while the neural nets dominate in calm markets, if the data say so."""

    def __init__(self, members, window=250, min_regime_n=40, power=3.0):
        self.names = [n for n, _ in members]
        self.members = [m for _, m in members]
        self.min_pos = max(m.min_pos for m in self.members)
        self.window, self.min_regime_n, self.power = window, min_regime_n, power
        self.reset_losses()
        self.last_w = None

    def reset_losses(self):
        from collections import deque
        self.loss = {"ALL": deque(maxlen=self.window)}      # entries: np.array(M) of mean pinball loss
        self.loss_reg = {}

    def fit(self, df, pos):
        for m in self.members:
            m.fit(df, pos)

    @staticmethod
    def _pinball(P, y):                                      # P (n,3), y (n,) -> (n,)
        e = y[:, None] - P
        qs = np.array(QS)[None, :]
        return np.maximum(qs * e, (qs - 1) * e).mean(axis=1)

    def member_preds(self, df, pos, regimes=None):
        return np.stack([m.predict(df, pos, regimes) for m in self.members], axis=1)   # (n, M, 3)

    def init(self, df, cal, y, regimes):
        """Called right after (re)training: seed the loss windows from the calibration rows."""
        self.reset_losses()
        MP = self.member_preds(df, cal)
        L = np.stack([self._pinball(MP[:, k, :], y) for k in range(len(self.members))], axis=1)   # (n, M)
        for row, reg in zip(L, regimes):
            self.loss["ALL"].append(row)
            self.loss_reg.setdefault(reg, __import__("collections").deque(maxlen=self.window)).append(row)

    def update(self, members_pred, y, regime):
        e = np.array([self._pinball(members_pred[k][None, :], np.array([y]))[0] for k in range(len(self.members))])
        self.loss["ALL"].append(e)
        from collections import deque
        self.loss_reg.setdefault(regime, deque(maxlen=self.window)).append(e)

    def _w(self, losses):
        L = np.mean(np.array(losses), axis=0) + 1e-12
        w = L ** (-self.power)
        return w / w.sum()

    def weights(self, regime):
        if not self.loss["ALL"]:
            return np.ones(len(self.members)) / len(self.members)
        wg = self._w(self.loss["ALL"])
        lr = self.loss_reg.get(regime)
        if lr is not None and len(lr) >= self.min_regime_n:
            return 0.5 * self._w(lr) + 0.5 * wg
        return wg

    def predict(self, df, pos, regimes=None):
        MP = self.member_preds(df, pos, regimes)
        if regimes is None:
            regimes = ["ALL"] * len(MP)
        W = np.stack([self.weights(r) for r in regimes])                 # (n, M)
        self.last_members, self.last_w = MP, W
        return np.sort((W[:, :, None] * MP).sum(axis=1), axis=1)


def make_forecaster(name):
    if name == "gbm":
        return GBMForecaster()
    if name == "torch":
        return TorchForecaster("cnn_tf")
    if name == "lstm":
        return TorchForecaster("lstm")
    if name == "garch":
        return GARCHForecaster()
    if name == "ensemble_light":     # CPU-light: tabular GBM + GARCH-t only
        return EnsembleForecaster([("gbm", GBMForecaster()), ("garch", GARCHForecaster())])
    if name == "ensemble":           # all four
        return EnsembleForecaster([("gbm", GBMForecaster()), ("cnn_tf", TorchForecaster("cnn_tf")),
                                   ("lstm", TorchForecaster("lstm")), ("garch", GARCHForecaster())])
    raise ValueError(name)


BACKENDS = ["gbm", "torch", "lstm", "garch", "ensemble_light", "ensemble"]


# ------------------------------------------------------------------ conformal helpers
def cq(scores, a):
    """Finite-sample conformal quantile at miscoverage a (split-conformal rule)."""
    n = len(scores)
    if n == 0:
        return 0.0
    k = int(np.ceil((n + 1) * (1 - a)))
    s = np.sort(scores)
    return float(s[-1] if k > n else s[max(k, 1) - 1])


def q_for(buf, idx, key, a, min_n):
    """Stratum-specific quantile; falls back to the global buffer when the stratum is too thin."""
    s = [b[2] for b in buf if b[idx] == key]
    if len(s) < min_n:
        s = [b[2] for b in buf]
    return cq(np.array(s), a), len(s)


# ------------------------------------------------------------------ online system
class OnlineSystem:
    # Calibrators. The *_online / aci intervals use the ROLLING buffer: the scores of the most recent `buf_max`
    # resolved forecasts, kept across retrainings. The *_reseed versions use the buffer that is re-seeded with the
    # calibration-day scores at every retraining (the original design, kept for comparison). Until `min_roll`
    # forecasts have resolved, the rolling calibrators fall back to the re-seeded ones (warm start).
    VARIANTS = ["raw", "global_online", "aci", "regime_static", "regime_online", "regime_coupling_online",
                "global_online_reseed", "aci_reseed", "regime_online_reseed", "regime_coupling_online_reseed"]

    def __init__(self, forecaster="gbm", h=5, alpha=0.2, retrain_every=63, calib_len=250,
                 min_n=60, buf_max=750, gamma=0.01, min_train=300, min_roll=100):
        self.fc, self.h, self.alpha = make_forecaster(forecaster), h, alpha
        self.retrain_every, self.calib_len, self.min_n = retrain_every, calib_len, min_n
        self.buf_max, self.gamma, self.min_train = buf_max, gamma, min_train
        self.last_retrain, self.era_start, self.th = None, 0, None
        self.static, self.online = [], deque(maxlen=buf_max)
        self.aci_alpha = alpha
        self.min_roll = min_roll
        self._init_roll()
        self.dir_hist, self.dir_cal = deque(maxlen=150), (0.0, 0.0)   # resolved (P(up), outcome) pairs
        self.store, self.last_t, self.n_retrains = {}, -1, 0

    def _init_roll(self):
        """Rolling calibration history (not re-seeded at retraining). Also used to upgrade states pickled by an
        older version: the history is rebuilt from the stored, already resolved forecasts."""
        self.min_roll = getattr(self, "min_roll", 100)
        self.roll = deque(maxlen=self.buf_max)
        self.aci_alpha_roll = getattr(self, "aci_alpha", self.alpha)
        for p in sorted(getattr(self, "store", {})):
            rec = self.store[p]
            if "y" in rec and not np.isnan(rec["y"]):
                self.roll.append((rec["vol_regime"], rec["stratum"], max(rec["q10"] - rec["y"], rec["y"] - rec["q90"])))
                rec["_rolled"] = True

    # -- retrain + recalibrate -------------------------------------------------
    def _can_retrain(self, t):
        labeled_end = t - self.h
        return labeled_end - self.calib_len - self.h - self.fc.min_pos >= self.min_train

    def retrain(self, df, t):
        h, cl = self.h, self.calib_len
        labeled_end = t - h                                    # last row whose label is known at time t
        cal = np.arange(labeled_end - cl + 1, labeled_end + 1)
        tr = np.arange(self.fc.min_pos, labeled_end - cl - h + 1)   # embargo of h rows before calibration
        self.th = fit_regime_thresholds(df.iloc[tr])
        self.fc.fit(df, tr)
        y = df["y"].iloc[cal].values
        st = apply_regimes(df.iloc[cal], self.th)
        if hasattr(self.fc, "init"):                       # ensemble: seed per-regime loss windows on calibration rows
            self.fc.init(df, cal, y, st["vol_regime"].values)
        p = self.fc.predict(df, cal, st["vol_regime"].values)
        sc = np.maximum(p[:, 0] - y, y - p[:, 2])
        self._fit_direction(p, y)
        self.static = list(zip(st["vol_regime"], st["stratum"], sc))
        self.online = deque(self.static, maxlen=self.buf_max)
        self.last_retrain = self.era_start = t
        self.n_retrains += 1

    @staticmethod
    def _z(p):
        return p[:, 1] / np.maximum((p[:, 2] - p[:, 0]) / (2 * 1.2816), 1e-9)

    def _dir_gate(self):
        """Direction skill gate: recent RESOLVED forecasts must beat the best constant forecast (Brier score),
        otherwise P(up) is replaced by the base rate and no trend lean is shown."""
        if len(self.dir_hist) < 100:
            return False, 0.5
        a = np.array(self.dir_hist); p, u = a[:, 0], a[:, 1]
        base = float(u.mean())
        return bool(np.mean((p - u) ** 2) < np.mean((base - u) ** 2) - 0.008), base   # require a real margin

    def _fit_direction(self, p, y):
        """Platt-scale z = median / (band width) -> P(up), on calibration rows the model never trained on.
        If the model has no directional skill the slope shrinks to ~0, P(up) collapses to the base rate and the
        system stops making confident trend calls: this is the 'admits when it doesn't know' mechanism for direction."""
        from sklearn.linear_model import LogisticRegression
        up = (y > 0).astype(int)
        if up.min() == up.max():
            self.dir_cal = (0.0, 0.0); return
        import warnings
        with warnings.catch_warnings():            # sklearn>=1.10 renames C->alpha; harmless, so keep the console clean
            warnings.simplefilter("ignore", FutureWarning)
            lr = LogisticRegression(C=1.0).fit(self._z(p).reshape(-1, 1), up)
        self.dir_cal = (float(lr.coef_[0, 0]), float(lr.intercept_[0]))

    # -- one step forward in time ---------------------------------------------
    def step(self, df, t):
        if (self.last_retrain is None or t - self.last_retrain >= self.retrain_every) and self._can_retrain(t):
            self.retrain(df, t)
        if self.th is None:
            return None
        # 1) learn from the outcome that just became known (row t-h)
        r = t - self.h
        if r >= self.era_start and r in self.store and "y" not in self.store[r]:
            rec, y = self.store[r], float(df["y"].iloc[r])
            if not np.isnan(y):
                rec["y"] = y
                self.dir_hist.append((rec["p_up_ungated"], float(y > 0)))
                if hasattr(self.fc, "update") and "members" in rec:
                    self.fc.update(rec["members"], y, rec["vol_regime"])
                self.online.append((rec["vol_regime"], rec["stratum"], max(rec["q10"] - y, y - rec["q90"])))
                lo_s, hi_s = rec.get("aci_reseed_lo", rec["aci_lo"]), rec.get("aci_reseed_hi", rec["aci_hi"])  # old states
                err = float(not (lo_s <= y <= hi_s))
                self.aci_alpha = float(np.clip(self.aci_alpha + self.gamma * (self.alpha - err), 0.001, 0.999))
        # 1b) rolling history: every resolved forecast, across retrainings
        if not hasattr(self, "roll"):
            self._init_roll()
        if r in self.store and not self.store[r].get("_rolled", False):
            rec_r, y_r = self.store[r], float(df["y"].iloc[r])
            if not np.isnan(y_r):
                rec_r["_rolled"] = True
                self.roll.append((rec_r["vol_regime"], rec_r["stratum"], max(rec_r["q10"] - y_r, y_r - rec_r["q90"])))
                if "aci_lo" in rec_r:
                    err = float(not (rec_r["aci_lo"] <= y_r <= rec_r["aci_hi"]))
                    self.aci_alpha_roll = float(np.clip(self.aci_alpha_roll + self.gamma * (self.alpha - err), 0.001, 0.999))
        # 2) predict now
        st = apply_regimes(df.iloc[[t]], self.th).iloc[0]
        sv, svc, a = st["vol_regime"], st["stratum"], self.alpha
        q = self.fc.predict(df, [t], [sv])[0]
        allo = np.array([b[2] for b in self.online])
        Qs = {"global_online": cq(allo, a), "aci": cq(allo, self.aci_alpha)}            # re-seeded buffer
        Qs["regime_online"], n_reg_s = q_for(self.online, 0, sv, a, self.min_n)
        Qs["regime_coupling_online"], n_rc_s = q_for(self.online, 1, svc, a, self.min_n)
        warm = len(self.roll) < self.min_roll
        if warm:                                                                         # warm start
            Qr, n_reg, n_rc, a_used = dict(Qs), n_reg_s, n_rc_s, self.aci_alpha
        else:
            allr = np.array([b[2] for b in self.roll])
            Qr = {"global_online": cq(allr, a), "aci": cq(allr, self.aci_alpha_roll)}
            Qr["regime_online"], n_reg = q_for(self.roll, 0, sv, a, self.min_n)
            Qr["regime_coupling_online"], n_rc = q_for(self.roll, 1, svc, a, self.min_n)
            a_used = self.aci_alpha_roll
        Q = {"raw": 0.0, **Qr}
        Q["regime_static"], _ = q_for(self.static, 0, sv, a, self.min_n)
        for k, v in Qs.items():
            Q[f"{k}_reseed"] = v
        rec = {"date": df.index[t], "pos": t, "q10": q[0], "q50": q[1], "q90": q[2],
               "vol_regime": sv, "coupling": st["coupling"], "stratum": svc,
               "n_calib_regime": n_reg, "n_calib_stratum": n_rc, "aci_alpha": a_used,
               "retrain_date": df.index[self.last_retrain]}
        for k, v in Q.items():
            rec[f"{k}_lo"], rec[f"{k}_hi"] = q[0] - v, q[2] + v
        sigma = max((rec["regime_online_hi"] - rec["regime_online_lo"]) / (2 * 1.2816), 1e-9)
        rec["p_up_norm"] = float(norm.cdf(q[1] / sigma))   # uncalibrated normal approximation (reference only)
        zq = float(self._z(q[None, :])[0])
        pcal = float(1 / (1 + np.exp(-(self.dir_cal[0] * zq + self.dir_cal[1]))))          # calibrated P(up)
        ok, base = self._dir_gate()
        rec["p_up_ungated"], rec["dir_skill"] = pcal, bool(ok)
        rec["p_up"] = pcal if ok else base      # no demonstrated skill -> fall back to the base rate (no lean)
        if hasattr(self.fc, "last_w"):                      # ensemble: remember what it trusted and what each member said
            rec["members"] = self.fc.last_members[0]
            for nme, w in zip(self.fc.names, self.fc.last_w[0]):
                rec[f"w_{nme}"] = float(w)
        rec["n_calib_regime_reseed"], rec["n_calib_stratum_reseed"] = n_reg_s, n_rc_s
        rec["aci_alpha_reseed"], rec["calib_warmup"] = self.aci_alpha, bool(warm)
        # outcome y is registered h steps later (see "learn" block above), exactly as in live use: no peeking
        self.store[t] = rec
        self.last_t = t
        return rec

    # -- reporting ---------------------------------------------------------------
    def records(self):
        df = pd.DataFrame([r for r in self.store.values()]).set_index("date")
        return df.drop(columns=["members", "_rolled"], errors="ignore")

    def regime_coverage(self, regime, variant="regime_online"):
        r = [x for x in self.store.values() if x["vol_regime"] == regime and "y" in x]
        if not r:
            return None, 0
        return float(np.mean([x[f"{variant}_lo"] <= x["y"] <= x[f"{variant}_hi"] for x in r])), len(r)

    @staticmethod
    def _wline(rec):
        w = {k[2:]: v for k, v in rec.items() if k.startswith("w_")}
        if not w:
            return ""
        return "Model trust     : " + ", ".join(f"{k} {v:.0%}" for k, v in w.items()) + " (this regime)\n"

    def _calib_text(self, rec):
        """Which scores calibrated this interval, and how many come from the current regime (latest record only)."""
        if rec.get("calib_warmup"):
            return f"{rec['n_calib_regime']} scores of the re-seeded buffer (warm start)", rec["n_calib_regime"]
        same = sum(1 for b in self.roll if b[0] == rec["vol_regime"])
        if same >= self.min_n:
            return f"the {same} same-regime days among the last {len(self.roll)} resolved forecasts", same
        return f"all of the last {len(self.roll)} resolved forecasts, as only {same} are from this regime", same

    def card(self, rec):
        lo, hi = rec["regime_online_lo"], rec["regime_online_hi"]
        p = rec["p_up"]
        if not rec["dir_skill"]:                            # gate closed: no trend call of any kind
            trend = "NO CALL (no reliable directional edge)"
        elif lo > 0 or hi < 0:
            trend = "UP (strong: calibrated interval is entirely above 0)" if lo > 0 else "DOWN (strong: calibrated interval is entirely below 0)"
        elif p >= 0.6 or p <= 0.4:
            trend = f"LEAN {'UP' if p > 0.5 else 'DOWN'} (weak: interval still straddles 0)"
        else:
            trend = "NO CALL (no reliable directional edge)"
        p_s = f"calibrated P(up) = {p:.0%}" if rec["dir_skill"] else f"P(up) = {p:.0%}, base rate of recent resolved forecasts"
        cov, n = self.regime_coverage(rec["vol_regime"])
        cov_s = f"{cov:.0%} over {n} resolved forecasts" if cov is not None else "not enough resolved forecasts yet"
        calib_s, n_same = self._calib_text(rec)
        thin = n_same < self.min_n * 2
        warn = ""
        if cov is not None and n >= 50 and cov < (1 - self.alpha) - 0.05:
            warn = (f"WARNING         : coverage in this regime ({cov:.0%}) is well below target; "
                    f"treat this interval as optimistic\n")
        return (f"=== Forecast card: {rec['date'].date()} (horizon {self.h}d) ===\n"
                f"Trend call      : {trend}\n"
                f"Median forecast : {rec['q50']:+.2%}   ({p_s})\n"
                f"{int((1 - self.alpha) * 100)}% interval     : [{lo:+.2%}, {hi:+.2%}]  (raw model band: [{rec['q10']:+.2%}, {rec['q90']:+.2%}])\n"
                f"Regime          : {rec['vol_regime']} volatility, {rec['coupling']} cross-market coupling\n"
                f"Assumptions     : future resembles {calib_s} (approx. exchangeable);\n"
                f"                  thresholds & model last refit {rec['retrain_date'].date()}\n"
                f"Track record    : this regime's intervals covered {cov_s} (target {1 - self.alpha:.0%})\n"
                f"{self._wline(rec)}"
                f"{'' if rec['dir_skill'] else 'Direction skill : not demonstrated on recent resolved forecasts, so no trend lean is shown' + chr(10)}"
                f"{warn}"
                f"Confidence note : {'LOW: thin calibration sample in this regime' if thin else 'adequate calibration sample'}\n"
                f"Not financial advice.")
