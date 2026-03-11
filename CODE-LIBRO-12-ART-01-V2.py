# -*- coding: utf-8 -*-
"""
Topological Signatures + Synthetic Telemetry IDS: Results Generator (Sections 5.1–5.3)
=====================================================================================

This single-file, fully reproducible script produces the MINIMUM set of tables and figures
needed to populate the chapter’s Results section:

  5.1 Synthetic Data Quality and Utility:
      - Distributional fidelity (KS + MMD-RBF)
      - Correlation preservation (Frobenius norm + heatmaps)
      - Temporal dependence similarity (ACF MAD)
      - Downstream validity (probe classifier)

  5.2 Detection Performance:
      - ROC-AUC / PR-AUC / Precision / Recall / F1 (test split)
      - Lead time and time-to-detect distributions (attack-level)
      - Alert-load proxies (benign alerts/day vs recall)

  5.3 Robustness and Contribution Analysis:
      - Cross-profile validation
      - Ablations (synthetic augmentation, topology)
      - Sensitivity study (window size)

Enhancements added WITHOUT removing prior functionality
-------------------------------------------------------
A) Privacy audit (government-grade "sensitive setting" proxy):
   - Membership disclosure risk: a simple membership inference attack (MIA) is run against
     the synthetic generator (train-members vs holdout non-members), reporting AUC and TPR@1%FPR.
   - Attribute disclosure proxy: trains attribute predictors on published synthetic data and evaluates
     inference strength on real holdout (R2/MAE). Also reports the "gap" vs a predictor trained on real.

   These privacy artifacts are written into:
     <RUN_ROOT>/provenance/privacy_audit_<Profile>.json

   (They do NOT add extra tables/figures into 5.1–5.3 to keep the Results section minimal.)

B) Topology drift by canonical diagram distances (as requested by the chapter):
   - If ripser is available: compute persistence diagrams (H0/H1) on embedding segments.
   - If persim is available: compute Wasserstein and bottleneck distances in the canonical way.
   - Otherwise: a fallback computes pseudo-diagrams via MST (H0 proxy) and kNN extra edges (H1 proxy),
     then computes an approximate Wasserstein distance via Hungarian assignment with diagonal matching.

   The detection "topology score" uses Wasserstein distance (default), with mode recorded for provenance.

C) Provenance (strict auditability):
   - Writes environment.json with Python/OS and key package versions
   - Writes pip_freeze.txt when possible
   - Writes git_info.json when inside a Git repo
   - Writes script_sha256.json for exact script fingerprinting
   - Writes dataset_fingerprint.json (simulation config hash + profile)

   All written into:
     <RUN_ROOT>/provenance/

Run
---
python topological_synthetic_ids_results_pipeline_enhanced.py --outdir results

Notes
-----
* The script is simulator-first to guarantee reproducible Results artifacts. It can be extended later
  to ingest real telemetry CSVs while preserving the same Results artifact contract.
* No additional figures/tables are created beyond those needed for 5.1–5.3.

Author: Auto-generated research pipeline for the chapter Results section.
"""

from __future__ import annotations

import os
import sys
import json
import time
import math
import argparse
import hashlib
import platform
import subprocess
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.optimize import linear_sum_assignment

from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_curve,
    precision_recall_curve,
    log_loss,
    brier_score_loss,
)

try:
    import importlib.metadata as importlib_metadata  # py>=3.8
except Exception:
    import importlib_metadata  # type: ignore

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


# =============================================================================
# Reproducibility + I/O utilities
# =============================================================================

def set_seed(seed: int) -> None:
    """Set seeds for deterministic behavior across numpy / python / torch."""
    np.random.seed(seed)
    try:
        import random
        random.seed(seed)
    except Exception:
        pass
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def save_json(obj: Dict, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def sha256_file(path: str) -> str:
    """Compute SHA-256 hash of a file for provenance."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# Provenance: environment + versions + git + pip freeze
# =============================================================================

def _pkg_version(name: str) -> Optional[str]:
    try:
        return importlib_metadata.version(name)
    except Exception:
        return None


def collect_environment_info() -> Dict:
    """Collect system and key-package versions for strict auditability."""
    info = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "packages": {
            "numpy": _pkg_version("numpy"),
            "pandas": _pkg_version("pandas"),
            "scipy": _pkg_version("scipy"),
            "scikit_learn": _pkg_version("scikit-learn"),
            "matplotlib": _pkg_version("matplotlib"),
            "torch": _pkg_version("torch"),
            "ripser": _pkg_version("ripser"),
            "persim": _pkg_version("persim"),
        }
    }
    return info


def try_pip_freeze() -> Optional[str]:
    """Attempt to run `python -m pip freeze` and return text; None if not possible."""
    try:
        out = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], stderr=subprocess.STDOUT, text=True)
        return out
    except Exception:
        return None


def try_git_info() -> Dict:
    """Attempt to collect git commit hash and status; empty if not inside git repo."""
    info = {}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.STDOUT, text=True).strip()
        info["commit"] = commit
        try:
            branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.STDOUT, text=True).strip()
            info["branch"] = branch
        except Exception:
            pass
        try:
            status = subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.STDOUT, text=True).strip()
            info["dirty"] = bool(status)
            info["status_porcelain"] = status[:2000]  # avoid huge
        except Exception:
            pass
    except Exception:
        pass
    return info


def write_provenance_bundle(run_root: str, cfg_dict: Dict, profile_name: str) -> None:
    """Create provenance bundle folder with environment, pip freeze, git info, and script hash."""
    prov = os.path.join(run_root, "provenance")
    ensure_dir(prov)

    env = collect_environment_info()
    save_json(env, os.path.join(prov, "environment.json"))

    pf = try_pip_freeze()
    if pf is not None:
        with open(os.path.join(prov, "pip_freeze.txt"), "w", encoding="utf-8") as f:
            f.write(pf)

    git = try_git_info()
    if git:
        save_json(git, os.path.join(prov, "git_info.json"))

    # script fingerprint
    try:
        script_path = os.path.abspath(__file__)
        script_hash = sha256_file(script_path)
        save_json({"script_path": script_path, "sha256": script_hash}, os.path.join(prov, "script_sha256.json"))
    except Exception:
        # __file__ may not exist in some notebook-like runs
        save_json({"script_path": None, "sha256": None}, os.path.join(prov, "script_sha256.json"))

    # dataset fingerprint (simulator config + profile)
    cfg_blob = json.dumps(cfg_dict, sort_keys=True).encode("utf-8")
    cfg_hash = hashlib.sha256(cfg_blob).hexdigest()
    save_json(
        {"mode": "simulated", "profile": profile_name, "config_sha256": cfg_hash, "config": cfg_dict},
        os.path.join(prov, "dataset_fingerprint.json")
    )


# =============================================================================
# Configuration and feature schema
# =============================================================================

FEATURES = [
    # Network
    "net_conn_count", "net_bytes_out", "net_bytes_in", "net_dst_diversity", "net_internal_ratio",
    "dns_nxdomain_rate", "tls_handshake_fail_rate",
    # Identity
    "auth_success", "auth_fail", "auth_lockouts", "mfa_challenges", "token_refresh", "privilege_changes",
    # Endpoint
    "proc_create_rate", "priv_exec_count", "persistence_indicator",
    # Service health
    "svc_req_rate", "svc_err_rate", "latency_p95", "queue_depth", "deploy_marker",
]


@dataclass
class Config:
    seed: int = 7

    # time grid
    dt_minutes: int = 5
    total_steps: int = 3600
    window_size: int = 24

    # benign regime shifts
    n_benign_shifts: int = 4

    # attacks
    n_attacks: int = 6
    attack_min_len: int = 120
    attack_max_len: int = 240
    impact_fraction: float = 0.50

    # splits
    train_fraction: float = 0.50
    val_fraction: float = 0.15

    # autoencoder
    ae_hidden: int = 64
    ae_embed_dim: int = 8
    ae_epochs: int = 18
    ae_batch: int = 256
    ae_lr: float = 1e-3

    # forecasting
    forecast_lags: int = 6
    forecast_alpha: float = 1.0

    # topology segments for drift computation
    topo_segment_len: int = 40
    topo_stride: int = 5
    topo_knn_k: int = 8
    topo_distance: str = "wasserstein"  # "wasserstein" or "bottleneck"
    topo_max_points: int = 50           # cap points in diagrams for tractable distances

    # alert-load operating point
    target_alerts_per_day: float = 20.0

    # privacy audit
    privacy_holdout_fraction: float = 0.30  # split real baseline into generator-train vs holdout
    mia_max_points: int = 2000              # cap for MIA distance computation
    mia_k: int = 1                          # kNN distance to synthetic set
    attribute_targets: Tuple[str, str] = ("privilege_changes", "net_internal_ratio")  # attribute inference proxies


@dataclass
class Profile:
    name: str
    scale_users: float
    scale_traffic: float
    season_amp: float
    weekend_drop: float
    corr_strength: float
    noise_scale: float


def profiles() -> List[Profile]:
    return [
        Profile("Profile_A", 1.0, 1.0, 1.0, 0.35, 0.60, 1.0),
        Profile("Profile_B", 0.7, 0.85, 1.2, 0.50, 0.45, 1.2),
        Profile("Profile_C", 1.3, 1.15, 0.8, 0.25, 0.70, 0.9),
    ]


# =============================================================================
# Simulation: multi-source telemetry + scenario injection
# =============================================================================

@dataclass
class Attack:
    name: str
    start: int
    end: int
    impact: int
    intensity: float


def _daily_cycle(t: np.ndarray, steps_per_day: int) -> np.ndarray:
    x = 2 * np.pi * (t % steps_per_day) / steps_per_day
    cyc = 0.55 + 0.35 * np.sin(x - np.pi / 2) + 0.10 * np.sin(2 * x)
    return np.clip(cyc, 0.05, 1.15)


def _weekly_mod(t: np.ndarray, steps_per_day: int, weekend_drop: float) -> np.ndarray:
    day = (t // steps_per_day) % 7
    weekend = (day >= 5).astype(float)
    return 1.0 - weekend_drop * weekend


def _spikes(rng: np.random.RandomState, T: int, p: float, scale: float) -> np.ndarray:
    return (rng.rand(T) < p).astype(float) * rng.exponential(scale=scale, size=T)


def _regimes(rng: np.random.RandomState, T: int, n_shifts: int) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.linspace(int(0.1 * T), int(0.9 * T), n_shifts + 2, dtype=int)[1:-1]
    pts = np.clip(
        pts + rng.randint(-int(0.03 * T), int(0.03 * T) + 1, size=n_shifts),
        1, T - 2
    )
    pts = sorted(set(pts.tolist()))

    r_id = np.zeros(T, dtype=int)
    mult = np.zeros((T, 3), dtype=float)
    sched = [(0, (1.0, 1.0, 1.0))]
    for p in pts:
        sched.append((
            p,
            (float(rng.uniform(0.85, 1.25)),
             float(rng.uniform(0.8, 1.6)),
             float(rng.uniform(0.85, 1.35)))
        ))
    sched = sorted(sched, key=lambda x: x[0])

    k = 0
    cur = sched[0][1]
    for i in range(T):
        if k + 1 < len(sched) and i >= sched[k + 1][0]:
            k += 1
            cur = sched[k][1]
        r_id[i] = k
        mult[i] = np.array(cur)
    return r_id, mult


def _attacks(rng: np.random.RandomState, T: int, n: int, min_len: int, max_len: int, impact_fraction: float) -> List[Attack]:
    names = ["password_spraying", "account_takeover", "privilege_escalation", "lateral_movement", "c2_beaconing", "exfiltration"]
    occ = np.zeros(T, dtype=bool)
    out: List[Attack] = []
    tries = 0
    while len(out) < n and tries < 4000:
        tries += 1
        L = int(rng.randint(min_len, max_len + 1))
        s = int(rng.randint(int(0.05 * T), int(0.95 * T) - L))
        e = s + L
        if occ[s:e].any():
            continue
        occ[s:e] = True
        name = names[len(out) % len(names)]
        intensity = float(rng.uniform(0.7, 1.5))
        impact = int(s + max(1, int(impact_fraction * L)))
        out.append(Attack(name, s, e, impact, intensity))
    return sorted(out, key=lambda a: a.start)


def simulate(cfg: Config, prof: Profile) -> Tuple[pd.DataFrame, pd.DataFrame, List[Attack]]:
    rng = np.random.RandomState(cfg.seed + (hash(prof.name) % 10000))
    T = cfg.total_steps
    d = len(FEATURES)
    spd = int((24 * 60) / cfg.dt_minutes)

    t = np.arange(T)
    cyc = (_daily_cycle(t, spd) ** prof.season_amp) * _weekly_mod(t, spd, prof.weekend_drop)

    # correlated innovations
    C = np.eye(d)
    for i in range(d):
        for j in range(d):
            if i != j:
                C[i, j] = prof.corr_strength * math.exp(-abs(i - j) / 6.0)
    C += 1e-3 * np.eye(d)
    Lc = np.linalg.cholesky(C)

    # baseline levels
    levels = np.array([
        60, 2e6, 3e6, 20, 0.65, 0.02, 0.01,
        800, 15, 0.2, 40, 75, 0.8,
        120, 1.2, 0.05,
        2200, 12, 280, 30, 0.02,
    ], dtype=float)

    levels *= np.array([
        prof.scale_users, prof.scale_traffic, prof.scale_traffic, 1.0, 1.0, 1.0, 1.0,
        prof.scale_users, prof.scale_users, prof.scale_users, prof.scale_users, prof.scale_users, prof.scale_users,
        prof.scale_users, prof.scale_users, 1.0,
        prof.scale_traffic, prof.scale_traffic, 1.0, 1.0, 1.0,
    ])

    reg_id, reg_mult = _regimes(rng, T, cfg.n_benign_shifts)
    spikes_net = _spikes(rng, T, 0.015, 0.8)
    spikes_svc = _spikes(rng, T, 0.010, 0.6)

    eps = (rng.normal(size=(T, d)) @ Lc.T) * prof.noise_scale
    phi = np.clip(rng.normal(0.75, 0.08, size=d), 0.45, 0.92)

    idx_traffic = [0, 1, 2, 3, 16]
    idx_err = [17]
    idx_lat = [18]

    X = np.zeros((T, d), dtype=float)
    for i in range(T):
        base = levels.copy()
        base[idx_traffic] *= reg_mult[i, 0]
        base[idx_err] *= reg_mult[i, 1]
        base[idx_lat] *= reg_mult[i, 2]

        base[0] *= (1.0 + 0.8 * spikes_net[i])
        base[16] *= (1.0 + 0.7 * spikes_svc[i])
        base[1] *= (1.0 + 0.9 * spikes_net[i])
        base[2] *= (1.0 + 0.7 * spikes_net[i])

        base *= cyc[i]

        if i == 0:
            X[i] = base + eps[i]
        else:
            X[i] = phi * X[i - 1] + (1.0 - phi) * base + eps[i]

    # constraints
    ratio_col = FEATURES.index("net_internal_ratio")
    marker_col = FEATURES.index("deploy_marker")
    X[:, ratio_col] = np.clip(X[:, ratio_col], 0, 1)
    X[:, marker_col] = np.clip(X[:, marker_col], 0, 1)
    for j in range(d):
        if j not in (ratio_col, marker_col):
            X[:, j] = np.maximum(X[:, j], 0)

    # attack injection
    attacks = _attacks(rng, T, cfg.n_attacks, cfg.attack_min_len, cfg.attack_max_len, cfg.impact_fraction)
    is_attack = np.zeros(T, dtype=int)
    a_name = np.array(["none"] * T, dtype=object)

    def ix(name: str) -> int:
        return FEATURES.index(name)

    for a in attacks:
        sl = slice(a.start, a.end)
        ramp = np.linspace(0, 1, a.end - a.start)
        intens = a.intensity
        is_attack[a.start:a.end] = 1
        a_name[a.start:a.end] = a.name

        if a.name == "password_spraying":
            X[sl, ix("auth_fail")] *= (1.0 + 5.0 * intens * ramp)
            X[sl, ix("auth_lockouts")] *= (1.0 + 8.0 * intens * ramp)
            X[sl, ix("mfa_challenges")] *= (1.0 + 2.5 * intens * ramp)

        elif a.name == "account_takeover":
            X[sl, ix("token_refresh")] *= (1.0 + 1.8 * intens * ramp)
            X[sl, ix("privilege_changes")] *= (1.0 + 2.2 * intens * ramp)
            X[sl, ix("net_dst_diversity")] *= (1.0 + 0.7 * intens)
            X[sl, ix("net_bytes_out")] *= (1.0 + 0.18 * intens * ramp)

        elif a.name == "privilege_escalation":
            X[sl, ix("priv_exec_count")] *= (1.0 + 4.0 * intens * ramp)
            X[sl, ix("proc_create_rate")] *= (1.0 + 0.35 * intens)
            X[sl, ix("persistence_indicator")] *= (1.0 + 7.0 * intens * ramp)

        elif a.name == "lateral_movement":
            X[sl, ix("net_conn_count")] *= (1.0 + 0.55 * intens * ramp)
            X[sl, ix("net_internal_ratio")] = np.clip(X[sl, ix("net_internal_ratio")] + 0.20 * intens * ramp, 0, 1)
            X[sl, ix("net_dst_diversity")] *= (1.0 + 0.9 * intens * ramp)
            X[sl, ix("dns_nxdomain_rate")] *= (1.0 + 2.5 * intens)

        elif a.name == "c2_beaconing":
            period = int(rng.randint(12, 30))
            beacon = (np.sin(2 * np.pi * np.arange(a.end - a.start) / period) > 0).astype(float)
            X[sl, ix("net_bytes_out")] *= (1.0 + 0.10 * intens * beacon)
            X[sl, ix("tls_handshake_fail_rate")] *= (1.0 + 3.0 * intens * (1 - beacon) * 0.5)
            X[sl, ix("dns_nxdomain_rate")] *= (1.0 + 1.8 * intens * beacon)

        elif a.name == "exfiltration":
            X[sl, ix("net_bytes_out")] *= (1.0 + 0.75 * intens * ramp)
            X[sl, ix("net_dst_diversity")] *= (1.0 + 0.55 * intens)
            X[sl, ix("svc_err_rate")] *= (1.0 + 1.2 * intens * ramp)
            X[sl, ix("latency_p95")] *= (1.0 + 0.25 * intens)

        # impact effects after impact time
        imp = slice(a.impact, a.end)
        X[imp, ix("svc_err_rate")] *= (1.0 + 0.6 * intens)
        X[imp, ix("latency_p95")] *= (1.0 + 0.25 * intens)
        X[imp, ix("queue_depth")] *= (1.0 + 0.5 * intens)

    deploy = (rng.rand(T) < 0.001).astype(float)
    X[:, ix("deploy_marker")] = np.clip(X[:, ix("deploy_marker")] + deploy, 0, 1)

    X_df = pd.DataFrame(X, columns=FEATURES)
    y_df = pd.DataFrame({
        "t": t,
        "regime_id": reg_id,
        "traffic_multiplier": reg_mult[:, 0],
        "error_multiplier": reg_mult[:, 1],
        "latency_multiplier": reg_mult[:, 2],
        "is_attack": is_attack,
        "attack_name": a_name,
    })

    return X_df, y_df, attacks


# =============================================================================
# Windowing / splits
# =============================================================================

def windows(X: np.ndarray, w: int) -> np.ndarray:
    T, d = X.shape
    N = T - w + 1
    W = np.zeros((N, w, d), dtype=float)
    for i in range(N):
        W[i] = X[i:i + w]
    return W


def flat(W: np.ndarray) -> np.ndarray:
    return W.reshape(W.shape[0], -1)


def split_idx(N: int, train_frac: float, val_frac: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_tr = int(train_frac * N)
    n_va = int(val_frac * N)
    return np.arange(0, n_tr), np.arange(n_tr, n_tr + n_va), np.arange(n_tr + n_va, N)


# =============================================================================
# Synthetic generator: AR(1) + quantile mapping
# =============================================================================

@dataclass
class SynthGen:
    phi: np.ndarray
    chol: np.ndarray
    quantiles: List[np.ndarray]
    seed: int

    @staticmethod
    def fit(X: np.ndarray, seed: int) -> "SynthGen":
        T, d = X.shape
        mu = np.median(X, axis=0)
        s = np.median(np.abs(X - mu), axis=0) + 1e-6
        Z = (X - mu) / s

        phi = np.zeros(d)
        resid = np.zeros((T - 1, d), dtype=float)
        for j in range(d):
            z0, z1 = Z[:-1, j], Z[1:, j]
            phi[j] = float(np.clip(np.dot(z0, z1) / (np.dot(z0, z0) + 1e-9), 0.20, 0.98))
            resid[:, j] = z1 - phi[j] * z0

        cov = np.cov(resid.T) + 1e-6 * np.eye(d)
        chol = np.linalg.cholesky(cov)
        qs = [np.sort(X[:, j]) for j in range(d)]
        return SynthGen(phi=phi, chol=chol, quantiles=qs, seed=int(seed))

    def _ppf(self, u: np.ndarray, j: int) -> np.ndarray:
        q = self.quantiles[j]
        u = np.clip(u, 1e-6, 1 - 1e-6)
        idx = (u * (len(q) - 1)).astype(int)
        return q[idx]

    def sample(self, T: int) -> np.ndarray:
        rng = np.random.RandomState(self.seed)
        d = len(self.phi)
        Z = np.zeros((T, d), dtype=float)
        z = np.zeros(d, dtype=float)
        for i in range(T):
            e = rng.normal(size=d) @ self.chol.T
            z = self.phi * z + e
            Z[i] = z
        U = stats.norm.cdf(Z)
        Xs = np.zeros_like(Z)
        for j in range(d):
            Xs[:, j] = self._ppf(U[:, j], j)
        return Xs


# =============================================================================
# Representation learning and forecasting residual
# =============================================================================

class AE(nn.Module):
    def __init__(self, din: int, hidden: int, emb: int):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, emb))
        self.dec = nn.Sequential(nn.Linear(emb, hidden), nn.ReLU(), nn.Linear(hidden, din))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z)


def train_ae(Xtr: np.ndarray, Xva: np.ndarray, cfg: Config) -> AE:
    if not TORCH_AVAILABLE:
        raise RuntimeError("Torch not available.")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AE(Xtr.shape[1], cfg.ae_hidden, cfg.ae_embed_dim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.ae_lr)
    loss_fn = nn.MSELoss()

    tr_dl = DataLoader(TensorDataset(torch.from_numpy(Xtr).float()), batch_size=cfg.ae_batch, shuffle=True)
    va_dl = DataLoader(TensorDataset(torch.from_numpy(Xva).float()), batch_size=cfg.ae_batch, shuffle=False)

    best = float("inf")
    best_state = None
    patience, bad = 6, 0
    for _ in range(cfg.ae_epochs):
        model.train()
        for (xb,) in tr_dl:
            xb = xb.to(dev)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, xb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            losses = []
            for (xb,) in va_dl:
                xb = xb.to(dev)
                losses.append(float(loss_fn(model(xb), xb).item()))
            v = float(np.mean(losses)) if losses else float("inf")

        if v < best - 1e-6:
            best = v
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def ae_embed_err(model: AE, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(X).float().to(dev)
        z = model.enc(Xt).detach().cpu().numpy()
        out = model(Xt)
        err = ((out - Xt) ** 2).mean(dim=1).detach().cpu().numpy()
    return z, err


def forecast_score(X: np.ndarray, lags: int, alpha: float) -> np.ndarray:
    T, d = X.shape
    if T <= lags + 1:
        return np.zeros(T)

    n = T - lags
    Xsup = np.zeros((n, lags * d), dtype=float)
    y = np.zeros((n, d), dtype=float)
    for i in range(n):
        Xsup[i] = X[i:i + lags].reshape(-1)
        y[i] = X[i + lags]

    split = max(10, int(0.5 * n))
    m = Ridge(alpha=alpha)
    m.fit(Xsup[:split], y[:split])
    yhat = m.predict(Xsup)
    resid = np.sqrt(((yhat - y) ** 2).mean(axis=1))

    s = np.zeros(T)
    s[:lags] = resid[0]
    s[lags:] = resid
    return s


# =============================================================================
# Diagram distances: Wasserstein/bottleneck (canonical if persim exists)
# =============================================================================

def _finite_diagram(dgm: np.ndarray) -> np.ndarray:
    """Remove non-finite deaths and ensure shape (n,2)."""
    if dgm is None or len(dgm) == 0:
        return np.zeros((0, 2), dtype=float)
    d = np.array(dgm, dtype=float)
    if d.ndim != 2 or d.shape[1] != 2:
        return np.zeros((0, 2), dtype=float)
    # remove points with inf death (replace with max finite if needed)
    finite = np.isfinite(d[:, 1])
    if finite.any():
        max_f = float(np.max(d[finite, 1]))
        d = np.where(np.isfinite(d), d, max_f)
    else:
        # all infinite - no meaningful distances
        return np.zeros((0, 2), dtype=float)
    # keep birth <= death
    d[:, 0] = np.minimum(d[:, 0], d[:, 1])
    return d


def _persistence(dgm: np.ndarray) -> np.ndarray:
    return np.maximum(dgm[:, 1] - dgm[:, 0], 0.0)


def _cap_diagram(dgm: np.ndarray, max_points: int) -> np.ndarray:
    """Keep top-k points by persistence to keep assignment tractable."""
    if dgm.shape[0] <= max_points:
        return dgm
    pers = _persistence(dgm)
    idx = np.argsort(-pers)[:max_points]
    return dgm[idx]


def _diag_cost_l2(dgm: np.ndarray) -> np.ndarray:
    """L2 distance of each point to the diagonal (b=d): |d-b|/sqrt(2)."""
    if dgm.shape[0] == 0:
        return np.zeros((0,), dtype=float)
    return np.abs(dgm[:, 1] - dgm[:, 0]) / math.sqrt(2.0)


def _diag_cost_linf(dgm: np.ndarray) -> np.ndarray:
    """L∞ distance to diagonal: |d-b|/2."""
    if dgm.shape[0] == 0:
        return np.zeros((0,), dtype=float)
    return np.abs(dgm[:, 1] - dgm[:, 0]) / 2.0


def wasserstein_approx(dA: np.ndarray, dB: np.ndarray, max_points: int = 50) -> float:
    """
    Approximate 1-Wasserstein distance between persistence diagrams with diagonal matching,
    using Hungarian assignment on an augmented cost matrix (L2 costs).
    Returns average assignment cost (normalized by n+m).
    """
    A = _cap_diagram(_finite_diagram(dA), max_points=max_points)
    B = _cap_diagram(_finite_diagram(dB), max_points=max_points)
    n, m = A.shape[0], B.shape[0]
    if n == 0 and m == 0:
        return 0.0

    # pairwise L2 costs
    if n > 0 and m > 0:
        C = cdist(A, B, metric="euclidean")
    else:
        C = np.zeros((n, m), dtype=float)

    # diagonal costs
    dA_cost = _diag_cost_l2(A)
    dB_cost = _diag_cost_l2(B)

    BIG = 1e6
    # build augmented (n+m) x (n+m) matrix:
    # [ C    Da ]
    # [ Db   0  ]
    M = np.zeros((n + m, n + m), dtype=float)

    # top-left: C
    if n > 0 and m > 0:
        M[:n, :m] = C

    # top-right: Da (n x n diagonal)
    if n > 0:
        Da = np.full((n, n), BIG, dtype=float)
        np.fill_diagonal(Da, dA_cost)
        M[:n, m:m + n] = Da

    # bottom-left: Db (m x m diagonal)
    if m > 0:
        Db = np.full((m, m), BIG, dtype=float)
        np.fill_diagonal(Db, dB_cost)
        M[n:n + m, :m] = Db

    # bottom-right: zeros
    # (already zeros)

    r, c = linear_sum_assignment(M)
    total = float(M[r, c].sum())
    denom = float(n + m) if (n + m) > 0 else 1.0
    return total / denom


def bottleneck_approx(dA: np.ndarray, dB: np.ndarray, max_points: int = 50) -> float:
    """
    Approximate bottleneck distance by solving a min-max assignment approximately:
    run Hungarian assignment with L∞-style costs and return the max assigned cost.
    If persim is available, canonical bottleneck can be used instead.
    """
    A = _cap_diagram(_finite_diagram(dA), max_points=max_points)
    B = _cap_diagram(_finite_diagram(dB), max_points=max_points)
    n, m = A.shape[0], B.shape[0]
    if n == 0 and m == 0:
        return 0.0

    # L∞ costs between points
    if n > 0 and m > 0:
        C = cdist(A, B, metric="chebyshev")
    else:
        C = np.zeros((n, m), dtype=float)

    dA_cost = _diag_cost_linf(A)
    dB_cost = _diag_cost_linf(B)

    BIG = 1e6
    M = np.zeros((n + m, n + m), dtype=float)

    if n > 0 and m > 0:
        M[:n, :m] = C

    if n > 0:
        Da = np.full((n, n), BIG, dtype=float)
        np.fill_diagonal(Da, dA_cost)
        M[:n, m:m + n] = Da

    if m > 0:
        Db = np.full((m, m), BIG, dtype=float)
        np.fill_diagonal(Db, dB_cost)
        M[n:n + m, :m] = Db

    r, c = linear_sum_assignment(M)
    return float(np.max(M[r, c]))


# =============================================================================
# Topology backend: ripser diagrams (if available) + distances (persim if available)
# =============================================================================

class Topology:
    """
    Provides persistence diagrams and canonical distances when possible.

    Modes:
      - mode_diagrams: "ripser" or "proxy"
      - mode_distance: "persim" or "approx"
    """
    def __init__(self):
        self.mode_diagrams = "proxy"
        self.mode_distance = "approx"
        self.ripser = None
        self.persim_w = None
        self.persim_b = None

        # Try ripser
        try:
            from ripser import ripser  # type: ignore
            self.ripser = ripser
            self.mode_diagrams = "ripser"
        except Exception:
            self.mode_diagrams = "proxy"

        # Try persim distances (canonical)
        try:
            from persim import wasserstein as persim_wasserstein  # type: ignore
            from persim import bottleneck as persim_bottleneck    # type: ignore
            self.persim_w = persim_wasserstein
            self.persim_b = persim_bottleneck
            self.mode_distance = "persim"
        except Exception:
            self.mode_distance = "approx"

    def proxy_diagrams(self, cloud: np.ndarray, knn_k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build pseudo-diagrams:
          - H0 proxy: MST edges interpreted as (birth=0, death=edge_weight)
          - H1 proxy: extra kNN edges beyond MST interpreted as (birth=0, death=edge_weight)
        """
        if cloud.shape[0] < 5:
            return np.zeros((0, 2)), np.zeros((0, 2))

        D = cdist(cloud, cloud)
        mst = minimum_spanning_tree(D)
        mst_w = np.array(mst.data)
        mst_w = mst_w[mst_w > 0]
        H0 = np.column_stack([np.zeros_like(mst_w), mst_w]) if mst_w.size else np.zeros((0, 2))

        n = cloud.shape[0]
        edges = {}
        for i in range(n):
            nn = np.argsort(D[i])[1:knn_k + 1]
            for j in nn:
                a, b = (i, j) if i < j else (j, i)
                edges[(a, b)] = float(D[a, b])
        w = np.array(list(edges.values()), dtype=float)
        extra = max(0, len(w) - (n - 1))
        if extra > 0:
            ww = np.sort(w)[-extra:]
            H1 = np.column_stack([np.zeros_like(ww), ww])
        else:
            H1 = np.zeros((0, 2))
        return H0, H1

    def diagrams(self, cloud: np.ndarray, knn_k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (H0, H1) diagrams either from ripser or from proxy construction."""
        if cloud.shape[0] < 5:
            return np.zeros((0, 2)), np.zeros((0, 2))

        if self.mode_diagrams == "ripser" and self.ripser is not None:
            out = self.ripser(cloud, maxdim=1)
            dgms = out.get("dgms", [])
            H0 = _finite_diagram(dgms[0]) if len(dgms) > 0 else np.zeros((0, 2))
            H1 = _finite_diagram(dgms[1]) if len(dgms) > 1 else np.zeros((0, 2))
            return H0, H1

        return self.proxy_diagrams(cloud, knn_k)

    def distance(self, dA: np.ndarray, dB: np.ndarray, metric: str, max_points: int) -> float:
        """
        metric: "wasserstein" or "bottleneck"
        Uses persim if available, otherwise uses in-script approximations.
        """
        A = _cap_diagram(_finite_diagram(dA), max_points=max_points)
        B = _cap_diagram(_finite_diagram(dB), max_points=max_points)

        if metric == "wasserstein":
            if self.mode_distance == "persim" and self.persim_w is not None:
                try:
                    # persim returns a float distance
                    return float(self.persim_w(A, B, matching=False))
                except Exception:
                    return float(wasserstein_approx(A, B, max_points=max_points))
            return float(wasserstein_approx(A, B, max_points=max_points))

        if metric == "bottleneck":
            if self.mode_distance == "persim" and self.persim_b is not None:
                try:
                    return float(self.persim_b(A, B))
                except Exception:
                    return float(bottleneck_approx(A, B, max_points=max_points))
            return float(bottleneck_approx(A, B, max_points=max_points))

        raise ValueError("Unknown topology distance metric.")


def topo_drift_score(
    emb: np.ndarray,
    seg_len: int,
    stride: int,
    knn_k: int,
    topo: Topology,
    metric: str,
    max_points: int
) -> np.ndarray:
    """
    Compute topology drift as a time series over the embedding sequence.

    For each segment cloud (emb[i-seg_len+1 : i+1]), compute persistence diagrams (H0,H1).
    Then compute drift as distance(diagram_t, diagram_{t-1}) aggregated across dimensions:
        drift_t = d(H0_t, H0_{t-1}) + d(H1_t, H1_{t-1})

    The output is aligned to window end indices by forward-filling between stride points.
    """
    N = emb.shape[0]
    if N < seg_len + 2:
        return np.zeros(N)

    stride = max(1, int(stride))
    idxs = list(range(seg_len - 1, N, stride))
    if len(idxs) < 3:
        return np.zeros(N)

    H0_list, H1_list = [], []
    for i in idxs:
        cloud = emb[i - seg_len + 1:i + 1]
        H0, H1 = topo.diagrams(cloud, knn_k)
        H0_list.append(H0)
        H1_list.append(H1)

    diffs = []
    for k in range(1, len(idxs)):
        d0 = topo.distance(H0_list[k], H0_list[k - 1], metric=metric, max_points=max_points)
        d1 = topo.distance(H1_list[k], H1_list[k - 1], metric=metric, max_points=max_points)
        diffs.append(float(d0 + d1))

    score = np.full(N, np.nan)
    for k in range(1, len(idxs)):
        score[idxs[k]] = diffs[k - 1]

    # fill early and forward-fill
    score[:idxs[1] + 1] = diffs[0]
    last = float(score[idxs[1]])
    for i in range(idxs[1] + 1, N):
        if not np.isnan(score[i]):
            last = float(score[i])
        else:
            score[i] = last
    return score


# =============================================================================
# Calibration, fusion, metrics, and operational thresholding
# =============================================================================

def calib(score: np.ndarray, y: np.ndarray) -> LogisticRegression:
    m = LogisticRegression(max_iter=250)
    m.fit(score.reshape(-1, 1), y)
    return m


def p_cal(m: LogisticRegression, score: np.ndarray) -> np.ndarray:
    return m.predict_proba(score.reshape(-1, 1))[:, 1]


def fuse(P: np.ndarray, y: np.ndarray) -> LogisticRegression:
    m = LogisticRegression(max_iter=400)
    m.fit(P, y)
    return m


def metrics(prob: np.ndarray, y: np.ndarray, thr: float) -> Dict[str, float]:
    if len(np.unique(y)) < 2:
        return {
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "log_loss": float("nan"),
            "brier": float("nan"),
        }

    roc = float(roc_auc_score(y, prob))
    pr = float(average_precision_score(y, prob))
    yp = (prob >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y, yp, average="binary", zero_division=0)
    ll = float(log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6)))
    br = float(brier_score_loss(y, prob))
    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "log_loss": ll,
        "brier": br,
    }


def threshold_by_alert_load(prob: np.ndarray, y: np.ndarray, dt_minutes: int, target_alerts_day: float) -> float:
    benign = prob[y == 0]
    if benign.size == 0:
        return 0.99
    spd = int((24 * 60) / dt_minutes)
    qs = np.linspace(0.80, 0.999, 200)
    best_thr = float(np.quantile(benign, 0.99))
    best_gap = float("inf")
    for q in qs:
        thr = float(np.quantile(benign, q))
        alerts_day = float((benign >= thr).mean() * spd)
        gap = abs(alerts_day - target_alerts_day)
        if gap < best_gap:
            best_gap, best_thr = gap, thr
    return best_thr


def ttd_lead(prob: np.ndarray, thr: float, attacks: List[Attack], window_offset: int) -> pd.DataFrame:
    rows = []
    for a in attacks:
        s = max(0, a.start - window_offset)
        e = min(len(prob), a.end - window_offset)
        hit = np.where(prob[s:e] >= thr)[0]
        if hit.size == 0:
            rows.append({
                "attack": a.name,
                "start_t": a.start,
                "impact_t": a.impact,
                "end_t": a.end,
                "detection_t": np.nan,
                "time_to_detect": np.nan,
                "lead_time": np.nan
            })
            continue
        det_i = int(s + hit[0])
        det_t = det_i + window_offset
        rows.append({
            "attack": a.name,
            "start_t": a.start,
            "impact_t": a.impact,
            "end_t": a.end,
            "detection_t": det_t,
            "time_to_detect": float(det_t - a.start),
            "lead_time": float(a.impact - det_t)
        })
    return pd.DataFrame(rows)


# =============================================================================
# 5.1: fidelity metrics and figures
# =============================================================================

def mmd_rbf(X: np.ndarray, Y: np.ndarray, max_n: int = 1000, seed: int = 7) -> float:
    rng = np.random.RandomState(seed)
    n = min(max_n, len(X))
    m = min(max_n, len(Y))
    Xs = X[rng.choice(len(X), size=n, replace=False)]
    Ys = Y[rng.choice(len(Y), size=m, replace=False)]

    Z = np.vstack([Xs, Ys])
    D = cdist(Z, Z)
    med = np.median(D[D > 0])
    gamma = 1.0 / (2 * (med ** 2 + 1e-9))

    Kxx = np.exp(-gamma * cdist(Xs, Xs) ** 2)
    Kyy = np.exp(-gamma * cdist(Ys, Ys) ** 2)
    Kxy = np.exp(-gamma * cdist(Xs, Ys) ** 2)
    return float(Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean())


def dist_fidelity(real: pd.DataFrame, syn: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in real.columns:
        ks = stats.ks_2samp(real[c].values, syn[c].values)
        rows.append({
            "feature": c,
            "ks_stat": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "real_mean": float(real[c].mean()),
            "syn_mean": float(syn[c].mean()),
            "real_std": float(real[c].std()),
            "syn_std": float(syn[c].std()),
        })
    return pd.DataFrame(rows).sort_values("ks_stat", ascending=False)


def corr_summary(real: pd.DataFrame, syn: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    Cr = np.corrcoef(real.values.T)
    Cs = np.corrcoef(syn.values.T)
    frob = float(np.linalg.norm(Cs - Cr, ord="fro"))
    return pd.DataFrame({"metric": ["corr_frobenius_norm"], "value": [frob]}), Cr, Cs


def acf_mad(real: pd.DataFrame, syn: pd.DataFrame, max_lag: int) -> pd.DataFrame:
    rows = []
    for c in real.columns:
        r, s = real[c].values, syn[c].values
        a_r = np.array([1.0] + [np.corrcoef(r[:-k], r[k:])[0, 1] if k < len(r) else 0 for k in range(1, max_lag + 1)])
        a_s = np.array([1.0] + [np.corrcoef(s[:-k], s[k:])[0, 1] if k < len(s) else 0 for k in range(1, max_lag + 1)])
        rows.append({"feature": c, "acf_mad": float(np.mean(np.abs(a_r - a_s)))})
    return pd.DataFrame(rows).sort_values("acf_mad", ascending=False)


def fig_marginals(real: pd.DataFrame, syn: pd.DataFrame, out: str, feats: List[str]) -> None:
    n = len(feats)
    cols = 3
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows))
    axes = np.array(axes).reshape(-1)
    for i, f in enumerate(feats):
        ax = axes[i]
        ax.hist(real[f].values, bins=40, density=True, alpha=0.55, label="Real")
        ax.hist(syn[f].values, bins=40, density=True, alpha=0.55, label="Synthetic")
        ax.set_title(f)
        ax.set_ylabel("Density")
        ax.legend(loc="best")
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def fig_corr(Cr: np.ndarray, Cs: np.ndarray, out: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    _ = ax[0].imshow(Cr, vmin=-1, vmax=1, aspect="auto")
    ax[0].set_title("Real Correlation")
    _ = ax[1].imshow(Cs, vmin=-1, vmax=1, aspect="auto")
    ax[1].set_title("Synthetic Correlation")
    fig.colorbar(ax[1].images[0], ax=ax.ravel().tolist(), shrink=0.75)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


# =============================================================================
# 5.2 figures
# =============================================================================

def fig_roc_pr(y: np.ndarray, probs: Dict[str, np.ndarray], out: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in probs.items():
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=name)
    ax[0].plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax[0].set_title("ROC")
    ax[0].set_xlabel("FPR")
    ax[0].set_ylabel("TPR")
    ax[0].legend(loc="best", fontsize=8)

    for name, p in probs.items():
        if len(np.unique(y)) < 2:
            continue
        pr, rc, _ = precision_recall_curve(y, p)
        ax[1].plot(rc, pr, label=name)
    ax[1].set_title("Precision-Recall")
    ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision")
    ax[1].legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def fig_timeline(end_t: np.ndarray, prob: np.ndarray, attacks: List[Attack], out: str, title: str) -> None:
    fig = plt.figure(figsize=(14, 4))
    ax = plt.gca()
    ax.plot(end_t, prob, linewidth=1.2, label="Fused probability")
    for a in attacks:
        ax.axvspan(a.start, a.end, alpha=0.15)
        ax.axvline(a.impact, linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Time index (window end)")
    ax.set_ylabel("Alert probability")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def fig_hist_ttd_lead(df: pd.DataFrame, out: str) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    ax[0].hist(df["time_to_detect"].dropna().values, bins=12, alpha=0.75)
    ax[0].set_title("Time-to-Detect")
    ax[0].set_xlabel("Steps")
    ax[0].set_ylabel("Count")

    ax[1].hist(df["lead_time"].dropna().values, bins=12, alpha=0.75)
    ax[1].set_title("Lead Time vs Impact")
    ax[1].set_xlabel("Steps (positive = before impact)")
    ax[1].set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def fig_alert_tradeoff(rec: np.ndarray, alerts_day: np.ndarray, out: str) -> None:
    fig = plt.figure(figsize=(6.5, 4.8))
    ax = plt.gca()
    ax.plot(rec, alerts_day, linewidth=1.6)
    ax.set_title("Alert-load proxy trade-off")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Expected alerts/day (benign)")
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def fig_bar(settings: List[str], values: List[float], out: str, title: str, ylabel: str = "roc_auc") -> None:
    fig = plt.figure(figsize=(9, 4.8))
    ax = plt.gca()
    x = np.arange(len(settings))
    ax.bar(x, values)
    ax.set_xticks(x)
    ax.set_xticklabels(settings, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


# =============================================================================
# Privacy audit: membership inference + attribute inference proxies
# =============================================================================

def _knn_distance_to_set(X: np.ndarray, Y: np.ndarray, k: int = 1, max_points: int = 2000, seed: int = 7) -> np.ndarray:
    """
    Compute kNN distance from each x in X to set Y (Euclidean).
    To keep computation tractable, Y can be subsampled to max_points.
    """
    rng = np.random.RandomState(seed)
    if Y.shape[0] > max_points:
        idx = rng.choice(Y.shape[0], size=max_points, replace=False)
        Y = Y[idx]
    D = cdist(X, Y, metric="euclidean")
    if k <= 1:
        return D.min(axis=1)
    # average of k smallest distances
    part = np.partition(D, kth=min(k - 1, D.shape[1] - 1), axis=1)[:, :k]
    return part.mean(axis=1)


def membership_inference_audit(
    X_real_train: np.ndarray,
    X_real_holdout: np.ndarray,
    X_syn: np.ndarray,
    seed: int,
    mia_k: int,
    mia_max_points: int
) -> Dict:
    """
    Membership disclosure proxy:
      - For each real record, compute kNN distance to synthetic set.
      - Train a simple attacker (logistic regression) to predict membership (train vs holdout).
      - Report AUC and TPR@1%FPR (an operationally interpretable low-FPR regime).
    """
    y = np.concatenate([np.ones(X_real_train.shape[0]), np.zeros(X_real_holdout.shape[0])]).astype(int)
    Xq = np.vstack([X_real_train, X_real_holdout])

    # Standardize for stable distances
    sc = RobustScaler()
    Xq_s = sc.fit_transform(Xq)
    Xs_s = sc.transform(X_syn)

    dist = _knn_distance_to_set(Xq_s, Xs_s, k=mia_k, max_points=mia_max_points, seed=seed)
    # attacker uses negative distance (closer => more likely member)
    s = (-dist).reshape(-1, 1)

    attacker = LogisticRegression(max_iter=300)
    attacker.fit(s, y)
    p = attacker.predict_proba(s)[:, 1]

    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")

    # TPR@1%FPR
    fpr, tpr, thr = roc_curve(y, p)
    target = 0.01
    idx = np.where(fpr <= target)[0]
    tpr_at = float(tpr[idx[-1]]) if idx.size else 0.0
    thr_at = float(thr[idx[-1]]) if idx.size else float(thr[-1])

    return {
        "attack": "kNN-distance membership inference",
        "mia_k": mia_k,
        "auc": auc,
        "tpr_at_1pct_fpr": tpr_at,
        "threshold_at_1pct_fpr": thr_at,
        "notes": "Closer real->synthetic distances can indicate memorization; AUC ~0.5 indicates low membership signal."
    }


def attribute_inference_audit(
    X_real_train: np.ndarray,
    X_real_holdout: np.ndarray,
    X_syn: np.ndarray,
    feature_names: List[str],
    targets: Tuple[str, str],
    seed: int
) -> Dict:
    """
    Attribute disclosure proxy:
      - Select target attribute(s) and train predictor on synthetic data.
      - Evaluate predictive power on real holdout.
      - Compare vs predictor trained on real train (to contextualize the risk).

    Interpretation:
      If synthetic-trained predictor achieves strong accuracy on real holdout, the released synthetic dataset
      may preserve inference pathways that enable attribute inference.
    """
    rng = np.random.RandomState(seed)
    out = {"attack": "attribute inference proxy", "targets": list(targets), "results": []}

    for target in targets:
        if target not in feature_names:
            continue

        j = feature_names.index(target)
        cols = [k for k in range(len(feature_names)) if k != j]

        # data
        Xr_tr = X_real_train[:, cols]
        yr_tr = X_real_train[:, j]
        Xr_ho = X_real_holdout[:, cols]
        yr_ho = X_real_holdout[:, j]

        Xs = X_syn[:, cols]
        ys = X_syn[:, j]

        # robust scaling
        sc = RobustScaler()
        Xr_tr_s = sc.fit_transform(Xr_tr)
        Xr_ho_s = sc.transform(Xr_ho)
        Xs_s = sc.transform(Xs)

        # models (ridge regression)
        m_syn = Ridge(alpha=1.0, random_state=None)
        m_real = Ridge(alpha=1.0, random_state=None)

        m_syn.fit(Xs_s, ys)
        m_real.fit(Xr_tr_s, yr_tr)

        pred_syn = m_syn.predict(Xr_ho_s)
        pred_real = m_real.predict(Xr_ho_s)

        # metrics
        def r2(y_true, y_pred):
            denom = float(np.sum((y_true - y_true.mean()) ** 2)) + 1e-12
            return float(1.0 - np.sum((y_true - y_pred) ** 2) / denom)

        def mae(y_true, y_pred):
            return float(np.mean(np.abs(y_true - y_pred)))

        r2_syn = r2(yr_ho, pred_syn)
        mae_syn = mae(yr_ho, pred_syn)
        r2_real = r2(yr_ho, pred_real)
        mae_real = mae(yr_ho, pred_real)

        out["results"].append({
            "target": target,
            "syn_trained_r2_on_real_holdout": r2_syn,
            "syn_trained_mae_on_real_holdout": mae_syn,
            "real_trained_r2_on_real_holdout": r2_real,
            "real_trained_mae_on_real_holdout": mae_real,
            "gap_r2_syn_minus_real": r2_syn - r2_real,
            "gap_mae_syn_minus_real": mae_syn - mae_real,
            "notes": "High syn-trained accuracy can indicate attribute inference risk via released synthetic data."
        })

    return out


# =============================================================================
# Core pipeline (one profile): 5.1 + 5.2 + privacy + provenance
# =============================================================================

@dataclass
class RunSummary:
    profile: str
    topo_diagrams_mode: str
    topo_distance_mode: str
    topo_metric_used: str
    fused_threshold: float
    fused_metrics: Dict[str, float]
    privacy_membership_auc: Optional[float]
    privacy_tpr_at_1pct_fpr: Optional[float]


def run_one(cfg: Config, prof: Profile, run_root: str, synthetic_aug: bool = True, include_topo: bool = True) -> Tuple[RunSummary, Dict]:
    set_seed(cfg.seed)

    # ensure provenance is created as early as possible
    write_provenance_bundle(run_root, cfg_dict=asdict(cfg), profile_name=prof.name)

    X_df, y_df, attacks = simulate(cfg, prof)
    X = X_df.values
    y_attack = y_df["is_attack"].values.astype(int)

    W = windows(X, cfg.window_size)
    Xw = flat(W)
    end_t = np.arange(len(Xw)) + (cfg.window_size - 1)
    y_w = y_attack[end_t]

    i_tr, i_va, i_te = split_idx(len(Xw), cfg.train_fraction, cfg.val_fraction)
    tr_norm = i_tr[y_w[i_tr] == 0]
    va_norm = i_va[y_w[i_va] == 0]

    # scaling for windowed models
    sc = RobustScaler()
    Xtr = sc.fit_transform(Xw[tr_norm])
    Xva = sc.transform(Xw[va_norm])
    Xall = sc.transform(Xw)

    # -------------------------
    # Synthetic stage + 5.1 fidelity + downstream validity
    # -------------------------
    out51 = os.path.join(run_root, "5.1_synthetic_quality_utility")
    t51 = os.path.join(out51, "tables")
    f51 = os.path.join(out51, "figures")
    ensure_dir(t51); ensure_dir(f51)

    # define real baseline region (first train_fraction of full time, benign only)
    base_mask = (np.arange(len(X)) < int(cfg.train_fraction * len(X))) & (y_attack == 0)
    X_base = X[base_mask]

    # split baseline into generator-train vs holdout for privacy audit
    rng = np.random.RandomState(cfg.seed)
    n_base = X_base.shape[0]
    n_hold = int(round(cfg.privacy_holdout_fraction * n_base))
    perm = rng.permutation(n_base)
    hold_idx = perm[:n_hold]
    train_idx = perm[n_hold:]
    X_base_train = X_base[train_idx]
    X_base_hold = X_base[hold_idx]

    # fit generator on TRAIN subset only (so holdout is "non-member")
    gen = SynthGen.fit(X_base_train, seed=cfg.seed)
    X_syn = gen.sample(len(X_base_train))
    real_base = pd.DataFrame(X_base_train, columns=FEATURES)
    syn = pd.DataFrame(X_syn, columns=FEATURES)

    # (5.1) fidelity tables
    dist_fidelity(real_base, syn).to_csv(os.path.join(t51, f"distribution_fidelity_{prof.name}.csv"), index=False)
    corr_tbl, Cr, Cs = corr_summary(real_base, syn)
    corr_tbl.to_csv(os.path.join(t51, f"correlation_preservation_{prof.name}.csv"), index=False)
    acf_mad(real_base, syn, max_lag=min(48, max(6, cfg.window_size))).to_csv(os.path.join(t51, f"temporal_dependence_acf_{prof.name}.csv"), index=False)
    pd.DataFrame({"metric": ["mmd_rbf"], "value": [mmd_rbf(real_base.values, syn.values, seed=cfg.seed)]}).to_csv(
        os.path.join(t51, f"mmd_overall_{prof.name}.csv"), index=False
    )

    # (5.1) minimal figures
    subset = ["net_bytes_out", "net_conn_count", "auth_fail", "token_refresh", "proc_create_rate", "priv_exec_count", "svc_req_rate", "latency_p95"]
    fig_marginals(real_base, syn, os.path.join(f51, f"marginals_overlay_{prof.name}.png"), [s for s in subset if s in FEATURES])
    fig_corr(Cr, Cs, os.path.join(f51, f"correlation_heatmaps_{prof.name}.png"))

    # downstream validity (probe): train on real windows; optionally augment normal manifold with synthetic normal windows
    # Build synthetic windows from X_syn (generator-train length)
    Wb = windows(X_base_train, cfg.window_size)
    Xb = sc.transform(flat(Wb)) if Wb.shape[0] > 0 else np.zeros((0, Xall.shape[1]))
    yb = np.zeros(len(Xb), dtype=int)

    Xprobe = Xall[i_tr]
    yprobe = y_w[i_tr]
    if synthetic_aug and Xb.shape[0] > 0:
        jitter = 0.02 * np.random.RandomState(cfg.seed).normal(size=Xb.shape)
        Xprobe = np.vstack([Xprobe, Xb + jitter])
        yprobe = np.hstack([yprobe, yb])

    probe = LogisticRegression(max_iter=300)
    probe.fit(Xprobe, yprobe)
    p_probe = probe.predict_proba(Xall[i_te])[:, 1]
    thr_probe = float(np.quantile(p_probe[y_w[i_te] == 0], 0.99)) if (y_w[i_te] == 0).any() else 0.99
    pd.DataFrame([{"setting": "downstream_probe", **metrics(p_probe, y_w[i_te], thr_probe)}]).to_csv(
        os.path.join(t51, f"downstream_validity_{prof.name}.csv"), index=False
    )

    # -------------------------
    # Privacy audit (written to provenance only; does not alter 5.1–5.3 artifact minimality)
    # -------------------------
    prov_dir = os.path.join(run_root, "provenance")
    mia = membership_inference_audit(
        X_real_train=X_base_train,
        X_real_holdout=X_base_hold,
        X_syn=X_syn,
        seed=cfg.seed,
        mia_k=cfg.mia_k,
        mia_max_points=cfg.mia_max_points
    )
    attr = attribute_inference_audit(
        X_real_train=X_base_train,
        X_real_holdout=X_base_hold,
        X_syn=X_syn,
        feature_names=FEATURES,
        targets=cfg.attribute_targets,
        seed=cfg.seed
    )
    privacy_report = {
        "profile": prof.name,
        "generator": "AR(1)+quantile-mapping SynthGen",
        "baseline_split": {"train_n": int(X_base_train.shape[0]), "holdout_n": int(X_base_hold.shape[0])},
        "membership_inference": mia,
        "attribute_inference": attr,
        "interpretation": {
            "membership": "AUC close to 0.5 indicates weak membership signal; higher indicates potential memorization risk.",
            "attribute": "High syn-trained predictive power on real holdout indicates potential attribute inference pathways in released synthetic data."
        }
    }
    save_json(privacy_report, os.path.join(prov_dir, f"privacy_audit_{prof.name}.json"))

    # -------------------------
    # Detectors (classical + deep/forecast + topology-by-diagram-distance)
    # -------------------------
    iforest = IsolationForest(n_estimators=250, contamination=0.02, random_state=cfg.seed)
    iforest.fit(Xtr)
    s_if = -iforest.decision_function(Xall)

    pca = PCA(n_components=min(40, Xtr.shape[1]))
    Ztr = pca.fit_transform(Xtr)
    Zall = pca.transform(Xall)
    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.03)
    ocsvm.fit(Ztr)
    s_svm = -ocsvm.decision_function(Zall)

    raw_sc = RobustScaler()
    Xraw = raw_sc.fit_transform(X)
    s_fore = forecast_score(Xraw, lags=cfg.forecast_lags, alpha=cfg.forecast_alpha)[end_t]

    if TORCH_AVAILABLE:
        ae = train_ae(Xtr, Xva, cfg)
        emb, s_ae = ae_embed_err(ae, Xall)
    else:
        ae = None
        emb = Zall[:, :min(cfg.ae_embed_dim, Zall.shape[1])]
        Xrec = pca.inverse_transform(Zall)
        s_ae = ((Xrec - Xall) ** 2).mean(axis=1)

    topo = Topology()
    if include_topo:
        s_top = topo_drift_score(
            emb=emb,
            seg_len=cfg.topo_segment_len,
            stride=cfg.topo_stride,
            knn_k=cfg.topo_knn_k,
            topo=topo,
            metric=cfg.topo_distance,
            max_points=cfg.topo_max_points
        )
    else:
        s_top = np.zeros_like(s_ae)

    # calibration set = train+val
    i_cal = np.hstack([i_tr, i_va])
    c_if = calib(s_if[i_cal], y_w[i_cal])
    c_svm = calib(s_svm[i_cal], y_w[i_cal])
    c_ae = calib(s_ae[i_cal], y_w[i_cal])
    c_fore = calib(s_fore[i_cal], y_w[i_cal])
    c_top = calib(s_top[i_cal], y_w[i_cal])

    P = np.vstack([
        p_cal(c_if, s_if),
        p_cal(c_svm, s_svm),
        p_cal(c_ae, s_ae),
        p_cal(c_fore, s_fore),
        p_cal(c_top, s_top),
    ]).T

    fuser = fuse(P[i_cal], y_w[i_cal])
    p_fused = fuser.predict_proba(P)[:, 1]

    thr = threshold_by_alert_load(p_fused[i_cal], y_w[i_cal], cfg.dt_minutes, cfg.target_alerts_per_day)

    # -------------------------
    # 5.2 exports
    # -------------------------
    out52 = os.path.join(run_root, "5.2_detection_performance")
    t52 = os.path.join(out52, "tables")
    f52 = os.path.join(out52, "figures")
    ensure_dir(t52); ensure_dir(f52)

    prob_dict = {
        "IForest": p_cal(c_if, s_if),
        "OCSVM": p_cal(c_svm, s_svm),
        "Autoencoder": p_cal(c_ae, s_ae),
        "Forecast": p_cal(c_fore, s_fore),
    }
    if include_topo:
        prob_dict["Topology"] = p_cal(c_top, s_top)
    prob_dict["Fused"] = p_fused

    rows = []
    for name, p in prob_dict.items():
        thr_m = thr if name == "Fused" else float(np.quantile(p[y_w == 0], 0.99)) if (y_w == 0).any() else 0.99
        rows.append({"model": name, **metrics(p[i_te], y_w[i_te], thr_m)})
    det_tbl = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    det_tbl.to_csv(os.path.join(t52, f"detection_metrics_{prof.name}.csv"), index=False)

    pd.DataFrame([{
        "model": "Fused",
        "threshold": thr,
        "target_alerts_per_day": cfg.target_alerts_per_day,
        "topology_diagrams_mode": topo.mode_diagrams,
        "topology_distance_mode": topo.mode_distance,
        "topology_metric": cfg.topo_distance
    }]).to_csv(os.path.join(t52, f"operating_point_{prof.name}.csv"), index=False)

    df_t = ttd_lead(p_fused, thr, attacks, window_offset=(cfg.window_size - 1))
    df_t.to_csv(os.path.join(t52, f"ttd_lead_time_per_attack_{prof.name}.csv"), index=False)

    def summ(v: np.ndarray) -> Dict[str, float]:
        return {"mean": float(np.mean(v)), "median": float(np.median(v)), "p90": float(np.quantile(v, 0.9))} if v.size else {"mean": float("nan"), "median": float("nan"), "p90": float("nan")}

    save_json({
        "time_to_detect": summ(df_t["time_to_detect"].dropna().values),
        "lead_time": summ(df_t["lead_time"].dropna().values),
    }, os.path.join(t52, f"ttd_lead_time_summary_{prof.name}.json"))

    spd = int((24 * 60) / cfg.dt_minutes)
    thrs = np.quantile(p_fused[i_cal][y_w[i_cal] == 0], np.linspace(0.80, 0.999, 40)) if (y_w[i_cal] == 0).any() else np.linspace(0.8, 0.999, 40)
    rec, alerts = [], []
    benign = (y_w[i_te] == 0)
    for th in thrs:
        yp = (p_fused[i_te] >= th).astype(int)
        rec.append(float((yp[y_w[i_te] == 1] == 1).mean()) if y_w[i_te].sum() else float("nan"))
        alerts.append(float((yp[benign] == 1).mean() * spd) if benign.any() else float("nan"))
    proxy = pd.DataFrame({"threshold": thrs, "recall": rec, "alerts_per_day": alerts})
    proxy.to_csv(os.path.join(t52, f"alert_load_proxy_{prof.name}.csv"), index=False)

    fig_roc_pr(y_w[i_te], {k: v[i_te] for k, v in prob_dict.items()}, os.path.join(f52, f"roc_pr_{prof.name}.png"))
    fig_timeline(end_t, p_fused, attacks, os.path.join(f52, f"detection_timeline_{prof.name}.png"), f"Detection timeline (window end) - {prof.name}")
    fig_hist_ttd_lead(df_t, os.path.join(f52, f"ttd_lead_hist_{prof.name}.png"))
    fig_alert_tradeoff(np.array(rec, dtype=float), np.array(alerts, dtype=float), os.path.join(f52, f"alert_load_tradeoff_{prof.name}.png"))

    fused_m = metrics(p_fused[i_te], y_w[i_te], thr)

    # also store a short provenance note about topology capability
    save_json(
        {
            "profile": prof.name,
            "topology": {
                "diagrams_mode": topo.mode_diagrams,
                "distance_mode": topo.mode_distance,
                "metric": cfg.topo_distance,
                "max_points": cfg.topo_max_points
            },
            "privacy": {
                "membership_auc": mia.get("auc", None),
                "tpr_at_1pct_fpr": mia.get("tpr_at_1pct_fpr", None)
            }
        },
        os.path.join(prov_dir, f"run_extensions_{prof.name}.json")
    )

    summary = RunSummary(
        profile=prof.name,
        topo_diagrams_mode=topo.mode_diagrams,
        topo_distance_mode=topo.mode_distance,
        topo_metric_used=cfg.topo_distance,
        fused_threshold=float(thr),
        fused_metrics=fused_m,
        privacy_membership_auc=mia.get("auc", None),
        privacy_tpr_at_1pct_fpr=mia.get("tpr_at_1pct_fpr", None),
    )

    cache = {
        "scaler": sc,
        "raw_scaler": raw_sc,
        "iforest": iforest,
        "pca": pca,
        "ocsvm": ocsvm,
        "ae": ae,
        "cal": {"if": c_if, "svm": c_svm, "ae": c_ae, "fore": c_fore, "top": c_top},
        "fuser": fuser,
        "include_topo": include_topo,
        "topo_meta": {"diagrams_mode": topo.mode_diagrams, "distance_mode": topo.mode_distance},
        "privacy_meta": {"membership_auc": mia.get("auc", None), "tpr_at_1pct_fpr": mia.get("tpr_at_1pct_fpr", None)}
    }

    return summary, cache


# =============================================================================
# 5.3: cross-profile, ablations, sensitivity (minimal)
# =============================================================================

def eval_on(cfg: Config, prof: Profile, cache: Dict, thr: float) -> Dict[str, float]:
    X_df, y_df, _ = simulate(cfg, prof)
    X = X_df.values
    y_attack = y_df["is_attack"].values.astype(int)

    W = windows(X, cfg.window_size)
    Xw = flat(W)
    end_t = np.arange(len(Xw)) + (cfg.window_size - 1)
    y_w = y_attack[end_t]

    _, _, i_te = split_idx(len(Xw), cfg.train_fraction, cfg.val_fraction)

    sc: RobustScaler = cache["scaler"]
    Xall = sc.transform(Xw)

    iforest: IsolationForest = cache["iforest"]
    s_if = -iforest.decision_function(Xall)

    pca: PCA = cache["pca"]
    Zall = pca.transform(Xall)

    ocsvm: OneClassSVM = cache["ocsvm"]
    s_svm = -ocsvm.decision_function(Zall)

    raw_sc: RobustScaler = cache["raw_scaler"]
    Xraw = raw_sc.transform(X)
    s_fore = forecast_score(Xraw, lags=cfg.forecast_lags, alpha=cfg.forecast_alpha)[end_t]

    if TORCH_AVAILABLE and cache.get("ae") is not None:
        emb, s_ae = ae_embed_err(cache["ae"], Xall)
    else:
        emb = Zall[:, :min(cfg.ae_embed_dim, Zall.shape[1])]
        Xrec = pca.inverse_transform(Zall)
        s_ae = ((Xrec - Xall) ** 2).mean(axis=1)

    topo = Topology()
    if cache.get("include_topo", True):
        s_top = topo_drift_score(
            emb=emb,
            seg_len=cfg.topo_segment_len,
            stride=cfg.topo_stride,
            knn_k=cfg.topo_knn_k,
            topo=topo,
            metric=cfg.topo_distance,
            max_points=cfg.topo_max_points
        )
    else:
        s_top = np.zeros_like(s_ae)

    cal = cache["cal"]
    P = np.vstack([
        p_cal(cal["if"], s_if),
        p_cal(cal["svm"], s_svm),
        p_cal(cal["ae"], s_ae),
        p_cal(cal["fore"], s_fore),
        p_cal(cal["top"], s_top),
    ]).T

    p_f = cache["fuser"].predict_proba(P)[:, 1]
    return metrics(p_f[i_te], y_w[i_te], thr)


def robustness(cfg: Config, profs: List[Profile], run_root: str, main_cache: Dict, main_thr: float) -> None:
    out53 = os.path.join(run_root, "5.3_robustness_contribution")
    t53 = os.path.join(out53, "tables")
    f53 = os.path.join(out53, "figures")
    ensure_dir(t53); ensure_dir(f53)

    # Cross-profile
    rows = []
    for p in profs:
        m = eval_on(cfg, p, main_cache, main_thr)
        rows.append({"train_profile": profs[0].name, "test_profile": p.name, **m})
    cross = pd.DataFrame(rows)
    cross.to_csv(os.path.join(t53, "cross_profile_metrics.csv"), index=False)
    fig_bar([f"Test={r['test_profile']}" for r in rows], [r["roc_auc"] for r in rows], os.path.join(f53, "cross_profile_roc_auc.png"),
            "Cross-profile ROC-AUC (trained on Profile_A)")

    # Ablations
    base = profs[0]
    settings = [
        ("Full (synthetic+topology)", True, True),
        ("No synthetic augmentation", False, True),
        ("No topology", True, False),
        ("No synthetic & no topology", False, False),
    ]

    ab = []
    fast_cfg = Config(**{**asdict(cfg), "ae_epochs": max(8, int(round(cfg.ae_epochs * 0.6)))})
    for label, syn, topo in settings:
        tmp = os.path.join(run_root, "_tmp_ablation")
        ensure_dir(tmp)
        summ, _ = run_one(fast_cfg, base, tmp, synthetic_aug=syn, include_topo=topo)
        ab.append({"setting": label, **summ.fused_metrics})
    ab_df = pd.DataFrame(ab)
    ab_df.to_csv(os.path.join(t53, "ablation_metrics.csv"), index=False)
    fig_bar(ab_df["setting"].tolist(), ab_df["roc_auc"].tolist(), os.path.join(f53, "ablation_roc_auc.png"),
            "Ablation: contribution of synthetic augmentation and topology")

    # Sensitivity (window size)
    win_sizes = [12, 24, 48]
    sens = []
    for ws in win_sizes:
        cfg2 = Config(**{**asdict(fast_cfg), "window_size": ws})
        tmp = os.path.join(run_root, "_tmp_sensitivity", f"ws_{ws}")
        ensure_dir(tmp)
        summ, _ = run_one(cfg2, base, tmp, synthetic_aug=True, include_topo=True)
        sens.append({"setting": f"window_size={ws}", **summ.fused_metrics})
    sens_df = pd.DataFrame(sens)
    sens_df.to_csv(os.path.join(t53, "sensitivity_window_size.csv"), index=False)
    fig_bar(sens_df["setting"].tolist(), sens_df["roc_auc"].tolist(), os.path.join(f53, "sensitivity_window_size_roc_auc.png"),
            "Sensitivity: window size vs ROC-AUC (fused)")


# =============================================================================
# Main entry point
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip_robustness", action="store_true", help="Skip 5.3; still produces 5.1 and 5.2")
    ap.add_argument("--topo_metric", type=str, default=None, choices=[None, "wasserstein", "bottleneck"],
                    help="Override topology drift metric.")
    args = ap.parse_args()

    cfg = Config(seed=int(args.seed))
    if args.topo_metric is not None:
        cfg.topo_distance = args.topo_metric

    profs = profiles()

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_root = os.path.join(args.outdir, f"run_{ts}")
    ensure_dir(run_root)

    save_json({
        "config": asdict(cfg),
        "features": FEATURES,
        "profiles": [asdict(p) for p in profs],
        "notes": {
            "purpose": "Artifacts for Results 5.1–5.3",
            "privacy_audit": "Written to provenance/ (JSON) to preserve minimal Results artifacts",
            "topology": "Uses ripser+persim if available; otherwise proxy diagrams + approximate distances"
        },
    }, os.path.join(run_root, "run_config.json"))

    summ, cache = run_one(cfg, profs[0], run_root, synthetic_aug=True, include_topo=True)
    save_json(asdict(summ), os.path.join(run_root, "run_summary.json"))

    if not args.skip_robustness:
        robustness(cfg, profs, run_root, cache, summ.fused_threshold)

    # compact README for the run folder
    with open(os.path.join(run_root, "README_RESULTS.txt"), "w", encoding="utf-8") as f:
        f.write("Results artifacts generated by topological_synthetic_ids_results_pipeline_enhanced.py\n\n")
        f.write("Folder layout:\n")
        f.write("  5.1_synthetic_quality_utility/{tables,figures}\n")
        f.write("  5.2_detection_performance/{tables,figures}\n")
        f.write("  5.3_robustness_contribution/{tables,figures}\n")
        f.write("  provenance/{environment.json, pip_freeze.txt (if available), git_info.json (if available),\n")
        f.write("             script_sha256.json, dataset_fingerprint.json, privacy_audit_<Profile>.json}\n\n")
        f.write("Topology drift metric used: %s\n" % cfg.topo_distance)

    print(f"DONE. Results written to: {run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

