#!/usr/bin/env python3
"""Run TrimCal experiments and build paper-ready artifacts.

The experiment studies post-hoc calibration when both the model-training labels
and the calibration labels are corrupted, while the held-out test labels remain
clean.  All datasets are local sklearn datasets or synthetic generators.
"""

from __future__ import annotations

import argparse
import platform
import json
import math
import shutil
import subprocess
import textwrap
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine, make_classification
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
PAPER = ROOT / "papers" / "trimcal"
LOGS = ROOT / "logs"

SEEDS = [11, 23, 37, 51, 73, 91]
MAIN_NOISE_RATES = [0.0, 0.1, 0.2, 0.3, 0.4]
ROBUST_NOISE_RATES = [0.2, 0.3]
Q_GRID = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
GATE_CENTERS = [0.25, 0.29, 0.33, 0.35]
GATE_WIDTHS = [0.08, 0.12, 0.16]
EPS = 1e-5
PRED_CLIP = 0.02


@dataclass(frozen=True)
class Dataset:
    name: str
    display: str
    X: np.ndarray
    y: np.ndarray
    family: str


def ensure_dirs() -> None:
    for directory in [DATA, FIGURES, PAPER, LOGS]:
        directory.mkdir(parents=True, exist_ok=True)


def make_datasets() -> list[Dataset]:
    cancer = load_breast_cancer()
    wine = load_wine()
    digits = load_digits()
    iris = load_iris()

    syn_overlap_X, syn_overlap_y = make_classification(
        n_samples=1800,
        n_features=24,
        n_informative=8,
        n_redundant=8,
        n_clusters_per_class=2,
        class_sep=0.72,
        flip_y=0.02,
        random_state=1001,
    )
    syn_sparse_X, syn_sparse_y = make_classification(
        n_samples=1900,
        n_features=72,
        n_informative=7,
        n_redundant=5,
        n_repeated=0,
        n_clusters_per_class=3,
        class_sep=0.95,
        flip_y=0.015,
        random_state=1002,
    )
    syn_imb_X, syn_imb_y = make_classification(
        n_samples=2200,
        n_features=30,
        n_informative=10,
        n_redundant=8,
        weights=[0.78, 0.22],
        class_sep=0.88,
        flip_y=0.015,
        random_state=1003,
    )

    return [
        Dataset("breast_cancer", "Breast Cancer", cancer.data.astype(float), cancer.target.astype(int), "real"),
        Dataset("wine_class0", "Wine Class 0", wine.data.astype(float), (wine.target == 0).astype(int), "real"),
        Dataset("wine_class2", "Wine Class 2", wine.data.astype(float), (wine.target == 2).astype(int), "real"),
        Dataset("digits_high", "Digits High", digits.data.astype(float), (digits.target >= 5).astype(int), "real"),
        Dataset("digits_even", "Digits Even", digits.data.astype(float), (digits.target % 2 == 0).astype(int), "real"),
        Dataset("iris_versicolor", "Iris Versicolor", iris.data.astype(float), (iris.target == 1).astype(int), "real"),
        Dataset("synthetic_overlap", "Synthetic Overlap", syn_overlap_X.astype(float), syn_overlap_y.astype(int), "synthetic"),
        Dataset("synthetic_sparse", "Synthetic Sparse", syn_sparse_X.astype(float), syn_sparse_y.astype(int), "synthetic"),
        Dataset("synthetic_imbalance", "Synthetic Imbalance", syn_imb_X.astype(float), syn_imb_y.astype(int), "synthetic"),
    ]


def split_data(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, ...]:
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, train_size=0.55, stratify=y, random_state=seed
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_tmp, y_tmp, train_size=0.45, stratify=y_tmp, random_state=seed + 1000
    )
    return X_train, X_cal, X_test, y_train, y_cal, y_test


def corrupt_labels(y: np.ndarray, rate: float, mode: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y_noisy = np.asarray(y).astype(int).copy()
    if rate <= 0:
        return y_noisy
    if mode == "symmetric":
        n_flip = int(round(rate * len(y_noisy)))
        idx = rng.choice(len(y_noisy), size=n_flip, replace=False)
        y_noisy[idx] = 1 - y_noisy[idx]
        return y_noisy
    if mode == "asymmetric":
        # A common annotation-bias pattern: positives are missed more often than
        # negatives are hallucinated.  The multiplier keeps the overall corruption
        # near the requested rate while preserving class asymmetry.
        pos_rate = min(0.85, 1.35 * rate)
        neg_rate = min(0.55, 0.55 * rate)
        pos = np.where(y_noisy == 1)[0]
        neg = np.where(y_noisy == 0)[0]
        pos_flip = rng.choice(pos, size=int(round(pos_rate * len(pos))), replace=False) if len(pos) else []
        neg_flip = rng.choice(neg, size=int(round(neg_rate * len(neg))), replace=False) if len(neg) else []
        idx = np.concatenate([np.asarray(pos_flip, dtype=int), np.asarray(neg_flip, dtype=int)])
        y_noisy[idx] = 1 - y_noisy[idx]
        return y_noisy
    raise ValueError(f"unknown noise mode: {mode}")


def rf_model(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=160,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )


def et_model(seed: int) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=180,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )


def gb_model(seed: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=110,
        learning_rate=0.055,
        max_depth=2,
        min_samples_leaf=3,
        random_state=seed,
    )


MODEL_BUILDERS: dict[str, Callable[[int], object]] = {
    "rf": rf_model,
    "extra_trees": et_model,
    "gb": gb_model,
}


def proba_pos(model: object, X: np.ndarray) -> np.ndarray:
    p = model.predict_proba(X)
    if p.shape[1] == 1:
        return np.full(len(X), float(model.classes_[0] == 1))
    cls = list(model.classes_).index(1)
    return np.clip(p[:, cls], EPS, 1.0 - EPS)


def ece(y_true: np.ndarray, p_pos: np.ndarray, n_bins: int = 15) -> float:
    y_true = np.asarray(y_true).astype(int)
    p_pos = np.clip(np.asarray(p_pos), EPS, 1.0 - EPS)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (p_pos >= lo) & (p_pos <= hi)
        else:
            mask = (p_pos >= lo) & (p_pos < hi)
        if mask.any():
            out += mask.mean() * abs(float(y_true[mask].mean()) - float(p_pos[mask].mean()))
    return float(out)


def adaptive_ece(y_true: np.ndarray, p_pos: np.ndarray, n_bins: int = 15) -> float:
    y_true = np.asarray(y_true).astype(int)
    p_pos = np.clip(np.asarray(p_pos), EPS, 1.0 - EPS)
    order = np.argsort(p_pos)
    bins = np.array_split(order, min(n_bins, len(order)))
    out = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        out += (len(idx) / len(y_true)) * abs(float(y_true[idx].mean()) - float(p_pos[idx].mean()))
    return float(out)


def platt_calibrate(p_cal: np.ndarray, y_cal: np.ndarray, p_eval: np.ndarray) -> np.ndarray:
    X_cal = logit(np.clip(p_cal, EPS, 1.0 - EPS)).reshape(-1, 1)
    X_eval = logit(np.clip(p_eval, EPS, 1.0 - EPS)).reshape(-1, 1)
    model = LogisticRegression(max_iter=1000, random_state=0)
    model.fit(X_cal, y_cal)
    return np.clip(model.predict_proba(X_eval)[:, 1], PRED_CLIP, 1.0 - PRED_CLIP)


def beta_calibrate(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_eval: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    p_cal = np.clip(p_cal, EPS, 1.0 - EPS)
    p_eval = np.clip(p_eval, EPS, 1.0 - EPS)
    X_cal = np.column_stack([np.log(p_cal), np.log1p(-p_cal)])
    X_eval = np.column_stack([np.log(p_eval), np.log1p(-p_eval)])
    model = LogisticRegression(max_iter=1000, random_state=0)
    model.fit(X_cal, y_cal, sample_weight=sample_weight)
    return np.clip(model.predict_proba(X_eval)[:, 1], PRED_CLIP, 1.0 - PRED_CLIP)


def isotonic_calibrate(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    p_eval: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(np.asarray(p_cal), np.asarray(y_cal), sample_weight=sample_weight)
    return np.clip(model.predict(np.asarray(p_eval)), PRED_CLIP, 1.0 - PRED_CLIP)


def noisy_loss(p_cal: np.ndarray, y_cal_noisy: np.ndarray) -> np.ndarray:
    return -np.log(np.where(y_cal_noisy == 1, p_cal, 1.0 - p_cal) + EPS)


def trim_mask(p_cal: np.ndarray, y_cal_noisy: np.ndarray, keep_quantile: float) -> np.ndarray:
    if keep_quantile >= 1.0:
        return np.ones(len(y_cal_noisy), dtype=bool)
    loss = noisy_loss(p_cal, y_cal_noisy)
    cutoff = float(np.quantile(loss, keep_quantile))
    mask = loss <= cutoff
    if mask.sum() < 12 or len(np.unique(y_cal_noisy[mask])) < 2:
        return np.ones(len(y_cal_noisy), dtype=bool)
    return mask


def confidence_weights(p_cal: np.ndarray, y_cal_noisy: np.ndarray) -> np.ndarray:
    loss = noisy_loss(p_cal, y_cal_noisy)
    med = float(np.median(loss))
    mad = float(np.median(np.abs(loss - med)) + 1e-6)
    z = (loss - med) / (1.4826 * mad)
    return np.clip(expit(-z), 0.05, 1.0)


def apparent_contradiction(p_cal: np.ndarray, y_cal_noisy: np.ndarray) -> float:
    return float(np.mean((p_cal >= 0.5) != (y_cal_noisy == 1)))


def gated_lwcal(
    p_cal: np.ndarray,
    y_cal_noisy: np.ndarray,
    p_eval: np.ndarray,
    center: float = 0.29,
    width: float = 0.12,
) -> np.ndarray:
    """Loss-weighted isotonic with a high-noise fallback to the raw model score."""
    weighted = isotonic_calibrate(
        p_cal,
        y_cal_noisy,
        p_eval,
        sample_weight=confidence_weights(p_cal, y_cal_noisy),
    )
    raw = np.clip(p_eval, PRED_CLIP, 1.0 - PRED_CLIP)
    # The gate is intentionally conservative: below roughly 29% apparent
    # disagreement it trusts the calibrator; above that it gradually backs off
    # to the raw rank-preserving score rather than forcing a noisy monotone map.
    rho = float(np.clip((apparent_contradiction(p_cal, y_cal_noisy) - center) / width, 0.0, 1.0))
    return np.clip((1.0 - rho) * weighted + rho * raw, PRED_CLIP, 1.0 - PRED_CLIP)


def conditional_ece(y_true: np.ndarray, p_pos: np.ndarray, mask: np.ndarray, n_bins: int = 10) -> float:
    if int(mask.sum()) < 4:
        return math.nan
    return ece(np.asarray(y_true)[mask], np.asarray(p_pos)[mask], n_bins=min(n_bins, int(mask.sum())))


def eval_metrics(y_true: np.ndarray, p_pos: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    p_pos = np.clip(np.asarray(p_pos), PRED_CLIP, 1.0 - PRED_CLIP)
    pred = (p_pos >= threshold).astype(int)
    out = {
        "ece": ece(y_true, p_pos),
        "adaptive_ece": adaptive_ece(y_true, p_pos),
        "brier": float(brier_score_loss(y_true, p_pos)),
        "nll": float(log_loss(y_true, np.column_stack([1.0 - p_pos, p_pos]), labels=[0, 1])),
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
    }
    class0 = conditional_ece(y_true, p_pos, y_true == 0)
    class1 = conditional_ece(y_true, p_pos, y_true == 1)
    out["classwise_ece"] = float(np.nanmean([class0, class1]))
    out["class_ece_gap"] = float(abs(class1 - class0)) if not (math.isnan(class0) or math.isnan(class1)) else math.nan
    minority_class = int(np.argmin(np.bincount(np.asarray(y_true).astype(int), minlength=2)))
    out["minority_ece"] = class0 if minority_class == 0 else class1
    try:
        out["auc"] = float(roc_auc_score(y_true, p_pos))
        out["auprc"] = float(average_precision_score(y_true, p_pos))
    except ValueError:
        out["auc"] = math.nan
        out["auprc"] = math.nan
    return out


def calibration_methods(p_cal: np.ndarray, y_cal_noisy: np.ndarray, p_test: np.ndarray) -> dict[str, np.ndarray]:
    weights = confidence_weights(p_cal, y_cal_noisy)
    mask_beta = trim_mask(p_cal, y_cal_noisy, 0.70)
    mask_iso = trim_mask(p_cal, y_cal_noisy, 0.80)
    return {
        "raw": np.clip(p_test, PRED_CLIP, 1.0 - PRED_CLIP),
        "platt": platt_calibrate(p_cal, y_cal_noisy, p_test),
        "isotonic": isotonic_calibrate(p_cal, y_cal_noisy, p_test),
        "beta": beta_calibrate(p_cal, y_cal_noisy, p_test),
        "lwcal": isotonic_calibrate(p_cal, y_cal_noisy, p_test, sample_weight=weights),
        "gated_lwcal": gated_lwcal(p_cal, y_cal_noisy, p_test),
        "trimcal_iso": isotonic_calibrate(p_cal[mask_iso], y_cal_noisy[mask_iso], p_test),
        "trimcal_beta": beta_calibrate(p_cal[mask_beta], y_cal_noisy[mask_beta], p_test),
    }


def q_sweep_methods(p_cal: np.ndarray, y_cal_noisy: np.ndarray, p_test: np.ndarray) -> dict[float, np.ndarray]:
    out = {}
    for q in Q_GRID:
        mask = trim_mask(p_cal, y_cal_noisy, q)
        out[q] = beta_calibrate(p_cal[mask], y_cal_noisy[mask], p_test)
    return out


def run_main_experiment(datasets: list[Dataset]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    q_rows: list[dict[str, object]] = []
    calib_rows: list[dict[str, object]] = []
    gate_rows: list[dict[str, object]] = []
    oracle_rows: list[dict[str, object]] = []

    for data in datasets:
        for seed in SEEDS:
            X_train, X_cal, X_test, y_train, y_cal, y_test = split_data(data.X, data.y, seed)
            for noise_mode in ["symmetric", "asymmetric"]:
                for noise_rate in MAIN_NOISE_RATES:
                    noise_seed = seed * 10000 + int(noise_rate * 1000) + (0 if noise_mode == "symmetric" else 997)
                    y_train_noisy = corrupt_labels(y_train, noise_rate, noise_mode, noise_seed)
                    y_cal_noisy = corrupt_labels(y_cal, noise_rate, noise_mode, noise_seed + 333)
                    model = rf_model(seed)
                    model.fit(X_train, y_train_noisy)
                    p_cal = proba_pos(model, X_cal)
                    p_test = proba_pos(model, X_test)
                    label_noise_train = float(np.mean(y_train_noisy != y_train))
                    label_noise_cal = float(np.mean(y_cal_noisy != y_cal))
                    cell = f"{data.name}|{seed}|rf|{noise_mode}|{noise_rate:.2f}"

                    for method, p_eval in calibration_methods(p_cal, y_cal_noisy, p_test).items():
                        row = {
                            "experiment": "main",
                            "cell": cell,
                            "dataset": data.name,
                            "dataset_display": data.display,
                            "dataset_family": data.family,
                            "seed": seed,
                            "base_model": "rf",
                            "noise_mode": noise_mode,
                            "noise_rate": noise_rate,
                            "observed_train_noise": label_noise_train,
                            "observed_cal_noise": label_noise_cal,
                            "method": method,
                            **eval_metrics(y_test, p_eval),
                        }
                        rows.append(row)

                    if noise_rate > 0:
                        oracle_eval = isotonic_calibrate(p_cal, y_cal, p_test)
                        oracle_rows.append(
                            {
                                "experiment": "clean_calibration_oracle",
                                "cell": cell,
                                "dataset": data.name,
                                "dataset_display": data.display,
                                "dataset_family": data.family,
                                "seed": seed,
                                "base_model": "rf",
                                "noise_mode": noise_mode,
                                "noise_rate": noise_rate,
                                "method": "clean_isotonic_oracle",
                                **eval_metrics(y_test, oracle_eval),
                            }
                        )
                        for q, p_eval in q_sweep_methods(p_cal, y_cal_noisy, p_test).items():
                            q_rows.append(
                                {
                                    "cell": cell,
                                    "dataset": data.name,
                                    "seed": seed,
                                    "noise_mode": noise_mode,
                                    "noise_rate": noise_rate,
                                    "keep_quantile": q,
                                    **eval_metrics(y_test, p_eval),
                                }
                            )
                        for center in GATE_CENTERS:
                            for width in GATE_WIDTHS:
                                p_eval = gated_lwcal(p_cal, y_cal_noisy, p_test, center=center, width=width)
                                gate_rows.append(
                                    {
                                        "cell": cell,
                                        "dataset": data.name,
                                        "seed": seed,
                                        "noise_mode": noise_mode,
                                        "noise_rate": noise_rate,
                                        "gate_center": center,
                                        "gate_width": width,
                                        **eval_metrics(y_test, p_eval),
                                    }
                                )

                    if data.name in {"digits_high", "synthetic_overlap"} and seed in {11, 23} and noise_rate in {0.2, 0.3}:
                        methods = calibration_methods(p_cal, y_cal_noisy, p_test)
                        for method in ["raw", "isotonic", "lwcal", "gated_lwcal"]:
                            p_eval = methods[method]
                            bins = np.linspace(0, 1, 11)
                            for lo, hi in zip(bins[:-1], bins[1:]):
                                mask = (p_eval >= lo) & ((p_eval <= hi) if hi == 1.0 else (p_eval < hi))
                                if not mask.any():
                                    continue
                                calib_rows.append(
                                    {
                                        "dataset": data.name,
                                        "seed": seed,
                                        "noise_mode": noise_mode,
                                        "noise_rate": noise_rate,
                                        "method": method,
                                        "bin_lo": lo,
                                        "bin_hi": hi,
                                        "count": int(mask.sum()),
                                        "confidence": float(p_eval[mask].mean()),
                                        "accuracy": float(y_test[mask].mean()),
                                    }
                                )

    return pd.DataFrame(rows), pd.DataFrame(q_rows), pd.DataFrame(calib_rows), pd.DataFrame(gate_rows), pd.DataFrame(oracle_rows)


def run_base_model_robustness(datasets: list[Dataset]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    robust_seeds = SEEDS[:3]
    for data in datasets:
        for seed in robust_seeds:
            X_train, X_cal, X_test, y_train, y_cal, y_test = split_data(data.X, data.y, seed)
            for base_model, builder in MODEL_BUILDERS.items():
                for noise_mode in ["symmetric", "asymmetric"]:
                    for noise_rate in ROBUST_NOISE_RATES:
                        noise_seed = seed * 20000 + int(noise_rate * 1000) + (0 if noise_mode == "symmetric" else 1777)
                        y_train_noisy = corrupt_labels(y_train, noise_rate, noise_mode, noise_seed)
                        y_cal_noisy = corrupt_labels(y_cal, noise_rate, noise_mode, noise_seed + 333)
                        model = builder(seed)
                        model.fit(X_train, y_train_noisy)
                        p_cal = proba_pos(model, X_cal)
                        p_test = proba_pos(model, X_test)
                        cell = f"{data.name}|{seed}|{base_model}|{noise_mode}|{noise_rate:.2f}"
                        methods = calibration_methods(p_cal, y_cal_noisy, p_test)
                        for method in ["raw", "isotonic", "beta", "lwcal", "gated_lwcal"]:
                            rows.append(
                                {
                                    "experiment": "base_model",
                                    "cell": cell,
                                    "dataset": data.name,
                                    "dataset_display": data.display,
                                    "dataset_family": data.family,
                                    "seed": seed,
                                    "base_model": base_model,
                                    "noise_mode": noise_mode,
                                    "noise_rate": noise_rate,
                                    "method": method,
                                    **eval_metrics(y_test, methods[method]),
                                }
                            )
    return pd.DataFrame(rows)


def summarize(
    df: pd.DataFrame,
    q_df: pd.DataFrame,
    robust_df: pd.DataFrame,
    gate_df: pd.DataFrame,
    oracle_df: pd.DataFrame,
    datasets: list[Dataset],
) -> None:
    noisy = df[df["noise_rate"] > 0].copy()
    main_summary = noisy.groupby("method")[
        ["ece", "adaptive_ece", "brier", "nll", "auc", "macro_f1", "classwise_ece", "minority_ece"]
    ].agg(["mean", "std", "count"])
    main_summary.to_csv(DATA / "main_summary.csv")

    by_noise = noisy.groupby(["noise_rate", "method"])[["ece", "brier", "nll"]].mean().reset_index()
    by_noise.to_csv(DATA / "noise_rate_summary.csv", index=False)

    by_mode = noisy.groupby(["noise_mode", "method"])[["ece", "brier", "nll"]].mean().reset_index()
    by_mode.to_csv(DATA / "noise_mode_summary.csv", index=False)

    q_summary = q_df.groupby("keep_quantile")[["ece", "brier", "nll"]].agg(["mean", "std", "count"])
    q_summary.to_csv(DATA / "q_sweep_summary.csv")

    gate_summary = gate_df.groupby(["gate_center", "gate_width"])[
        ["ece", "brier", "nll", "classwise_ece", "minority_ece"]
    ].agg(["mean", "std", "count"])
    gate_summary.to_csv(DATA / "gate_sensitivity_summary.csv")

    oracle_summary = oracle_df.groupby("method")[["ece", "brier", "nll", "auc"]].agg(["mean", "std", "count"])
    oracle_summary.to_csv(DATA / "oracle_summary.csv")

    robust_noisy = robust_df[robust_df["noise_rate"] > 0].copy()
    robust_summary = robust_noisy.groupby(["base_model", "method"])[["ece", "brier", "nll", "auc"]].mean().reset_index()
    robust_summary.to_csv(DATA / "base_model_summary.csv", index=False)

    dataset_rows = []
    for data in datasets:
        dataset_rows.append(
            {
                "dataset": data.name,
                "display": data.display,
                "family": data.family,
                "n_samples": int(data.X.shape[0]),
                "n_features": int(data.X.shape[1]),
                "positive_rate": float(np.mean(data.y)),
            }
        )
    pd.DataFrame(dataset_rows).to_csv(DATA / "dataset_summary.csv", index=False)

    paired_delta_tables(noisy, robust_noisy)
    win_rate_tables(noisy)
    write_latex_tables(noisy, robust_noisy, q_df, gate_df, oracle_df, datasets)


def paired_bootstrap_delta(
    pivot: pd.DataFrame,
    candidate: str,
    baseline: str,
    metric: str,
    n_boot: int = 1200,
    seed: int = 913,
) -> tuple[float, float, float]:
    pair = pivot[[candidate, baseline]].dropna()
    diff = pair[candidate].to_numpy() - pair[baseline].to_numpy()
    mean = float(diff.mean())
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(diff), size=len(diff))
        boots.append(float(diff[idx].mean()))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return mean, float(lo), float(hi)


def paired_delta_tables(noisy: pd.DataFrame, robust_noisy: pd.DataFrame) -> None:
    rows = []
    for metric in ["ece", "brier", "nll"]:
        pivot = noisy.pivot_table(index="cell", columns="method", values=metric, aggfunc="mean")
        for baseline in ["raw", "platt", "isotonic", "beta", "lwcal"]:
            mean, lo, hi = paired_bootstrap_delta(pivot, "gated_lwcal", baseline, metric)
            rows.append(
                {
                    "scope": "main_rf",
                    "metric": metric,
                    "candidate": "gated_lwcal",
                    "baseline": baseline,
                    "delta": mean,
                    "ci_low": lo,
                    "ci_high": hi,
                    "direction": "negative_is_better",
                }
            )
    for metric in ["ece", "brier", "nll"]:
        pivot = robust_noisy.pivot_table(index="cell", columns="method", values=metric, aggfunc="mean")
        for baseline in ["raw", "isotonic", "beta", "lwcal"]:
            mean, lo, hi = paired_bootstrap_delta(pivot, "gated_lwcal", baseline, metric, seed=1117)
            rows.append(
                {
                    "scope": "base_model_robustness",
                    "metric": metric,
                    "candidate": "gated_lwcal",
                    "baseline": baseline,
                    "delta": mean,
                    "ci_low": lo,
                    "ci_high": hi,
                    "direction": "negative_is_better",
                }
            )
    pd.DataFrame(rows).to_csv(DATA / "paired_deltas.csv", index=False)


def win_rate_tables(noisy: pd.DataFrame) -> None:
    rows = []
    for metric in ["ece", "brier", "nll"]:
        pivot = noisy.pivot_table(index="cell", columns="method", values=metric, aggfunc="mean")
        for baseline in ["raw", "platt", "isotonic", "beta", "lwcal"]:
            pair = pivot[["gated_lwcal", baseline]].dropna()
            wins = float((pair["gated_lwcal"] < pair[baseline]).mean())
            rows.append({"metric": metric, "baseline": baseline, "win_rate": wins, "n_cells": int(len(pair))})
    pd.DataFrame(rows).to_csv(DATA / "win_rates.csv", index=False)


def fmt3(value: float) -> str:
    return f"{value:.3f}"


def pct(value: float) -> str:
    return f"{100.0 * value:.1f}\\%"


def write_latex_tables(
    noisy: pd.DataFrame,
    robust_noisy: pd.DataFrame,
    q_df: pd.DataFrame,
    gate_df: pd.DataFrame,
    oracle_df: pd.DataFrame,
    datasets: list[Dataset],
) -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    main = noisy.groupby("method")[["ece", "brier", "nll", "auc"]].mean().sort_values("nll")
    names = {
        "raw": "Raw RF",
        "platt": "Platt",
        "isotonic": "Isotonic",
        "beta": "Beta",
        "lwcal": "LWCal",
        "gated_lwcal": "Gated-LWCal",
        "trimcal_iso": "TrimCal-Iso",
        "trimcal_beta": "TrimCal-Beta",
        "clean_isotonic_oracle": "Clean-Iso Oracle",
    }
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Method & ECE $\\downarrow$ & Brier $\\downarrow$ & NLL $\\downarrow$ & AUC $\\uparrow$\\\\",
        "\\midrule",
    ]
    best = {
        "ece": main["ece"].idxmin(),
        "brier": main["brier"].idxmin(),
        "nll": main["nll"].idxmin(),
        "auc": main["auc"].idxmax(),
    }
    for method, row in main.iterrows():
        vals = []
        for metric in ["ece", "brier", "nll", "auc"]:
            value = fmt3(row[metric])
            if best[metric] == method:
                value = f"\\textbf{{{value}}}"
            vals.append(value)
        lines.append(f"{names.get(method, method)} & {' & '.join(vals)}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "table_main.tex").write_text("\n".join(lines) + "\n")

    oracle_part = noisy[noisy["method"].isin(["raw", "lwcal", "gated_lwcal"])].groupby("method")[
        ["ece", "brier", "nll"]
    ].mean()
    oracle_clean = oracle_df.groupby("method")[["ece", "brier", "nll"]].mean()
    oracle_lines = [
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Calibration labels & ECE $\\downarrow$ & Brier $\\downarrow$ & NLL $\\downarrow$\\\\",
        "\\midrule",
        f"Noisy / Raw RF & {fmt3(oracle_part.loc['raw', 'ece'])} & "
        f"{fmt3(oracle_part.loc['raw', 'brier'])} & {fmt3(oracle_part.loc['raw', 'nll'])}\\\\",
        f"Noisy / LWCal & {fmt3(oracle_part.loc['lwcal', 'ece'])} & "
        f"{fmt3(oracle_part.loc['lwcal', 'brier'])} & {fmt3(oracle_part.loc['lwcal', 'nll'])}\\\\",
        f"Noisy / G-LWCal & {fmt3(oracle_part.loc['gated_lwcal', 'ece'])} & "
        f"{fmt3(oracle_part.loc['gated_lwcal', 'brier'])} & {fmt3(oracle_part.loc['gated_lwcal', 'nll'])}\\\\",
        f"Clean / Iso oracle & {fmt3(oracle_clean.loc['clean_isotonic_oracle', 'ece'])} & "
        f"{fmt3(oracle_clean.loc['clean_isotonic_oracle', 'brier'])} & "
        f"{fmt3(oracle_clean.loc['clean_isotonic_oracle', 'nll'])}\\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (PAPER / "table_oracle.tex").write_text("\n".join(oracle_lines) + "\n")
    (PAPER / "oracle_text.tex").write_text(
        "An audit-only clean-calibration isotonic oracle, trained on the uncorrupted "
        "calibration labels that \\method never observes, reaches "
        f"ECE {fmt3(oracle_clean.loc['clean_isotonic_oracle', 'ece'])} and "
        f"NLL {fmt3(oracle_clean.loc['clean_isotonic_oracle', 'nll'])}.  "
        "The oracle quantifies headroom rather than a deployable baseline: the noisy-label "
        f"methods close much of the ECE gap (\\method {fmt3(oracle_part.loc['lwcal', 'ece'])}, "
        f"\\gmethod {fmt3(oracle_part.loc['gated_lwcal', 'ece'])}) while remaining below "
        f"the oracle on proper scores (\\gmethod NLL {fmt3(oracle_part.loc['gated_lwcal', 'nll'])}).\n"
    )

    noise = noisy.groupby(["noise_rate", "method"])[["ece", "nll"]].mean().reset_index()
    keep_methods = ["raw", "isotonic", "lwcal", "gated_lwcal"]
    lines = [
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Noise & \\multicolumn{4}{c}{ECE $\\downarrow$} & \\multicolumn{4}{c}{NLL $\\downarrow$}\\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        " & Raw & Iso & LWCal & G-LWCal & Raw & Iso & LWCal & G-LWCal\\\\",
        "\\midrule",
    ]
    for rate in sorted(noise["noise_rate"].unique()):
        part = noise[noise["noise_rate"] == rate].set_index("method")
        eces = [fmt3(part.loc[m, "ece"]) for m in keep_methods]
        nlls = [fmt3(part.loc[m, "nll"]) for m in keep_methods]
        lines.append(f"{int(rate * 100)}\\% & {' & '.join(eces + nlls)}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "table_noise.tex").write_text("\n".join(lines) + "\n")

    mode_methods = ["raw", "isotonic", "lwcal", "gated_lwcal"]
    mode_summary = noisy[noisy["method"].isin(mode_methods)].groupby(["noise_mode", "method"])[
        ["ece", "nll"]
    ].mean().reset_index()
    lines = [
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Noise type & \\multicolumn{4}{c}{ECE $\\downarrow$} & \\multicolumn{4}{c}{NLL $\\downarrow$}\\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        " & Raw & Iso & LWCal & G-LWCal & Raw & Iso & LWCal & G-LWCal\\\\",
        "\\midrule",
    ]
    for mode_name in ["symmetric", "asymmetric"]:
        part = mode_summary[mode_summary["noise_mode"] == mode_name].set_index("method")
        eces = [fmt3(part.loc[m, "ece"]) for m in mode_methods]
        nlls = [fmt3(part.loc[m, "nll"]) for m in mode_methods]
        lines.append(f"{mode_name.title()} & {' & '.join(eces + nlls)}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "table_mode.tex").write_text("\n".join(lines) + "\n")

    deltas = pd.read_csv(DATA / "paired_deltas.csv")
    deltas = deltas[(deltas["scope"] == "base_model_robustness") & (deltas["baseline"].isin(["raw", "isotonic", "beta", "lwcal"]))]
    lines = [
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Metric & Baseline & $\\Delta$ & 95\\% CI low & 95\\% CI high\\\\",
        "\\midrule",
    ]
    for _, row in deltas.iterrows():
        lines.append(
            f"{row['metric'].upper()} & {names.get(row['baseline'], row['baseline'])} & "
            f"{row['delta']:.4f} & {row['ci_low']:.4f} & {row['ci_high']:.4f}\\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "table_deltas.tex").write_text("\n".join(lines) + "\n")

    robust = robust_noisy.groupby(["base_model", "method"])[["ece", "nll"]].mean().reset_index()
    lines = [
        "\\begin{tabular}{llrr}",
        "\\toprule",
        "Base learner & Method & ECE $\\downarrow$ & NLL $\\downarrow$\\\\",
        "\\midrule",
    ]
    for base in ["rf", "extra_trees", "gb"]:
        part = robust[robust["base_model"] == base].set_index("method")
        for method in ["raw", "isotonic", "beta", "lwcal", "gated_lwcal"]:
            lines.append(
                f"{base.replace('_', ' ').title()} & {names.get(method, method)} & "
                f"{fmt3(part.loc[method, 'ece'])} & {fmt3(part.loc[method, 'nll'])}\\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "table_base.tex").write_text("\n".join(lines) + "\n")

    q_summary = q_df.groupby("keep_quantile")[["ece", "brier", "nll"]].mean()
    lines = [
        "\\begin{tabular}{rrrr}",
        "\\toprule",
        "Keep quantile & ECE $\\downarrow$ & Brier $\\downarrow$ & NLL $\\downarrow$\\\\",
        "\\midrule",
    ]
    for q, row in q_summary.iterrows():
        lines.append(f"{q:.2f} & {fmt3(row['ece'])} & {fmt3(row['brier'])} & {fmt3(row['nll'])}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "table_q.tex").write_text("\n".join(lines) + "\n")

    ds_lines = [
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Dataset & $n$ & $d$ & Pos. rate\\\\",
        "\\midrule",
    ]
    for data in datasets:
        ds_lines.append(f"{data.display} & {data.X.shape[0]} & {data.X.shape[1]} & {fmt3(float(np.mean(data.y)))}\\\\")
    ds_lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "table_datasets.tex").write_text("\n".join(ds_lines) + "\n")

    dataset_part = noisy[noisy["method"].isin(["raw", "lwcal", "gated_lwcal"])].groupby(
        ["dataset_display", "method"]
    )[["ece", "nll"]].mean().reset_index()
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Dataset & Raw ECE & LWCal ECE & Raw NLL & G-LWCal NLL\\\\",
        "\\midrule",
    ]
    for dataset in sorted(dataset_part["dataset_display"].unique()):
        part = dataset_part[dataset_part["dataset_display"] == dataset].set_index("method")
        lines.append(
            f"{dataset} & {fmt3(part.loc['raw', 'ece'])} & {fmt3(part.loc['lwcal', 'ece'])} & "
            f"{fmt3(part.loc['raw', 'nll'])} & {fmt3(part.loc['gated_lwcal', 'nll'])}\\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "table_dataset_results.tex").write_text("\n".join(lines) + "\n")

    class_summary = noisy[noisy["method"].isin(["raw", "isotonic", "lwcal", "gated_lwcal"])].groupby("method")[
        ["classwise_ece", "minority_ece", "class_ece_gap"]
    ].mean()
    lines = [
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Method & Classwise ECE $\\downarrow$ & Minority ECE $\\downarrow$ & Class gap $\\downarrow$\\\\",
        "\\midrule",
    ]
    for method in ["raw", "isotonic", "lwcal", "gated_lwcal"]:
        row = class_summary.loc[method]
        lines.append(
            f"{names.get(method, method)} & {fmt3(row['classwise_ece'])} & "
            f"{fmt3(row['minority_ece'])} & {fmt3(row['class_ece_gap'])}\\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "table_classwise.tex").write_text("\n".join(lines) + "\n")

    gate_summary = gate_df.groupby(["gate_center", "gate_width"])[["ece", "brier", "nll"]].mean().reset_index()
    gate_summary = gate_summary.sort_values(["gate_center", "gate_width"])
    lines = [
        "\\begin{tabular}{rrrrr}",
        "\\toprule",
        "Center & Width & ECE $\\downarrow$ & Brier $\\downarrow$ & NLL $\\downarrow$\\\\",
        "\\midrule",
    ]
    for _, row in gate_summary.iterrows():
        lines.append(
            f"{row['gate_center']:.2f} & {row['gate_width']:.2f} & "
            f"{fmt3(row['ece'])} & {fmt3(row['brier'])} & {fmt3(row['nll'])}\\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    (PAPER / "table_gate.tex").write_text("\n".join(lines) + "\n")


def make_figures(
    df: pd.DataFrame,
    q_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    robust_df: pd.DataFrame,
    gate_df: pd.DataFrame,
) -> None:
    noisy = df[df["noise_rate"] > 0].copy()
    method_order = ["raw", "platt", "isotonic", "beta", "lwcal", "gated_lwcal", "trimcal_iso", "trimcal_beta"]
    labels = {
        "raw": "Raw",
        "platt": "Platt",
        "isotonic": "Iso",
        "beta": "Beta",
        "lwcal": "LWCal",
        "gated_lwcal": "G-LWCal",
        "trimcal_iso": "T-Iso",
        "trimcal_beta": "T-Beta",
    }
    colors = {
        "raw": "#7b7f87",
        "platt": "#4c78a8",
        "isotonic": "#72b7b2",
        "beta": "#54a24b",
        "lwcal": "#b279a2",
        "gated_lwcal": "#e45756",
        "trimcal_iso": "#f58518",
        "trimcal_beta": "#9d755d",
    }

    summary = noisy.groupby("method")[["ece", "brier", "nll"]].mean().loc[method_order]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0))
    for ax, metric in zip(axes, ["ece", "brier", "nll"]):
        ax.bar(
            [labels[m] for m in method_order],
            summary[metric],
            color=[colors[m] for m in method_order],
            edgecolor="#333333",
            linewidth=0.4,
        )
        ax.set_title(metric.upper())
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "main_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    curve = noisy[noisy["method"].isin(["raw", "isotonic", "lwcal", "gated_lwcal"])].groupby(
        ["noise_rate", "method"]
    )[["ece", "nll"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for metric, ax in zip(["ece", "nll"], axes):
        for method in ["raw", "isotonic", "lwcal", "gated_lwcal"]:
            part = curve[curve["method"] == method].sort_values("noise_rate")
            ax.plot(
                part["noise_rate"],
                part[metric],
                marker="o",
                label=labels[method],
                color=colors[method],
                linewidth=1.8,
            )
        ax.set_xlabel("Injected label noise")
        ax.set_ylabel(metric.upper())
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "noise_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    trade = noisy.groupby("method")[["ece", "nll", "brier"]].mean().loc[method_order]
    fig, ax = plt.subplots(figsize=(5.2, 3.7))
    for method, row in trade.iterrows():
        ax.scatter(row["ece"], row["nll"], s=70 + 600 * row["brier"], color=colors[method], edgecolor="#333333")
        ax.annotate(labels[method], (row["ece"], row["nll"]), xytext=(4, 2), textcoords="offset points", fontsize=8)
    ax.set_xlabel("ECE")
    ax.set_ylabel("NLL")
    ax.set_title("Calibration and proper-score tradeoff")
    ax.grid(color="#dddddd", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "tradeoff.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    q_summary = q_df.groupby("keep_quantile")[["ece", "brier", "nll"]].mean().reset_index()
    fig, ax1 = plt.subplots(figsize=(5.4, 3.3))
    ax1.plot(q_summary["keep_quantile"], q_summary["ece"], marker="o", label="ECE", color="#e45756")
    ax1.plot(q_summary["keep_quantile"], q_summary["brier"], marker="s", label="Brier", color="#4c78a8")
    ax1.set_xlabel("Calibration points retained")
    ax1.set_ylabel("Error")
    ax1.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax2 = ax1.twinx()
    ax2.plot(q_summary["keep_quantile"], q_summary["nll"], marker="^", label="NLL", color="#54a24b")
    ax2.set_ylabel("NLL")
    lines, line_labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, line_labels + labels2, frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "q_sweep.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    gate_summary = gate_df.groupby(["gate_center", "gate_width"])["nll"].mean().reset_index()
    pivot = gate_summary.pivot(index="gate_center", columns="gate_width", values="nll")
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    im = ax.imshow(pivot.values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), [f"{v:.2f}" for v in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [f"{v:.2f}" for v in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
    ax.set_xlabel("Gate width")
    ax.set_ylabel("Gate center")
    ax.set_title("Gate sensitivity: mean NLL")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURES / "gate_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    if not calib_df.empty:
        agg = calib_df.groupby(["method", "bin_lo", "bin_hi"])[["confidence", "accuracy", "count"]].agg(
            {"confidence": "mean", "accuracy": "mean", "count": "sum"}
        ).reset_index()
        fig, ax = plt.subplots(figsize=(4.2, 3.7))
        ax.plot([0, 1], [0, 1], "--", color="#555555", linewidth=1.0)
        for method in ["raw", "isotonic", "lwcal", "gated_lwcal"]:
            part = agg[agg["method"] == method].sort_values("confidence")
            ax.plot(part["confidence"], part["accuracy"], marker="o", label=labels[method], color=colors[method])
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Empirical positive rate")
        ax.set_title("Representative reliability curve")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(color="#dddddd", linewidth=0.5)
        fig.tight_layout()
        fig.savefig(FIGURES / "reliability_curve.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    robust_noisy = robust_df[robust_df["noise_rate"] > 0].copy()
    robust = robust_noisy[robust_noisy["method"].isin(["raw", "isotonic", "lwcal", "gated_lwcal"])].groupby(
        ["base_model", "method"]
    )[["nll"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    x = np.arange(3)
    width = 0.18
    bases = ["rf", "extra_trees", "gb"]
    for offset, method in zip([-1.5, -0.5, 0.5, 1.5], ["raw", "isotonic", "lwcal", "gated_lwcal"]):
        vals = [float(robust[(robust["base_model"] == b) & (robust["method"] == method)]["nll"].iloc[0]) for b in bases]
        ax.bar(x + offset * width, vals, width=width, label=labels[method], color=colors[method], edgecolor="#333333")
    ax.set_xticks(x, ["Random Forest", "Extra Trees", "Gradient Boosting"])
    ax.set_ylabel("NLL")
    ax.set_title("Base-learner robustness")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "base_model_robustness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_manifest(start_time: float, end_time: float) -> None:
    files = []
    for subdir in ["data", "figures", "papers/trimcal", "scripts", "logs"]:
        for path in sorted((ROOT / subdir).glob("*")):
            if path.is_file() and should_package(path):
                files.append(str(path.relative_to(ROOT)))
    for path in [ROOT / "environment.json", ROOT / "requirements.txt"]:
        if path.exists():
            files.append(str(path.relative_to(ROOT)))
    payload = {
        "artifact_root": ".",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(end_time)),
        "runtime_seconds": end_time - start_time,
        "target": "ICTAI 2026 full paper",
        "paper": "papers/trimcal/paper.pdf",
        "script": "scripts/trimcal_eval.py",
        "files": files,
        "notes": [
            "No go-code repository is used.",
            "No Terminal-Bench, Terminal-Wrench, or BenchGuard data is used.",
            "All labels corrupted by the experiment are synthetic corruptions of local sklearn datasets.",
            "Use python3 scripts/trimcal_eval.py --quick --skip-compile for a short smoke test.",
            "Full runs are deterministic at the rounded table level; tiny library-level floating-point differences can change CSV bytes.",
        ],
    }
    (ROOT / "artifact_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")


def write_environment_metadata() -> None:
    import matplotlib as mpl
    import scipy
    import sklearn

    payload = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": mpl.__version__,
    }
    (ROOT / "environment.json").write_text(json.dumps(payload, indent=2) + "\n")
    (ROOT / "requirements.txt").write_text(
        "\n".join(
            [
                f"numpy=={np.__version__}",
                f"pandas=={pd.__version__}",
                f"scipy=={scipy.__version__}",
                f"scikit-learn=={sklearn.__version__}",
                f"matplotlib=={mpl.__version__}",
            ]
        )
        + "\n"
    )


def package_artifact() -> Path:
    zip_path = ROOT / "trimcal_artifact.zip"
    if zip_path.exists():
        zip_path.unlink()
    include_roots = ["data", "figures", "papers/trimcal", "scripts", "logs"]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_root in include_roots:
            for path in sorted((ROOT / rel_root).rglob("*")):
                if path.is_file() and should_package(path):
                    zf.write(path, path.relative_to(ROOT))
        zf.write(ROOT / "artifact_manifest.json", "artifact_manifest.json")
        zf.write(ROOT / "environment.json", "environment.json")
        zf.write(ROOT / "requirements.txt", "requirements.txt")
    return zip_path


def should_package(path: Path) -> bool:
    """Keep the public artifact reproducible while excluding build transients."""
    if "__pycache__" in path.parts or path.suffix == ".pyc":
        return False
    if path.parent == PAPER and path.suffix in {".aux", ".blg", ".fdb_latexmk", ".fls", ".log"}:
        return False
    return True


def compile_paper() -> None:
    tex = PAPER / "paper.tex"
    if not tex.exists():
        return
    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", tex.name]
    proc = subprocess.run(cmd, cwd=PAPER, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (LOGS / "latexmk.log").write_text(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"latexmk failed; see {LOGS / 'latexmk.log'}")


def main() -> None:
    global SEEDS, MAIN_NOISE_RATES, ROBUST_NOISE_RATES, GATE_CENTERS, GATE_WIDTHS
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-compile", action="store_true")
    parser.add_argument("--package", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Run a short smoke test over two datasets and one seed.")
    args = parser.parse_args()
    start = time.time()
    ensure_dirs()
    datasets = make_datasets()
    if args.quick:
        datasets = datasets[:2]
        SEEDS = [11]
        MAIN_NOISE_RATES = [0.0, 0.2]
        ROBUST_NOISE_RATES = [0.2]
        GATE_CENTERS = [0.29]
        GATE_WIDTHS = [0.12]
    main_df, q_df, calib_df, gate_df, oracle_df = run_main_experiment(datasets)
    robust_df = run_base_model_robustness(datasets)
    main_df.to_csv(DATA / "main_results.csv", index=False)
    q_df.to_csv(DATA / "q_sweep.csv", index=False)
    calib_df.to_csv(DATA / "calibration_bins.csv", index=False)
    gate_df.to_csv(DATA / "gate_sensitivity.csv", index=False)
    oracle_df.to_csv(DATA / "oracle_results.csv", index=False)
    robust_df.to_csv(DATA / "base_model_results.csv", index=False)
    summarize(main_df, q_df, robust_df, gate_df, oracle_df, datasets)
    make_figures(main_df, q_df, calib_df, robust_df, gate_df)
    end = time.time()
    write_environment_metadata()
    write_manifest(start, end)
    if not args.skip_compile:
        compile_paper()
    if args.package:
        package_artifact()
    print(json.dumps({"workspace": str(ROOT), "runtime_seconds": end - start}, indent=2))


if __name__ == "__main__":
    main()
