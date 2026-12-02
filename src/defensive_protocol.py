# -*- coding: utf-8 -*-
"""Defensive Analysis Protocol (DAP v2) for active leakage, drift, and
stability monitoring across all cross-validation and ablation runs.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import numpy as np
from scipy import stats


@dataclass
class AuditRecord:
    experiment: str
    check_name: str
    passed: bool
    metric: float
    threshold: float
    severity: str  # "info", "warning", "critical"
    message: str


class DefensiveMonitor:
    """Active experiment monitor guarding against leakage, overfitting,
    inner-vs-outer validation drift, and multi-seed instability.
    """

    def __init__(self, output_path: Path):
        self.output_path = output_path
        self.records: list[AuditRecord] = []

    def _add(self, exp: str, name: str, passed: bool, metric: float,
             threshold: float, severity: str, msg: str) -> AuditRecord:
        rec = AuditRecord(
            experiment=exp,
            check_name=name,
            passed=bool(passed),
            metric=round(float(metric), 6),
            threshold=round(float(threshold), 6),
            severity=severity,
            message=msg,
        )
        self.records.append(rec)
        icon = "PASS" if passed else ("WARN" if severity == "warning" else "HALT")
        print(f"  [DAP:{icon}] {exp} | {name}: {msg}", flush=True)
        if severity == "critical" and not passed:
            raise RuntimeError(f"DAP CRITICAL HALT [{exp}::{name}]: {msg}")
        return rec

    def assert_disjoint_split(self, exp: str, unit_name: str,
                              train_ids: np.ndarray, val_ids: np.ndarray,
                              test_ids: np.ndarray | None = None) -> None:
        tr_set = set(map(str, train_ids))
        va_set = set(map(str, val_ids))
        ov_tv = len(tr_set & va_set)
        ov_tt = 0
        ov_vt = 0
        if test_ids is not None:
            te_set = set(map(str, test_ids))
            ov_tt = len(tr_set & te_set)
            ov_vt = len(va_set & te_set)
        total_ov = ov_tv + ov_tt + ov_vt
        self._add(
            exp,
            f"disjoint_{unit_name}",
            total_ov == 0,
            float(total_ov),
            0.0,
            "critical" if total_ov > 0 else "info",
            f"Overlap across train/val/test on {unit_name}: {total_ov} (tv={ov_tv}, tt={ov_tt}, vt={ov_vt})",
        )

    def check_feature_target_leakage(self, exp: str, X: np.ndarray, y: np.ndarray,
                                     crit_thresh: float = 0.85, warn_thresh: float = 0.55) -> None:
        max_abs_r = 0.0
        for j in range(X.shape[1]):
            xj = X[:, j]
            if np.std(xj) < 1e-10:
                continue
            for k in range(y.shape[1]):
                yk = y[:, k]
                if np.std(yk) < 1e-10:
                    continue
                r = abs(float(np.corrcoef(xj, yk)[0, 1]))
                if np.isfinite(r):
                    max_abs_r = max(max_abs_r, r)
        if max_abs_r >= crit_thresh:
            self._add(exp, "feature_target_leakage", False, max_abs_r, crit_thresh, "critical",
                      f"Potential target leakage: max|r|={max_abs_r:.4f} >= {crit_thresh}")
        elif max_abs_r >= warn_thresh:
            self._add(exp, "feature_target_leakage", True, max_abs_r, warn_thresh, "warning",
                      f"Elevated feature-target correlation: max|r|={max_abs_r:.4f}")
        else:
            self._add(exp, "feature_target_leakage", True, max_abs_r, warn_thresh, "info",
                      f"Clean feature-target correlation bound: max|r|={max_abs_r:.4f} < {warn_thresh}")

    def check_overfit_and_drift(self, exp: str, train_mse: float, inner_val_mse: float,
                                outer_test_mse: float, inner_val_r2: float,
                                outer_test_r2: float) -> None:
        ratio = outer_test_mse / max(train_mse, 1e-8)
        drift = abs(inner_val_r2 - outer_test_r2)
        sev = "critical" if ratio >= 2.0 else ("warning" if ratio >= 1.50 else "info")
        self._add(
            exp,
            "overfit_mse_ratio",
            ratio < 1.50,
            ratio,
            1.50,
            sev,
            f"test_MSE/train_MSE = {ratio:.3f} (train={train_mse:.3f}, inner_val={inner_val_mse:.3f}, test={outer_test_mse:.3f})",
        )
        self._add(
            exp,
            "val_to_test_r2_drift",
            drift < 0.12,
            drift,
            0.12,
            "warning" if drift >= 0.12 else "info",
            f"|R2_inner_val ({inner_val_r2:.4f}) - R2_outer_test ({outer_test_r2:.4f})| = {drift:.4f}",
        )

    def check_covariate_shift(self, exp: str, X_tr: np.ndarray, X_te: np.ndarray,
                              alpha: float = 0.05) -> None:
        n_shift = 0
        for j in range(X_tr.shape[1]):
            _, p = stats.ks_2samp(X_tr[:, j], X_te[:, j])
            if p < alpha:
                n_shift += 1
        frac = n_shift / max(1, X_tr.shape[1])
        self._add(
            exp,
            "covariate_shift_rate",
            True,
            frac,
            0.50,
            "info" if frac < 0.50 else "warning",
            f"{n_shift}/{X_tr.shape[1]} features ({frac*100:.1f}%) shifted at KS p<{alpha}",
        )

    def check_seed_stability(self, exp: str, vals: list[float], max_cv: float = 0.15) -> None:
        arr = np.asarray(vals, dtype=float)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        cv = sd / max(abs(mu), 1e-6)
        self._add(
            exp,
            "multi_seed_stability",
            cv < max_cv,
            cv,
            max_cv,
            "warning" if cv >= max_cv else "info",
            f"mean={mu:.4f}, SD_seed={sd:.4f}, CV={cv:.4f} (threshold<{max_cv})",
        )

    def check_permutation_null(self, exp: str, obs_val: float, null_vals: np.ndarray) -> dict:
        null_arr = np.asarray(null_vals, dtype=float)
        M = len(null_arr)
        b = int(np.sum(null_arr >= obs_val))
        p_emp = float((b + 1) / (M + 1))
        mu_null = float(null_arr.mean())
        sd_null = float(null_arr.std(ddof=1)) if M > 1 else 1e-6
        z_null = float((obs_val - mu_null) / max(sd_null, 1e-8))
        self._add(
            exp,
            "permutation_separation",
            p_emp <= 0.05,
            p_emp,
            0.05,
            "critical" if p_emp > 0.05 else "info",
            f"obs={obs_val:.4f}, null={mu_null:.4f}+/-{sd_null:.4f}, M={M}, b={b}, p_emp={p_emp:.4f}, z_null={z_null:.2f}",
        )
        return {
            "observed": round(obs_val, 4),
            "M_permutations": int(M),
            "exceed_count_b": int(b),
            "empirical_p": round(p_emp, 5),
            "null_mean": round(mu_null, 4),
            "null_std": round(sd_null, 4),
            "z_null": round(z_null, 2),
        }

    def save(self) -> dict:
        n_crit = sum(1 for r in self.records if not r.passed and r.severity == "critical")
        n_warn = sum(1 for r in self.records if r.severity == "warning" or not r.passed)
        report = {
            "total_checks": len(self.records),
            "passed": sum(1 for r in self.records if r.passed),
            "warnings": int(n_warn),
            "critical": int(n_crit),
            "verdict": "PASS" if n_crit == 0 else "HALT",
            "checks": [asdict(r) for r in self.records],
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
