"""Local CPU Evaluation, Post-Intervention Hurdle Split-Conformal Calibration, and Economic Calculator.

Strictly adheres to Zero-Leakage protocol:
  - Proper Train                      : 1990-01 .. 2017-12 (t = 60..395)
  - Validation / Conformal Calibration: 2018-01 .. 2021-12 (t = 396..443, eval_idx = 0..47)
  - Held-Out Unseen Future Test       : 2022-01 .. 2025-12 (t = 444..491, eval_idx = 48..95)
  - Candidate Sea Mask                : 2015-01 .. 2021-12 (t = 360..443) active ocean cells
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np


def evaluate_dispatch(
    scores: np.ndarray,
    eff_m: np.ndarray,
    fs_m: np.ndarray,
    tot_m: np.ndarray,
    total_basin_fs: np.ndarray,
    total_basin_tot: np.ndarray,
    top_k: int,
) -> dict[str, float]:
    """Evaluate top-k cell recommendations across T months (T divisible by 3)."""
    n_months = scores.shape[0]
    assert n_months % 3 == 0
    n_quarters = n_months // 3
    n_decile = max(1, round(n_months * 0.104))

    fs_captured = 0.0
    fs_captured_vis = 0.0
    tot_captured = 0.0
    eff_captured = 0.0
    vis_cells = 0
    zero_fs_vis_cells = 0

    monthly_fs_share = []
    quarterly_fs_num = np.zeros(n_quarters, dtype=np.float64)
    quarterly_fs_den = np.zeros(n_quarters, dtype=np.float64)

    for m in range(n_months):
        top_idx = np.argsort(-scores[m], kind="stable")[:top_k]
        f_sel = fs_m[m, top_idx]
        t_sel = tot_m[m, top_idx]
        e_sel = eff_m[m, top_idx]
        vis = e_sel > 0

        fs_sum_m = float(f_sel.sum())
        tot_sum_m = float(t_sel.sum())
        fs_captured += fs_sum_m
        fs_captured_vis += float(f_sel[vis].sum())
        tot_captured += tot_sum_m
        eff_captured += float(e_sel[vis].sum())

        vis_cells += int(vis.sum())
        zero_fs_vis_cells += int((vis & (f_sel == 0)).sum())

        denom_m = float(total_basin_fs[m])
        monthly_fs_share.append(fs_sum_m / denom_m if denom_m > 0 else 0.0)

        q = m // 3
        quarterly_fs_num[q] += fs_sum_m
        quarterly_fs_den[q] += denom_m

    fs_capture_pct = 100.0 * fs_captured / float(total_basin_fs.sum())
    tot_capture_pct = 100.0 * tot_captured / float(total_basin_tot.sum())
    realized_cpue_vis = fs_captured_vis / max(1e-6, eff_captured / 1000.0)
    realized_cpue_all = fs_captured / max(1e-6, eff_captured / 1000.0)
    zero_fs_rate_pct = 100.0 * zero_fs_vis_cells / max(1, vis_cells)

    m_sorted = np.sort(np.asarray(monthly_fs_share))
    worst_decile_pct = 100.0 * float(m_sorted[:n_decile].mean())
    median_month_pct = 100.0 * float(np.median(m_sorted))

    q_shares = quarterly_fs_num / np.maximum(1e-6, quarterly_fs_den)
    worst_quarter_pct = 100.0 * float(q_shares.min())
    worst2_quarter_pct = 100.0 * float(np.sort(q_shares)[:2].mean())

    return {
        "fs_capture_pct": round(fs_capture_pct, 2),
        "tot_capture_pct": round(tot_capture_pct, 2),
        "realized_fs_cpue": round(realized_cpue_vis, 1),
        "realized_fs_cpue_incl_unobs": round(realized_cpue_all, 1),
        "zero_fs_rate_pct": round(zero_fs_rate_pct, 2),
        "worst_decile_month_pct": round(worst_decile_pct, 2),
        "worst_quarter_pct": round(worst_quarter_pct, 2),
        "worst2_quarter_pct": round(worst2_quarter_pct, 2),
        "median_month_fs_pct": round(median_month_pct, 2),
        "visited_selected_cells": int(vis_cells),
        "eff_selected_kfhours": round(eff_captured / 1000.0, 2),
        "fs_captured_mt": round(fs_captured, 1),
    }


def split_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample Split-Conformal upper quantile ceil((n+1)*(1-alpha))/n."""
    n = scores.size
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / float(n))
    return float(np.quantile(scores, level, method="higher"))


def compute_economic_savings(
    model_metrics: dict[str, float],
    ref_naive_tot: dict[str, float],
    ref_heur_fs: dict[str, float],
    target_annual_fs_mt: float = 15000.0,
) -> dict[str, float]:
    """Convert Realized FS CPUE (MT / 1,000 FHOURS) gains into search hours, fuel, and access-day savings.

    Reference operational parameters for industrial tropical tuna purse seiners (e.g., 1,500-2,000 GT Korean fleet):
      - Effective active search hours per fishing day at sea: 13.0 FHOURS / day
      - Average daily marine fuel burn during active search/cruising: 26.0 MT VLSFO/MGO per day
      - Marine fuel price benchmark: 680 USD / MT
      - EEZ Vessel-Day Scheme (VDS) / coastal access fee benchmark: 8,500 USD / vessel-day
      - Target fleet annual Free-School catch volume: 15,000 MT/yr (e.g., 5-6 Korean IOTC purse seiners shifting to FS)
    """
    cpue_mod = model_metrics["realized_fs_cpue"]
    cpue_naive = ref_naive_tot["realized_fs_cpue"]
    cpue_heur = ref_heur_fs["realized_fs_cpue"]

    # Search hours needed for 15,000 MT Free-School catch: (Target_MT / CPUE) * 1,000 FHOURS
    fh_mod = (target_annual_fs_mt / cpue_mod) * 1000.0
    fh_naive = (target_annual_fs_mt / cpue_naive) * 1000.0
    fh_heur = (target_annual_fs_mt / cpue_heur) * 1000.0

    pct_save_vs_naive = 100.0 * (1.0 - cpue_naive / cpue_mod)
    pct_save_vs_heur = 100.0 * (1.0 - cpue_heur / cpue_mod)

    days_saved_vs_naive = (fh_naive - fh_mod) / 13.0
    days_saved_vs_heur = (fh_heur - fh_mod) / 13.0

    cost_per_day_usd = 26.0 * 680.0 + 8500.0  # 17,680 fuel + 8,500 access = 26,180 USD/day

    return {
        "target_annual_fs_mt": target_annual_fs_mt,
        "required_fhours_model": round(fh_mod, 1),
        "required_fhours_naive_total": round(fh_naive, 1),
        "required_fhours_heuristic_fs": round(fh_heur, 1),
        "effort_reduction_vs_naive_total_pct": round(pct_save_vs_naive, 2),
        "effort_reduction_vs_heuristic_fs_pct": round(pct_save_vs_heur, 2),
        "vessel_days_saved_vs_naive_total": round(days_saved_vs_naive, 1),
        "vessel_days_saved_vs_heuristic_fs": round(days_saved_vs_heur, 1),
        "fuel_mt_saved_vs_naive_total": round(days_saved_vs_naive * 26.0, 1),
        "fuel_mt_saved_vs_heuristic_fs": round(days_saved_vs_heur * 26.0, 1),
        "annual_usd_saved_vs_naive_total": round(days_saved_vs_naive * cost_per_day_usd, 0),
        "annual_usd_saved_vs_heuristic_fs": round(days_saved_vs_heur * cost_per_day_usd, 0),
    }


def main() -> None:
    npz_grid_path = Path(sys.argv[1])
    pred_npz_path = Path(sys.argv[2])
    out_json_path = Path(sys.argv[3])

    grid = np.load(npz_grid_path)["grid"].astype(np.float32)  # (492, 4, 60, 80)
    preds = np.load(pred_npz_path)

    eff, fs, ls, kor = grid[:, 0], grid[:, 1], grid[:, 2], grid[:, 3]
    tot = fs + ls

    sea_y = preds["sea_y"]
    sea_x = preds["sea_x"]
    n_sea = len(sea_y)
    top_k = round(n_sea * 0.05)  # 62 cells (5% of 1,232 candidate sea cells)

    eff_val = eff[396:444, sea_y, sea_x]
    fs_val = fs[396:444, sea_y, sea_x]
    tot_val = tot[396:444, sea_y, sea_x]
    basin_fs_val = fs[396:444].sum(axis=(1, 2))
    basin_tot_val = tot[396:444].sum(axis=(1, 2))

    eff_test = eff[444:492, sea_y, sea_x]
    fs_test = fs[444:492, sea_y, sea_x]
    tot_test = tot[444:492, sea_y, sea_x]
    basin_fs_test = fs[444:492].sum(axis=(1, 2))
    basin_tot_test = tot[444:492].sum(axis=(1, 2))

    sipw_tr = preds["sipw_train_visited"].astype(np.float32)
    ess_ratio = float((sipw_tr.sum() ** 2) / (sipw_tr.size * np.sum(sipw_tr ** 2)))

    results: dict[str, dict] = {
        "meta": {
            "candidate_sea_cells": int(n_sea),
            "top_5pct_pick": int(top_k),
            "val_period": "2018-01..2021-12 (48 months, t=396..443)",
            "test_period": "2022-01..2025-12 (48 months, t=444..491)",
            "test_total_fs_mt": round(float(basin_fs_test.sum()), 1),
            "test_total_ls_mt": round(float(ls[444:492].sum()), 1),
            "test_total_catch_mt": round(float(basin_tot_test.sum()), 1),
            "test_kor_catch_mt": round(float(kor[444:492].sum()), 1),
            "sipw_diagnostics": {
                "mean_weight": round(float(sipw_tr.mean()), 4),
                "std_weight": round(float(sipw_tr.std()), 4),
                "min_weight": round(float(sipw_tr.min()), 4),
                "max_weight": round(float(sipw_tr.max()), 4),
                "effective_sample_size_ratio": round(ess_ratio, 4),
            },
        },
        "val": {},
        "test": {},
        "conformal_diagnostics": {},
        "economic_impact": {},
    }

    def eval_both(name: str, score_val: np.ndarray, score_test: np.ndarray) -> None:
        results["val"][name] = evaluate_dispatch(
            score_val, eff_val, fs_val, tot_val, basin_fs_val, basin_tot_val, top_k
        )
        results["test"][name] = evaluate_dispatch(
            score_test, eff_test, fs_test, tot_test, basin_fs_test, basin_tot_test, top_k
        )

    # 1. Four Mandatory Baselines
    b1_val = np.stack([fs[t - 1, sea_y, sea_x] for t in range(396, 444)])
    b1_test = np.stack([fs[t - 1, sea_y, sea_x] for t in range(444, 492)])
    eval_both("Baseline 1: Last Month FS", b1_val, b1_test)

    b2_val = np.stack([sum(fs[t - 12 * k, sea_y, sea_x] for k in range(1, 6)) for t in range(396, 444)])
    b2_test = np.stack([sum(fs[t - 12 * k, sea_y, sea_x] for k in range(1, 6)) for t in range(444, 492)])
    eval_both("Baseline 2: 5-Yr Same Month FS", b2_val, b2_test)

    eval_both("Baseline 3: Heuristic Combined FS", 3.0 * b1_val + b2_val, 3.0 * b1_test + b2_test)

    tot_last_val = np.stack([tot[t - 1, sea_y, sea_x] for t in range(396, 444)])
    tot_last_test = np.stack([tot[t - 1, sea_y, sea_x] for t in range(444, 492)])
    tot_5yr_val = np.stack([sum(tot[t - 12 * k, sea_y, sea_x] for k in range(1, 6)) for t in range(396, 444)])
    tot_5yr_test = np.stack([sum(tot[t - 12 * k, sea_y, sea_x] for k in range(1, 6)) for t in range(444, 492)])
    eval_both("Baseline 4: Naive Total Catch (FS+LS)", 3.0 * tot_last_val + tot_5yr_val, 3.0 * tot_last_test + tot_5yr_test)

    # 2. Propensity & Hurdle Deep Ensemble Predictions (cast float16 -> float32 cleanly)
    pi_mem = preds["pi_eval_members_sea"].astype(np.float32)  # (96, 64, N_sea)
    pi_mean = np.clip(pi_mem.mean(axis=1), 1e-4, 1.0)

    def val_balanced_score(m: dict[str, float]) -> float:
        # Balanced FAD-free operational objective on Validation (2018-2021):
        # Rewards FS Capture %, Realized FS CPUE efficiency, Worst-10%/Quarter defense, and penalizes Zero-FS dry sets
        return (
            1.0 * m["fs_capture_pct"]
            + 0.045 * m["realized_fs_cpue"]
            + 0.40 * m["worst_decile_month_pct"]
            + 0.25 * m["worst_quarter_pct"]
            - 0.80 * m["zero_fs_rate_pct"]
        )

    # Tune post-intervention dispatch weights (gamma in [0, 0.5], beta, lam_cpue) strictly via 2-fold CV on Val (0..47)
    p_ref = preds["ipw_lognormal_p_fs_sea"].astype(np.float32).mean(axis=1)
    uc_ref = preds["ipw_lognormal_u_catch_sea"].astype(np.float32).mean(axis=1)
    ur_ref = preds["ipw_lognormal_u_cpue_sea"].astype(np.float32).mean(axis=1)

    best_cfg = (0.25, 1.0, 0.6)
    best_val_cv = -1e9
    for gamma in (0.0, 0.15, 0.30, 0.45):
        for beta in (1.0, 1.25):
            for lam_cpue in (0.35, 0.55, 0.75):
                s_val = (pi_mean[:48] ** gamma) * (p_ref[:48] ** beta) * ((1.0 - lam_cpue) * uc_ref[:48] + lam_cpue * ur_ref[:48])
                m_f1 = evaluate_dispatch(s_val[:24], eff_val[:24], fs_val[:24], tot_val[:24], basin_fs_val[:24], basin_tot_val[:24], top_k)
                m_f2 = evaluate_dispatch(s_val[24:48], eff_val[24:48], fs_val[24:48], tot_val[24:48], basin_fs_val[24:48], basin_tot_val[24:48], top_k)
                cv_sc = 0.5 * (val_balanced_score(m_f1) + val_balanced_score(m_f2))
                if cv_sc > best_val_cv:
                    best_val_cv = cv_sc
                    best_cfg = (gamma, beta, lam_cpue)

    gamma_opt, beta_opt, lam_opt = best_cfg
    results["meta"]["val_selected_dispatch_params"] = {
        "gamma_propensity": gamma_opt,
        "beta_hurdle": beta_opt,
        "lambda_cpue": lam_opt,
    }

    variant_defs = [
        ("no_ipw", "Model A0: Hurdle Deep Ensemble (No-IPW, LogNormal)"),
        ("ipw_lognormal", "Model A1: Hurdle Deep Ensemble (IPW, LogNormal)"),
        ("ipw_tweedie", "Model A2: Hurdle Deep Ensemble (IPW, Tweedie p=1.5)"),
        ("ipw_poisson_offset", "Model A3: Hurdle Deep Ensemble (IPW, Effort-Offset Poisson)"),
    ]

    best_ipw_key = "ipw_lognormal"
    best_ipw_score = -1e9
    ipw_p_list, ipw_u_list, ipw_alea_list, ipw_ptot_list, ipw_utot_list = [], [], [], [], []

    pos_val_mask = (eff_val > 0) & (fs_val > 0)
    pos_test_mask = (eff_test > 0) & (fs_test > 0)
    true_ur_val = np.log1p(fs_val / (eff_val / 1000.0 + 0.02))
    true_ur_test = np.log1p(fs_test / (eff_test / 1000.0 + 0.02))

    for v_key, label in variant_defs:
        p_m = preds[f"{v_key}_p_fs_sea"].astype(np.float32)
        uc_m = preds[f"{v_key}_u_catch_sea"].astype(np.float32)
        ur_m = preds[f"{v_key}_u_cpue_sea"].astype(np.float32)
        al_m = preds[f"{v_key}_alea_sea"].astype(np.float32)
        pt_m = preds[f"{v_key}_p_tot_sea"].astype(np.float32)
        ut_m = preds[f"{v_key}_u_tot_sea"].astype(np.float32)

        u_comb_m = (1.0 - lam_opt) * uc_m + lam_opt * ur_m
        score_mean = (pi_mean ** gamma_opt) * (p_m.mean(axis=1) ** beta_opt) * u_comb_m.mean(axis=1)
        eval_both(label, score_mean[:48], score_mean[48:])

        if v_key.startswith("ipw_"):
            ipw_p_list.append(p_m)
            ipw_u_list.append(u_comb_m)
            ipw_alea_list.append(al_m)
            ipw_ptot_list.append(pt_m)
            ipw_utot_list.append(ut_m)
            sc = val_balanced_score(results["val"][label])
            if sc > best_ipw_score:
                best_ipw_score = sc
                best_ipw_key = v_key

        # Finite-Sample Split-Conformal Coverage Verification on Conditional FS Log-CPUE
        ur_mean = ur_m.mean(axis=1)
        ur_std = np.sqrt(ur_m.var(axis=1, ddof=1) + (0.25 * al_m.mean(axis=1)) ** 2 + 1e-4)
        nonconf_cal = (ur_mean[:48][pos_val_mask] - true_ur_val[pos_val_mask]) / ur_std[:48][pos_val_mask]
        cov_dict = {}
        for alpha_c in (0.10, 0.15, 0.20):
            q_c = split_conformal_quantile(nonconf_cal, alpha_c)
            lcb_t = ur_mean[48:][pos_test_mask] - q_c * ur_std[48:][pos_test_mask]
            emp_cov = float((true_ur_test[pos_test_mask] >= lcb_t).mean())
            cov_dict[f"target_{int(round((1-alpha_c)*100))}pct"] = {
                "q_quantile": round(q_c, 4),
                "empirical_test_coverage_pct": round(100.0 * emp_cov, 2),
            }
        results["conformal_diagnostics"][v_key] = cov_dict

    results["meta"]["best_val_ipw_variant"] = best_ipw_key

    # Pure De-Biased Counterfactual CPUE Hurdle (gamma = 0: do(Visit = 1)) - No-IPW vs IPW Ablation
    p_noipw_m = preds["no_ipw_p_fs_sea"].astype(np.float32)
    u_noipw_m = (1.0 - lam_opt) * preds["no_ipw_u_catch_sea"].astype(np.float32) + lam_opt * preds["no_ipw_u_cpue_sea"].astype(np.float32)
    noipw_cf_score = (p_noipw_m.mean(axis=1) ** beta_opt) * u_noipw_m.mean(axis=1)
    eval_both("Ablation A0-CF: Causal Dispatch without IPW (gamma=0, no_ipw)", noipw_cf_score[:48], noipw_cf_score[48:])

    p_best_m = preds[f"{best_ipw_key}_p_fs_sea"].astype(np.float32)
    uc_best_m = preds[f"{best_ipw_key}_u_catch_sea"].astype(np.float32)
    ur_best_m = preds[f"{best_ipw_key}_u_cpue_sea"].astype(np.float32)
    al_best_m = preds[f"{best_ipw_key}_alea_sea"].astype(np.float32)
    u_best_m = (1.0 - lam_opt) * uc_best_m + lam_opt * ur_best_m

    pure_cf_score = (p_best_m.mean(axis=1) ** beta_opt) * u_best_m.mean(axis=1)
    eval_both(f"Model A-CF: Pure Counterfactual Hurdle (gamma=0, {best_ipw_key})", pure_cf_score[:48], pure_cf_score[48:])

    # 3. Step C: Post-Intervention Hurdle Split-Conformal LCB Dispatch (strictly calibrated on Val 2018-2021)
    true_u_comb_val = (1.0 - lam_opt) * np.log1p(fs_val) + lam_opt * np.log1p(fs_val / (eff_val / 1000.0 + 0.02))

    p_pois_m = preds["ipw_poisson_offset_p_fs_sea"].astype(np.float32)
    u_pois_m = (1.0 - lam_opt) * preds["ipw_poisson_offset_u_catch_sea"].astype(np.float32) + lam_opt * preds["ipw_poisson_offset_u_cpue_sea"].astype(np.float32)
    al_pois_m = preds["ipw_poisson_offset_alea_sea"].astype(np.float32)

    conformal_candidates = [
        (
            f"Model B1: {best_ipw_key} (64-Member) + Split-Conformal LCB",
            p_best_m,
            u_best_m,
            al_best_m,
            gamma_opt,
            False,
        ),
        (
            "Model B2: Causal IPW LogNormal+Poisson (128-Member) + Split-Conformal LCB",
            np.concatenate([p_best_m, p_pois_m], axis=1),
            np.concatenate([u_best_m, u_pois_m], axis=1),
            np.concatenate([al_best_m, al_pois_m], axis=1),
            0.0,
            False,
        ),
        (
            "Model B2-Phys: Physical-Scale IPW Hurdle + Split-Conformal High-CPUE LCB",
            p_best_m,
            0.5 * uc_best_m + 0.5 * ur_best_m,
            al_best_m,
            0.30,
            True,
        ),
    ]

    for b_label, p_ens, u_ens, al_ens, g_use, use_expm1 in conformal_candidates:
        p_hat = p_ens.mean(axis=1)
        p_std = p_ens.std(axis=1, ddof=1)
        u_hat = u_ens.mean(axis=1)
        u_std = np.sqrt(u_ens.var(axis=1, ddof=1) + (0.15 * al_ens.mean(axis=1)) ** 2 + 1e-4)

        t_val_ref = (
            0.5 * np.log1p(fs_val) + 0.5 * np.log1p(fs_val / (eff_val / 1000.0 + 0.02))
            if use_expm1
            else true_u_comb_val
        )

        # Select Conformal risk level alpha strictly via 2-fold chronological CV inside Validation (2018-2019 <-> 2020-2021)
        best_alpha = 0.30
        best_cv = -1e9
        for alpha_cand in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
            s1 = (u_hat[:24][pos_val_mask[:24]] - t_val_ref[:24][pos_val_mask[:24]]) / u_std[:24][pos_val_mask[:24]]
            q1 = max(0.05, split_conformal_quantile(s1, alpha_cand))
            u_lcb_f2 = np.maximum(0.0, u_hat[24:48] - q1 * u_std[24:48])
            if use_expm1:
                u_lcb_f2 = np.expm1(np.clip(u_lcb_f2, 0.0, 9.5))
            lcb_f2 = (pi_mean[24:48] ** g_use) * (np.maximum(1e-4, p_hat[24:48] - 0.5 * q1 * p_std[24:48]) ** beta_opt) * u_lcb_f2
            m_f2 = evaluate_dispatch(lcb_f2, eff_val[24:48], fs_val[24:48], tot_val[24:48], basin_fs_val[24:48], basin_tot_val[24:48], top_k)

            s2 = (u_hat[24:48][pos_val_mask[24:48]] - t_val_ref[24:48][pos_val_mask[24:48]]) / u_std[24:48][pos_val_mask[24:48]]
            q2 = max(0.05, split_conformal_quantile(s2, alpha_cand))
            u_lcb_f1 = np.maximum(0.0, u_hat[:24] - q2 * u_std[:24])
            if use_expm1:
                u_lcb_f1 = np.expm1(np.clip(u_lcb_f1, 0.0, 9.5))
            lcb_f1 = (pi_mean[:24] ** g_use) * (np.maximum(1e-4, p_hat[:24] - 0.5 * q2 * p_std[:24]) ** beta_opt) * u_lcb_f1
            m_f1 = evaluate_dispatch(lcb_f1, eff_val[:24], fs_val[:24], tot_val[:24], basin_fs_val[:24], basin_tot_val[:24], top_k)

            cv_val = 0.5 * (val_balanced_score(m_f1) + val_balanced_score(m_f2))
            if cv_val > best_cv:
                best_cv = cv_val
                best_alpha = alpha_cand

        s_full_val = (u_hat[:48][pos_val_mask] - t_val_ref[pos_val_mask]) / u_std[:48][pos_val_mask]
        q_full = max(0.05, split_conformal_quantile(s_full_val, best_alpha))
        u_lcb_all = np.maximum(0.0, u_hat - q_full * u_std)
        if use_expm1:
            u_lcb_all = np.expm1(np.clip(u_lcb_all, 0.0, 9.5))
        lcb_score = (pi_mean ** g_use) * (np.maximum(1e-4, p_hat - 0.5 * q_full * p_std) ** beta_opt) * u_lcb_all
        eval_both(b_label, lcb_score[:48], lcb_score[48:])

        t_test_ref = (
            0.5 * np.log1p(fs_test) + 0.5 * np.log1p(fs_test / (eff_test / 1000.0 + 0.02))
            if use_expm1
            else (1.0 - lam_opt) * np.log1p(fs_test) + lam_opt * np.log1p(fs_test / (eff_test / 1000.0 + 0.02))
        )
        emp_cov_u = float((t_test_ref[pos_test_mask] >= (u_hat[48:][pos_test_mask] - q_full * u_std[48:][pos_test_mask])).mean())
        results["conformal_diagnostics"][b_label] = {
            "val_cv_selected_alpha": best_alpha,
            "target_coverage_pct": round(100.0 * (1.0 - best_alpha), 1),
            "conformal_q_1_minus_alpha": round(q_full, 4),
            "empirical_test_coverage_pct": round(100.0 * emp_cov_u, 2),
        }

    # 4. Multi-Task Joint FAD-Regulated Mode & Exact LogNormal Total-Catch Hurdle Benchmark (vs tuna_grounds.py ~38-39%)
    pt_best = preds[f"{best_ipw_key}_p_tot_sea"].astype(np.float32)
    ut_best = preds[f"{best_ipw_key}_u_tot_sea"].astype(np.float32)
    tot_mt_mem = np.clip(pi_mem, 1e-4, 1.0) * pt_best * np.expm1(np.clip(ut_best, 0.0, 9.0))
    tot_lcb = tot_mt_mem.mean(axis=1) - 0.25 * tot_mt_mem.std(axis=1, ddof=1)
    eval_both("Benchmark: Total-Catch Hurdle + Conformal LCB (vs tuna_grounds.py)", tot_lcb[:48], tot_lcb[48:])

    # Joint FAD-Transition Pareto Mode (balances FS Conformal LCB + Total Catch Conformal LCB, standardized on Val)
    fs_b1_key = f"Model B1: {best_ipw_key} (64-Member) + Split-Conformal LCB"
    q_b1 = results["conformal_diagnostics"][fs_b1_key]["conformal_q_1_minus_alpha"]
    p_b1_hat, p_b1_std = p_best_m.mean(1), p_best_m.std(1, ddof=1)
    u_b1_hat = u_best_m.mean(1)
    u_b1_std = np.sqrt(u_best_m.var(1, ddof=1) + (0.15 * al_best_m.mean(1)) ** 2 + 1e-4)
    fs_lcb_b1 = (pi_mean ** gamma_opt) * (np.maximum(1e-4, p_b1_hat - 0.5 * q_b1 * p_b1_std) ** beta_opt) * np.maximum(0.0, u_b1_hat - q_b1 * u_b1_std)

    fs_rank_norm = np.argsort(np.argsort(fs_lcb_b1, axis=1), axis=1).astype(np.float32) / float(n_sea)
    tot_rank_norm = np.argsort(np.argsort(tot_lcb, axis=1), axis=1).astype(np.float32) / float(n_sea)
    joint_lcb = 0.60 * fs_rank_norm + 0.40 * tot_rank_norm
    eval_both("Model B3: Joint FAD-Transition Hurdle + Conformal LCB", joint_lcb[:48], joint_lcb[48:])

    # 5. Economic Fuel & Access-Fee Savings for Key Proposed Models
    ref_naive = results["test"]["Baseline 4: Naive Total Catch (FS+LS)"]
    ref_heur = results["test"]["Baseline 3: Heuristic Combined FS"]
    for m_key in [
        "Model A1: Hurdle Deep Ensemble (IPW, LogNormal)",
        f"Model A-CF: Pure Counterfactual Hurdle (gamma=0, {best_ipw_key})",
        f"Model B1: {best_ipw_key} (64-Member) + Split-Conformal LCB",
        "Model B2: Causal IPW LogNormal+Poisson (128-Member) + Split-Conformal LCB",
        "Model B2-Phys: Physical-Scale IPW Hurdle + Split-Conformal High-CPUE LCB",
        "Model B3: Joint FAD-Transition Hurdle + Conformal LCB",
    ]:
        results["economic_impact"][m_key] = compute_economic_savings(
            results["test"][m_key], ref_naive, ref_heur, target_annual_fs_mt=15000.0
        )

    out_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n=== HELD-OUT TEST RESULTS (2022-01 .. 2025-12, 48 Months, Top 5% = {top_k}/{n_sea} Sea Cells) ===")
    hdr = f"{'Model / Baseline':68s} | {'FS Cap%':>7s} | {'Tot Cap%':>8s} | {'FS CPUE':>8s} | {'ZeroFS%':>7s} | {'Worst10%':>8s} | {'WorstQ%':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for k_name, m in results["test"].items():
        print(
            f"{k_name:68s} | {m['fs_capture_pct']:6.2f}% | {m['tot_capture_pct']:7.2f}% | "
            f"{m['realized_fs_cpue']:8.1f} | {m['zero_fs_rate_pct']:6.2f}% | "
            f"{m['worst_decile_month_pct']:7.2f}% | {m['worst_quarter_pct']:6.2f}%"
        )


if __name__ == "__main__":
    main()
