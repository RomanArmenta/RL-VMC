#!/usr/bin/env python3
"""
scripts/postprocess_right_wing_exploration.py
=============================================
Post-procesamiento científico para `run_right_wing_exploration.sh`.

1. Audita todos los `run_bundle.h5` generados en `results_right_wing_exploration/runs/`:
   - Energía exacta CASSCF (`selected_energy`), `E_mean`, `SE_E`, `Delta_E_mHa`, `z_E`, `Var_E`
   - `acceptance`, `ESJD`, `tau_int_E`, `tau_int_pos`, `ESS_total`, `ESS_per_sec`
   - `hyst_flips_total_1k`, `hyst_flips_opp_1k`, `hyst_flips_same_1k`, `f1_ballistic_frac`
   - `D_KL_spin`, `D_KL_total`, `sigma_eff`, sonda espacial (`mu_sgn_weighted`, `pct_inward`)
2. Fusiona automáticamente con `results_prb1_definitive_production/csv/per_system/summary_*.csv`
   (sigma <= 1.0) en `csv/combined_full_sigma_sweep.csv`.
3. Genera 3 figuras globales (PDF + PNG):
   - `fig1_full_sigma_sweep_with_right_wing`: matriz 2x4 D_KL^spin y D_KL^tot en [0.001, 3.5] a0
   - `fig2_right_wing_pareto_flips_esjd_tauE`: flips, ESJD y tau_int(E) en el ala derecha
   - `fig3_near_nodal_variance_and_unlocked_sigma`: auditoría Var(E_L) + sigma_eff / % inward RL
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "True")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_right_wing_pp")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def _kl_div_1d(p: np.ndarray, q: np.ndarray, dx: float, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, None)
    q = np.clip(np.asarray(q, dtype=np.float64), eps, None)
    sp = float(np.sum(p) * dx)
    sq = float(np.sum(q) * dx)
    if sp <= 0.0 or sq <= 0.0:
        return float("nan")
    p = p / sp
    q = q / sq
    mask = p > eps
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])) * dx)


def resolve_casscf_npz(base_out: Path, prb1_dir: Path, sys_tag: str, n_elec: int, g_val: float) -> Path | None:
    for cand in [
        base_out / "casscf_refs" / sys_tag / "casscf_state.npz",
        prb1_dir / "casscf_refs" / sys_tag / "casscf_state.npz",
    ]:
        if cand.is_file():
            return cand
    g_variants = [f"{g_val:.1f}", f"{g_val:g}"]
    for p in sorted((REPO_ROOT / "CASSCF_csv").glob("*.npz")):
        if f"n{n_elec}_" in p.name and any(f"_g{gv}_" in p.name for gv in g_variants):
            return p
    return None


def read_casscf_energy(npz_path: Path) -> float:
    with np.load(str(npz_path), allow_pickle=True) as z:
        for key in ("selected_energy", "energy", "E_cas", "ground_energy"):
            if key in z:
                return float(np.asarray(z[key]).reshape(-1)[0])
    return float("nan")


def save_fig(fig: plt.Figure, out_stem: Path, formats: list[str], dpi: int = 300) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(f"{out_stem}.{fmt}", dpi=dpi if fmt == "png" else 300, bbox_inches="tight")
    plt.close(fig)


def run_postprocess(
    base_out: Path,
    prb1_dir: Path,
    systems: list[str],
    formats: list[str],
    dpi: int = 300,
) -> None:
    from rl_vmc.config import Experiment1DConfig
    from rl_vmc.io.hdf5_io import load_run_bundle_h5
    from rl_vmc.postprocess.diagnostics import PostProcessConfig, summarize_bundle_diagnostics
    from rl_vmc.postprocess.casscf_baseline import compute_exact_casscf_1body_density
    from rl_vmc.postprocess.crossing_analysis import compute_flip_statistics, load_bundle_walkers_and_meta
    from rl_vmc.postprocess.spatial_probe import run_spatial_actor_probe, save_probe_csv

    runs_dir = base_out / "runs"
    csv_dir = base_out / "csv"
    fig_dir = base_out / "figures"
    probes_dir = csv_dir / "actor_probes"
    hist_dir = csv_dir / "training_histories"
    for d in (csv_dir, fig_dir, probes_dir, hist_dir):
        d.mkdir(parents=True, exist_ok=True)

    h5_files = sorted(runs_dir.glob("*/*/run_bundle.h5"))
    if systems:
        sys_set = set(systems)
        h5_files = [p for p in h5_files if p.parent.parent.name in sys_set]
    if not h5_files:
        print(f"[Post] No se encontraron bundles en {runs_dir}")
        return

    pp_cfg = PostProcessConfig()
    ref_cache: dict[str, dict] = {}
    rows: list[dict] = []

    for h5_path in h5_files:
        model_key = h5_path.parent.name
        sys_tag = h5_path.parent.parent.name
        try:
            bundle = load_run_bundle_h5(str(h5_path))
        except Exception as exc:
            print(f"[Post][WARN] Error leyendo {h5_path}: {exc}")
            continue

        cfg = Experiment1DConfig.from_dict(bundle.get("config", {}))
        N = int(cfg.system.n_elec)
        n_up = int(cfg.system.n_up)
        g_val = float(cfg.system.interaction_strength)
        omega = float(cfg.system.omega)
        npz_path = resolve_casscf_npz(base_out, prb1_dir, sys_tag, N, g_val)

        if sys_tag not in ref_cache and npz_path is not None:
            xmax = max(16.0, float(math.ceil(4.6 / math.sqrt(max(omega, 0.01)) + 1.5 * math.sqrt(max(g_val, 0.0)) + 0.6 * max(N - 4, 0))))
            ref_cache[sys_tag] = compute_exact_casscf_1body_density(
                str(npz_path), x_min=-xmax, x_max=xmax, n_grid=800
            )
            ref_cache[sys_tag]["E_CASSCF"] = read_casscf_energy(npz_path)

        ref_data = ref_cache.get(sys_tag)
        e_cas = float(ref_data["E_CASSCF"]) if ref_data else float("nan")

        diag = summarize_bundle_diagnostics(bundle, pp_cfg)
        dsum = diag.get("summary", {})

        binfo = load_bundle_walkers_and_meta(str(h5_path))
        w = np.asarray(binfo["walkers"], dtype=np.float64)
        fstats = compute_flip_statistics(
            w,
            n_up=n_up,
            omega=omega,
            g_val=g_val,
            tau=float(cfg.proposal.tau),
            actor_amp=float(cfg.proposal.actor_amplitude),
            sigma_scale=float(cfg.proposal.sigma_action_scale),
            actor_params=None,
            is_neural=False,
            npz_path=str(npz_path) if (npz_path is not None and npz_path.is_file()) else None,
        )

        kl_spin, kl_tot = float("nan"), float("nan")
        if ref_data is not None:
            xg_r = np.asarray(ref_data["x"], dtype=np.float64)
            dx_r = float(xg_r[1] - xg_r[0])
            edges = np.concatenate([[xg_r[0] - 0.5 * dx_r], 0.5 * (xg_r[:-1] + xg_r[1:]), [xg_r[-1] + 0.5 * dx_r]])
            h_up, _ = np.histogram(w[..., :n_up].reshape(-1), bins=edges, density=True)
            h_dn, _ = np.histogram(w[..., n_up:].reshape(-1), bins=edges, density=True)
            h_tt, _ = np.histogram(w.reshape(-1), bins=edges, density=True)
            kl_spin = 0.5 * (_kl_div_1d(h_up, ref_data["p_up"], dx_r) + _kl_div_1d(h_dn, ref_data["p_down"], dx_r))
            kl_tot = _kl_div_1d(h_tt, ref_data["p_total"], dx_r)

        prod = bundle.get("production", {})
        prod_stats = prod.get("sampler_stats", {})
        eloc_var_arr = prod.get("local_energy_var", None)
        if eloc_var_arr is not None and np.asarray(eloc_var_arr).size > 0:
            var_e = float(np.mean(eloc_var_arr))
        else:
            var_e = float(dsum.get("E_var", float("nan")))

        e_mean = float(dsum.get("E_mean", float("nan")))
        se_e = float(dsum.get("SE_E", float("nan")))
        delta_e_mha = (e_mean - e_cas) * 1e3 if (np.isfinite(e_mean) and np.isfinite(e_cas)) else float("nan")
        z_e = (e_mean - e_cas) / se_e if (np.isfinite(e_mean) and np.isfinite(e_cas) and np.isfinite(se_e) and se_e > 0) else float("nan")
        tau_e = float(dsum.get("tau_int_E", float("nan")))
        tau_pos = float(dsum.get("tau_int_pos", float("nan")))
        wall_sec = float(dsum.get("wall_time_sec", float("nan")))
        ess_s = float(dsum.get("ESS_per_sec", float("nan")))
        n_total_samples = int(cfg.eval.n_eval_chains) * int(cfg.eval.measure_steps) * int(cfg.mcmc.batch_size)
        ess_total = float(n_total_samples / tau_e) if (np.isfinite(tau_e) and tau_e > 0) else float("nan")

        is_rl = cfg.proposal.proposal_type in ("neural_deepset", "neural_flat")
        if "actor_sigma" in prod_stats and np.asarray(prod_stats["actor_sigma"]).size > 0:
            sig_eff = float(np.mean(prod_stats["actor_sigma"]))
        elif cfg.proposal.proposal_type == "metropolis":
            sig_eff = float(cfg.proposal.rw_sigma)
        else:
            sig_eff = math.sqrt(2.0 * float(cfg.proposal.tau))

        if is_rl:
            family = "RL-MALA-unlocked"
        elif cfg.proposal.proposal_type == "metropolis":
            family = "RWMH"
        else:
            family = "MALA"

        mu_sgn_w = float("nan")
        pct_inward = float("nan")
        if is_rl:
            try:
                pres = run_spatial_actor_probe(
                    bundle,
                    str(h5_path),
                    probe_spin="down",
                    n_grid=401,
                    casscf_npz_override=str(npz_path) if npz_path else None,
                )
                save_probe_csv(pres, str(probes_dir / f"probe_{sys_tag}__{model_key}.csv"))
                xg = np.asarray(pres["x_grid"], dtype=np.float64)
                mu_a = np.asarray(pres["mu_actor"], dtype=np.float64)
                if ref_data is not None:
                    rho_w = np.interp(xg, ref_data["x"], ref_data["p_total"], left=0.0, right=0.0)
                    rho_w = rho_w / max(float(np.sum(rho_w)), 1e-12)
                else:
                    rho_w = np.ones_like(xg) / len(xg)
                mu_sgn_w = float(np.sum(rho_w * mu_a * np.sign(xg)))
                mask_nz = np.abs(xg) > 0.5
                pct_inward = float(
                    100.0
                    * np.sum(rho_w[mask_nz] * (mu_a[mask_nz] * xg[mask_nz] < 0.0))
                    / max(float(np.sum(rho_w[mask_nz])), 1e-12)
                )
            except Exception as exc:
                print(f"[Post][WARN] Sonda espacial falló en {sys_tag}/{model_key}: {exc}")

            trn_df = bundle.get("training_df", None)
            if trn_df is not None:
                df_t = trn_df if isinstance(trn_df, pd.DataFrame) else pd.DataFrame(trn_df)
                df_t.to_csv(hist_dir / f"training_history_{sys_tag}__{model_key}.csv", index=False)

        rows.append(
            {
                "source": "right_wing",
                "system_tag": sys_tag,
                "N": N,
                "omega": omega,
                "g": g_val,
                "model_key": model_key,
                "family": family,
                "proposal_mode": str(cfg.proposal.proposal_mode) if is_rl else str(cfg.proposal.proposal_type),
                "sigma_nominal": sig_eff if not is_rl else float("nan"),
                "sigma_eff": sig_eff,
                "E_CASSCF": e_cas,
                "E_mean": e_mean,
                "SE_E": se_e,
                "Delta_E_mHa": delta_e_mha,
                "z_E": z_e,
                "Var_E": var_e,
                "acceptance": float(dsum.get("acceptance", float("nan"))),
                "ESJD": float(dsum.get("ESJD", float("nan"))),
                "tau_int_E": tau_e,
                "tau_int_pos": tau_pos,
                "ESS_total": ess_total,
                "ESS_per_sec": ess_s,
                "wall_time_sec": wall_sec,
                "hyst_flips_total_1k": float(fstats.get("hyst_flips_total_1k", float("nan"))),
                "hyst_flips_opp_1k": float(fstats.get("hyst_flips_opp_1k", float("nan"))),
                "hyst_flips_same_1k": float(fstats.get("hyst_flips_same_1k", float("nan"))),
                "f1_ballistic_frac": float(fstats.get("f1_ballistic_frac", float("nan"))),
                "D_KL_spin": kl_spin,
                "D_KL_total": kl_tot,
                "mu_sgn_weighted": mu_sgn_w,
                "pct_inward": pct_inward,
                "n_chains": int(cfg.eval.n_eval_chains),
                "measure_steps": int(cfg.eval.measure_steps),
            }
        )

    df_rw = pd.DataFrame(rows).sort_values(["N", "g", "family", "sigma_eff"]).reset_index(drop=True)
    rw_csv = csv_dir / "right_wing_master_summary.csv"
    df_rw.to_csv(rw_csv, index=False)
    print(f"[+] Guardado {rw_csv} ({len(df_rw)} corridas)")

    # Fusión con PRB1 (sigma <= 1.0)
    prb1_csvs = sorted((prb1_dir / "csv" / "per_system").glob("summary_N*.csv"))
    df_comb = df_rw.copy()
    if prb1_csvs:
        df_p1 = pd.concat([pd.read_csv(p) for p in prb1_csvs], ignore_index=True)
        df_p1["source"] = "prb1"
        if "RL-MALA" in set(df_p1["family"].dropna().unique()):
            df_p1.loc[df_p1["family"] == "RL-MALA", "family"] = "RL-MALA-prb1"
        keep_sys = set(df_rw["system_tag"].unique())
        df_p1 = df_p1[df_p1["system_tag"].isin(keep_sys)].copy()
        df_comb = pd.concat([df_p1, df_rw], ignore_index=True, sort=False)
        comb_csv = csv_dir / "combined_full_sigma_sweep.csv"
        df_comb.to_csv(comb_csv, index=False)
        print(f"[+] Guardado {comb_csv} ({len(df_comb)} corridas combinadas PRB1 + Ala Derecha)")

    _plot_right_wing_figures(df_rw, df_comb, fig_dir, formats, dpi)


def _plot_right_wing_figures(
    df_rw: pd.DataFrame,
    df_comb: pd.DataFrame,
    fig_dir: Path,
    formats: list[str],
    dpi: int,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8.5,
            "axes.labelsize": 8.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
        }
    )

    ns = sorted(df_rw["N"].unique())
    gs = sorted(df_rw["g"].unique())

    # 1) Matriz completa D_KL^spin en sigma in [0.001, 3.5] a0
    fig, axes = plt.subplots(len(ns), len(gs), figsize=(3.0 * len(gs), 2.7 * len(ns)), sharex=True, sharey=True, squeeze=False)
    for r, nv in enumerate(ns):
        for c, gv in enumerate(gs):
            ax = axes[r, c]
            sub = df_comb[(df_comb["N"] == nv) & (np.isclose(df_comb["g"], gv))]
            dm = sub[sub["family"] == "MALA"].sort_values("sigma_eff")
            dr = sub[sub["family"] == "RWMH"].sort_values("sigma_eff")
            drl_p1 = sub[sub["family"] == "RL-MALA-prb1"]
            drl_u = sub[sub["family"] == "RL-MALA-unlocked"]

            ax.axhline(math.log(2.0), color="#996B2B", ls="--", lw=0.8, alpha=0.65)
            ax.axhline(1e-3, color="#6F7682", ls=":", lw=0.85)
            ax.axvline(1.0, color="#B0B6C0", ls=":", lw=0.8)

            if len(dm):
                ax.plot(dm["sigma_eff"], dm["D_KL_total"], color="#9AA1AD", ls=":", lw=0.95)
                ax.plot(dm["sigma_eff"], dm["D_KL_spin"], color="#DF737B", ls="--", marker="o", ms=3.5, mfc="white", lw=1.35)
            if len(dr):
                ax.plot(dr["sigma_eff"], dr["D_KL_spin"], color="#996B2B", ls="-.", marker="D", ms=3.2, mfc="white", lw=1.25)
            if len(drl_p1):
                ax.plot(drl_p1["sigma_eff"], drl_p1["D_KL_spin"], ls="none", marker="^", ms=6.2, mfc="#8EB8DF", mec="#255B8E", zorder=11)
            for _, row in drl_u.iterrows():
                mk = "*" if "resMALA" in str(row["model_key"]) else "P"
                col = "#255B8E" if "resMALA" in str(row["model_key"]) else "#287D52"
                ax.plot([row["sigma_eff"]], [row["D_KL_spin"]], ls="none", marker=mk, ms=8.0 if mk == "*" else 6.5, mfc=col, mec="white", mew=0.4, zorder=14)

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(7e-4, 6.2)
            ax.set_ylim(5e-6, 2.5)
            ax.grid(True, which="major", alpha=0.28, lw=0.45)
            if r == 0:
                ax.set_title(rf"$g = {gv:g}$")
            if c == 0:
                ax.set_ylabel(rf"$N={nv},\; D_{{\mathrm{{KL}}}}$")
            if r == len(ns) - 1:
                ax.set_xlabel(r"$\sigma_{\mathrm{eff}}$ ($a_0$)")

    leg = [
        Line2D([0], [0], ls="none", marker="*", ms=8, mfc="#255B8E", mec="white", label="RL resMALA unlocked"),
        Line2D([0], [0], ls="none", marker="P", ms=6.5, mfc="#287D52", mec="white", label="RL fullGauss unlocked"),
        Line2D([0], [0], ls="none", marker="^", ms=6, mfc="#8EB8DF", mec="#255B8E", label="RL PRB1 (capped)"),
        Line2D([0], [0], color="#DF737B", ls="--", marker="o", ms=4, mfc="white", label="MALA"),
        Line2D([0], [0], color="#996B2B", ls="-.", marker="D", ms=3.5, mfc="white", label="RWMH"),
        Line2D([0], [0], color="#9AA1AD", ls=":", label=r"$D_{\mathrm{KL}}^{\mathrm{tot}}$"),
    ]
    fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=6, fontsize=7.5)
    save_fig(fig, fig_dir / "fig1_full_sigma_sweep_with_right_wing", formats, dpi)

    # 2) Ala derecha: Flips/1k, ESJD y tau_int(E)
    fig, axes = plt.subplots(3, len(gs), figsize=(3.0 * len(gs), 7.2), sharex="col", squeeze=False)
    metrics = [
        ("hyst_flips_total_1k", r"Flips / $10^3$ sweeps", True),
        ("ESJD", r"ESJD ($a_0^2$)", False),
        ("tau_int_E", r"$\tau_{\mathrm{int}}(E)$ (sweeps)", True),
    ]
    for c, gv in enumerate(gs):
        for r, (mcol, ylab, use_log) in enumerate(metrics):
            ax = axes[r, c]
            for nv, ls_n, alpha_n in [(4, "-", 0.95), (6, "--", 0.85)]:
                sub = df_comb[(df_comb["N"] == nv) & (np.isclose(df_comb["g"], gv)) & (df_comb["sigma_eff"] >= 0.95)]
                dm = sub[sub["family"] == "MALA"].sort_values("sigma_eff")
                dr = sub[sub["family"] == "RWMH"].sort_values("sigma_eff")
                du = sub[sub["family"] == "RL-MALA-unlocked"]
                if len(dm):
                    ax.plot(dm["sigma_eff"], dm[mcol], color="#DF737B", ls=ls_n, marker="o", ms=3.5, mfc="white" if nv == 6 else "#DF737B", alpha=alpha_n)
                if len(dr):
                    ax.plot(dr["sigma_eff"], dr[mcol], color="#996B2B", ls=ls_n, marker="D", ms=3.3, mfc="white" if nv == 6 else "#996B2B", alpha=alpha_n)
                for _, row in du.iterrows():
                    mk = "*" if "resMALA" in str(row["model_key"]) else "P"
                    col = "#255B8E" if "resMALA" in str(row["model_key"]) else "#287D52"
                    ax.plot([row["sigma_eff"]], [row[mcol]], ls="none", marker=mk, ms=7.8 if mk == "*" else 6.2, mfc="white" if nv == 6 else col, mec=col, mew=1.0, zorder=12)
            if use_log:
                ax.set_yscale("log")
            ax.grid(True, alpha=0.28, lw=0.45)
            if r == 0:
                ax.set_title(rf"$g = {gv:g}$")
            if c == 0:
                ax.set_ylabel(ylab)
            if r == 2:
                ax.set_xlabel(r"$\sigma_{\mathrm{eff}}$ ($a_0$)")
    save_fig(fig, fig_dir / "fig2_right_wing_pareto_flips_esjd_tauE", formats, dpi)

    # 3) Auditoría Var(E_L) + sigma_eff aprendida por RL desbloqueado
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))
    for sys_tag in sorted(df_rw["system_tag"].unique()):
        s = df_rw[df_rw["system_tag"] == sys_tag]
        rw_med = float(s[s["family"] == "RWMH"]["Var_E"].median()) if len(s[s["family"] == "RWMH"]) else float("nan")
        if not np.isfinite(rw_med) or rw_med <= 0:
            continue
        for fam, col, mk in [("MALA", "#DF737B", "o"), ("RWMH", "#996B2B", "D"), ("RL-MALA-unlocked", "#255B8E", "*")]:
            sf = s[s["family"] == fam]
            if len(sf):
                rel = 100.0 * (sf["Var_E"] - rw_med) / rw_med
                ax1.scatter(sf["sigma_eff"], rel, color=col, marker=mk, s=55 if mk == "*" else 28, alpha=0.82)
    ax1.axhline(0.0, color="#444", ls=":", lw=0.9)
    ax1.axhline(-5.0, color="#A83E48", ls="--", lw=0.8, alpha=0.7)
    ax1.set_xlabel(r"$\sigma_{\mathrm{eff}}$ ($a_0$)")
    ax1.set_ylabel(r"$\Delta \mathrm{Var}(E_L)$ vs RWMH median (%)")
    ax1.set_title("Near-Nodal Variance Suppression Audit")
    ax1.grid(True, alpha=0.28)

    rl_u = df_rw[df_rw["family"] == "RL-MALA-unlocked"]
    if len(rl_u):
        for mkey, col, mk in [("RL_resMALA_unlocked", "#255B8E", "*"), ("RL_fullGauss_unlocked", "#287D52", "P")]:
            for nv, ls_n in [(4, "-"), (6, "--")]:
                su = rl_u[(rl_u["model_key"] == mkey) & (rl_u["N"] == nv)].sort_values("g")
                if len(su):
                    ax2.plot(su["g"], su["sigma_eff"], color=col, ls=ls_n, marker=mk, ms=7.0 if mk == "*" else 5.5, label=f"{mkey.replace('_unlocked','')} N={nv}")
        ax2.axhline(5.45, color="#888", ls=":", lw=0.8, label=r"Unlocked cap ($5.45\,a_0$)")
        ax2.axhline(2.71, color="#C89D60", ls="--", lw=0.8, label=r"Baker cap ($2.71\,a_0$)")
        ax2.legend(fontsize=6.8, loc="best")
    ax2.set_xlabel(r"Interaction strength $g$")
    ax2.set_ylabel(r"Learned $\sigma_{\mathrm{eff}}$ ($a_0$)")
    ax2.set_title("Unconstrained RL Width Discovery")
    ax2.grid(True, alpha=0.28)

    save_fig(fig, fig_dir / "fig3_near_nodal_variance_and_unlocked_sigma", formats, dpi)
    print(f"[+] Figuras globales guardadas en {fig_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Postprocess right-wing MALA/RWMH + unlocked RL-MALA benchmark.")
    parser.add_argument("--base_out", type=str, default="results_right_wing_exploration")
    parser.add_argument("--prb1_dir", type=str, default="results_prb1_definitive_production")
    parser.add_argument("--systems", nargs="*", default=[])
    parser.add_argument("--formats", type=str, default="pdf,png")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    run_postprocess(Path(args.base_out), Path(args.prb1_dir), list(args.systems), formats, args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
