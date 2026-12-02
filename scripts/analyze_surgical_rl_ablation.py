#!/usr/bin/env python3
"""
scripts/analyze_surgical_rl_ablation.py
=======================================
Post-procesamiento científico y diagnóstico numérico crudo (sin escalar) de
recompensas para el Experimento Quirúrgico de RL-MALA.

Modos de ejecución:
  --mode landscape    Evalúa directamente sobre los estados CASSCF exactos
                      (sin entrenar) los valores CRUDOS por caminante de cada
                      componente de recompensa (r_exploit, r_entropy, r_explore,
                      r_esjd_raw, r_conf_raw, r_out_raw) en función de sigma,
                      dirección de deriva (inward/zero/outward) y proposal_mode,
                      y compara esquemas de escalamiento multi-peso.
  --mode postprocess  Audita los bundles HDF5 completados del experimento
                      quirúrgico, genera las tablas CSV maestras (incluyendo la
                      descomposición cruda de recompensas de entrenamiento y
                      varianzas por caminante) y produce las figuras globales.
  --mode all          Ejecuta ambos modos en secuencia.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "True")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_surgical_ablation")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_CASSCF_MAP = {
    "N4_w0.1_g1.0": (4, 2, 2, 1.0, "CASSCF_csv/casscf_state_cas_n4_g1.0_omega0.1_soft0.1_b256_c0-a4_det6.npz"),
    "N4_w0.1_g3.0": (4, 2, 2, 3.0, "CASSCF_csv/casscf_state_cas_n4_g3.0_omega0.1_soft0.1_b256_c0-a4_det6.npz"),
    "N6_w0.1_g1.0": (6, 3, 3, 1.0, "CASSCF_csv/casscf_state_cas_n6_g1.0_omega0.1_soft0.1_b256_c0-a6_det-20.npz"),
    "N10_w0.1_g1.0": (10, 5, 5, 1.0, "CASSCF_csv/casscf_state_cas_n10_g1.0_omega0.1_soft0.1_b256_c0-a10_det252.npz"),
}


def resolve_casscf_npz(base_out: Path, sys_tag: str, n_elec: int, g_val: float) -> Path | None:
    cand1 = base_out / "casscf_refs" / sys_tag / "casscf_state.npz"
    if cand1.is_file():
        return cand1
    if sys_tag in DEFAULT_CASSCF_MAP:
        cand2 = REPO_ROOT / DEFAULT_CASSCF_MAP[sys_tag][4]
        if cand2.is_file():
            return cand2
    # Fallback: buscar en CASSCF_csv
    g_str = f"{g_val:g}"
    g_str1 = f"{g_val:.1f}"
    for p in sorted((REPO_ROOT / "CASSCF_csv").glob("*.npz")):
        name = p.name
        if f"n{n_elec}_" in name and (f"_g{g_str}_" in name or f"_g{g_str1}_" in name):
            return p
    return None


def _save_fig(fig, out_stem: Path, formats: list[str], dpi: int = 300):
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(f"{out_stem}.{fmt}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# MODO 1: PAISAJE NUMERICO CRUDO DE RECOMPENSAS SOBRE ESTADOS CASSCF EXACTOS
# ==============================================================================
def run_landscape_probe(
    base_out: Path,
    systems: list[str],
    formats: list[str],
    dpi: int = 300,
    omega: float = 0.1,
    soft: float = 0.1,
) -> pd.DataFrame:
    import jax
    import jax.numpy as jnp
    from rl_vmc.config import Experiment1DConfig
    from rl_vmc.ansatze.ansatz_1d import CASSCF1DAnsatz
    from rl_vmc.proposals.proposals_1d import gaussian_log_prob

    csv_dir = base_out / "csv"
    fig_dir = base_out / "figures"
    csv_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for sys_tag in systems:
        if sys_tag in DEFAULT_CASSCF_MAP:
            n_elec, n_up, n_dn, g_val, _ = DEFAULT_CASSCF_MAP[sys_tag]
        else:
            # Parse N{n}_w{w}_g{g}
            parts = sys_tag.split("_")
            n_elec = int(parts[0][1:])
            n_up = n_elec // 2
            n_dn = n_elec - n_up
            g_val = float(parts[2][1:])
        npz_path = resolve_casscf_npz(base_out, sys_tag, n_elec, g_val)
        if npz_path is None or not npz_path.is_file():
            print(f"[Landscape] Saltando {sys_tag}: no se encontró casscf_state.npz")
            continue

        t0 = time.perf_counter()
        cfg = Experiment1DConfig()
        cfg.system.n_elec = n_elec
        cfg.system.n_up = n_up
        cfg.system.n_dn = n_dn
        cfg.system.omega = omega
        cfg.system.interaction_strength = g_val
        cfg.system.softening = soft
        cfg.ansatz.ansatz_type = "casscf_npz"
        cfg.ansatz.casscf_npz_path = str(npz_path)
        cfg.ansatz.casscf_trainable = False

        ansatz = CASSCF1DAnsatz(cfg)
        params = ansatz.init(jax.random.PRNGKey(0), jnp.zeros((1, n_elec, 1)))

        batch_size = 512 if n_elec <= 6 else 128
        eq_steps = 600 if n_elec <= 6 else 250
        sig_eq = 1.8 if n_elec == 4 else (1.4 if n_elec == 6 else 1.0)

        key = jax.random.PRNGKey(123 + n_elec * 31)
        key, k0 = jax.random.split(key)
        walkers = jax.random.normal(k0, (batch_size, n_elec, 1)) * 3.5

        @jax.jit
        def rw_step(carry, k):
            w, lp = carry
            k1, k2 = jax.random.split(k)
            w_prop = w + sig_eq * jax.random.normal(k1, w.shape)
            lp_prop = ansatz.apply(params, w_prop)
            lr = jnp.clip(jnp.nan_to_num(2.0 * (lp_prop - lp), nan=-50.0, neginf=-50.0, posinf=50.0), -50.0, 50.0)
            acc = jnp.minimum(1.0, jnp.exp(lr))
            u = jax.random.uniform(k2, acc.shape)
            ok = u < acc
            return (jnp.where(ok[:, None, None], w_prop, w), jnp.where(ok, lp_prop, lp)), acc

        lp0 = jax.jit(lambda w: ansatz.apply(params, w))(walkers)
        keys = jax.random.split(key, eq_steps)
        (walkers_eq, _), _ = jax.lax.scan(rw_step, (walkers, lp0), keys)

        @jax.jit
        def val_and_grad(w):
            return ansatz.value_and_grad(params, w, min_clip=-500.0, max_clip=500.0)

        lp_curr, grad_curr = val_and_grad(walkers_eq)

        @jax.jit
        def eval_metrics(k_step, w_curr, lp_c, g_c, sigma_val, drift_amp, drift_sign, mode_flag, tau_val):
            x_c = w_curr[..., 0]
            mu_res_fwd = drift_sign * drift_amp * jnp.tanh(jnp.sqrt(omega) * x_c)[..., None]
            langevin_res = jnp.clip(tau_val * g_c, -10.0, 10.0)
            langevin_pure = jnp.clip(0.5 * (sigma_val ** 2) * g_c, -10.0, 10.0)
            mu_fwd = jnp.where(
                mode_flag == 0,
                w_curr + langevin_res + mu_res_fwd,
                jnp.where(mode_flag == 1, w_curr + mu_res_fwd, w_curr + langevin_pure),
            )
            sig_fwd = jnp.full_like(w_curr, sigma_val)
            w_prop = mu_fwd + sig_fwd * jax.random.normal(k_step, w_curr.shape)

            lp_p, g_p = ansatz.value_and_grad(params, w_prop, min_clip=-500.0, max_clip=500.0)
            x_p = w_prop[..., 0]
            mu_res_rev = drift_sign * drift_amp * jnp.tanh(jnp.sqrt(omega) * x_p)[..., None]
            langevin_rev_res = jnp.clip(tau_val * g_p, -10.0, 10.0)
            langevin_rev_pure = jnp.clip(0.5 * (sigma_val ** 2) * g_p, -10.0, 10.0)
            mu_rev = jnp.where(
                mode_flag == 0,
                w_prop + langevin_rev_res + mu_res_rev,
                jnp.where(mode_flag == 1, w_prop + mu_res_rev, w_prop + langevin_rev_pure),
            )
            sig_rev = jnp.full_like(w_prop, sigma_val)

            log_q_fwd = gaussian_log_prob(w_prop, mu_fwd, sig_fwd)
            log_q_rev = gaussian_log_prob(w_curr, mu_rev, sig_rev)
            log_p_diff = 2.0 * (lp_p - lp_c)
            lr = jnp.clip(jnp.nan_to_num(log_p_diff + log_q_rev - log_q_fwd, nan=-50.0, neginf=-50.0, posinf=50.0), -50.0, 50.0)
            alpha = jnp.minimum(1.0, jnp.exp(lr))

            r_exploit = alpha * jnp.clip(jnp.nan_to_num(log_p_diff, nan=0.0, neginf=-50.0, posinf=50.0), -50.0, 50.0)
            r_entropy = -alpha * jnp.log(alpha + 1e-8) - (1.0 - alpha) * jnp.log(1.0 - alpha + 1e-8)
            r_explore = alpha * (-log_q_fwd + 0.5 * float(n_elec) * jnp.log(2.0 * jnp.pi))

            v_c = 0.5 * (omega ** 2) * jnp.mean(w_curr ** 2, axis=(-2, -1))
            v_p = 0.5 * (omega ** 2) * jnp.mean(w_prop ** 2, axis=(-2, -1))
            r_conf_raw = -(1.0 - alpha) * jax.nn.relu(v_p - v_c)

            out_align = mu_res_fwd[..., 0] * jnp.tanh(jnp.sqrt(omega) * x_c)
            r_out_raw = -jnp.mean(jax.nn.relu(out_align), axis=-1)

            disp_sq = jnp.sum((w_prop - w_curr) ** 2, axis=(-2, -1))
            esjd = alpha * disp_sq
            r_esjd_raw = jnp.clip(esjd / float(n_elec), 0.0, 25.0)

            xu_c, xd_c = x_c[:, :n_up], x_c[:, n_up:]
            xu_p, xd_p = x_p[:, :n_up], x_p[:, n_up:]
            swapped_opp = jnp.sum(((xu_c[:, :, None] - xd_c[:, None, :]) * (xu_p[:, :, None] - xd_p[:, None, :])) < 0.0, axis=(-2, -1))
            exp_flips_opp = alpha * swapped_opp

            return {
                "alpha": alpha,
                "esjd": esjd,
                "r_esjd_raw": r_esjd_raw,
                "exp_flips_opp": exp_flips_opp,
                "r_exploit": r_exploit,
                "r_entropy": r_entropy,
                "r_explore": r_explore,
                "r_conf_raw": r_conf_raw,
                "r_out_raw": r_out_raw,
            }

        sigmas = [0.45, 1.0, 1.5, 2.0, 2.71, 3.5]
        modes = [("residual_mala", 0), ("full_gaussian", 1), ("pure_mala", 2)]
        dirs = [("inward_0.5", -1.0, 0.50), ("inward_0.8", -1.0, 0.80), ("zero", 0.0, 0.0), ("outward_0.8", +1.0, 0.80)]
        base_key = jax.random.PRNGKey(999 + n_elec * 100 + int(g_val * 10))
        n_rep = 4

        for m_name, m_flag in modes:
            for d_name, d_sign, d_amp in dirs:
                if m_name == "pure_mala" and d_name != "zero":
                    continue
                for sig in sigmas:
                    agg = {}
                    for _ in range(n_rep):
                        base_key, k_rep = jax.random.split(base_key)
                        out = eval_metrics(k_rep, walkers_eq, lp_curr, grad_curr, sig, d_amp, d_sign, m_flag, 0.10)
                        for k, v in out.items():
                            agg.setdefault(k, []).append(np.asarray(v))
                    rec = {
                        "system": sys_tag, "N": n_elec, "g": g_val,
                        "mode": m_name, "drift_dir": d_name, "drift_amp": d_amp, "sigma": sig,
                    }
                    for k, lst in agg.items():
                        arr = np.concatenate(lst)
                        rec[f"{k}_mean"] = float(np.mean(arr))
                        rec[f"{k}_std"] = float(np.std(arr))
                    # Esquemas compuestos de interés
                    N_f = float(n_elec)
                    rec["R_cdlb_std"] = rec["r_exploit_mean"] + rec["r_entropy_mean"] + rec["r_explore_mean"]
                    rec["R_per_e_bal"] = (
                        0.25 * (rec["r_exploit_mean"] / N_f)
                        + 1.00 * rec["r_entropy_mean"]
                        + 1.00 * (rec["r_explore_mean"] / N_f)
                        + 0.10 * rec["r_conf_raw_mean"]
                        + 0.15 * rec["r_out_raw_mean"]
                    )
                    rec["R_hybrid_esjd"] = (
                        0.25 * (rec["r_exploit_mean"] / N_f)
                        + 0.50 * rec["r_entropy_mean"]
                        + 0.25 * (rec["r_explore_mean"] / N_f)
                        + 1.00 * rec["r_esjd_raw_mean"]
                        + 0.10 * rec["r_conf_raw_mean"]
                        + 0.15 * rec["r_out_raw_mean"]
                    )
                    all_rows.append(rec)
        print(f"[Landscape] {sys_tag} completado en {time.perf_counter() - t0:.1f}s")

    df = pd.DataFrame(all_rows)
    out_csv = csv_dir / "raw_reward_landscape_probe.csv"
    df.to_csv(out_csv, index=False)
    print(f"[Landscape] Tabla guardada: {out_csv} ({len(df)} filas)")

    # Figura 0: Paisaje crudo (magnitudes reales, std por caminante y alineación de argmax_sigma)
    if not df.empty:
        sys_list = list(df["system"].unique())
        n_sys = len(sys_list)
        fig, axes = plt.subplots(3, n_sys, figsize=(4.6 * n_sys, 10.5), sharex=True)
        if n_sys == 1:
            axes = axes[:, None]
        for j, st in enumerate(sys_list):
            sub_in = df[(df["system"] == st) & (df["mode"] == "full_gaussian") & (df["drift_dir"] == "inward_0.5")].sort_values("sigma")
            sub_z = df[(df["system"] == st) & (df["mode"] == "full_gaussian") & (df["drift_dir"] == "zero")].sort_values("sigma")
            sub_out = df[(df["system"] == st) & (df["mode"] == "full_gaussian") & (df["drift_dir"] == "outward_0.8")].sort_values("sigma")
            N_val = int(sub_in["N"].iloc[0])

            # Fila 0: Valores medios CRUDOS (sin escalar)
            ax = axes[0, j]
            ax.plot(sub_in["sigma"], sub_in["r_explore_mean"], "o-", lw=2, color="#1f77b4", label=r"$r_{\mathrm{explore}}$ (crudo)")
            ax.plot(sub_in["sigma"], sub_in["r_entropy_mean"], "s-", lw=2, color="#2ca02c", label=r"$r_{\mathrm{entropy}}=H_2(\alpha)$")
            ax.plot(sub_in["sigma"], sub_in["r_exploit_mean"], "^-", lw=1.8, color="#d62728", label=r"$r_{\mathrm{exploit}}$ (media $\approx 0$)")
            ax.plot(sub_in["sigma"], sub_in["r_esjd_raw_mean"], "D--", lw=2, color="#9467bd", label=r"$\mathrm{ESJD}/N$ (crudo)")
            ax.plot(sub_out["sigma"], sub_out["r_conf_raw_mean"], "v:", lw=1.6, color="#ff7f0e", label=r"$r_{\mathrm{conf}}^{\mathrm{raw}}$ (out)")
            ax.axhline(0.0, color="k", lw=0.7, alpha=0.4)
            ax.set_title(f"{st} ($N={N_val}$)\nValores Medios CRUDOS", fontsize=10, fontweight="bold")
            if j == 0:
                ax.set_ylabel("Valor crudo sin escalar")
                ax.legend(fontsize=7.2, loc="upper right", framealpha=0.9)
            ax.grid(alpha=0.25)

            # Fila 1: Desviación estándar POR CAMINANTE (ruido de gradiente TD3)
            ax = axes[1, j]
            ax.plot(sub_in["sigma"], sub_in["r_explore_std"], "o-", lw=2, color="#1f77b4", label=r"$\mathrm{Std}_w(r_{\mathrm{explore}})$")
            ax.plot(sub_in["sigma"], sub_in["r_exploit_std"], "^-", lw=1.8, color="#d62728", label=r"$\mathrm{Std}_w(r_{\mathrm{exploit}})$")
            ax.plot(sub_in["sigma"], sub_in["r_entropy_std"], "s-", lw=2, color="#2ca02c", label=r"$\mathrm{Std}_w(r_{\mathrm{entropy}})$")
            ax.plot(sub_in["sigma"], sub_in["r_esjd_raw_std"], "D--", lw=1.8, color="#9467bd", label=r"$\mathrm{Std}_w(\mathrm{ESJD}/N)$")
            ax.set_title("Dispersión por Caminante (Std)", fontsize=9.5)
            if j == 0:
                ax.set_ylabel(r"$\mathrm{Std}_w(r_k)$ por caminante")
                ax.legend(fontsize=7.2, loc="upper left", framealpha=0.9)
            ax.grid(alpha=0.25)

            # Fila 2: Alineación de óptimo en sigma: CDLB estándar vs Multi-peso vs Flips reales
            ax = axes[2, j]
            def _norm01(s):
                arr = np.asarray(s, dtype=float)
                mx = np.max(np.abs(arr))
                return arr / mx if mx > 1e-12 else arr

            ax.plot(sub_in["sigma"], _norm01(sub_in["R_cdlb_std"]), "o-", lw=2, color="#1f77b4", label=r"CDLB std ($1:1:1$, un $\lambda$)")
            ax.plot(sub_in["sigma"], _norm01(sub_in["R_per_e_bal"]), "s--", lw=1.8, color="#ff7f0e", label=r"CDLB/$N$ balanceado")
            ax.plot(sub_in["sigma"], _norm01(sub_in["R_hybrid_esjd"]), "D-", lw=2.2, color="#9467bd", label=r"Multi-peso + ESJD/$N$")
            ax.plot(sub_in["sigma"], _norm01(sub_in["exp_flips_opp_mean"]), "*-", lw=2.2, ms=8, color="#2ca02c", label=r"Flips $\uparrow\downarrow$ (objetivo real)")
            ax.set_xlabel(r"$\sigma$ propuesta ($a_0$)")
            ax.set_title("Alineación de $\\arg\\max_\\sigma$ (normalizado)", fontsize=9.5)
            if j == 0:
                ax.set_ylabel("Perfil normalizado ($/\\max$)")
                ax.legend(fontsize=7.0, loc="lower right", framealpha=0.9)
            ax.grid(alpha=0.25)

        fig.suptitle(
            "Anatomía Numérica Cruda de Recompensas (sin escalar) y Alineación Multi-Peso en Estados CASSCF",
            fontsize=12.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        _save_fig(fig, fig_dir / "fig0_raw_reward_landscape_and_scaling", formats, dpi=dpi)
        print(f"[Landscape] Figura guardada: {fig_dir / 'fig0_raw_reward_landscape_and_scaling.png'}")

    return df


# ==============================================================================
# MODO 2: POST-PROCESAMIENTO COMPLETO DE LOS BUNDLES DEL EXPERIMENTO QUIRÚRGICO
# ==============================================================================
def _kl_div_1d(p: np.ndarray, q: np.ndarray, dx: float, eps: float = 1e-12) -> float:
    p_s = np.clip(np.asarray(p, dtype=np.float64), 0.0, None)
    q_s = np.clip(np.asarray(q, dtype=np.float64), eps, None)
    p_norm = float(np.sum(p_s) * dx)
    q_norm = float(np.sum(q_s) * dx)
    if p_norm <= 0.0 or q_norm <= 0.0:
        return float("nan")
    p_s = p_s / p_norm
    q_s = q_s / q_norm
    mask = p_s > eps
    return float(np.sum(p_s[mask] * np.log(p_s[mask] / q_s[mask])) * dx)


def run_surgical_postprocess(base_out: Path, formats: list[str], dpi: int = 300):
    from rl_vmc.config import Experiment1DConfig, PostProcessConfig
    from rl_vmc.core.io_bundle import load_run_bundle_h5
    from rl_vmc.postprocess.diagnostics import summarize_bundle_diagnostics
    from rl_vmc.postprocess.casscf_baseline import compute_exact_casscf_1body_density
    from scripts.analyze_flips_vs_g import compute_flip_statistics, load_bundle_walkers_and_meta
    from scripts.probe_actor_spatial_response import run_spatial_actor_probe, save_probe_csv

    runs_dir = base_out / "runs"
    csv_dir = base_out / "csv"
    fig_dir = base_out / "figures"
    probes_dir = csv_dir / "actor_probes"
    csv_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    probes_dir.mkdir(parents=True, exist_ok=True)

    h5_files = sorted(runs_dir.glob("*/*/run_bundle.h5"))
    if not h5_files:
        print(f"[Post] No se encontraron bundles en {runs_dir}")
        return

    pp_cfg = PostProcessConfig()
    master_rows = []
    reward_rows = []
    ref_cache: dict[str, dict] = {}
    probe_cache: dict[tuple[str, str], dict] = {}
    train_hist_cache: dict[tuple[str, str], pd.DataFrame] = {}

    for h5_path in h5_files:
        model_key = h5_path.parent.name
        sys_tag = h5_path.parent.parent.name
        try:
            bundle = load_run_bundle_h5(str(h5_path))
        except Exception as exc:
            print(f"[Post][WARN] Error leyendo {h5_path}: {exc}")
            continue

        cfg_dict = bundle.get("config", {})
        cfg = Experiment1DConfig.from_dict(cfg_dict)
        N = int(cfg.system.n_elec)
        n_up = int(cfg.system.n_up)
        g_val = float(cfg.system.interaction_strength)
        omega = float(cfg.system.omega)
        npz_path = resolve_casscf_npz(base_out, sys_tag, N, g_val)

        if sys_tag not in ref_cache and npz_path is not None:
            xmax = max(14.0, 4.5 / math.sqrt(max(omega, 0.01)) + 0.8 * math.sqrt(max(g_val, 0.0)))
            ref_cache[sys_tag] = compute_exact_casscf_1body_density(
                str(npz_path), x_min=-xmax, x_max=xmax, n_grid=800
            )
            with np.load(str(npz_path), allow_pickle=True) as z:
                ref_cache[sys_tag]["E_CASSCF"] = float(z["energy"]) if "energy" in z else float("nan")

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

        # Divergencias KL de espín y carga total frente a CASSCF exacto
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

        prod_stats = bundle.get("production", {}).get("sampler_stats", {})
        wall_sec = float(dsum.get("wall_time_sec", float("nan")))
        e_mean = float(dsum.get("E_mean", float("nan")))
        se_e = float(dsum.get("SE_E", float("nan")))
        tau_e = float(dsum.get("tau_int_E", float("nan")))
        tau_pos = float(dsum.get("tau_int_pos", float("nan")))
        ess_s = float(dsum.get("ESS_per_sec", float("nan")))
        acc = float(dsum.get("acceptance", float("nan")))
        esjd = float(dsum.get("ESJD", float("nan")))
        if "actor_sigma" in prod_stats and np.asarray(prod_stats["actor_sigma"]).size > 0:
            sig_eff = float(np.mean(prod_stats["actor_sigma"]))
        elif cfg.proposal.proposal_type == "metropolis":
            sig_eff = float(cfg.proposal.rw_sigma)
        else:
            sig_eff = math.sqrt(2.0 * float(cfg.proposal.tau))

        # Sonda espacial para modelos neuronales
        mu_sgn_w = float("nan")
        pct_inward = float("nan")
        sig_probe_std = float("nan")
        sig_probe_min = float("nan")
        sig_probe_max = float("nan")
        fq_sens_mu = float("nan")
        parity_asym = float("nan")

        is_rl = cfg.proposal.proposal_type in ("neural_deepset", "neural_flat")
        if is_rl:
            try:
                pres = run_spatial_actor_probe(
                    bundle,
                    str(h5_path),
                    probe_spin="down",
                    n_grid=401,
                    casscf_npz_override=str(npz_path) if npz_path else None,
                )
                probe_cache[(sys_tag, model_key)] = pres
                save_probe_csv(pres, str(probes_dir / f"probe_{sys_tag}__{model_key}.csv"))
                xg = np.asarray(pres["x_grid"], dtype=np.float64)
                mu_a = np.asarray(pres["mu_actor"], dtype=np.float64)
                sig_a = np.asarray(pres["sigma_applied"], dtype=np.float64)
                # Ponderación por densidad exacta si está disponible
                if ref_data is not None:
                    rho_w = np.interp(xg, ref_data["x"], ref_data["p_total"], left=0.0, right=0.0)
                    rho_w = rho_w / max(float(np.sum(rho_w)), 1e-12)
                else:
                    rho_w = np.ones_like(xg) / len(xg)
                sgn_x = np.sign(xg)
                mu_sgn_w = float(np.sum(rho_w * mu_a * sgn_x))
                mask_nz = np.abs(xg) > 0.5
                pct_inward = float(100.0 * np.sum(rho_w[mask_nz] * (mu_a[mask_nz] * xg[mask_nz] < 0.0)) / max(float(np.sum(rho_w[mask_nz])), 1e-12))
                sig_probe_std = float(np.std(sig_a))
                sig_probe_min = float(np.min(sig_a))
                sig_probe_max = float(np.max(sig_a))
                psum = pres.get("summary", {}) if isinstance(pres.get("summary"), dict) else {}
                fq_sens_mu = float(psum.get("max_fq_sensitivity_mu", float("nan")))
                parity_asym = float(psum.get("mean_parity_asymmetry_mu", float("nan")))
            except Exception as exc:
                print(f"[Post][WARN] Sonda espacial falló en {sys_tag}/{model_key}: {exc}")

        # Descomposición de recompensas crudas de entrenamiento
        trn_df = bundle.get("training_df", None)
        if is_rl and trn_df is not None:
            df_t = trn_df if isinstance(trn_df, pd.DataFrame) else pd.DataFrame(trn_df)
            if not df_t.empty:
                train_hist_cache[(sys_tag, model_key)] = df_t
                half = len(df_t) // 2
                tail = df_t.iloc[half:]
                rrec = {
                    "system": sys_tag,
                    "N": N,
                    "g": g_val,
                    "model_key": model_key,
                    "proposal_mode": cfg.proposal.proposal_mode,
                    "actor_amp": float(cfg.proposal.actor_amplitude),
                    "penalty_factor": float(cfg.rl.penalty_factor),
                    "cdlb_per_electron": bool(cfg.rl.cdlb_per_electron),
                    "w_exploit": float(cfg.rl.w_exploit),
                    "w_entropy": float(cfg.rl.w_entropy),
                    "w_explore": float(cfg.rl.w_explore),
                    "w_esjd": float(cfg.rl.w_esjd),
                    "conf_w": float(cfg.rl.confinement_weight),
                    "out_w": float(cfg.rl.outward_drift_penalty),
                }
                for col in [
                    "RL_Reward", "RL_Reward_Std",
                    "RL_Exploit", "RL_Exploit_Std",
                    "RL_Entropy", "RL_Entropy_Std",
                    "RL_Explore", "RL_Explore_Std",
                    "RL_ESJD_Raw", "RL_ESJD_Raw_Std",
                    "RL_Conf_Raw", "RL_Conf_Raw_Std",
                    "RL_Out_Raw", "RL_Out_Raw_Std",
                    "RL_Confinement", "RL_Outward",
                    "Actor_Sigma_Mean", "Actor_Mu_Abs_Mean",
                    "Acceptance", "ESJD",
                ]:
                    if col in tail.columns:
                        rrec[f"{col}_2nd"] = float(tail[col].mean())
                        rrec[f"{col}_all"] = float(df_t[col].mean())
                # Cuotas relativas crudas (sin escalar) de media y varianza por caminante
                v_exp = float(rrec.get("RL_Exploit_Std_2nd", 0.0)) ** 2
                v_ent = float(rrec.get("RL_Entropy_Std_2nd", 0.0)) ** 2
                v_exr = float(rrec.get("RL_Explore_Std_2nd", 0.0)) ** 2
                v_esj = float(rrec.get("RL_ESJD_Raw_Std_2nd", 0.0)) ** 2
                v_cnf = float(rrec.get("RL_Conf_Raw_Std_2nd", 0.0)) ** 2
                v_tot = max(v_exp + v_ent + v_exr + v_esj + v_cnf, 1e-12)
                rrec["var_share_exploit_pct"] = 100.0 * v_exp / v_tot
                rrec["var_share_entropy_pct"] = 100.0 * v_ent / v_tot
                rrec["var_share_explore_pct"] = 100.0 * v_exr / v_tot
                rrec["var_share_esjd_pct"] = 100.0 * v_esj / v_tot
                rrec["var_share_conf_pct"] = 100.0 * v_cnf / v_tot
                reward_rows.append(rrec)

        master_rows.append(
            {
                "system": sys_tag,
                "N": N,
                "g": g_val,
                "model_key": model_key,
                "is_rl": is_rl,
                "proposal_type": cfg.proposal.proposal_type,
                "proposal_mode": cfg.proposal.proposal_mode if is_rl else cfg.proposal.proposal_type,
                "actor_amp": float(cfg.proposal.actor_amplitude) if is_rl else 0.0,
                "sigma_action_scale": float(cfg.proposal.sigma_action_scale) if is_rl else 0.0,
                "cdlb_per_electron": bool(cfg.rl.cdlb_per_electron) if is_rl else False,
                "w_exploit": float(cfg.rl.w_exploit) if is_rl else 0.0,
                "w_entropy": float(cfg.rl.w_entropy) if is_rl else 0.0,
                "w_explore": float(cfg.rl.w_explore) if is_rl else 0.0,
                "w_esjd": float(cfg.rl.w_esjd) if is_rl else 0.0,
                "conf_w": float(cfg.rl.confinement_weight) if is_rl else 0.0,
                "out_w": float(cfg.rl.outward_drift_penalty) if is_rl else 0.0,
                "sigma_eff": sig_eff,
                "E_CASSCF": e_cas,
                "E_mean": e_mean,
                "SE_E": se_e,
                "Delta_E_mHa": 1e3 * (e_mean - e_cas) if (np.isfinite(e_mean) and np.isfinite(e_cas)) else float("nan"),
                "acceptance": acc,
                "ESJD": esjd,
                "tau_int_E": tau_e,
                "tau_int_pos": tau_pos,
                "ESS_per_sec": ess_s,
                "wall_time_sec": wall_sec,
                "D_KL_spin": kl_spin,
                "D_KL_total": kl_tot,
                "hyst_flips_total_1k": float(fstats.get("hyst_flips_total_mean", float("nan"))),
                "hyst_flips_opp_1k": float(fstats.get("hyst_flips_opp_mean", float("nan"))),
                "hyst_flips_same_1k": float(fstats.get("hyst_flips_same_mean", float("nan"))),
                "f1_ballistic_frac": float(fstats.get("one_step_fraction", float("nan"))),
                "mu_sgn_weighted": mu_sgn_w,
                "pct_inward": pct_inward,
                "sigma_probe_std": sig_probe_std,
                "sigma_probe_min": sig_probe_min,
                "sigma_probe_max": sig_probe_max,
                "max_fq_sens_mu": fq_sens_mu,
                "parity_asym_mu": parity_asym,
            }
        )

    df_master = pd.DataFrame(master_rows)
    df_master.to_csv(csv_dir / "surgical_master_summary.csv", index=False)
    print(f"[Post] Tabla maestra guardada: {csv_dir / 'surgical_master_summary.csv'} ({len(df_master)} filas)")

    df_rew = pd.DataFrame(reward_rows)
    if not df_rew.empty:
        df_rew.to_csv(csv_dir / "surgical_raw_reward_breakdown.csv", index=False)
        print(f"[Post] Descomposición cruda de recompensas: {csv_dir / 'surgical_raw_reward_breakdown.csv'} ({len(df_rew)} filas)")

    # -------------------------------------------------------------------------
    # FIGURA 1: Matriz comparativa de desempeño (Flips/1k, ESJD, D_KL_spin, tau_int_E)
    # -------------------------------------------------------------------------
    systems = sorted(df_master["system"].unique())
    n_sys = len(systems)
    if n_sys > 0:
        fig, axes = plt.subplots(4, n_sys, figsize=(5.8 * n_sys, 14.5))
        if n_sys == 1:
            axes = axes[:, None]
        metrics = [
            ("hyst_flips_total_1k", "Flips / $10^3$ pasos (más alto = mejor)", False),
            ("ESJD", "ESJD ($a_0^2$, más alto = mejor)", False),
            ("D_KL_spin", r"$D_{\mathrm{KL}}^{\mathrm{spin}}$ (más bajo = mejor)", True),
            ("tau_int_E", r"$\tau_{\mathrm{int}}(E)$ (más bajo = mejor)", True),
        ]
        for j, st in enumerate(systems):
            sub = df_master[df_master["system"] == st].copy()
            # Orden lógico: MALA, RWMH, RL
            order_prefix = {"CTRL_MALA": 0, "CTRL_RWMH": 1, "RL_scale": 2, "RL_resMALA": 3, "RL_fullGauss": 4}
            def _rank(mk):
                for p, r in order_prefix.items():
                    if mk.startswith(p):
                        return (r, mk)
                return (9, mk)
            sub["_ord"] = sub["model_key"].map(_rank)
            sub = sub.sort_values("_ord")
            labels = [m.replace("CTRL_", "").replace("RL_", "") for m in sub["model_key"]]
            colors = []
            for mk in sub["model_key"]:
                if mk.startswith("CTRL_MALA"):
                    colors.append("#7f7f7f")
                elif mk.startswith("CTRL_RWMH"):
                    colors.append("#1f77b4")
                elif "wHybridESJD" in mk:
                    colors.append("#9467bd")
                elif "wBalanced" in mk:
                    colors.append("#2ca02c")
                elif "regSoft" in mk:
                    colors.append("#ff7f0e")
                else:
                    colors.append("#d62728")

            x_pos = np.arange(len(sub))
            for i, (mcol, ylabel, is_log) in enumerate(metrics):
                ax = axes[i, j]
                vals = sub[mcol].to_numpy(dtype=float)
                ax.bar(x_pos, vals, color=colors, alpha=0.88, edgecolor="black", lw=0.5)
                if is_log:
                    ax.set_yscale("log")
                if i == 0:
                    ax.set_title(f"{st}", fontsize=11.5, fontweight="bold")
                if j == 0:
                    ax.set_ylabel(ylabel, fontsize=9)
                ax.set_xticks(x_pos)
                if i == len(metrics) - 1:
                    ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=7.5)
                else:
                    ax.set_xticklabels([])
                ax.grid(axis="y", alpha=0.25)

        fig.suptitle(
            "Experimento Quirúrgico RL-MALA: Desbloqueo, Regularización, Proposal Mode y Escalamiento Multi-Peso",
            fontsize=13,
            fontweight="bold",
            y=1.005,
        )
        fig.tight_layout()
        _save_fig(fig, fig_dir / "fig1_surgical_performance_matrix", formats, dpi=dpi)

    # -------------------------------------------------------------------------
    # FIGURA 2: Anatomía cruda (sin escalar) de las recompensas durante entrenamiento
    # -------------------------------------------------------------------------
    if not df_rew.empty:
        fig, axes = plt.subplots(2, n_sys, figsize=(5.8 * n_sys, 8.8))
        if n_sys == 1:
            axes = axes[:, None]
        for j, st in enumerate(systems):
            sub_r = df_rew[df_rew["system"] == st].sort_values("model_key")
            if sub_r.empty:
                continue
            x = np.arange(len(sub_r))
            lbls = [m.replace("RL_", "") for m in sub_r["model_key"]]

            # Panel superior: medias CRUDAS (sin escalar) en segunda mitad de entrenamiento
            ax = axes[0, j]
            w_bar = 0.16
            ax.bar(x - 2 * w_bar, sub_r.get("RL_Explore_2nd", 0), w_bar, label=r"$r_{\mathrm{explore}}$", color="#1f77b4")
            ax.bar(x - 1 * w_bar, sub_r.get("RL_Entropy_2nd", 0), w_bar, label=r"$r_{\mathrm{entropy}}$", color="#2ca02c")
            ax.bar(x + 0 * w_bar, sub_r.get("RL_Exploit_2nd", 0), w_bar, label=r"$r_{\mathrm{exploit}}$", color="#d62728")
            ax.bar(x + 1 * w_bar, sub_r.get("RL_ESJD_Raw_2nd", 0), w_bar, label=r"$\mathrm{ESJD}/N$", color="#9467bd")
            ax.bar(x + 2 * w_bar, sub_r.get("RL_Out_Raw_2nd", 0), w_bar, label=r"$r_{\mathrm{out}}^{\mathrm{raw}}$", color="#ff7f0e")
            ax.axhline(0.0, color="k", lw=0.7)
            ax.set_title(f"{st}: Medias CRUDAS (sin escalar)", fontsize=10.5, fontweight="bold")
            if j == 0:
                ax.set_ylabel("Valor medio crudo (2ª mitad)")
                ax.legend(fontsize=7.5, loc="upper right", ncol=2)
            ax.set_xticks(x)
            ax.set_xticklabels([])
            ax.grid(axis="y", alpha=0.25)

            # Panel inferior: cuota de VARIANZA POR CAMINANTE (%)
            ax = axes[1, j]
            b1 = sub_r["var_share_explore_pct"].to_numpy()
            b2 = sub_r["var_share_exploit_pct"].to_numpy()
            b3 = sub_r["var_share_entropy_pct"].to_numpy()
            b4 = sub_r["var_share_esjd_pct"].to_numpy()
            b5 = sub_r["var_share_conf_pct"].to_numpy()
            ax.bar(x, b1, label="Explore", color="#1f77b4")
            ax.bar(x, b2, bottom=b1, label="Exploit (ruido)", color="#d62728")
            ax.bar(x, b3, bottom=b1 + b2, label="Entropy", color="#2ca02c")
            ax.bar(x, b4, bottom=b1 + b2 + b3, label="ESJD/N", color="#9467bd")
            ax.bar(x, b5, bottom=b1 + b2 + b3 + b4, label="Conf", color="#ff7f0e")
            ax.set_title("Presupuesto de Varianza por Caminante (%)", fontsize=10)
            if j == 0:
                ax.set_ylabel("% Varianza cruda por caminante")
                ax.legend(fontsize=7.5, loc="lower right", ncol=2)
            ax.set_xticks(x)
            ax.set_xticklabels(lbls, rotation=38, ha="right", fontsize=7.5)
            ax.set_ylim(0, 102)
            ax.grid(axis="y", alpha=0.25)

        fig.suptitle(
            "Comparación Numérica Real (sin escalar) de los Componentes de Recompensa durante Entrenamiento TD3",
            fontsize=12.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        _save_fig(fig, fig_dir / "fig2_raw_reward_unscaled_anatomy", formats, dpi=dpi)

    # -------------------------------------------------------------------------
    # FIGURA 3: Sondas espaciales de los actores (mu_theta(x) y sigma_theta(x))
    # -------------------------------------------------------------------------
    if probe_cache:
        fig, axes = plt.subplots(2, n_sys, figsize=(5.5 * n_sys, 7.6), sharex=True)
        if n_sys == 1:
            axes = axes[:, None]
        cmap = plt.get_cmap("tab10")
        for j, st in enumerate(systems):
            keys_s = sorted([mk for (s, mk) in probe_cache.keys() if s == st])
            for k_idx, mk in enumerate(keys_s):
                pr = probe_cache[(st, mk)]
                xg = np.asarray(pr["x_grid"])
                mu_a = np.asarray(pr["mu_actor"])
                sig_a = np.asarray(pr["sigma_applied"])
                col = cmap(k_idx % 10)
                lbl = mk.replace("RL_", "")
                axes[0, j].plot(xg, mu_a, lw=1.6, color=col, label=lbl)
                axes[1, j].plot(xg, sig_a, lw=1.6, color=col, label=lbl)
            axes[0, j].axhline(0.0, color="k", lw=0.7, ls="--", alpha=0.5)
            axes[0, j].axvline(0.0, color="k", lw=0.7, ls="--", alpha=0.5)
            axes[0, j].set_title(f"{st}: Deriva residual $\\mu_\\theta(x)$", fontsize=10.5, fontweight="bold")
            axes[1, j].set_title(f"{st}: Ancho adaptativo $\\sigma_\\theta(x)$", fontsize=10)
            axes[1, j].set_xlabel(r"Posición de prueba $x$ ($a_0$)")
            if j == 0:
                axes[0, j].set_ylabel(r"$\mu_\theta(x)$ ($a_0$)")
                axes[1, j].set_ylabel(r"$\sigma_\theta(x)$ ($a_0$)")
                axes[0, j].legend(fontsize=6.8, loc="best", framealpha=0.88)
            axes[0, j].grid(alpha=0.25)
            axes[1, j].grid(alpha=0.25)
        fig.suptitle(
            "Expresividad Espacial del Actor: Rama Entrante vs Saliente y Modulación de $\\sigma_\\theta(x)$",
            fontsize=12.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        _save_fig(fig, fig_dir / "fig3_actor_spatial_expressivity", formats, dpi=dpi)

    print(f"[Post] Figuras generadas en {fig_dir}")


def main():
    parser = argparse.ArgumentParser(description="Análisis quirúrgico de RL-MALA y anatomía cruda de recompensas.")
    parser.add_argument("--mode", choices=["landscape", "postprocess", "all"], default="all")
    parser.add_argument("--base_out", type=str, default="results_surgical_rl_ablation")
    parser.add_argument("--systems", nargs="+", default=["N4_w0.1_g1.0", "N4_w0.1_g3.0", "N6_w0.1_g1.0", "N10_w0.1_g1.0"])
    parser.add_argument("--formats", type=str, default="pdf,png")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    base_out = Path(args.base_out)
    fmts = [f.strip().lower() for f in args.formats.split(",") if f.strip()]

    if args.mode in ("landscape", "all"):
        run_landscape_probe(base_out, args.systems, fmts, dpi=args.dpi)
    if args.mode in ("postprocess", "all"):
        run_surgical_postprocess(base_out, fmts, dpi=args.dpi)


if __name__ == "__main__":
    main()
