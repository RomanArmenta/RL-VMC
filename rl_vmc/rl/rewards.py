from __future__ import annotations

import jax
import jax.numpy as jnp
from rl_vmc.config import Experiment1DConfig


def compute_rl_reward(
    rl_info: dict,
    cfg: Experiment1DConfig,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """
    Calcula la recompensa por caminante para entrenar el Actor MCMC según `cfg.rl.reward_type`.
    Soporta:
      - `cdlb`: Capacitated Detailed-Balance Lower Bound (Wang et al., 2026)
      - `log_esjd`: Log Expected Squared Jump Distance regularizado
      - `barker_jump`: Barker acceptance ponderado por distancia física
      - `kappa_jump`: Distancia esperada + término de varianza de aceptación kappa*alpha*(1-alpha)
    Retorna:
      (reward, components_dict) donde cada tensor tiene shape (batch_size,).
    """
    alpha = rl_info["alpha"]
    log_p_diff = rl_info["log_p_diff"]
    log_q_fwd = rl_info["log_q_fwd"]
    disp = rl_info["proposed_disp"]
    n_elec_f = float(max(1, cfg.system.n_elec))

    max_phys_jump = cfg.rl.max_phys_jump_factor * jnp.sqrt(cfg.proposal.tau)
    clipped_dist = jnp.clip(disp, 0.0, max_phys_jump)

    # Componentes CRUDOS (sin escalar por lambda ni por pesos individuales)
    is_exact_1e = "cdlb_exploit_1e" in rl_info
    if is_exact_1e:
        # Acumuladores CDLB exactos electrón por electrón (modo single_electron):
        # eliminan el producto cruzado bilineal mean_alpha * sum_e(Delta log p_e) que
        # violaba la cota inferior -e^{-1} de CDLB y provocaba colapso tardío en N>=6.
        r_exploit = rl_info["cdlb_exploit_1e"]
        r_entropy = rl_info["cdlb_entropy_1e"]
        r_explore = rl_info["cdlb_explore_raw_1e"]
        if getattr(cfg.rl, "cdlb_exact_entropy", False):
            # Cada término 1e es promedio por electrón (propuesta 1D), por lo que la
            # constante exacta de normalización Gaussiana 1D es +0.5*log(2*pi) por electrón.
            r_explore = r_explore + alpha * (0.5 * jnp.log(2.0 * jnp.pi))
    else:
        r_exploit = alpha * log_p_diff
        r_entropy = -alpha * jnp.log(alpha + 1e-8) - (1.0 - alpha) * jnp.log(
            1.0 - alpha + 1e-8
        )
        r_explore = -alpha * log_q_fwd
        if getattr(cfg.rl, "cdlb_exact_entropy", False):
            # Restaura la constante exacta de normalización Gaussiana +(N/2)*log(2*pi)
            # omitida en gaussian_log_prob (que solo cancela en MH, NO en -alpha*log_q_fwd).
            # Garantiza entropía diferencial positiva en el rango físico y elimina el exploit alpha -> 0.
            r_explore = r_explore + alpha * (0.5 * n_elec_f * jnp.log(2.0 * jnp.pi))

    if "esjd_per_elec_1e" in rl_info:
        r_esjd_raw = jnp.clip(rl_info["esjd_per_elec_1e"], 0.0, 25.0)
    elif "disp_sq" in rl_info:
        r_esjd_raw = jnp.clip(alpha * (rl_info["disp_sq"] / n_elec_f), 0.0, 25.0)
    else:
        r_esjd_raw = jnp.clip(alpha * (disp ** 2), 0.0, 25.0)

    rtype = cfg.rl.reward_type
    if rtype == "cdlb":
        n_div = 1.0 if is_exact_1e else (n_elec_f if bool(getattr(cfg.rl, "cdlb_per_electron", False)) else 1.0)
        w_exp = float(getattr(cfg.rl, "w_exploit", 1.0))
        w_ent = float(getattr(cfg.rl, "w_entropy", 1.0))
        w_exr = float(getattr(cfg.rl, "w_explore", 1.0))
        w_esjd = float(getattr(cfg.rl, "w_esjd", 0.0))
        reward = cfg.rl.penalty_factor * (
            w_exp * (r_exploit / n_div)
            + w_ent * r_entropy
            + w_exr * (r_explore / n_div)
            + w_esjd * r_esjd_raw
        )
    elif rtype == "log_esjd":
        reward = jnp.log(cfg.rl.reward_epsilon + alpha * (clipped_dist ** 2))
    elif rtype == "barker_jump":
        barker_p = alpha / (1.0 + alpha)
        reward = barker_p * (cfg.rl.beta * clipped_dist) + cfg.rl.gamma * alpha
    elif rtype == "kappa_jump":
        reward = (alpha * clipped_dist) + cfg.rl.kappa * (1.0 - alpha) * alpha
    else:
        raise ValueError(f"Tipo de recompensa RL no soportado: {rtype}")

    # Regularización física par-simétrica de confinamiento armónico (opcional; 0.0 por defecto).
    # Preserva balance detallado exacto en evaluación (no modifica el kernel MH) y paridad x -> -x.
    # Calculamos siempre los valores CRUDOS (sin peso) para telemetría directa en entrenamiento.
    r_conf_raw = jnp.zeros_like(reward)
    r_out_raw = jnp.zeros_like(reward)
    r_confinement = jnp.zeros_like(reward)
    r_outward = jnp.zeros_like(reward)
    conf_w = float(getattr(cfg.rl, "confinement_weight", 0.0))
    out_w = float(getattr(cfg.rl, "outward_drift_penalty", 0.0))
    omega = float(cfg.system.omega)

    if "r_conf_raw_1e" in rl_info:
        r_conf_raw = rl_info["r_conf_raw_1e"]
        if conf_w > 0.0:
            r_confinement = conf_w * r_conf_raw
            reward = reward + r_confinement
    elif ("walkers_curr" in rl_info) and ("walkers_prop" in rl_info):
        w_curr = rl_info["walkers_curr"]
        w_prop = rl_info["walkers_prop"]
        v_curr = 0.5 * (omega ** 2) * jnp.mean(w_curr ** 2, axis=(-2, -1))
        v_prop = 0.5 * (omega ** 2) * jnp.mean(w_prop ** 2, axis=(-2, -1))
        r_conf_raw = -(1.0 - alpha) * jax.nn.relu(v_prop - v_curr)
        if conf_w > 0.0:
            r_confinement = conf_w * r_conf_raw
            reward = reward + r_confinement

    if ("walkers_curr" in rl_info) and ("action" in rl_info):
        w_curr = rl_info["walkers_curr"]
        x_curr = w_curr[..., 0] if w_curr.ndim == 3 else w_curr
        a_mu = rl_info["action"][..., 0]
        res_drift = float(cfg.proposal.actor_amplitude) * a_mu
        # Producto par-simétrico: bajo x -> -x, res_drift -> -res_drift y tanh(sqrt(omega)*x) -> -tanh(sqrt(omega)*x)
        outward_align = res_drift * jnp.tanh(jnp.sqrt(max(omega, 1e-6)) * x_curr)
        r_out_raw = -jnp.mean(jax.nn.relu(outward_align), axis=-1)
        if out_w > 0.0:
            r_outward = out_w * r_out_raw
            reward = reward + r_outward

    reward = jnp.nan_to_num(reward, nan=-10.0, posinf=50.0, neginf=-50.0)
    reward = jnp.clip(reward, -50.0, 50.0)
    return reward, {
        "r_exploit": r_exploit,
        "r_entropy": r_entropy,
        "r_explore": r_explore,
        "r_esjd_raw": r_esjd_raw,
        "r_conf_raw": r_conf_raw,
        "r_out_raw": r_out_raw,
        "r_confinement": r_confinement,
        "r_outward": r_outward,
    }
