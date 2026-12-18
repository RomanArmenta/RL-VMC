#!/usr/bin/env bash
# ==============================================================================
# run_uniform_40k_convergence.sh
# ==============================================================================
# ORQUESTADOR UNIFORME (>= 40k PASOS MCMC / CADENA) PARA CIERRE DE CONVERGENCIA
# RL-MALA, MALA, RWMH Y CONTROLES — PRB LETTERS (V3)
#
# Motivación (auditoría 17-dic-2026 de Baker_2, Ayler_2, 91226, RightWing, Bench):
#   1. Estandariza TODAS las producciones faltantes, cortas (<40k) o no
#      convergidas al mismo presupuesto exacto:
#          3 cadenas x 40,000 sweeps MCMC (120k sweeps x 128 walkers)
#          burn-in eval = 2,500, init eval = spin_ordered_offset (adversarial).
#      (Las corridas ya convergidas >= 3x40k de 91226 [3x50k], Bench [3x40k],
#       Baker_2 [3x40k/60k/80k] y Ayler_2 [3x40k] NO se repiten; en análisis se
#       truncan limpiamente a los primeros 40k pasos para comparación exacta.)
#   2. Hiperparámetros prudentes e informados por la física (d_adj exacto CASSCF)
#      y por la telemetría de Baker_2 (commit aa4bb93):
#      - tau_RL = 0.10 fijo (sigma_0 = sqrt(2*tau) = 0.4472 a_0) y
#        scale_clip_min = -0.35 (mantiene a_sigma=0 estrictamente in-distribution
#        para TD3, evitando gradientes muertos / extrapolación OOD del crítico).
#      - En all_electrons: techo sigma_max = 0.45 * d_adj (N=2, 4, 6 g<=2).
#        Corrige N4_g2 regSoft (antes topado en 2.00 a_0 -> 2.71 a_0) y N2_g5
#        (antes 2.71 -> 3.84 a_0).
#      - En single_electron (N=6 g>=5, N=8 g>=1, N=10): como la aceptación es
#        45-55%, se libera sigma_max ~ 0.60-0.75 * d_adj (antes topado en 2.71):
#          * N6_g5 (d=6.73): sc_max=2.20 -> sigma_max=4.04 a_0
#          * N6_g8 (d=7.76): sc_max=2.35 -> sigma_max=4.69 a_0
#          * N8_g3 (d=5.01): sc_max=2.00 -> sigma_max=3.30 a_0
#          * N8_g5 (d=5.91): sc_max=2.15 -> sigma_max=3.84 a_0
#          * N10_g1 (d=3.44): sc_max=1.85 -> 2.85 a_0
#          * N10_g2 (d=4.10): sc_max=1.95 -> 3.14 a_0
#          * N10_g3 (d=4.59): sc_max=2.05 -> 3.47 a_0
#      - Fix de telemetría N=10 (Baker_2): en single_electron N=10, out_w=0.10
#        consumía ~25% de la recompensa CDLB (-0.034 vs R=0.143) y w_esjd=0
#        dejaba plana la meseta log(sigma) arriba de 1.3 a_0; además el pico de
#        N10_g1 (ESJD=9.72, sig=1.92) ocurrió en el paso 1100 (< ckpt_min=1500).
#        Aquí se usa out_w=0.03, conf_w=0.04, amp=0.30, w_esjd=0.15-0.20,
#        train_steps=4500-5000 y ckpt_min_step=800 (y ckpt_min=800 en todo 1-e).
#      - Reutilización automática (--load_bundle_h5 --train_mode eval_only) de
#        actores V2 YA SANOS Y CONVERGIDOS (N2 g=2,3 y N8 g=1,2) si existen en
#        results_prb_final_closure_91226/runs/ (evita riesgo 1/5 de mala semilla
#        TD3); si no existen en ese host, entrena desde cero con la misma semilla.
#   3. Completa y estandariza a 3x40k los MALA/RWMH faltantes, cortos (<40k) o
#      sub-sintonizados (ala derecha sigma=1.50, 2.00, 2.50 en N=4,6,8, más
#      N=2 completo y N=10 g=1,2).
#
# Fases (--phase p1 | p2 | core | frontier | all; default: core = p1 + p2):
#   --cluster baker (Cola RL-MALA):
#     p1       (14 jobs, ~30h 1 GPU / ~15h 2 GPUs): N6_g5, N6_g8, N8_g3, N8_g2,
#              N8_g1, N2 g=0.1..5.0, N4_g2, N6_g2, N8_g0.1.
#     p2       ( 2 jobs, ~18h 1 GPU /  ~9h 2 GPUs): N10_g1, N10_g2 (1 slot/GPU).
#     frontier ( 7 jobs, opcional): N2_g8, N6_g5 all_e backup, N8_g5, N10_g3,
#              y semillas de respaldo s2 para N6_g5, N8_g3, N10_g1.
#
#   --cluster ayler (Cola MALA + RWMH + controles):
#     p1       (36 jobs, ~46h 1 GPU / ~23h 2 GPUs): N2 g=0.1..5.0 MALA/RWMH (18),
#              N4 & N6 g=2,3,5,8 ala derecha MALA (12), N8 g=0.1,2,3 MALA/RWMH (6).
#     p2       (11 jobs, ~65h 1 GPU / ~32h 2 GPUs): N4 & N6 segundo sigma MALA (4),
#              N8 g=2,3 MALA 2.00 (2), N10 g=1,2 MALA 1-e + all_e + RWMH (5).
#     frontier (17 jobs, opcional): N2_g8, N8_g5, N10_g3, Q5 (HMC/1-e MALA 3x40k),
#              Q1 (DecoupledMALA N6_g5/g8 3x40k) y RWMH 2.71 en N4/N6 g>=3.
#
# Uso:
#   chmod +x run_uniform_40k_convergence.sh
#   ./run_uniform_40k_convergence.sh --cluster baker --dry-run
#   ./run_uniform_40k_convergence.sh --cluster ayler --dry-run
#   nohup ./run_uniform_40k_convergence.sh --cluster baker --phase core --gpus "0" \
#       --jobs-per-gpu 2 > launch_u40k_baker.out 2>&1 &
#   nohup ./run_uniform_40k_convergence.sh --cluster ayler --phase core --gpus "0" \
#       --jobs-per-gpu 2 > launch_u40k_ayler.out 2>&1 &
# ==============================================================================

set -u
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

detect_python_bin() {
    if [[ -n "${PYTHON_BIN:-}" ]] && "$PYTHON_BIN" -c "import jax, flax, h5py, pandas" >/dev/null 2>&1; then
        echo "$PYTHON_BIN"
        return 0
    fi
    local candidates=(
        "python3"
        "python"
        "/usr/local/bin/python3.12"
        "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12"
        "$HOME/miniconda3/bin/python3"
        "$HOME/anaconda3/bin/python3"
        "$HOME/.conda/envs/rl_vmc/bin/python3"
        "/opt/conda/bin/python3"
    )
    for c in "${candidates[@]}"; do
        if command -v "$c" >/dev/null 2>&1; then
            if "$c" -c "import jax, flax, h5py, pandas" >/dev/null 2>&1; then
                echo "$c"
                return 0
            fi
        fi
    done
    echo "python3"
}

PYTHON_BIN="$(detect_python_bin)"

export PYTHONUNBUFFERED=1
export JAX_ENABLE_X64=True
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export TF_FORCE_GPU_ALLOW_GROWTH=true
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_cache_prb_u40k_${USER:-rlvmc}"
mkdir -p "$MPLCONFIGDIR"

# ==============================================================================
# 1. ARGUMENTOS CLI Y PARÁMETROS GLOBALES UNIFORMES
# ==============================================================================
BASE_OUT_DIR="${BASE_OUT_DIR:-results_prb_uniform_3x40k}"
CLUSTER_MODE="${CLUSTER_MODE:-all}"   # baker | ayler | all
PHASE_MODE="${PHASE_MODE:-core}"      # p1 | p2 | core | frontier | all
GPUS_ARG=""
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
N10_JOBS_PER_GPU="${N10_JOBS_PER_GPU:-1}"
N_CHAINS="${N_CHAINS:-3}"
MEASURE_STEPS="${MEASURE_STEPS:-40000}"
REUSE_ACTORS=1
DRY_RUN=0
QUICK_TEST=0
FORCE_RERUN=0

OMEGA="0.1"
SOFTENING="0.1"
N_WALKERS="${N_WALKERS:-128}"
RL_BURN_IN="${RL_BURN_IN:-1000}"
EVAL_BURN_IN="${EVAL_BURN_IN:-2500}"
TAU_RL_BASE="0.10"
SCALE_CLIP_MIN="-0.35"
PENALTY_FACTOR="0.25"
LR_ACTOR="1e-4"
LR_CRITIC="3e-4"

usage() {
    cat <<'EOF'
Uso: ./run_uniform_40k_convergence.sh [opciones]

Opciones:
  --cluster baker|ayler|all          Cola: baker=RL-MALA, ayler=MALA/RWMH, all=ambas.
  --phase p1|p2|core|frontier|all    Fase: p1 (N<=8), p2 (N=10+extras), core=p1+p2 (default),
                                     frontier (extremos opcionales + s2), all=todo.
  --gpus "0" | "0 1"                 GPUs a usar (auto-detecta nvidia-smi si se omite).
  --jobs-per-gpu K                   Jobs simultáneos por GPU para N<=8 (default: 2).
  --n10-jobs-per-gpu K               Jobs simultáneos por GPU para N=10 (default: 1).
  --n-chains C                       Cadenas independientes de evaluación (default: 3).
  --measure-steps T                  Pasos MCMC por cadena (default: 40000; mínimo: 40000).
  --out-dir DIR                      Carpeta de salida (default: results_prb_uniform_3x40k).
  --no-reuse-actors                  Fuerza re-entrenar incluso N2 g=2,3 y N8 g=1,2.
  --quick-test                       Prueba de humo (120 pasos RL, 1x200 eval, B=32).
  --dry-run                          Imprime todos los jobs y estado sin ejecutar.
  --force-rerun                      Re-ejecuta aunque run_bundle.h5 íntegro >=CxT exista.
  -h, --help                         Muestra esta ayuda.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cluster) CLUSTER_MODE="$2"; shift 2 ;;
        --phase) PHASE_MODE="$2"; shift 2 ;;
        --gpus) GPUS_ARG="$2"; shift 2 ;;
        --jobs-per-gpu) JOBS_PER_GPU="$2"; shift 2 ;;
        --n10-jobs-per-gpu) N10_JOBS_PER_GPU="$2"; shift 2 ;;
        --n-chains) N_CHAINS="$2"; shift 2 ;;
        --measure-steps) MEASURE_STEPS="$2"; shift 2 ;;
        --out-dir) BASE_OUT_DIR="$2"; shift 2 ;;
        --no-reuse-actors) REUSE_ACTORS=0; shift ;;
        --quick-test) QUICK_TEST=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --force-rerun) FORCE_RERUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[ERROR] Opción desconocida: $1"; usage; exit 1 ;;
    esac
done

case "$CLUSTER_MODE" in
    baker|ayler|all) ;;
    *) echo "[ERROR] --cluster inválido: ${CLUSTER_MODE} (use baker|ayler|all)"; exit 1 ;;
esac

case "$PHASE_MODE" in
    p1|p2|core|frontier|all) ;;
    *) echo "[ERROR] --phase inválido: ${PHASE_MODE} (use p1|p2|core|frontier|all)"; exit 1 ;;
esac

if [[ "$QUICK_TEST" -eq 0 && "$MEASURE_STEPS" -lt 40000 ]]; then
    echo "[ERROR] --measure-steps=${MEASURE_STEPS} es menor que el mínimo uniforme requerido (40000)."
    echo "        Use >= 40000 (default: 40000) o --quick-test para prueba de humo."
    exit 1
fi

if [[ "$QUICK_TEST" -eq 1 ]]; then
    N_WALKERS=32
    RL_BURN_IN=40
    EVAL_BURN_IN=80
    N_CHAINS=1
    MEASURE_STEPS=200
fi

STEP_TAG="$((MEASURE_STEPS / 1000))k"
[[ "$QUICK_TEST" -eq 1 ]] && STEP_TAG="200"
BUDGET_TAG="${N_CHAINS}x${STEP_TAG}"

phase_enabled() {
    local target="$1"
    case "$PHASE_MODE" in
        all) return 0 ;;
        core) [[ "$target" == "p1" || "$target" == "p2" ]] && return 0 || return 1 ;;
        *) [[ "$PHASE_MODE" == "$target" ]] && return 0 || return 1 ;;
    esac
}

mkdir -p "$BASE_OUT_DIR/runs" "$BASE_OUT_DIR/csv/production_metrics" "$BASE_OUT_DIR/logs/jobs" "$BASE_OUT_DIR/casscf_refs"
MASTER_CSV="$BASE_OUT_DIR/csv/master_runs_live.csv"
ORCH_LOG="$BASE_OUT_DIR/logs/orchestrator_u40k_${CLUSTER_MODE}_${PHASE_MODE}_$(date +%Y%m%d_%H%M%S).log"
FAILED_LOG="$BASE_OUT_DIR/logs/failed_jobs_u40k_${CLUSTER_MODE}_${PHASE_MODE}.log"
: > "$FAILED_LOG"

log_msg() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
    echo "$msg" | tee -a "$ORCH_LOG"
}

# ==============================================================================
# 2. RESOLUCIÓN DE REFERENCIAS CASSCF (.npz) + AUTO-GENERACIÓN N=2 EN CPU
# ==============================================================================
resolve_casscf_npz() {
    local N="$1"
    local G="$2"
    local st="N${N}_w${OMEGA}_g${G}"
    local g_short="${G%.0}"

    # 1. Priorizar bases b256 oficiales en CASSCF_csv/ (para N>=4)
    local match=""
    match="$(ls CASSCF_csv/*n${N}_g${G}_*b256*.npz 2>/dev/null | head -n 1 || true)"
    if [[ -n "$match" && -f "$match" ]]; then
        echo "$match"
        return 0
    fi
    match="$(ls CASSCF_csv/*n${N}_g${g_short}_*b256*.npz 2>/dev/null | head -n 1 || true)"
    if [[ -n "$match" && -f "$match" ]]; then
        echo "$match"
        return 0
    fi

    # 2. Buscar en carpetas de referencias CASSCF de campañas previas y actual
    local candidates=(
        "${BASE_OUT_DIR}/casscf_refs/${st}/casscf_state.npz"
        "results_prb_final_closure_91226/casscf_refs/${st}/casscf_state.npz"
        "results_prb_final_closure_91226_Baker_2/casscf_refs/${st}/casscf_state.npz"
        "results_prb_final_closure_91226_Ayler_2/casscf_refs/${st}/casscf_state.npz"
        "results_prb1_definitive_production_new_91226/casscf_refs/${st}/casscf_state.npz"
        "results_prb1_definitive_production/casscf_refs/${st}/casscf_state.npz"
        "results_prb_final_benchmark/generated_casscf/${st}/casscf_state.npz"
    )
    for c in "${candidates[@]}"; do
        if [[ -f "$c" ]]; then
            echo "$c"
            return 0
        fi
    done
    echo ""
    return 1
}

ensure_n2_casscf_if_needed() {
    local G="$1"
    local existing
    existing="$(resolve_casscf_npz 2 "$G" || true)"
    if [[ -n "$existing" && -f "$existing" ]]; then
        return 0
    fi
    local out_c="${BASE_OUT_DIR}/casscf_refs/N2_w${OMEGA}_g${G}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        log_msg "[DRY-RUN] Auto-generaría CASSCF CPU para N=2, g=${G} -> ${out_c}/casscf_state.npz"
        return 0
    fi
    log_msg "[CASSCF-CPU] Generando referencia rápida N=2, g=${G}..."
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        "$PYTHON_BIN" -u cli/run_casscf_1d.py \
        --n_elec 2 --omega "${OMEGA}" --g "${G}" --softening "${SOFTENING}" \
        --outdir "${out_c}" >> "${BASE_OUT_DIR}/logs/jobs/casscf_N2_g${G}.log" 2>&1 || true
}

resolve_pretrained_actor() {
    local rel_path="$1"
    [[ -z "$rel_path" || "$REUSE_ACTORS" -eq 0 ]] && { echo ""; return 1; }
    local roots=(
        "results_prb_final_closure_91226/runs"
        "results_prb_final_closure_91226_Baker_2/runs"
        "results_prb_final_closure_91226_Ayler_2/runs"
    )
    local r
    for r in "${roots[@]}"; do
        local cand="${r}/${rel_path}"
        if [[ -f "$cand" ]]; then
            if "$PYTHON_BIN" -c "
import h5py, sys
try:
    with h5py.File('$cand', 'r') as f:
        assert 'checkpoints' in f and 'actor_final' in f['checkpoints']
    sys.exit(0)
except Exception:
    sys.exit(1)
" >/dev/null 2>&1; then
                echo "$cand"
                return 0
            fi
        fi
    done
    echo ""
    return 1
}

init_offsets_for_system() {
    local N="$1"
    local G="$2"
    "$PYTHON_BIN" -c "
N, g = int('$N'), float('$G')
d = 2.6 + 1.15 * (g ** 0.45) * (4.0 / max(N, 2)) ** 0.20
base = -0.5 * (N - 1) * d
print(f'{base:.4f} {d:.4f}')
"
}

h5_is_valid() {
    local hp="$1"
    local min_c="${2:-$N_CHAINS}"
    local min_t="${3:-$MEASURE_STEPS}"
    [[ -f "$hp" ]] || return 1
    "$PYTHON_BIN" -c "
import h5py, sys
try:
    with h5py.File('$hp', 'r') as f:
        shp = f['production']['walkers'].shape
        assert shp[0] >= int('$min_c') and shp[1] >= int('$min_t')
    sys.exit(0)
except Exception:
    sys.exit(1)
" >/dev/null 2>&1
}

# ==============================================================================
# 3. CONSTRUCTORES DE TRABAJOS (TODOS ESTRICTAMENTE ${N_CHAINS}x${MEASURE_STEPS})
# ==============================================================================
JOB_NAMES=()
JOB_NS=()
JOB_H5S=()
JOB_CMDS=()
JOB_DESCS=()
JOB_ESTH=()

add_job() {
    JOB_NAMES+=("$1")
    JOB_NS+=("$2")
    JOB_H5S+=("$3")
    JOB_CMDS+=("$4")
    JOB_DESCS+=("$5")
    JOB_ESTH+=("$6")
}

build_rl_job() {
    local N="$1"
    local G="$2"
    local base_label="$3"
    local sig_clip_max="$4"
    local update_mode="$5"
    local actor_amp="$6"
    local out_w="$7"
    local conf_w="$8"
    local w_esjd="$9"
    local train_steps="${10}"
    local ckpt_min_step="${11}"
    local seed="${12}"
    local est_h="${13}"
    local reuse_rel="${14:-}"

    local n_up=$(( N / 2 ))
    local st="N${N}_w${OMEGA}_g${G}"
    local label="${base_label}_${BUDGET_TAG}"
    local run_name="${st}__${label}"
    local h5_out="${BASE_OUT_DIR}/runs/${st}/${label}/run_bundle.h5"

    if [[ "$N" -eq 2 ]]; then
        ensure_n2_casscf_if_needed "$G"
    fi
    local npz_path
    npz_path="$(resolve_casscf_npz "$N" "$G" || true)"
    if [[ -z "$npz_path" ]]; then
        if [[ "$N" -eq 2 && "$DRY_RUN" -eq 1 ]]; then
            npz_path="${BASE_OUT_DIR}/casscf_refs/${st}/casscf_state.npz"
        else
            log_msg "[WARN] No se encontró CASSCF npz para ${st}; omitiendo ${run_name}."
            return 0
        fi
    fi

    local offsets
    offsets="$(init_offsets_for_system "$N" "$G")"
    local off_base="${offsets%% *}"
    local off_step="${offsets##* }"

    local eff_train="$train_steps"
    local eff_ckpt="$ckpt_min_step"
    if [[ "$QUICK_TEST" -eq 1 ]]; then
        eff_train=120
        eff_ckpt=60
    fi

    local eloc_chunk=16
    local jit_chunk=250
    [[ "$N" -le 6 ]] && eloc_chunk=64 && jit_chunk=500

    local pretrained_h5=""
    if [[ "$QUICK_TEST" -eq 0 && -n "$reuse_rel" ]]; then
        pretrained_h5="$(resolve_pretrained_actor "$reuse_rel" || true)"
    fi

    local train_block=""
    local mode_note=""
    if [[ -n "$pretrained_h5" ]]; then
        train_block="--train_mode eval_only --load_bundle_h5 ${pretrained_h5} --use_actor_in_eval"
        mode_note="REUSE-V2"
    else
        train_block="--train_mode rl_only --rl_algorithm td3 --reward_type cdlb --cdlb_exact_entropy \
--penalty_factor ${PENALTY_FACTOR} --w_esjd ${w_esjd} \
--confinement_weight ${conf_w} --outward_drift_penalty ${out_w} \
--use_reward_centering --reward_centering_lr 0.01 \
--rl_best_checkpoint --rl_best_ckpt_min_step ${eff_ckpt} --rl_best_ckpt_metric esjd --rl_best_ckpt_min_acc 0.03 \
--lr_actor ${LR_ACTOR} --lr_critic ${LR_CRITIC} \
--use_lr_scheduler --lr_scheduler_type cosine --lr_warmup_steps 250 --lr_min_ratio 0.05 \
--rl_replay_capacity 100000 --rl_batch_size 256 \
--policy_delay 2 --tau_polyak 0.005 --target_noise 0.15 --noise_clip 0.35 \
--exp_noise_init 0.20 --exp_noise_final 0.02 \
--n_ter ${RL_BURN_IN} --train_steps ${eff_train} \
--init_mode randomized_wigner --init_std 3.0"
        mode_note="TRAIN(${eff_train},ckpt>=${eff_ckpt},wesjd=${w_esjd})"
    fi

    local cmd="$PYTHON_BIN -u cli/run_1d.py \
--run_name ${run_name} --seed ${seed} \
${train_block} \
--proposal_type neural_deepset --proposal_mode residual_mala \
--update_mode ${update_mode} \
--parity_equivariant --unclip_sigma_action \
--tau ${TAU_RL_BASE} --actor_amplitude ${actor_amp} \
--sigma_action_scale ${sig_clip_max} \
--scale_clip_min ${SCALE_CLIP_MIN} --scale_clip_max ${sig_clip_max} \
--n_elec ${N} --n_up ${n_up} --n_dn ${n_up} --omega ${OMEGA} --g ${G} --softening ${SOFTENING} \
--ansatz_type casscf_npz --casscf_npz_path ${npz_path} --no-casscf_trainable \
--batch_size ${N_WALKERS} \
--eval_init_mode spin_ordered_offset --init_offset_base ${off_base} --init_offset_step ${off_step} \
--n_eval_chains ${N_CHAINS} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${MEASURE_STEPS} \
--jit_chunk_size ${jit_chunk} --eloc_chunk_size ${eloc_chunk} \
--save_walkers_max_batch 32 --save_production_energy_mode step_mean \
--save_production_walkers_dtype float32 --save_production_stats_dtype float32 \
--no-export_legacy_files \
--reference_casscf_npz ${npz_path} \
--output_h5 ${h5_out} \
--pipeline_stage prb_uniform_3x40k \
--master_csv ${MASTER_CSV} \
--csv_collect_dir ${BASE_OUT_DIR}/csv/production_metrics"

    add_job "$run_name" "$N" "$h5_out" "$cmd" \
        "RL(${update_mode},sc=${sig_clip_max},amp=${actor_amp},out=${out_w},conf=${conf_w},${mode_note},${BUDGET_TAG})" \
        "$est_h"
}

build_decoupled_mala_job() {
    local N="$1"
    local G="$2"
    local sig_clip="$3"
    local sig_tag="$4"
    local seed="$5"
    local est_h="$6"

    local n_up=$(( N / 2 ))
    local st="N${N}_w${OMEGA}_g${G}"
    local label="CTRL_DecoupledMALA_tau0.10_sig${sig_tag}_noNN_${BUDGET_TAG}"
    local run_name="${st}__${label}"
    local h5_out="${BASE_OUT_DIR}/runs/${st}/${label}/run_bundle.h5"
    local npz_path
    npz_path="$(resolve_casscf_npz "$N" "$G" || true)"
    [[ -z "$npz_path" ]] && { log_msg "[WARN] Falta CASSCF ${st}; omitiendo ${run_name}."; return 0; }

    local offsets
    offsets="$(init_offsets_for_system "$N" "$G")"
    local off_base="${offsets%% *}"
    local off_step="${offsets##* }"

    local cmd="$PYTHON_BIN -u cli/run_1d.py \
--run_name ${run_name} --seed ${seed} \
--train_mode eval_only \
--proposal_type neural_deepset --proposal_mode scale_only \
--update_mode all_electrons \
--unclip_sigma_action \
--tau 0.10 --actor_amplitude 0.0 \
--scale_clip_min ${sig_clip} --scale_clip_max ${sig_clip} \
--n_elec ${N} --n_up ${n_up} --n_dn ${n_up} --omega ${OMEGA} --g ${G} --softening ${SOFTENING} \
--ansatz_type casscf_npz --casscf_npz_path ${npz_path} --no-casscf_trainable \
--batch_size ${N_WALKERS} \
--eval_init_mode spin_ordered_offset --init_offset_base ${off_base} --init_offset_step ${off_step} \
--n_eval_chains ${N_CHAINS} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${MEASURE_STEPS} \
--jit_chunk_size 500 --eloc_chunk_size 64 \
--save_walkers_max_batch 32 --save_production_energy_mode step_mean \
--save_production_walkers_dtype float32 --save_production_stats_dtype float32 \
--no-export_legacy_files \
--reference_casscf_npz ${npz_path} \
--output_h5 ${h5_out} \
--pipeline_stage prb_uniform_3x40k \
--master_csv ${MASTER_CSV} \
--csv_collect_dir ${BASE_OUT_DIR}/csv/production_metrics"

    add_job "$run_name" "$N" "$h5_out" "$cmd" "DecoupledMALA(sig=${sig_tag},noNN,${BUDGET_TAG})" "$est_h"
}

build_classical_job() {
    local N="$1"
    local G="$2"
    local ptype="$3"        # mala | metropolis | hmc
    local sig_or_eps="$4"
    local update_mode="$5"  # all_electrons | single_electron
    local seed="$6"
    local est_h="$7"

    local n_up=$(( N / 2 ))
    local st="N${N}_w${OMEGA}_g${G}"
    local label=""
    local extra=""
    if [[ "$ptype" == "mala" ]]; then
        local tau_val
        tau_val="$("$PYTHON_BIN" -c "s=float('$sig_or_eps'); print(f'{0.5*s*s:.6f}')")"
        label="CTRL_MALA_${update_mode}_sig${sig_or_eps}_${BUDGET_TAG}"
        extra="--proposal_type mala --tau ${tau_val} --update_mode ${update_mode}"
    elif [[ "$ptype" == "metropolis" ]]; then
        label="CTRL_RWMH_${update_mode}_sig${sig_or_eps}_${BUDGET_TAG}"
        extra="--proposal_type metropolis --rw_sigma ${sig_or_eps} --update_mode ${update_mode}"
    else
        label="CTRL_HMC_eps${sig_or_eps}_L5_${BUDGET_TAG}"
        extra="--proposal_type hmc --hmc_step_size ${sig_or_eps} --hmc_leapfrog_steps 5 --update_mode all_electrons"
    fi

    local run_name="${st}__${label}"
    local h5_out="${BASE_OUT_DIR}/runs/${st}/${label}/run_bundle.h5"

    if [[ "$N" -eq 2 ]]; then
        ensure_n2_casscf_if_needed "$G"
    fi
    local npz_path
    npz_path="$(resolve_casscf_npz "$N" "$G" || true)"
    if [[ -z "$npz_path" ]]; then
        if [[ "$N" -eq 2 && "$DRY_RUN" -eq 1 ]]; then
            npz_path="${BASE_OUT_DIR}/casscf_refs/${st}/casscf_state.npz"
        else
            log_msg "[WARN] Falta CASSCF ${st}; omitiendo ${run_name}."; return 0
        fi
    fi

    local offsets
    offsets="$(init_offsets_for_system "$N" "$G")"
    local off_base="${offsets%% *}"
    local off_step="${offsets##* }"

    local eloc_chunk=16; local jit_chunk=250
    [[ "$N" -le 6 ]] && eloc_chunk=64 && jit_chunk=500

    local cmd="$PYTHON_BIN -u cli/run_1d.py \
--run_name ${run_name} --seed ${seed} \
--train_mode eval_only ${extra} \
--n_elec ${N} --n_up ${n_up} --n_dn ${n_up} --omega ${OMEGA} --g ${G} --softening ${SOFTENING} \
--ansatz_type casscf_npz --casscf_npz_path ${npz_path} --no-casscf_trainable \
--batch_size ${N_WALKERS} \
--eval_init_mode spin_ordered_offset --init_offset_base ${off_base} --init_offset_step ${off_step} \
--n_eval_chains ${N_CHAINS} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${MEASURE_STEPS} \
--jit_chunk_size ${jit_chunk} --eloc_chunk_size ${eloc_chunk} \
--save_walkers_max_batch 32 --save_production_energy_mode step_mean \
--save_production_walkers_dtype float32 --save_production_stats_dtype float32 \
--no-export_legacy_files \
--reference_casscf_npz ${npz_path} \
--output_h5 ${h5_out} \
--pipeline_stage prb_uniform_3x40k \
--master_csv ${MASTER_CSV} \
--csv_collect_dir ${BASE_OUT_DIR}/csv/production_metrics"

    add_job "$run_name" "$N" "$h5_out" "$cmd" "${label}" "$est_h"
}

# ==============================================================================
# 4. COLA BAKER (RL-MALA) Y COLA AYLER (MALA / RWMH / CONTROLES)
# ==============================================================================
# Firma build_rl_job:
#   N G base_label sc_max update_mode amp out_w conf_w w_esjd train_steps ckpt_min seed est_h [reuse_rel]

if [[ "$CLUSTER_MODE" == "baker" || "$CLUSTER_MODE" == "all" ]]; then
    if phase_enabled "p1"; then
        # [P1-RL-A] Rápidos N=2 (g=0.1..5.0) + N=4,6 g=2.0 regSoft uniformes (~4.3h ef.)
        build_rl_job 2 0.1 "RL_regSoft_all_v3_sig2.21" 1.60 all_electrons   0.60 0.10 0.10 0.00 3000 1200 5001 0.45
        build_rl_job 2 0.5 "RL_regSoft_all_v3_sig2.71" 1.80 all_electrons   0.70 0.12 0.10 0.00 3000 1200 5002 0.45
        build_rl_job 2 1.0 "RL_regSoft_all_v3_sig2.85" 1.85 all_electrons   0.75 0.12 0.10 0.00 3000 1200 5003 0.45
        build_rl_job 2 2.0 "RL_regSoft_all_v3_sig2.71" 1.80 all_electrons   0.80 0.15 0.10 0.00 3000 1200 3021 0.36 "N2_w0.1_g2.0/RL_regSoft_sig2.71_v2_3x25k/run_bundle.h5"
        build_rl_job 2 3.0 "RL_regSoft_all_v3_sig2.71" 1.80 all_electrons   0.80 0.15 0.10 0.00 3000 1200 3022 0.36 "N2_w0.1_g3.0/RL_regSoft_sig2.71_v2_3x25k/run_bundle.h5"
        build_rl_job 2 5.0 "RL_regSoft_all_v3_sig3.84" 2.15 all_electrons   0.80 0.15 0.10 0.00 3500 1200 5006 0.45
        build_rl_job 4 2.0 "RL_regSoft_all_v3_sig2.71" 1.80 all_electrons   0.80 0.15 0.10 0.00 3500 1200 5011 2.90
        build_rl_job 6 2.0 "RL_regSoft_all_v3_sig2.57" 1.75 all_electrons   0.80 0.15 0.10 0.00 3500 1200 5012 2.90

        # [P1-RL-B] No convergidos N=6 (g=5.0, 8.0) en single_electron con sigma_max ~ 0.60*d_adj (~5.0h ef.)
        build_rl_job 6 5.0 "RL_regSoft_1e_v3_sig4.04"  2.20 single_electron 0.45 0.05 0.06 0.10 4000  800 5021 5.00
        build_rl_job 6 8.0 "RL_regSoft_1e_v3_sig4.69"  2.35 single_electron 0.45 0.04 0.05 0.15 4500  800 5022 5.00

        # [P1-RL-C] Familia N=8 (g=0.1 faltante; g=3.0 no convergido; g=2.0, 1.0 cortos 2x8k -> 3x40k) (~21h ef.)
        build_rl_job 8 0.1 "RL_regSoft_all_v3_sig1.91" 1.45 all_electrons   0.40 0.05 0.06 0.00 3500 1000 5030 3.00
        build_rl_job 8 3.0 "RL_regSoft_1e_v3_sig3.30"  2.00 single_electron 0.45 0.05 0.06 0.10 4000  800 5033 12.00
        build_rl_job 8 2.0 "RL_regSoft_1e_v3_sig2.71"  1.80 single_electron 0.45 0.10 0.10 0.00 3500 1500 3012 13.40 "N8_w0.1_g2.0/RL_regSoft_singleElec_v2_2x8k/run_bundle.h5"
        build_rl_job 8 1.0 "RL_regSoft_1e_v3_sig2.71"  1.80 single_electron 0.45 0.10 0.10 0.00 3500 1500 3011 13.50 "N8_w0.1_g1.0/RL_regSoft_singleElec_v2_2x8k/run_bundle.h5"
    fi

    if phase_enabled "p2"; then
        # [P2-RL-10D] No convergidos N=10 (g=1.0, 2.0) — fix out_w/conf_w/w_esjd/ckpt_min (1 slot/GPU, ~18h)
        build_rl_job 10 1.0 "RL_regSoft_1e_v3_sig2.85" 1.85 single_electron 0.30 0.03 0.04 0.15 4500  800 5041 9.00
        build_rl_job 10 2.0 "RL_regSoft_1e_v3_sig3.14" 1.95 single_electron 0.30 0.03 0.04 0.20 5000  800 5042 9.00
    fi

    if phase_enabled "frontier"; then
        # [FRONTIER-RL] Extremos opcionales + semillas de respaldo s2 (contra 1/5 varianza TD3)
        build_rl_job 2  8.0 "RL_regSoft_all_v3_sig4.46"   2.30 all_electrons   0.80 0.15 0.10 0.00 4000 1200 5101 0.45
        build_rl_job 6  5.0 "RL_regSoft_all_v3_sig2.99"   1.90 all_electrons   0.70 0.10 0.10 0.00 4000 1200 5102 2.90
        build_rl_job 6  5.0 "RL_regSoft_1e_v3_sig4.04_s2" 2.20 single_electron 0.45 0.05 0.06 0.10 4000  800 5121 5.00
        build_rl_job 8  5.0 "RL_regSoft_1e_v3_sig3.84"    2.15 single_electron 0.45 0.04 0.05 0.15 4500  800 5135 13.00
        build_rl_job 8  3.0 "RL_regSoft_1e_v3_sig3.30_s2" 2.00 single_electron 0.45 0.05 0.06 0.10 4000  800 5133 12.00
        build_rl_job 10 3.0 "RL_regSoft_1e_v3_sig3.47"    2.05 single_electron 0.30 0.03 0.04 0.20 5000  800 5143 9.00
        build_rl_job 10 1.0 "RL_regSoft_1e_v3_sig2.85_s2" 1.85 single_electron 0.30 0.03 0.04 0.15 4500  800 5141 9.00
    fi
fi

if [[ "$CLUSTER_MODE" == "ayler" || "$CLUSTER_MODE" == "all" ]]; then
    if phase_enabled "p1"; then
        # [P1-CL-A] N=2 completo (g=0.1..5.0): MALA 1.00, 1.50 (+2.00 en g>=2) + RWMH 2.71 (18 jobs, ~2.7h ef.)
        for g2 in 0.1 0.5 1.0; do
            build_classical_job 2 "$g2" mala       1.00 all_electrons 6001 0.30
            build_classical_job 2 "$g2" mala       1.50 all_electrons 6002 0.30
        done
        for g2 in 2.0 3.0 5.0; do
            build_classical_job 2 "$g2" mala       1.00 all_electrons 6003 0.30
            build_classical_job 2 "$g2" mala       1.50 all_electrons 6004 0.30
            build_classical_job 2 "$g2" mala       2.00 all_electrons 6005 0.30
            build_classical_job 2 "$g2" metropolis 2.71 all_electrons 6006 0.30
        done

        # [P1-CL-B] N=4 y N=6 g=2,3,5,8 — mejores MALA de ala derecha a 3x40k (antes solo 2x25k o sig<=1.0)
        #           Primero el mejor sigma (#1) de cada punto (8 jobs, ~12.2h ef.)
        build_classical_job 4 2.0 mala 2.00 all_electrons 6011 3.00
        build_classical_job 4 3.0 mala 2.50 all_electrons 6012 3.00
        build_classical_job 4 5.0 mala 2.50 all_electrons 6013 3.00
        build_classical_job 4 8.0 mala 2.50 all_electrons 6014 3.00
        build_classical_job 6 2.0 mala 2.00 all_electrons 6021 3.15
        build_classical_job 6 3.0 mala 2.50 all_electrons 6022 3.15
        build_classical_job 6 5.0 mala 2.50 all_electrons 6023 3.15
        build_classical_job 6 8.0 mala 2.50 all_electrons 6024 3.15
        #           Segundo sigma de validación en g=3,5 (4 jobs, ~6.1h ef.)
        build_classical_job 4 3.0 mala 2.00 all_electrons 6015 3.00
        build_classical_job 4 5.0 mala 2.00 all_electrons 6016 3.00
        build_classical_job 6 3.0 mala 2.00 all_electrons 6025 3.15
        build_classical_job 6 5.0 mala 2.00 all_electrons 6026 3.15

        # [P1-CL-C] N=8 g=0.1 (faltante) y g=2.0, 3.0 (cortos 2x20k -> 3x40k) (6 jobs, ~24.5h ef.)
        build_classical_job 8 0.1 mala       1.50 all_electrons 6030 2.50
        build_classical_job 8 0.1 metropolis 2.71 all_electrons 6031 2.50
        build_classical_job 8 2.0 mala       1.50 all_electrons 6032 11.20
        build_classical_job 8 2.0 metropolis 2.71 all_electrons 6033 11.00
        build_classical_job 8 3.0 mala       1.50 all_electrons 6034 11.00
        build_classical_job 8 3.0 metropolis 2.71 all_electrons 6035 11.00
    fi

    if phase_enabled "p2"; then
        # [P2-CL-A] Segundo sigma MALA en N=4,6 g=2,8 + N=8 g=2,3 MALA 2.00 (6 jobs, ~17h ef.)
        build_classical_job 4 2.0 mala 1.50 all_electrons 6041 3.00
        build_classical_job 4 8.0 mala 2.00 all_electrons 6042 3.00
        build_classical_job 6 2.0 mala 1.50 all_electrons 6043 3.15
        build_classical_job 6 8.0 mala 2.00 all_electrons 6044 3.15
        build_classical_job 8 2.0 mala 2.00 all_electrons 6045 11.20
        build_classical_job 8 3.0 mala 2.00 all_electrons 6046 11.00

        # [P2-CL-B] N=10 g=1.0, 2.0 MALA (1-e + all_e) y RWMH a 3x40k (1 slot/GPU, ~40h)
        build_classical_job 10 1.0 mala       1.22 single_electron 6051 12.40
        build_classical_job 10 2.0 mala       1.22 single_electron 6052 12.40
        build_classical_job 10 1.0 mala       1.00 all_electrons   6053  7.50
        build_classical_job 10 2.0 mala       1.00 all_electrons   6054  7.50
        build_classical_job 10 1.0 metropolis 1.50 all_electrons   6055  7.50
    fi

    if phase_enabled "frontier"; then
        # [FRONTIER-CL] Extremos + paridad Q5/Q1/RWMH 2.71 a 3x40k
        build_classical_job 2 8.0 mala       1.50 all_electrons 6101 0.30
        build_classical_job 2 8.0 mala       2.50 all_electrons 6102 0.30
        build_classical_job 2 8.0 metropolis 3.50 all_electrons 6103 0.30
        build_classical_job 4 3.0 metropolis 2.71 all_electrons 6111 3.00
        build_classical_job 4 5.0 metropolis 2.71 all_electrons 6112 3.00
        build_classical_job 4 8.0 metropolis 3.47 all_electrons 6113 3.00
        build_classical_job 6 3.0 metropolis 2.71 all_electrons 6114 3.15
        build_classical_job 6 5.0 metropolis 2.71 all_electrons 6115 3.15
        build_classical_job 6 8.0 metropolis 3.47 all_electrons 6116 3.15
        build_decoupled_mala_job 6 5.0 2.05 "3.47" 6121 3.20
        build_decoupled_mala_job 6 8.0 2.05 "3.47" 6122 3.20
        build_classical_job 6 3.0 mala       1.22 single_electron 6131 6.00
        build_classical_job 6 3.0 hmc        0.25 all_electrons   6132 4.90
        build_classical_job 8 5.0 mala       1.50 all_electrons   6141 11.20
        build_classical_job 8 5.0 metropolis 2.71 all_electrons   6142 11.00
        build_classical_job 10 1.0 hmc       0.20 all_electrons   6151  9.90
        build_classical_job 10 3.0 mala      1.22 single_electron 6152 12.40
    fi
fi

# ==============================================================================
# 5. DETECCIÓN DE GPUs Y EJECUCIÓN PARALELA CON GESTIÓN DE SLOTS
# ==============================================================================
GPUS=()
if [[ -n "$GPUS_ARG" ]]; then
    read -r -a GPUS <<< "$GPUS_ARG"
elif command -v nvidia-smi >/dev/null 2>&1; then
    while IFS= read -r gid; do
        [[ -n "$gid" ]] && GPUS+=("$gid")
    done < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)
fi
if [[ ${#GPUS[@]} -eq 0 ]]; then
    GPUS=("cpu")
fi

TOTAL_JOBS=${#JOB_NAMES[@]}
NGPUS=${#GPUS[@]}

EST_SUMMARY="$("$PYTHON_BIN" -c "
ns = [int(x) for x in '''${JOB_NS[*]}'''.split()] if '''${JOB_NS[*]}'''.strip() else []
hs = [float(x) for x in '''${JOB_ESTH[*]}'''.split()] if '''${JOB_ESTH[*]}'''.strip() else []
ng = max(1, int('$NGPUS'))
jpg = max(1, int('$JOBS_PER_GPU'))
n10pg = max(1, int('$N10_JOBS_PER_GPU'))
scale = (int('$N_CHAINS') / 3.0) * (int('$MEASURE_STEPS') / 40000.0)
t_le8 = sum(h for n, h in zip(ns, hs) if n < 10) * scale
t_10 = sum(h for n, h in zip(ns, hs) if n >= 10) * scale
eff_1gpu = t_le8 / jpg + t_10 / n10pg
eff_ngpu = eff_1gpu / ng
print(f'{t_le8+t_10:.1f}h GPU-job | ~{eff_1gpu:.1f}h pared (1 GPU) | ~{eff_ngpu:.1f}h pared ({ng} GPUs)')
")"

log_msg "=========================================================================="
log_msg "ORQUESTADOR UNIFORME >=40k (cluster=${CLUSTER_MODE}, phase=${PHASE_MODE})"
log_msg "Presupuesto : ${BUDGET_TAG} (N_CHAINS=${N_CHAINS}, MEASURE_STEPS=${MEASURE_STEPS}, B=${N_WALKERS})"
log_msg "Salida      : ${BASE_OUT_DIR}"
log_msg "Python      : ${PYTHON_BIN}"
log_msg "GPUs        : ${GPUS[*]} (slots/GPU N<=8: ${JOBS_PER_GPU}, N=10: ${N10_JOBS_PER_GPU})"
log_msg "Total jobs  : ${TOTAL_JOBS} | Est.: ${EST_SUMMARY}"
log_msg "=========================================================================="

if [[ "$DRY_RUN" -eq 1 ]]; then
    for ((i=0; i<TOTAL_JOBS; i++)); do
        st_done="PENDING"
        if [[ "$FORCE_RERUN" -eq 0 ]] && h5_is_valid "${JOB_H5S[$i]}"; then
            st_done="SKIP(done)"
        fi
        printf "[%02d/%02d] %-10s | N=%-2s | %5.1fh | %-48s | %s\n" \
            "$((i+1))" "$TOTAL_JOBS" "$st_done" "${JOB_NS[$i]}" "${JOB_ESTH[$i]}" "${JOB_NAMES[$i]}" "${JOB_DESCS[$i]}"
    done
    exit 0
fi

declare -a ACTIVE_PIDS=()
declare -a ACTIVE_GPUS=()
declare -a ACTIVE_NS=()
declare -a ACTIVE_NAMES=()

reap_finished() {
    local new_pids=() new_gpus=() new_ns=() new_names=()
    local idx
    for ((idx=0; idx<${#ACTIVE_PIDS[@]}; idx++)); do
        local pid="${ACTIVE_PIDS[$idx]}"
        if kill -0 "$pid" 2>/dev/null; then
            new_pids+=("$pid")
            new_gpus+=("${ACTIVE_GPUS[$idx]}")
            new_ns+=("${ACTIVE_NS[$idx]}")
            new_names+=("${ACTIVE_NAMES[$idx]}")
        else
            local rc=0
            wait "$pid" || rc=$?
            if [[ "$rc" -eq 0 ]]; then
                log_msg "[DONE ] [GPU ${ACTIVE_GPUS[$idx]}] ${ACTIVE_NAMES[$idx]} (exit=0)"
            else
                log_msg "[FAIL ] [GPU ${ACTIVE_GPUS[$idx]}] ${ACTIVE_NAMES[$idx]} (exit=${rc})"
                echo "${ACTIVE_NAMES[$idx]} (exit=${rc})" >> "$FAILED_LOG"
            fi
        fi
    done
    ACTIVE_PIDS=(${new_pids[@]+"${new_pids[@]}"})
    ACTIVE_GPUS=(${new_gpus[@]+"${new_gpus[@]}"})
    ACTIVE_NS=(${new_ns[@]+"${new_ns[@]}"})
    ACTIVE_NAMES=(${new_names[@]+"${new_names[@]}"})
}

find_available_gpu() {
    local req_n="$1"
    local g
    for g in "${GPUS[@]}"; do
        local cnt=0
        local has_n10=0
        local idx
        for ((idx=0; idx<${#ACTIVE_GPUS[@]}; idx++)); do
            if [[ "${ACTIVE_GPUS[$idx]}" == "$g" ]]; then
                cnt=$((cnt + 1))
                if [[ "${ACTIVE_NS[$idx]}" -ge 10 ]]; then
                    has_n10=1
                fi
            fi
        done
        if [[ "$req_n" -ge 10 ]]; then
            if [[ "$cnt" -lt "$N10_JOBS_PER_GPU" ]]; then
                echo "$g"
                return 0
            fi
        else
            if [[ "$has_n10" -eq 0 && "$cnt" -lt "$JOBS_PER_GPU" ]]; then
                echo "$g"
                return 0
            fi
        fi
    done
    echo ""
    return 1
}

SKIPPED=0
LAUNCHED=0
for ((i=0; i<TOTAL_JOBS; i++)); do
    jname="${JOB_NAMES[$i]}"
    jn="${JOB_NS[$i]}"
    jh5="${JOB_H5S[$i]}"
    jcmd="${JOB_CMDS[$i]}"
    jdesc="${JOB_DESCS[$i]}"
    jlog="${BASE_OUT_DIR}/logs/jobs/${jname}.log"

    if [[ "$FORCE_RERUN" -eq 0 ]] && h5_is_valid "$jh5"; then
        log_msg "[SKIP ] ($((i+1))/${TOTAL_JOBS}) ${jname} ya posee run_bundle.h5 íntegro (>=${BUDGET_TAG})."
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    target_gpu=""
    while [[ -z "$target_gpu" ]]; do
        reap_finished
        target_gpu="$(find_available_gpu "$jn" || true)"
        [[ -z "$target_gpu" ]] && sleep 5
    done

    log_msg "[START] ($((i+1))/${TOTAL_JOBS}) [GPU ${target_gpu}] ${jname} | ${jdesc}"
    if [[ "$target_gpu" == "cpu" ]]; then
        ( JAX_PLATFORMS=cpu eval "$jcmd" > "$jlog" 2>&1 ) &
    else
        ( CUDA_VISIBLE_DEVICES="$target_gpu" eval "$jcmd" > "$jlog" 2>&1 ) &
    fi
    ACTIVE_PIDS+=("$!")
    ACTIVE_GPUS+=("$target_gpu")
    ACTIVE_NS+=("$jn")
    ACTIVE_NAMES+=("$jname")
    LAUNCHED=$((LAUNCHED + 1))
    sleep 2
done

while [[ ${#ACTIVE_PIDS[@]} -gt 0 ]]; do
    reap_finished
    [[ ${#ACTIVE_PIDS[@]} -gt 0 ]] && sleep 5
done

N_FAILS="$(wc -l < "$FAILED_LOG" | tr -d ' ')"
log_msg "=========================================================================="
log_msg "CORRIDA UNIFORME ${BUDGET_TAG} FINALIZADA (${CLUSTER_MODE}/${PHASE_MODE}): lanzados=${LAUNCHED}, omitidos=${SKIPPED}, fallos=${N_FAILS}"
log_msg "Tabla maestra en vivo : ${MASTER_CSV}"
log_msg "Registro de fallos    : ${FAILED_LOG}"
log_msg "=========================================================================="
exit 0
