#!/usr/bin/env bash
# ==============================================================================
# run_final_prb_closure_benchmark.sh
# ==============================================================================
# BENCHMARK FINAL DE CIERRE (< 24 HORAS) PARA PHYSICAL REVIEW B (LETTERS)
#
# Diseñado tras la auditoría forense de `results_prb1_definitive_production_new_91226`
# (CDLB puro sin regularización) y los 18 cuestionamientos del referee (Q1-Q18).
#
# Estructura en 2 niveles (--tier 1 | 2 | all):
#
#   TIER 1 — Cierre de Convergencia RL-MALA Regularizado (`regSoft`, 14 jobs):
#     - Usa SIEMPRE regularización física validada (`regSoft`: w_conf=0.10, w_out=0.15),
#       piso anti-colapso (`scale_clip_min=-0.35`, sigma_min=0.315 > 0.242 a0),
#       `--parity_equivariant`, `--unclip_sigma_action`, `--cdlb_exact_entropy`,
#       `--no-rl_best_checkpoint`, cosine LR y 4,500 pasos TD3 (burn-in 1,000).
#     - Cierra TODOS los sistemas faltantes/frontera/truncados:
#         * N=4, g=5.0  (regSoft, sig_max=2.71, 3x40k) -> validación homogénea regSoft
#         * N=4, g=8.0  (regSoft, sig_max=3.47, 3x60k) -> cierra cristal extremo g=8
#         * N=6, g=3.0  (regSoft, sig_max=2.71, 3x80k) -> baja 9.94e-4 -> ~3e-4 (Q12)
#         * N=6, g=5.0  (regSoft all_elec sig_max=3.00 3x80k + single_electron 3x15k) -> cierra frontera #1
#         * N=8, g=0.5, 1.0, 2.0, 3.0 (regSoft, sig_max=2.71, 3x40k) -> cierra N=8 + reemplaza H5s corruptos
#         * N=10, g=0.1 (regSoft, sig_max=1.81, 3x40k) -> reemplaza explosión Cadena 2 de 91226
#         * N=10, g=1.0 (regSoft all_elec sig_max=1.34 3x40k + single_electron sig_max=2.71 3x8k) -> cierra Q4
#         * N=10, g=2.0 (regSoft single_electron sig_max=2.71 3x8k) -> llena hueco N=10, g=2.0
#         * N=10, g=3.0 (regSoft single_electron sig_max=2.71 3x8k) -> prueba cura colapso nodal 10D
#
#   TIER 2 — Controles Críticos del Referee (Q1, Q3, Q5, Q7 — 28 jobs):
#     - [Q1] MALA Desacoplado Clásico (tau_0=0.10, sigma_0=2.7055, SIN entrenamiento RL):
#            N=4 (g=3,5), N=6 (g=3,5) [4 jobs, eval_only + scale_only clip=[1.8,1.8]]
#     - [Q3] Barrido justo de MALA (sig=1.0, 1.5) + RWMH (sig=2.71) en N=8 (g=0.5,1,2,3) [12 jobs]
#     - [Q7] Reproducibilidad multi-semilla TD3 (seeds 101, 102, 103, 104) en N=4,g=3 y N=6,g=3 [8 jobs, 2x25k]
#     - [Q5] Controles clásicos `single_electron` MALA + HMC en N=6,g=3 y N=10,g=1 [4 jobs]
#
# Tiempos estimados de reloj de pared (medidos empíricamente en Baker y Ayler):
#   - TIER 1 solo (14 jobs RL): ~9.5-12.5 h en Baker (1 GPU, 2 slots) | ~8.5-11.5 h en Ayler (3 GPUs)
#   - TIER 1 + TIER 2 (42 jobs): ~16-21 h en Ayler (3 GPUs) | ~11 h en paralelo (Baker T1 + Ayler T2)
#
# Uso típico:
#   chmod +x run_final_prb_closure_benchmark.sh
#   ./run_final_prb_closure_benchmark.sh --tier 1 --dry-run
#   nohup ./run_final_prb_closure_benchmark.sh --tier 1 --gpus "0 1 2" --jobs-per-gpu 2 \
#       > launch_prb_closure_t1.out 2>&1 &
#   nohup ./run_final_prb_closure_benchmark.sh --tier all --gpus "0 1 2" --jobs-per-gpu 2 \
#       > launch_prb_closure_all.out 2>&1 &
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
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_cache_prb_closure_${USER:-rlvmc}"
mkdir -p "$MPLCONFIGDIR"

# ==============================================================================
# 1. CONFIGURACIÓN GENERAL Y ARGUMENTOS CLI
# ==============================================================================
BASE_OUT_DIR="${BASE_OUT_DIR:-results_prb_final_closure_91226}"
TIER="${TIER:-all}"                # 1 | 2 | all
GPUS_ARG=""
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
N10_JOBS_PER_GPU="${N10_JOBS_PER_GPU:-1}"
DRY_RUN=0
QUICK_TEST=0
FORCE_RERUN=0

OMEGA="0.1"
SOFTENING="0.1"
N_WALKERS="${N_WALKERS:-128}"
RL_BURN_IN="${RL_BURN_IN:-1000}"
RL_TRAIN_STEPS="${RL_TRAIN_STEPS:-4500}"
EVAL_BURN_IN="${EVAL_BURN_IN:-3000}"
SEED_BASE="${SEED_BASE:-42}"

# Hiperparámetros regSoft validados (Baker + anti-colapso)
TAU_RL_BASE="0.10"
ACTOR_AMP="0.80"
SCALE_CLIP_MIN="-0.35"   # sigma_min = 0.315 a0 > 0.242 a0 (bloquea colapso de entropía CDLB!)
CONF_WEIGHT="0.10"
OUTWARD_PENALTY="0.15"
PENALTY_FACTOR="0.25"
LR_ACTOR="1e-4"
LR_CRITIC="3e-4"

usage() {
    cat <<'EOF'
Uso: ./run_final_prb_closure_benchmark.sh [opciones]

Opciones:
  --tier 1|2|all          Nivel a ejecutar (1=solo cierre RL <12h, 2=controles referee, all=todo <24h).
  --gpus "0 1 2"          GPUs a utilizar (auto-detecta nvidia-smi si se omite).
  --jobs-per-gpu K        Jobs simultáneos por GPU para N<=8 (default: 2).
  --n10-jobs-per-gpu K    Jobs simultáneos por GPU para N=10 (default: 1; evita contención 252-det).
  --out-dir DIR           Carpeta de salida (default: results_prb_final_closure_91226).
  --train-steps T         Pasos TD3 de entrenamiento (default: 4500).
  --quick-test            Prueba rápida de humo (120 pasos RL, 1x300 eval, B=32).
  --dry-run               Imprime la cola completa de comandos sin ejecutar.
  --force-rerun           Re-ejecuta aunque run_bundle.h5 íntegro ya exista.
  -h, --help              Muestra esta ayuda.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier) TIER="$2"; shift 2 ;;
        --gpus) GPUS_ARG="$2"; shift 2 ;;
        --jobs-per-gpu) JOBS_PER_GPU="$2"; shift 2 ;;
        --n10-jobs-per-gpu) N10_JOBS_PER_GPU="$2"; shift 2 ;;
        --out-dir) BASE_OUT_DIR="$2"; shift 2 ;;
        --train-steps) RL_TRAIN_STEPS="$2"; shift 2 ;;
        --quick-test) QUICK_TEST=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --force-rerun) FORCE_RERUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[ERROR] Opción desconocida: $1"; usage; exit 1 ;;
    esac
done

if [[ "$QUICK_TEST" -eq 1 ]]; then
    N_WALKERS=32
    RL_BURN_IN=50
    RL_TRAIN_STEPS=120
    EVAL_BURN_IN=100
fi

mkdir -p "$BASE_OUT_DIR/runs" "$BASE_OUT_DIR/csv/production_metrics" "$BASE_OUT_DIR/logs/jobs"
MASTER_CSV="$BASE_OUT_DIR/csv/master_runs_live.csv"
ORCH_LOG="$BASE_OUT_DIR/logs/orchestrator_$(date +%Y%m%d_%H%M%S).log"
FAILED_LOG="$BASE_OUT_DIR/logs/failed_jobs.log"
: > "$FAILED_LOG"

log_msg() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
    echo "$msg" | tee -a "$ORCH_LOG"
}

# ==============================================================================
# 2. RESOLUCIÓN AUTOMÁTICA DE REFERENCIAS CASSCF (.npz)
# ==============================================================================
resolve_casscf_npz() {
    local N="$1"
    local G="$2"
    local st="N${N}_w${OMEGA}_g${G}"
    local g_short="${G%.0}"

    local candidates=(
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
    # Buscar en CASSCF_csv/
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
    echo ""
    return 1
}

# Parámetros físicos de inicialización adversaria `spin_ordered_offset`
init_offsets_for_system() {
    local N="$1"
    local G="$2"
    "$PYTHON_BIN" -c "
import math
N, g = int('$N'), float('$G')
# Espaciamiento aproximado de cristal de Wigner en omega=0.1
d = 2.6 + 1.15 * (g ** 0.45) * (4.0 / max(N, 2)) ** 0.20
base = -0.5 * (N - 1) * d
print(f'{base:.4f} {d:.4f}')
"
}

h5_is_valid() {
    local hp="$1"
    [[ -f "$hp" ]] || return 1
    "$PYTHON_BIN" -c "
import h5py, sys
try:
    with h5py.File('$hp', 'r') as f:
        _ = f['production']['walkers'].shape
    sys.exit(0)
except Exception:
    sys.exit(1)
" >/dev/null 2>&1
}

# ==============================================================================
# 3. CONSTRUCCIÓN DE LA COLA DE TRABAJOS (JOBS)
# ==============================================================================
# Cada job se codifica en arrays paralelos:
JOB_NAMES=()
JOB_NS=()
JOB_H5S=()
JOB_CMDS=()
JOB_DESCS=()

add_job() {
    local name="$1"
    local N="$2"
    local h5p="$3"
    local cmd="$4"
    local desc="$5"
    JOB_NAMES+=("$name")
    JOB_NS+=("$N")
    JOB_H5S+=("$h5p")
    JOB_CMDS+=("$cmd")
    JOB_DESCS+=("$desc")
}

build_rl_job() {
    local N="$1"
    local G="$2"
    local label="$3"
    local sig_clip_max="$4"
    local update_mode="$5"
    local n_chains="$6"
    local meas_steps="$7"
    local seed="$8"
    local prop_mode="${9:-residual_mala}"

    local n_up=$(( N / 2 ))
    local st="N${N}_w${OMEGA}_g${G}"
    local run_name="${st}__${label}"
    local h5_out="${BASE_OUT_DIR}/runs/${st}/${label}/run_bundle.h5"
    local npz_path
    npz_path="$(resolve_casscf_npz "$N" "$G")"
    if [[ -z "$npz_path" ]]; then
        log_msg "[WARN] No se encontró CASSCF npz para ${st}; omitiendo ${run_name}."
        return 0
    fi
    local offsets
    offsets="$(init_offsets_for_system "$N" "$G")"
    local off_base="${offsets%% *}"
    local off_step="${offsets##* }"

    if [[ "$QUICK_TEST" -eq 1 ]]; then
        n_chains=1
        meas_steps=300
    fi

    local eloc_chunk=16
    local jit_chunk=250
    [[ "$N" -le 6 ]] && eloc_chunk=64 && jit_chunk=500

    local cmd="$PYTHON_BIN -u cli/run_1d.py \
--run_name ${run_name} --seed ${seed} \
--train_mode rl_only \
--proposal_type neural_deepset --proposal_mode ${prop_mode} \
--update_mode ${update_mode} \
--parity_equivariant --unclip_sigma_action \
--tau ${TAU_RL_BASE} --actor_amplitude ${ACTOR_AMP} \
--sigma_action_scale ${sig_clip_max} \
--scale_clip_min ${SCALE_CLIP_MIN} --scale_clip_max ${sig_clip_max} \
--rl_algorithm td3 --reward_type cdlb --cdlb_exact_entropy \
--penalty_factor ${PENALTY_FACTOR} \
--confinement_weight ${CONF_WEIGHT} --outward_drift_penalty ${OUTWARD_PENALTY} \
--use_reward_centering --reward_centering_lr 0.01 \
--no-rl_best_checkpoint \
--lr_actor ${LR_ACTOR} --lr_critic ${LR_CRITIC} \
--use_lr_scheduler --lr_scheduler_type cosine --lr_warmup_steps 300 --lr_min_ratio 0.05 \
--rl_replay_capacity 100000 --rl_batch_size 256 \
--policy_delay 2 --tau_polyak 0.005 --target_noise 0.15 --noise_clip 0.35 \
--exp_noise_init 0.20 --exp_noise_final 0.02 \
--n_ter ${RL_BURN_IN} --train_steps ${RL_TRAIN_STEPS} \
--n_elec ${N} --n_up ${n_up} --n_dn ${n_up} --omega ${OMEGA} --g ${G} --softening ${SOFTENING} \
--ansatz_type casscf_npz --casscf_npz_path ${npz_path} --no-casscf_trainable \
--batch_size ${N_WALKERS} \
--init_mode randomized_wigner --init_std 3.0 \
--eval_init_mode spin_ordered_offset --init_offset_base ${off_base} --init_offset_step ${off_step} \
--n_eval_chains ${n_chains} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${meas_steps} \
--jit_chunk_size ${jit_chunk} --eloc_chunk_size ${eloc_chunk} \
--save_walkers_max_batch 32 --save_production_energy_mode step_mean \
--save_production_walkers_dtype float32 --save_production_stats_dtype float32 \
--no-export_legacy_files \
--reference_casscf_npz ${npz_path} \
--output_h5 ${h5_out} \
--pipeline_stage prb_final_closure_91226 \
--master_csv ${MASTER_CSV} \
--csv_collect_dir ${BASE_OUT_DIR}/csv/production_metrics"

    add_job "$run_name" "$N" "$h5_out" "$cmd" "RL(${prop_mode},${update_mode},clip=${sig_clip_max},${n_chains}x${meas_steps})"
}

build_decoupled_mala_job() {
    # Control Q1: MALA clásico DESACOPLADO (tau_0=0.10, sigma_0=2.7055, SIN entrenamiento ni deriva neuronal!)
    local N="$1"
    local G="$2"
    local n_chains="$3"
    local meas_steps="$4"
    local seed="$5"

    local n_up=$(( N / 2 ))
    local st="N${N}_w${OMEGA}_g${G}"
    local label="CTRL_DecoupledMALA_tau0.10_sig2.71_noNN"
    local run_name="${st}__${label}"
    local h5_out="${BASE_OUT_DIR}/runs/${st}/${label}/run_bundle.h5"
    local npz_path
    npz_path="$(resolve_casscf_npz "$N" "$G")"
    [[ -z "$npz_path" ]] && return 0
    local offsets
    offsets="$(init_offsets_for_system "$N" "$G")"
    local off_base="${offsets%% *}"
    local off_step="${offsets##* }"
    if [[ "$QUICK_TEST" -eq 1 ]]; then n_chains=1; meas_steps=300; fi

    local cmd="$PYTHON_BIN -u cli/run_1d.py \
--run_name ${run_name} --seed ${seed} \
--train_mode eval_only \
--proposal_type neural_deepset --proposal_mode scale_only \
--update_mode all_electrons \
--unclip_sigma_action \
--tau 0.10 --actor_amplitude 0.0 \
--scale_clip_min 1.80 --scale_clip_max 1.80 \
--n_elec ${N} --n_up ${n_up} --n_dn ${n_up} --omega ${OMEGA} --g ${G} --softening ${SOFTENING} \
--ansatz_type casscf_npz --casscf_npz_path ${npz_path} --no-casscf_trainable \
--batch_size ${N_WALKERS} \
--eval_init_mode spin_ordered_offset --init_offset_base ${off_base} --init_offset_step ${off_step} \
--n_eval_chains ${n_chains} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${meas_steps} \
--jit_chunk_size 500 --eloc_chunk_size 64 \
--save_walkers_max_batch 32 --save_production_energy_mode step_mean \
--save_production_walkers_dtype float32 --save_production_stats_dtype float32 \
--no-export_legacy_files \
--reference_casscf_npz ${npz_path} \
--output_h5 ${h5_out} \
--pipeline_stage prb_final_closure_91226 \
--master_csv ${MASTER_CSV} \
--csv_collect_dir ${BASE_OUT_DIR}/csv/production_metrics"

    add_job "$run_name" "$N" "$h5_out" "$cmd" "Q1-DecoupledMALA(tau=0.10,sig=2.71,noNN,${n_chains}x${meas_steps})"
}

build_classical_job() {
    local N="$1"
    local G="$2"
    local ptype="$3"        # mala | metropolis | hmc
    local sig_or_eps="$4"
    local update_mode="$5"  # all_electrons | single_electron
    local n_chains="$6"
    local meas_steps="$7"
    local seed="$8"

    local n_up=$(( N / 2 ))
    local st="N${N}_w${OMEGA}_g${G}"
    local label=""
    local extra=""
    if [[ "$ptype" == "mala" ]]; then
        local tau_val
        tau_val="$("$PYTHON_BIN" -c "s=float('$sig_or_eps'); print(f'{0.5*s*s:.6f}')")"
        label="CTRL_MALA_${update_mode}_sig${sig_or_eps}"
        extra="--proposal_type mala --tau ${tau_val} --update_mode ${update_mode}"
    elif [[ "$ptype" == "metropolis" ]]; then
        label="CTRL_RWMH_${update_mode}_sig${sig_or_eps}"
        extra="--proposal_type metropolis --rw_sigma ${sig_or_eps} --update_mode ${update_mode}"
    else
        label="CTRL_HMC_eps${sig_or_eps}_L5"
        extra="--proposal_type hmc --hmc_step_size ${sig_or_eps} --hmc_leapfrog_steps 5 --update_mode all_electrons"
    fi

    local run_name="${st}__${label}"
    local h5_out="${BASE_OUT_DIR}/runs/${st}/${label}/run_bundle.h5"
    local npz_path
    npz_path="$(resolve_casscf_npz "$N" "$G")"
    [[ -z "$npz_path" ]] && return 0
    local offsets
    offsets="$(init_offsets_for_system "$N" "$G")"
    local off_base="${offsets%% *}"
    local off_step="${offsets##* }"
    if [[ "$QUICK_TEST" -eq 1 ]]; then n_chains=1; meas_steps=300; fi

    local eloc_chunk=16; local jit_chunk=250
    [[ "$N" -le 6 ]] && eloc_chunk=64 && jit_chunk=500

    local cmd="$PYTHON_BIN -u cli/run_1d.py \
--run_name ${run_name} --seed ${seed} \
--train_mode eval_only ${extra} \
--n_elec ${N} --n_up ${n_up} --n_dn ${n_up} --omega ${OMEGA} --g ${G} --softening ${SOFTENING} \
--ansatz_type casscf_npz --casscf_npz_path ${npz_path} --no-casscf_trainable \
--batch_size ${N_WALKERS} \
--eval_init_mode spin_ordered_offset --init_offset_base ${off_base} --init_offset_step ${off_step} \
--n_eval_chains ${n_chains} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${meas_steps} \
--jit_chunk_size ${jit_chunk} --eloc_chunk_size ${eloc_chunk} \
--save_walkers_max_batch 32 --save_production_energy_mode step_mean \
--save_production_walkers_dtype float32 --save_production_stats_dtype float32 \
--no-export_legacy_files \
--reference_casscf_npz ${npz_path} \
--output_h5 ${h5_out} \
--pipeline_stage prb_final_closure_91226 \
--master_csv ${MASTER_CSV} \
--csv_collect_dir ${BASE_OUT_DIR}/csv/production_metrics"

    add_job "$run_name" "$N" "$h5_out" "$cmd" "${label}(${n_chains}x${meas_steps})"
}

# --- TIER 1: CIERRE DE CONVERGENCIA RL-MALA REGULARIZADO (`regSoft`, 14 jobs) ---
if [[ "$TIER" == "1" || "$TIER" == "all" ]]; then
    # N=4 (cierre g=5 homogéneo + cristal extremo g=8)
    build_rl_job 4 5.0 "RL_regSoft_sig2.71_3x40k"         1.80 all_electrons   3 40000 1001
    build_rl_job 4 8.0 "RL_regSoft_sig3.47_3x60k"         2.05 all_electrons   3 60000 1002
    # N=6 (bajar g=3 a ~3e-4 [Q12] + cerrar g=5.0 debajo de 1e-3 con all_elec y single_electron!)
    build_rl_job 6 3.0 "RL_regSoft_sig2.71_3x80k"         1.80 all_electrons   3 80000 1003
    build_rl_job 6 5.0 "RL_regSoft_sig3.00_3x80k"         1.90 all_electrons   3 80000 1004
    build_rl_job 6 5.0 "RL_regSoft_singleElec_3x15k"      1.80 single_electron 3 15000 1005
    # N=8 (reemplazar los 26 HDF5 corruptos + converger g=2.0 y g=3.0!)
    build_rl_job 8 0.5 "RL_regSoft_sig2.71_3x40k"         1.80 all_electrons   3 40000 1006
    build_rl_job 8 1.0 "RL_regSoft_sig2.71_3x40k"         1.80 all_electrons   3 40000 1007
    build_rl_job 8 2.0 "RL_regSoft_sig2.71_3x40k"         1.80 all_electrons   3 40000 1008
    build_rl_job 8 3.0 "RL_regSoft_sig2.71_3x50k"         1.80 all_electrons   3 50000 1009
    # N=10 (limpiar g=0.1 + resolver inversión g=1.0 + llenar g=2.0 + probar cura colapso g=3.0!)
    build_rl_job 10 0.1 "RL_regSoft_sig1.81_3x40k"        1.40 all_electrons   3 40000 1010
    build_rl_job 10 1.0 "RL_regSoft_sig1.34_3x40k"        1.10 all_electrons   3 40000 1011
    build_rl_job 10 1.0 "RL_regSoft_singleElec_3x8k"      1.80 single_electron 3  8000 1012
    build_rl_job 10 2.0 "RL_regSoft_singleElec_3x8k"      1.80 single_electron 3  8000 1013
    build_rl_job 10 3.0 "RL_regSoft_singleElec_3x8k"      1.80 single_electron 3  8000 1014
fi

# --- TIER 2: CONTROLES CRÍTICOS DEL REFEREE (Q1, Q3, Q5, Q7 — 28 jobs) ---
if [[ "$TIER" == "2" || "$TIER" == "all" ]]; then
    # [Q1] MALA Clásico Desacoplado (tau_0=0.10, sig=2.71, SIN red neuronal!)
    build_decoupled_mala_job 4 3.0 3 40000 2001
    build_decoupled_mala_job 4 5.0 3 40000 2002
    build_decoupled_mala_job 6 3.0 3 40000 2003
    build_decoupled_mala_job 6 5.0 3 40000 2004

    # [Q3] Barrido justo de MALA (sig=1.0, 1.5) y RWMH (sig=2.71) en N=8 (g=0.5, 1.0, 2.0, 3.0)
    for g8 in 0.5 1.0 2.0 3.0; do
        build_classical_job 8 "$g8" mala       1.00 all_electrons 3 40000 2101
        build_classical_job 8 "$g8" mala       1.50 all_electrons 3 40000 2102
        build_classical_job 8 "$g8" metropolis 2.71 all_electrons 3 40000 2103
    done

    # [Q7] Reproducibilidad multi-semilla TD3 (4 semillas adicionales en N=4,g=3.0 y N=6,g=3.0)
    for sd in 101 102 103 104; do
        build_rl_job 4 3.0 "RL_regSoft_seed${sd}" 1.80 all_electrons 2 25000 "$sd"
        build_rl_job 6 3.0 "RL_regSoft_seed${sd}" 1.80 all_electrons 2 25000 "$sd"
    done

    # [Q5] Controles clásicos `single_electron` MALA + HMC en N=6,g=3.0 y N=10,g=1.0
    build_classical_job 6  3.0 mala 1.22 single_electron 3 15000 2201
    build_classical_job 6  3.0 hmc  0.25 all_electrons   3 25000 2202
    build_classical_job 10 1.0 mala 1.22 single_electron 3  8000 2203
    build_classical_job 10 1.0 hmc  0.20 all_electrons   3 15000 2204
fi

# ==============================================================================
# 4. DETECCIÓN DE GPUs Y EJECUCIÓN PARALELA CON GESTIÓN DE SLOTS
# ==============================================================================
GPUS=()
if [[ -n "$GPUS_ARG" ]]; then
    read -r -a GPUS <<< "$GPUS_ARG"
elif command -v nvidia-smi >/dev/null 2>&1; then
    while IFS= read -r idx; do
        [[ -n "$idx" ]] && GPUS+=("$idx")
    done < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null || true)
fi
if [[ "${#GPUS[@]}" -eq 0 ]]; then
    GPUS=(0)
fi

TOTAL_JOBS="${#JOB_NAMES[@]}"
log_msg "======================================================================"
log_msg "BENCHMARK FINAL DE CIERRE PRB LETTERS (tier=${TIER})"
log_msg "Salida      : ${BASE_OUT_DIR}"
log_msg "GPUs        : ${GPUS[*]} (slots/GPU=${JOBS_PER_GPU}, N=10 slots/GPU=${N10_JOBS_PER_GPU})"
log_msg "Total jobs  : ${TOTAL_JOBS}"
log_msg "======================================================================"

if [[ "$DRY_RUN" -eq 1 ]]; then
    for (( i=0; i<TOTAL_JOBS; i++ )); do
        echo "[$((i+1))/${TOTAL_JOBS}] ${JOB_NAMES[$i]} | N=${JOB_NS[$i]} | ${JOB_DESCS[$i]}"
        echo "    CMD: ${JOB_CMDS[$i]}"
    done
    exit 0
fi

# Seguimiento de slots activos por GPU (bash 3.2+ compatible usando archivos temporales)
SLOT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/prb_closure_slots.XXXXXX")"
trap 'rm -rf "$SLOT_DIR"' EXIT

active_on_gpu() {
    local g="$1"
    local cnt=0
    for f in "$SLOT_DIR"/gpu_${g}_*.pid; do
        [[ -f "$f" ]] || continue
        local pid
        pid="$(cat "$f" 2>/dev/null || true)"
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            cnt=$((cnt + 1))
        else
            rm -f "$f"
        fi
    done
    echo "$cnt"
}

has_n10_on_gpu() {
    local g="$1"
    for f in "$SLOT_DIR"/gpu_${g}_N10_*.pid; do
        [[ -f "$f" ]] || continue
        local pid
        pid="$(cat "$f" 2>/dev/null || true)"
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            echo 1
            return 0
        else
            rm -f "$f"
        fi
    done
    echo 0
}

LAUNCHED=0
SKIPPED=0

for (( i=0; i<TOTAL_JOBS; i++ )); do
    jname="${JOB_NAMES[$i]}"
    jn="${JOB_NS[$i]}"
    jh5="${JOB_H5S[$i]}"
    jcmd="${JOB_CMDS[$i]}"
    jdesc="${JOB_DESCS[$i]}"

    if [[ "$FORCE_RERUN" -eq 0 ]] && h5_is_valid "$jh5"; then
        log_msg "[SKIP] ($((i+1))/${TOTAL_JOBS}) ${jname} (HDF5 íntegro existente)"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # Esperar GPU disponible respetando límite de slots (y exclusividad para N=10)
    CHOSEN_GPU=""
    while [[ -z "$CHOSEN_GPU" ]]; do
        for g in "${GPUS[@]}"; do
            occ="$(active_on_gpu "$g")"
            has10="$(has_n10_on_gpu "$g")"
            if [[ "$jn" -ge 10 ]]; then
                if [[ "$occ" -lt "$N10_JOBS_PER_GPU" ]]; then
                    CHOSEN_GPU="$g"
                    break
                fi
            else
                if [[ "$has10" -eq 0 && "$occ" -lt "$JOBS_PER_GPU" ]]; then
                    CHOSEN_GPU="$g"
                    break
                fi
            fi
        done
        [[ -z "$CHOSEN_GPU" ]] && sleep 5
    done

    jlog="${BASE_OUT_DIR}/logs/jobs/${jname}.log"
    LAUNCHED=$((LAUNCHED + 1))
    log_msg "[START] ($((i+1))/${TOTAL_JOBS}) [GPU ${CHOSEN_GPU}] ${jname} | ${jdesc}"

    (
        export CUDA_VISIBLE_DEVICES="$CHOSEN_GPU"
        eval "$jcmd" > "$jlog" 2>&1
        rc=$?
        if [[ "$rc" -ne 0 ]]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED rc=${rc} GPU=${CHOSEN_GPU} ${jname}" >> "$FAILED_LOG"
            log_msg "[FAIL ] [GPU ${CHOSEN_GPU}] ${jname} (rc=${rc}, ver ${jlog})"
        else
            log_msg "[DONE ] [GPU ${CHOSEN_GPU}] ${jname} (exit=0)"
        fi
    ) &
    bg_pid=$!
    if [[ "$jn" -ge 10 ]]; then
        echo "$bg_pid" > "${SLOT_DIR}/gpu_${CHOSEN_GPU}_N10_${bg_pid}.pid"
    else
        echo "$bg_pid" > "${SLOT_DIR}/gpu_${CHOSEN_GPU}_${bg_pid}.pid"
    fi
    sleep 1
done

wait
log_msg "======================================================================"
log_msg "BENCHMARK FINAL COMPLETADO: lanzados=${LAUNCHED}, omitidos=${SKIPPED}."
log_msg "Fallos registrados: $(wc -l < "$FAILED_LOG") (ver ${FAILED_LOG})"
log_msg "======================================================================"
