#!/usr/bin/env bash
# ==============================================================================
# run_final_prb_closure_v2_patched.sh
# ==============================================================================
# ORQUESTADOR RE-ESCRITO DE CIERRE FINAL PARA PRB LETTERS (TRAS PARCHES V2)
#
# Incluye las correcciones verificadas tras la auditoría preliminar del 11-dic:
#   1. `step_single_electron` con acumuladores CDLB exactos por electrón
#      (elimina producto cruzado bilineal, baja Lc 32x, ESJD ~7-12 en N=6,8,10!).
#   2. Checkpointing con compuerta post-expansión (`--rl_best_checkpoint`,
#      `--rl_best_ckpt_min_step 1500`, `--rl_best_ckpt_metric esjd`).
#   3. Tiempos reales calibrados (N=8 2x20k en Ayler ahorra 22h; Q7 movido a Baker).
#
# Modos de ejecución (--cluster baker | ayler | all):
#
#   --cluster baker  (Cola A — ~17-19 h pared en 1 GPU, 2 slots N<=8, 1 slot N=10):
#     [A1] N6_g5.0 RL single_electron corregido (3x15k)              -> ~2.3 h (1.2h ef.)
#     [A2] Q7 5-semillas TD3 (N4_g3, N6_g3, seeds 101-104, 2x20k)    -> ~4.2 h
#     [A3] N8 g=1.0, 2.0, 3.0 RL single_electron corregido (2x8k)    -> ~5.5 h
#     [A4] Micro-cola (N2 g=2,3,5; N4/6 g=2 regSoft; Q14 rand-init)  -> ~2.2 h
#     [A5] N10 g=1.0, 2.0 RL single_electron corregido (2x5k, 1slot) -> ~5.0 h
#          (opcional: --include-n10-g3 añade N10 g=3.0 ~2.5 h)
#
#   --cluster ayler  (Cola B — ~16-18 h pared en 1 GPU, 2 slots):
#     [B1] Q3 N8 g=2.0, 3.0 MALA(1.0,1.5) + RWMH(2.71) en 2x20k      -> ~11.2 h (ahorra 22h!)
#     [B2] Q5 single_electron MALA + HMC en N6_g3 y N10_g1           -> ~4.2 h
#     [B3] Q1 Decoupled MALA noNN extremos (N4_g8 3x60k, N6_g5 3x80k)-> ~3.2 h
#
# Uso:
#   chmod +x run_final_prb_closure_v2_patched.sh
#   ./run_final_prb_closure_v2_patched.sh --cluster baker --dry-run
#   nohup ./run_final_prb_closure_v2_patched.sh --cluster baker --gpus "0" --jobs-per-gpu 2 \
#       > launch_closure_v2_baker.out 2>&1 &
#   nohup ./run_final_prb_closure_v2_patched.sh --cluster ayler --gpus "0" --jobs-per-gpu 2 \
#       > launch_closure_v2_ayler.out 2>&1 &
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
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_cache_prb_closure_v2_${USER:-rlvmc}"
mkdir -p "$MPLCONFIGDIR"

# ==============================================================================
# 1. ARGUMENTOS CLI Y PARÁMETROS GLOBALES
# ==============================================================================
BASE_OUT_DIR="${BASE_OUT_DIR:-results_prb_final_closure_91226}"
CLUSTER_MODE="${CLUSTER_MODE:-all}"   # baker | ayler | all
GPUS_ARG=""
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
N10_JOBS_PER_GPU="${N10_JOBS_PER_GPU:-1}"
INCLUDE_N10_G3=0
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
CONF_WEIGHT="0.10"
PENALTY_FACTOR="0.25"
LR_ACTOR="1e-4"
LR_CRITIC="3e-4"

usage() {
    cat <<'EOF'
Uso: ./run_final_prb_closure_v2_patched.sh [opciones]

Opciones:
  --cluster baker|ayler|all  Cola a ejecutar (baker=Cola A, ayler=Cola B, all=ambas).
  --gpus "0"                 GPUs a utilizar (auto-detecta nvidia-smi si se omite).
  --jobs-per-gpu K           Jobs simultáneos por GPU para N<=8 (default: 2).
  --n10-jobs-per-gpu K       Jobs simultáneos por GPU para N=10 (default: 1).
  --include-n10-g3           Añade N=10, g=3.0 single_electron al final de Cola A (~2.5h extra).
  --out-dir DIR              Carpeta de salida (default: results_prb_final_closure_91226).
  --quick-test               Prueba rápida de humo (120 pasos RL, 1x200 eval, B=32).
  --dry-run                  Imprime todos los jobs y comandos sin ejecutar.
  --force-rerun              Re-ejecuta aunque run_bundle.h5 íntegro ya exista.
  -h, --help                 Muestra esta ayuda.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cluster) CLUSTER_MODE="$2"; shift 2 ;;
        --gpus) GPUS_ARG="$2"; shift 2 ;;
        --jobs-per-gpu) JOBS_PER_GPU="$2"; shift 2 ;;
        --n10-jobs-per-gpu) N10_JOBS_PER_GPU="$2"; shift 2 ;;
        --include-n10-g3) INCLUDE_N10_G3=1; shift ;;
        --out-dir) BASE_OUT_DIR="$2"; shift 2 ;;
        --quick-test) QUICK_TEST=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --force-rerun) FORCE_RERUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[ERROR] Opción desconocida: $1"; usage; exit 1 ;;
    esac
done

if [[ "$QUICK_TEST" -eq 1 ]]; then
    N_WALKERS=32
    RL_BURN_IN=40
    EVAL_BURN_IN=80
fi

mkdir -p "$BASE_OUT_DIR/runs" "$BASE_OUT_DIR/csv/production_metrics" "$BASE_OUT_DIR/logs/jobs" "$BASE_OUT_DIR/casscf_refs"
MASTER_CSV="$BASE_OUT_DIR/csv/master_runs_live.csv"
ORCH_LOG="$BASE_OUT_DIR/logs/orchestrator_v2_${CLUSTER_MODE}_$(date +%Y%m%d_%H%M%S).log"
FAILED_LOG="$BASE_OUT_DIR/logs/failed_jobs_v2_${CLUSTER_MODE}.log"
: > "$FAILED_LOG"

log_msg() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
    echo "$msg" | tee -a "$ORCH_LOG"
}

# ==============================================================================
# 2. RESOLUCIÓN DE REFERENCIAS CASSCF (.npz) + AUTO-GENERACIÓN RÁPIDA N=2
# ==============================================================================
resolve_casscf_npz() {
    local N="$1"
    local G="$2"
    local st="N${N}_w${OMEGA}_g${G}"
    local g_short="${G%.0}"

    local candidates=(
        "${BASE_OUT_DIR}/casscf_refs/${st}/casscf_state.npz"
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
    log_msg "[CASSCF-CPU] Generando referencia rápida N=2, g=${G} (n_basis=36, quad=100, c0-a4)..."
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        "$PYTHON_BIN" -u cli/run_casscf_1d.py \
        --n_elec 2 --omega "${OMEGA}" --g "${G}" --softening "${SOFTENING}" \
        --outdir "${out_c}" >> "${BASE_OUT_DIR}/logs/jobs/casscf_N2_g${G}.log" 2>&1 || true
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
# 3. CONSTRUCTORES DE TRABAJOS
# ==============================================================================
JOB_NAMES=()
JOB_NS=()
JOB_H5S=()
JOB_CMDS=()
JOB_DESCS=()

add_job() {
    JOB_NAMES+=("$1")
    JOB_NS+=("$2")
    JOB_H5S+=("$3")
    JOB_CMDS+=("$4")
    JOB_DESCS+=("$5")
}

build_rl_job() {
    local N="$1"
    local G="$2"
    local label="$3"
    local sig_clip_max="$4"
    local update_mode="$5"
    local actor_amp="$6"
    local out_w="$7"
    local train_steps="$8"
    local ckpt_min_step="$9"
    local n_chains="${10}"
    local meas_steps="${11}"
    local seed="${12}"
    local eval_init_mode="${13:-spin_ordered_offset}"

    local n_up=$(( N / 2 ))
    local st="N${N}_w${OMEGA}_g${G}"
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
        n_chains=1
        meas_steps=200
    fi

    local eloc_chunk=16
    local jit_chunk=250
    [[ "$N" -le 6 ]] && eloc_chunk=64 && jit_chunk=500

    local init_eval_flags="--eval_init_mode ${eval_init_mode}"
    if [[ "$eval_init_mode" == "spin_ordered_offset" ]]; then
        init_eval_flags="${init_eval_flags} --init_offset_base ${off_base} --init_offset_step ${off_step}"
    fi

    local cmd="$PYTHON_BIN -u cli/run_1d.py \
--run_name ${run_name} --seed ${seed} \
--train_mode rl_only \
--proposal_type neural_deepset --proposal_mode residual_mala \
--update_mode ${update_mode} \
--parity_equivariant --unclip_sigma_action \
--tau ${TAU_RL_BASE} --actor_amplitude ${actor_amp} \
--sigma_action_scale ${sig_clip_max} \
--scale_clip_min ${SCALE_CLIP_MIN} --scale_clip_max ${sig_clip_max} \
--rl_algorithm td3 --reward_type cdlb --cdlb_exact_entropy \
--penalty_factor ${PENALTY_FACTOR} \
--confinement_weight ${CONF_WEIGHT} --outward_drift_penalty ${out_w} \
--use_reward_centering --reward_centering_lr 0.01 \
--rl_best_checkpoint --rl_best_ckpt_min_step ${eff_ckpt} --rl_best_ckpt_metric esjd --rl_best_ckpt_min_acc 0.03 \
--lr_actor ${LR_ACTOR} --lr_critic ${LR_CRITIC} \
--use_lr_scheduler --lr_scheduler_type cosine --lr_warmup_steps 250 --lr_min_ratio 0.05 \
--rl_replay_capacity 100000 --rl_batch_size 256 \
--policy_delay 2 --tau_polyak 0.005 --target_noise 0.15 --noise_clip 0.35 \
--exp_noise_init 0.20 --exp_noise_final 0.02 \
--n_ter ${RL_BURN_IN} --train_steps ${eff_train} \
--n_elec ${N} --n_up ${n_up} --n_dn ${n_up} --omega ${OMEGA} --g ${G} --softening ${SOFTENING} \
--ansatz_type casscf_npz --casscf_npz_path ${npz_path} --no-casscf_trainable \
--batch_size ${N_WALKERS} \
--init_mode randomized_wigner --init_std 3.0 \
${init_eval_flags} \
--n_eval_chains ${n_chains} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${meas_steps} \
--jit_chunk_size ${jit_chunk} --eloc_chunk_size ${eloc_chunk} \
--save_walkers_max_batch 32 --save_production_energy_mode step_mean \
--save_production_walkers_dtype float32 --save_production_stats_dtype float32 \
--no-export_legacy_files \
--reference_casscf_npz ${npz_path} \
--output_h5 ${h5_out} \
--pipeline_stage prb_final_closure_v2_patched \
--master_csv ${MASTER_CSV} \
--csv_collect_dir ${BASE_OUT_DIR}/csv/production_metrics"

    add_job "$run_name" "$N" "$h5_out" "$cmd" "RL(${update_mode},amp=${actor_amp},out=${out_w},tr=${eff_train},${n_chains}x${meas_steps})"
}

build_decoupled_mala_job() {
    local N="$1"
    local G="$2"
    local sig_clip="$3"
    local sig_tag="$4"
    local n_chains="$5"
    local meas_steps="$6"
    local seed="$7"

    local n_up=$(( N / 2 ))
    local st="N${N}_w${OMEGA}_g${G}"
    local label="CTRL_DecoupledMALA_tau0.10_sig${sig_tag}_noNN_${n_chains}x$((meas_steps/1000))k"
    local run_name="${st}__${label}"
    local h5_out="${BASE_OUT_DIR}/runs/${st}/${label}/run_bundle.h5"
    local npz_path
    npz_path="$(resolve_casscf_npz "$N" "$G" || true)"
    [[ -z "$npz_path" ]] && { log_msg "[WARN] Falta CASSCF ${st}; omitiendo ${run_name}."; return 0; }

    local offsets
    offsets="$(init_offsets_for_system "$N" "$G")"
    local off_base="${offsets%% *}"
    local off_step="${offsets##* }"
    if [[ "$QUICK_TEST" -eq 1 ]]; then n_chains=1; meas_steps=200; fi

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
--n_eval_chains ${n_chains} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${meas_steps} \
--jit_chunk_size 500 --eloc_chunk_size 64 \
--save_walkers_max_batch 32 --save_production_energy_mode step_mean \
--save_production_walkers_dtype float32 --save_production_stats_dtype float32 \
--no-export_legacy_files \
--reference_casscf_npz ${npz_path} \
--output_h5 ${h5_out} \
--pipeline_stage prb_final_closure_v2_patched \
--master_csv ${MASTER_CSV} \
--csv_collect_dir ${BASE_OUT_DIR}/csv/production_metrics"

    add_job "$run_name" "$N" "$h5_out" "$cmd" "Q1-DecoupledMALA(tau=0.10,sig=${sig_tag},noNN,${n_chains}x${meas_steps})"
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
        label="CTRL_MALA_${update_mode}_sig${sig_or_eps}_${n_chains}x$((meas_steps/1000))k"
        extra="--proposal_type mala --tau ${tau_val} --update_mode ${update_mode}"
    elif [[ "$ptype" == "metropolis" ]]; then
        label="CTRL_RWMH_${update_mode}_sig${sig_or_eps}_${n_chains}x$((meas_steps/1000))k"
        extra="--proposal_type metropolis --rw_sigma ${sig_or_eps} --update_mode ${update_mode}"
    else
        label="CTRL_HMC_eps${sig_or_eps}_L5_${n_chains}x$((meas_steps/1000))k"
        extra="--proposal_type hmc --hmc_step_size ${sig_or_eps} --hmc_leapfrog_steps 5 --update_mode all_electrons"
    fi

    local run_name="${st}__${label}"
    local h5_out="${BASE_OUT_DIR}/runs/${st}/${label}/run_bundle.h5"
    local npz_path
    npz_path="$(resolve_casscf_npz "$N" "$G" || true)"
    [[ -z "$npz_path" ]] && { log_msg "[WARN] Falta CASSCF ${st}; omitiendo ${run_name}."; return 0; }

    local offsets
    offsets="$(init_offsets_for_system "$N" "$G")"
    local off_base="${offsets%% *}"
    local off_step="${offsets##* }"
    if [[ "$QUICK_TEST" -eq 1 ]]; then n_chains=1; meas_steps=200; fi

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
--pipeline_stage prb_final_closure_v2_patched \
--master_csv ${MASTER_CSV} \
--csv_collect_dir ${BASE_OUT_DIR}/csv/production_metrics"

    add_job "$run_name" "$N" "$h5_out" "$cmd" "${label}"
}

# ==============================================================================
# 4. COLA A (BAKER) Y COLA B (AYLER)
# ==============================================================================
if [[ "$CLUSTER_MODE" == "baker" || "$CLUSTER_MODE" == "all" ]]; then
    # [A1] Frontera #1 del paper: N=6, g=5.0 single_electron corregido (~2.3 h, 1.2h ef.)
    build_rl_job 6 5.0 "RL_regSoft_singleElec_v2_3x15k"     1.80 single_electron 0.50 0.10 3500 1500 3 15000 3001

    # [A2] Q7 Reproducibilidad multi-semilla TD3 (seeds 101-104 en N4_g3 y N6_g3, ~4.2 h)
    for sd in 101 102 103 104; do
        build_rl_job 4 3.0 "RL_regSoft_seed${sd}_v2_2x20k"  1.80 all_electrons   0.80 0.15 3500 1500 2 20000 "$sd"
        build_rl_job 6 3.0 "RL_regSoft_seed${sd}_v2_2x20k"  1.80 all_electrons   0.80 0.15 3500 1500 2 20000 "$sd"
    done

    # [A3] Familia N=8 en single_electron corregido (g=1.0, 2.0, 3.0; ~5.5 h en 2 slots)
    build_rl_job 8 1.0 "RL_regSoft_singleElec_v2_2x8k"      1.80 single_electron 0.45 0.10 3500 1500 2  8000 3011
    build_rl_job 8 2.0 "RL_regSoft_singleElec_v2_2x8k"      1.80 single_electron 0.45 0.10 3500 1500 2  8000 3012
    build_rl_job 8 3.0 "RL_regSoft_singleElec_v2_2x8k"      1.80 single_electron 0.45 0.10 3500 1500 2  8000 3013

    # [A4] Micro-cola de cierre: R8 (N=2 regSoft), R2 (g=2 regSoft), Q14 (init aleatorio) (~2.2 h)
    build_rl_job 2 2.0 "RL_regSoft_sig2.71_v2_3x25k"        1.80 all_electrons   0.80 0.15 3000 1200 3 25000 3021
    build_rl_job 2 3.0 "RL_regSoft_sig2.71_v2_3x25k"        1.80 all_electrons   0.80 0.15 3000 1200 3 25000 3022
    build_rl_job 2 5.0 "RL_regSoft_sig2.71_v2_3x25k"        1.80 all_electrons   0.80 0.15 3000 1200 3 25000 3023
    build_rl_job 4 2.0 "RL_regSoft_sig2.00_v2_3x30k"        1.50 all_electrons   0.80 0.15 3500 1500 3 30000 3024
    build_rl_job 6 2.0 "RL_regSoft_sig2.00_v2_3x30k"        1.50 all_electrons   0.80 0.15 3500 1500 3 30000 3025
    build_rl_job 4 3.0 "RL_regSoft_Q14_randInit_2x25k"      1.80 all_electrons   0.80 0.15 3500 1500 2 25000 3026 "randomized_wigner"
    build_rl_job 6 3.0 "RL_regSoft_Q14_randInit_2x25k"      1.80 all_electrons   0.80 0.15 3500 1500 2 25000 3027 "randomized_wigner"

    # [A5] Familia N=10 en single_electron corregido (g=1.0, 2.0; ~5.0 h en 1 slot)
    build_rl_job 10 1.0 "RL_regSoft_singleElec_v2_2x5k"     1.80 single_electron 0.40 0.10 3000 1500 2  5000 3031
    build_rl_job 10 2.0 "RL_regSoft_singleElec_v2_2x5k"     1.80 single_electron 0.40 0.10 3000 1500 2  5000 3032
    if [[ "$INCLUDE_N10_G3" -eq 1 ]]; then
        build_rl_job 10 3.0 "RL_regSoft_singleElec_v2_2x5k" 1.80 single_electron 0.40 0.10 3000 1500 2  5000 3033
    fi
fi

if [[ "$CLUSTER_MODE" == "ayler" || "$CLUSTER_MODE" == "all" ]]; then
    # [B1] Q3 N=8 g=2.0 y g=3.0 acotado a 2x20k (ahorra 22h respecto a 3x40k!)
    for g8 in 2.0 3.0; do
        build_classical_job 8 "$g8" mala       1.00 all_electrons 2 20000 4101
        build_classical_job 8 "$g8" mala       1.50 all_electrons 2 20000 4102
        build_classical_job 8 "$g8" metropolis 2.71 all_electrons 2 20000 4103
    done

    # [B2] Q5 Controles clásicos single_electron MALA + HMC en N6_g3 y N10_g1 (~4.2 h)
    build_classical_job 6  3.0 mala 1.22 single_electron 3 12000 4201
    build_classical_job 6  3.0 hmc  0.25 all_electrons   3 20000 4202
    build_classical_job 10 1.0 mala 1.22 single_electron 2  5000 4203
    build_classical_job 10 1.0 hmc  0.20 all_electrons   2  8000 4204

    # [B3] Q1 Extensión justa Decoupled MALA noNN en extremos N4_g8 (3x60k) y N6_g5 (3x80k) (~3.2 h)
    build_decoupled_mala_job 4 8.0 2.05 "3.47" 3 60000 4301
    build_decoupled_mala_job 6 5.0 1.80 "2.71" 3 80000 4302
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
log_msg "======================================================================"
log_msg "BENCHMARK FINAL DE CIERRE V2 PARCHEADO (cluster=${CLUSTER_MODE})"
log_msg "Salida      : ${BASE_OUT_DIR}"
log_msg "Python      : ${PYTHON_BIN}"
log_msg "GPUs        : ${GPUS[*]} (slots/GPU=${JOBS_PER_GPU}, N=10 slots/GPU=${N10_JOBS_PER_GPU})"
log_msg "Total jobs  : ${TOTAL_JOBS}"
log_msg "======================================================================"

if [[ "$DRY_RUN" -eq 1 ]]; then
    for ((i=0; i<TOTAL_JOBS; i++)); do
        st_done="PENDING"
        if [[ "$FORCE_RERUN" -eq 0 ]] && h5_is_valid "${JOB_H5S[$i]}"; then
            st_done="SKIP(done)"
        fi
        printf "[%02d/%02d] %-10s | N=%-2s | %-50s | %s\n" \
            "$((i+1))" "$TOTAL_JOBS" "$st_done" "${JOB_NS[$i]}" "${JOB_NAMES[$i]}" "${JOB_DESCS[$i]}"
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
    ACTIVE_PIDS=("${new_pids[@]}")
    ACTIVE_GPUS=("${new_gpus[@]}")
    ACTIVE_NS=("${new_ns[@]}")
    ACTIVE_NAMES=("${new_names[@]}")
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
        log_msg "[SKIP ] ($((i+1))/${TOTAL_JOBS}) ${jname} ya posee run_bundle.h5 íntegro."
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
log_msg "======================================================================"
log_msg "CIERRE V2 FINALIZADO (${CLUSTER_MODE}): lanzados=${LAUNCHED}, omitidos=${SKIPPED}, fallos=${N_FAILS}"
log_msg "Tabla maestra en vivo : ${MASTER_CSV}"
log_msg "Registro de fallos    : ${FAILED_LOG}"
log_msg "======================================================================"
exit 0
