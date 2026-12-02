#!/usr/bin/env bash
# ==============================================================================
# run_surgical_rl_mala_ablation.sh
# ==============================================================================
# EXPERIMENTO QUIRÚRGICO DE ABLACIÓN RL-MALA (3 SISTEMAS REPRESENTATIVOS)
#
# Diseñado para responder de forma directa, controlada y a prueba de árbitros:
#   1. Regularización física confinante vs. sin regularización (`noReg` vs `regSoft`)
#   2. Hiperparámetros desbloqueados del actor (`A=0.50/0.80`, `s_sigma=1.8`,
#      `--unclip_sigma_action`, `--parity_equivariant`, `--rl_best_checkpoint`, cosine LR)
#   3. Comparación directa de `proposal_mode`:
#        - `residual_mala`  (x + tau*F_Q + A*a_mu)
#        - `full_gaussian`  (x + A*a_mu, recibiendo tanh(F_Q/5) como entrada sin bloqueo nodal fijo)
#        - `scale_only`     (x + tau*F_Q, solo modulación espacial de sigma_theta(x))
#   4. Valores numéricos CRUDOS (sin escalar) de todos los componentes de recompensa
#      + comparación de escalamiento multi-peso (intensivo 1/N + pesos independientes
#      w_exploit, w_entropy, w_explore, w_esjd) frente a CDLB estándar con un solo lambda.
#   5. Comparación justa contra controles clásicos EXTENDIDOS en el ala derecha:
#        - MALA: sigma in (1.0, 1.5)         [tau = sigma^2 / 2]
#        - RWMH: sigma in (1.5, 2.0, 2.71, 3.5)
#
# Sistemas por defecto (3 regímenes físicos clave):
#   - 4:1.0  (correlación intermedia-fuerte; MALA ya muestra tau_int(E)=48 en sig=1.0)
#   - 4:3.0  (cristal de Wigner fuerte; prueba decisiva de full_gaussian + multi-peso vs RWMH)
#   - 6:1.0  (escalamiento multi-electrón, 400 dets; desbalance explore:entropy 12:1 y checkpointing)
#   (Se puede incluir 10:1.0 con `--systems "4:1.0 4:3.0 6:1.0 10:1.0"`).
#
# Uso en Ayler (3 GPUs, 2 jobs/GPU -> 42 jobs en ~3 horas):
#   chmod +x run_surgical_rl_mala_ablation.sh
#   nohup ./run_surgical_rl_mala_ablation.sh --gpus "0 1 2" --jobs-per-gpu 2 \
#       > launch_surgical_ablation.out 2>&1 &
#
# Prueba rápida local / humo end-to-end:
#   ./run_surgical_rl_mala_ablation.sh --quick-test --systems "4:1.0"
#   ./run_surgical_rl_mala_ablation.sh --dry-run
#   ./run_surgical_rl_mala_ablation.sh --landscape-only
#   ./run_surgical_rl_mala_ablation.sh --postprocess-only
# ==============================================================================

set -u
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

detect_python_bin() {
    if [[ -n "${PYTHON_BIN:-}" ]] && "$PYTHON_BIN" -c "import jax, flax, h5py, pandas, matplotlib" >/dev/null 2>&1; then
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
            if "$c" -c "import jax, flax, h5py, pandas, matplotlib" >/dev/null 2>&1; then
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
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_cache_surgical_${USER:-rlvmc}"
mkdir -p "$MPLCONFIGDIR"

# ==============================================================================
# 1. CONFIGURACIÓN GENERAL
# ==============================================================================
BASE_OUT_DIR="${BASE_OUT_DIR:-results_surgical_rl_ablation}"
SYSTEMS_LIST="${SYSTEMS_LIST:-4:1.0 4:3.0 6:1.0}"
OMEGA="${OMEGA:-0.1}"
SOFTENING="${SOFTENING:-0.1}"

N_WALKERS="${N_WALKERS:-128}"
RL_BURN_IN="${RL_BURN_IN:-2000}"
RL_TRAIN_STEPS="${RL_TRAIN_STEPS:-6000}"
N_EVAL_CHAINS="${N_EVAL_CHAINS:-3}"
EVAL_BURN_IN="${EVAL_BURN_IN:-4000}"
MEASURE_STEPS="${MEASURE_STEPS:-40000}"
SEED_BASE="${SEED_BASE:-42}"

RL_INIT_MODE="${RL_INIT_MODE:-randomized_wigner}"
EVAL_INIT_MODE="${EVAL_INIT_MODE:-spin_ordered_offset}"

LR_ACTOR="${LR_ACTOR:-1e-4}"
LR_CRITIC="${LR_CRITIC:-3e-4}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-300}"
LR_MIN_RATIO="${LR_MIN_RATIO:-0.05}"
RL_BATCH_SIZE="${RL_BATCH_SIZE:-256}"
RL_REPLAY_CAPACITY="${RL_REPLAY_CAPACITY:-100000}"

TAU_RL_BASE="${TAU_RL_BASE:-0.10}"
SCALE_CLIP_MIN="${SCALE_CLIP_MIN:--0.5}"
SCALE_CLIP_MAX="${SCALE_CLIP_MAX:-1.8}"
SIGMA_ACTION_SCALE="${SIGMA_ACTION_SCALE:-1.8}"

GPUS_ARG=""
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
N10_JOBS_PER_GPU="${N10_JOBS_PER_GPU:-1}"
DRY_RUN=0
QUICK_TEST=0
FORCE_RERUN=0
POSTPROCESS_ONLY=0
LANDSCAPE_ONLY=0
PLOT_FORMATS="${PLOT_FORMATS:-pdf,png}"
PLOT_DPI="${PLOT_DPI:-300}"

usage() {
    cat <<'EOF'
Uso: ./run_surgical_rl_mala_ablation.sh [opciones]

Opciones:
  --gpus "0 1 2"          GPUs a usar (auto-detecta con nvidia-smi si se omite).
  --jobs-per-gpu K        Jobs simultáneos por GPU en N=4,6 (default: 2).
  --n10-jobs-per-gpu K    Jobs simultáneos por GPU en N=10 (default: 1).
  --systems "4:1.0 ..."   Lista de sistemas N:g (default: "4:1.0 4:3.0 6:1.0").
  --out-dir DIR           Carpeta de resultados (default: results_surgical_rl_ablation).
  --train-steps T         Pasos TD3 (default: 6000).
  --measure-steps M       Barridos MCMC por cadena (default: 40000; x3 cadenas).
  --quick-test            Prueba rápida de humo (120 pasos RL, 1x300 eval, B=32).
  --dry-run               Imprime la cola y comandos sin ejecutar.
  --force-rerun           Re-ejecuta incluso si run_bundle.h5 ya está completo.
  --landscape-only        Solo corre el diagnóstico numérico crudo sobre CASSCF.
  --postprocess-only      Solo genera CSVs y figuras a partir de HDF5 existentes.
  -h, --help              Muestra esta ayuda.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus) GPUS_ARG="$2"; shift 2 ;;
        --jobs-per-gpu) JOBS_PER_GPU="$2"; shift 2 ;;
        --n10-jobs-per-gpu) N10_JOBS_PER_GPU="$2"; shift 2 ;;
        --systems) SYSTEMS_LIST="$2"; shift 2 ;;
        --out-dir) BASE_OUT_DIR="$2"; shift 2 ;;
        --train-steps) RL_TRAIN_STEPS="$2"; shift 2 ;;
        --measure-steps) MEASURE_STEPS="$2"; shift 2 ;;
        --quick-test) QUICK_TEST=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --force-rerun) FORCE_RERUN=1; shift ;;
        --landscape-only) LANDSCAPE_ONLY=1; shift ;;
        --postprocess-only) POSTPROCESS_ONLY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[ERROR] Opción desconocida: $1"; usage; exit 1 ;;
    esac
done

if [[ "$QUICK_TEST" -eq 1 ]]; then
    N_WALKERS=32
    RL_BURN_IN=40
    RL_TRAIN_STEPS=120
    N_EVAL_CHAINS=1
    EVAL_BURN_IN=40
    MEASURE_STEPS=300
    RL_BATCH_SIZE=64
    LR_WARMUP_STEPS=20
fi

CASSCF_DIR="${BASE_OUT_DIR}/casscf_refs"
RUNS_DIR="${BASE_OUT_DIR}/runs"
CSV_DIR="${BASE_OUT_DIR}/csv"
LOGS_DIR="${BASE_OUT_DIR}/logs"
FIG_DIR="${BASE_OUT_DIR}/figures"
mkdir -p "$CASSCF_DIR" "$RUNS_DIR" "$CSV_DIR" "$LOGS_DIR/jobs" "$FIG_DIR"

ORCH_LOG="${LOGS_DIR}/orchestrator_$(date +%Y%m%d_%H%M%S).log"
FAILED_LOG="${LOGS_DIR}/failed_jobs.log"
touch "$FAILED_LOG"

ts() { date '+%Y-%m-%d %H:%M:%S'; }
log_msg() {
    local lvl="$1"; shift
    printf '[%s] [%-5s] %s\n' "$(ts)" "$lvl" "$*" | tee -a "$ORCH_LOG"
}

detect_gpus() {
    if [[ -n "$GPUS_ARG" ]]; then
        echo "$GPUS_ARG"
        return 0
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        local g
        g=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ' | xargs || true)
        if [[ -n "$g" ]]; then
            echo "$g"
            return 0
        fi
    fi
    echo "cpu"
}

GPU_STR="$(detect_gpus)"
read -r -a GPU_ARRAY <<< "$GPU_STR"
NUM_GPUS="${#GPU_ARRAY[@]}"
if [[ "$GPU_STR" == "cpu" ]]; then
    JOBS_PER_GPU=1
    N10_JOBS_PER_GPU=1
fi

log_msg "INFO" "=================================================================="
log_msg "INFO" "EXPERIMENTO QUIRÚRGICO RL-MALA (Reg / Unlock / Proposal / Multi-W)"
log_msg "INFO" "=================================================================="
log_msg "INFO" "Python      : ${PYTHON_BIN}"
log_msg "INFO" "Salida      : ${BASE_OUT_DIR}"
log_msg "INFO" "Sistemas    : ${SYSTEMS_LIST} (omega=${OMEGA}, a=${SOFTENING})"
log_msg "INFO" "Dispositivos: ${GPU_STR} (slots/GPU: ${JOBS_PER_GPU}, N10: ${N10_JOBS_PER_GPU})"
log_msg "INFO" "Estadística : RL=${RL_TRAIN_STEPS} pasos | Eval=${N_EVAL_CHAINS}x${MEASURE_STEPS} (B=${N_WALKERS})"

# ==============================================================================
# 2. UTILIDADES DE RESOLUCIÓN CASSCF Y VALIDACIÓN HDF5
# ==============================================================================
find_casscf_npz() {
    local N="$1" G="$2" SYS_TAG="$3"
    local dst="${CASSCF_DIR}/${SYS_TAG}/casscf_state.npz"
    if [[ -f "$dst" ]]; then
        echo "$dst"
        return 0
    fi
    "$PYTHON_BIN" - "$N" "$G" "$SCRIPT_DIR" "$dst" <<'PYEOF'
import os, shutil, sys
from pathlib import Path

N, g = int(sys.argv[1]), float(sys.argv[2])
root = Path(sys.argv[3])
dst = Path(sys.argv[4])

g_variants = [f"{g:.1f}", f"{g:g}"]
cands = []
for folder in [root / "CASSCF_csv", root / "results_prb1_definitive_production" / "casscf_refs"]:
    if not folder.exists():
        continue
    for p in folder.rglob("*.npz"):
        name = p.name
        if p.parent.name == f"N{N}_w0.1_g{g:.1f}":
            cands.insert(0, p)
        elif f"n{N}_" in name and any(f"_g{gv}_" in name for gv in g_variants):
            cands.append(p)

if not cands:
    sys.exit(1)

src = cands[0]
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(src, dst)
print(str(dst))
PYEOF
}

get_wigner_offsets() {
    local npz="$1" N="$2" G="$3"
    "$PYTHON_BIN" - "$npz" "$N" "$G" "$OMEGA" <<'PYEOF'
import math, sys
import numpy as np
from rl_vmc.postprocess.casscf_baseline import compute_exact_casscf_1body_density

npz, N, g, w = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
xmax = max(14.0, 4.5 / math.sqrt(max(w, 0.01)) + 0.8 * math.sqrt(max(g, 0.0)))
ref = compute_exact_casscf_1body_density(npz, x_min=-xmax, x_max=xmax, n_grid=800)
xg = np.asarray(ref["x"], dtype=np.float64)
pt = np.asarray(ref["p_total"], dtype=np.float64)
x_rms = math.sqrt(max(float(np.sum((xg ** 2) * pt) * float(xg[1] - xg[0])), 0.25))
d_adj = round(float(max(0.65, min(x_rms * math.sqrt(12.0 / max(N * N - 1, 1)), 6.5))), 4)
base = round(-0.5 * float(N - 1) * d_adj, 4)
print(f"{base} {d_adj}")
PYEOF
}

is_bundle_complete() {
    local h5="$1"
    [[ -f "$h5" ]] || return 1
    "$PYTHON_BIN" - "$h5" <<'PYEOF' >/dev/null 2>&1
import json, sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r") as f:
    if "config_json" not in f.attrs or "production" not in f or "checkpoints" not in f:
        sys.exit(1)
    el = np.asarray(f["production"]["local_energy"][0], dtype=np.float64)
    if el.size < 5 or not np.all(np.isfinite(el)):
        sys.exit(1)
sys.exit(0)
PYEOF
}

sigma_to_tau() {
    "$PYTHON_BIN" -c "import sys; s=float(sys.argv[1]); print(f'{0.5*(s**2):.12g}')" "$1"
}

# ==============================================================================
# 3. ETAPA 0: PAISAJE CRUDO DE RECOMPENSAS SOBRE CASSCF (siempre rápido, ~15s)
# ==============================================================================
SYS_TAGS_ARR=()
for tok in $SYSTEMS_LIST; do
    N_tok="${tok%%:*}"
    G_tok="${tok##*:}"
    SYS_TAGS_ARR+=("N${N_tok}_w${OMEGA}_g${G_tok}")
done

if [[ "$POSTPROCESS_ONLY" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
    log_msg "INFO" "Ejecutando Etapa 0: Paisaje numérico crudo (sin escalar) de recompensas..."
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu "$PYTHON_BIN" scripts/analyze_surgical_rl_ablation.py \
        --mode landscape \
        --base_out "$BASE_OUT_DIR" \
        --systems "${SYS_TAGS_ARR[@]}" \
        --formats "$PLOT_FORMATS" \
        --dpi "$PLOT_DPI" \
        > "${LOGS_DIR}/stage0_raw_reward_landscape.log" 2>&1 \
        && log_msg "INFO" "Etapa 0 completada -> ${CSV_DIR}/raw_reward_landscape_probe.csv" \
        || log_msg "WARN" "Etapa 0 presentó avisos (revisar ${LOGS_DIR}/stage0_raw_reward_landscape.log)"
fi

if [[ "$LANDSCAPE_ONLY" -eq 1 ]]; then
    log_msg "INFO" "Flag --landscape-only activo. Finalizando."
    exit 0
fi

if [[ "$POSTPROCESS_ONLY" -eq 1 ]]; then
    log_msg "INFO" "Flag --postprocess-only activo: generando tablas y figuras desde HDF5..."
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu "$PYTHON_BIN" scripts/analyze_surgical_rl_ablation.py \
        --mode postprocess \
        --base_out "$BASE_OUT_DIR" \
        --systems "${SYS_TAGS_ARR[@]}" \
        --formats "$PLOT_FORMATS" \
        --dpi "$PLOT_DPI" | tee -a "$ORCH_LOG"
    exit 0
fi

# ==============================================================================
# 4. CONSTRUCCIÓN DE LA MATRIZ QUIRÚRGICA (14 MODELOS x CADA SISTEMA)
# ==============================================================================
JOB_LABELS=()
JOB_N=()
JOB_CMDS=()
JOB_LOGS=()
JOB_H5=()

add_job() {
    local label="$1" n_val="$2" h5_path="$3" log_path="$4" cmd="$5"
    JOB_LABELS+=("$label")
    JOB_N+=("$n_val")
    JOB_H5+=("$h5_path")
    JOB_LOGS+=("$log_path")
    JOB_CMDS+=("$cmd")
}

for tok in $SYSTEMS_LIST; do
    N="${tok%%:*}"
    G="${tok##*:}"
    N_UP=$((N / 2))
    N_DN=$((N - N_UP))
    SYS_TAG="N${N}_w${OMEGA}_g${G}"

    NPZ_PATH="$(find_casscf_npz "$N" "$G" "$SYS_TAG" || true)"
    if [[ -z "$NPZ_PATH" || ! -f "$NPZ_PATH" ]]; then
        log_msg "ERROR" "No se encontró casscf_state.npz para ${SYS_TAG} en CASSCF_csv/. Saltando."
        continue
    fi

    read -r WIG_BASE WIG_STEP <<< "$(get_wigner_offsets "$NPZ_PATH" "$N" "$G")"
    ELOC_CHUNK=20000
    JIT_CHUNK=500
    SAVE_WB=64
    if [[ "$N" -ge 10 ]]; then
        ELOC_CHUNK=16
        JIT_CHUNK=250
        SAVE_WB=32
    elif [[ "$N" -ge 6 ]]; then
        ELOC_CHUNK=4096
        JIT_CHUNK=500
    fi

    # 1) CONTROLES CLÁSICOS EXTENDIDOS (MALA 1.0, 1.5; RWMH 1.5, 2.0, 2.71, 3.5)
    for sig in 1.0 1.5; do
        mkey="CTRL_MALA_sig${sig}"
        tau_m="$(sigma_to_tau "$sig")"
        out_dir="${RUNS_DIR}/${SYS_TAG}/${mkey}"
        h5="${out_dir}/run_bundle.h5"
        jlog="${LOGS_DIR}/jobs/${SYS_TAG}__${mkey}.log"
        cmd="${PYTHON_BIN} -u cli/run_1d.py"
        cmd+=" --n_elec ${N} --n_up ${N_UP} --n_dn ${N_DN} --omega ${OMEGA} --g ${G} --softening ${SOFTENING}"
        cmd+=" --ansatz_type casscf_npz --casscf_npz_path \"${NPZ_PATH}\" --no-casscf_trainable"
        cmd+=" --proposal_type mala --tau ${tau_m} --legacy_drift_factor --max_drift_clip 10.0"
        cmd+=" --batch_size ${N_WALKERS} --train_mode eval_only --seed ${SEED_BASE}"
        cmd+=" --init_mode ${EVAL_INIT_MODE} --init_offset_base ${WIG_BASE} --init_offset_step ${WIG_STEP}"
        cmd+=" --run_evaluation --n_eval_chains ${N_EVAL_CHAINS} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${MEASURE_STEPS}"
        cmd+=" --eval_init_mode ${EVAL_INIT_MODE} --jit_chunk_size ${JIT_CHUNK} --eloc_chunk_size ${ELOC_CHUNK}"
        cmd+=" --save_walkers_max_batch ${SAVE_WB} --save_production_energy_mode step_mean"
        cmd+=" --results_out_dir \"${out_dir}\" --run_name \"${SYS_TAG}__${mkey}\""
        cmd+=" --csv_collect_dir \"${CSV_DIR}/raw_runs\" --reference_casscf_npz \"${NPZ_PATH}\" --pipeline_stage surgical_ablation"
        add_job "${SYS_TAG}/${mkey}" "$N" "$h5" "$jlog" "$cmd"
    done

    for sig in 1.5 2.0 2.71 3.5; do
        mkey="CTRL_RWMH_sig${sig}"
        out_dir="${RUNS_DIR}/${SYS_TAG}/${mkey}"
        h5="${out_dir}/run_bundle.h5"
        jlog="${LOGS_DIR}/jobs/${SYS_TAG}__${mkey}.log"
        cmd="${PYTHON_BIN} -u cli/run_1d.py"
        cmd+=" --n_elec ${N} --n_up ${N_UP} --n_dn ${N_DN} --omega ${OMEGA} --g ${G} --softening ${SOFTENING}"
        cmd+=" --ansatz_type casscf_npz --casscf_npz_path \"${NPZ_PATH}\" --no-casscf_trainable"
        cmd+=" --proposal_type metropolis --rw_sigma ${sig}"
        cmd+=" --batch_size ${N_WALKERS} --train_mode eval_only --seed ${SEED_BASE}"
        cmd+=" --init_mode ${EVAL_INIT_MODE} --init_offset_base ${WIG_BASE} --init_offset_step ${WIG_STEP}"
        cmd+=" --run_evaluation --n_eval_chains ${N_EVAL_CHAINS} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${MEASURE_STEPS}"
        cmd+=" --eval_init_mode ${EVAL_INIT_MODE} --jit_chunk_size ${JIT_CHUNK} --eloc_chunk_size ${ELOC_CHUNK}"
        cmd+=" --save_walkers_max_batch ${SAVE_WB} --save_production_energy_mode step_mean"
        cmd+=" --results_out_dir \"${out_dir}\" --run_name \"${SYS_TAG}__${mkey}\""
        cmd+=" --csv_collect_dir \"${CSV_DIR}/raw_runs\" --reference_casscf_npz \"${NPZ_PATH}\" --pipeline_stage surgical_ablation"
        add_job "${SYS_TAG}/${mkey}" "$N" "$h5" "$jlog" "$cmd"
    done

    # 2) ABLACIÓN QUIRÚRGICA RL-MALA (8 variantes)
    # Formato: "MODEL_KEY|PROP_MODE|AMP|PENALTY|PER_E_FLAG|W_EXP|W_ENT|W_EXR|W_ESJD|CONF_W|OUT_W"
    RL_SPECS=(
        "RL_resMALA_noReg_cdlbStd|residual_mala|0.80|0.25|--no-cdlb_per_electron|1.0|1.0|1.0|0.0|0.0|0.0"
        "RL_resMALA_regSoft_cdlbStd|residual_mala|0.80|0.25|--no-cdlb_per_electron|1.0|1.0|1.0|0.0|0.10|0.15"
        "RL_fullGauss_noReg_cdlbStd|full_gaussian|0.80|0.25|--no-cdlb_per_electron|1.0|1.0|1.0|0.0|0.0|0.0"
        "RL_fullGauss_regSoft_cdlbStd|full_gaussian|0.80|0.25|--no-cdlb_per_electron|1.0|1.0|1.0|0.0|0.10|0.15"
        "RL_scaleOnly_regSoft_cdlbStd|scale_only|0.00|0.25|--no-cdlb_per_electron|1.0|1.0|1.0|0.0|0.10|0.0"
        "RL_fullGauss_reg_wBalanced|full_gaussian|0.50|1.00|--cdlb_per_electron|0.25|1.0|1.0|0.0|0.10|0.15"
        "RL_fullGauss_reg_wHybridESJD|full_gaussian|0.50|1.00|--cdlb_per_electron|0.25|0.50|0.25|1.0|0.10|0.15"
        "RL_resMALA_reg_wHybridESJD|residual_mala|0.50|1.00|--cdlb_per_electron|0.25|0.50|0.25|1.0|0.10|0.15"
    )

    for spec in "${RL_SPECS[@]}"; do
        IFS='|' read -r mkey pmode amp pen per_e_flag wexp went wexr wesjd confw outw <<< "$spec"
        out_dir="${RUNS_DIR}/${SYS_TAG}/${mkey}"
        h5="${out_dir}/run_bundle.h5"
        jlog="${LOGS_DIR}/jobs/${SYS_TAG}__${mkey}.log"
        cmd="${PYTHON_BIN} -u cli/run_1d.py"
        cmd+=" --n_elec ${N} --n_up ${N_UP} --n_dn ${N_DN} --omega ${OMEGA} --g ${G} --softening ${SOFTENING}"
        cmd+=" --ansatz_type casscf_npz --casscf_npz_path \"${NPZ_PATH}\" --no-casscf_trainable"
        cmd+=" --proposal_type neural_deepset --proposal_mode ${pmode}"
        cmd+=" --tau ${TAU_RL_BASE} --legacy_drift_factor --max_drift_clip 10.0"
        cmd+=" --actor_amplitude ${amp} --sigma_action_scale ${SIGMA_ACTION_SCALE}"
        cmd+=" --scale_clip_min ${SCALE_CLIP_MIN} --scale_clip_max ${SCALE_CLIP_MAX}"
        cmd+=" --parity_equivariant --unclip_sigma_action"
        cmd+=" --batch_size ${N_WALKERS} --n_burn_in ${RL_BURN_IN}"
        cmd+=" --init_mode ${RL_INIT_MODE} --init_offset_base ${WIG_BASE} --init_offset_step ${WIG_STEP}"
        cmd+=" --train_mode rl_only --train_steps ${RL_TRAIN_STEPS} --rl_algorithm td3 --seed ${SEED_BASE}"
        cmd+=" --reward_type cdlb --cdlb_exact_entropy ${per_e_flag}"
        cmd+=" --penalty_factor ${pen} --w_exploit ${wexp} --w_entropy ${went} --w_explore ${wexr} --w_esjd ${wesjd}"
        cmd+=" --confinement_weight ${confw} --outward_drift_penalty ${outw}"
        cmd+=" --lr_actor ${LR_ACTOR} --lr_critic ${LR_CRITIC}"
        cmd+=" --use_lr_scheduler --lr_scheduler_type cosine --lr_warmup_steps ${LR_WARMUP_STEPS} --lr_min_ratio ${LR_MIN_RATIO}"
        cmd+=" --use_reward_centering --rl_best_checkpoint"
        cmd+=" --rl_batch_size ${RL_BATCH_SIZE} --rl_replay_capacity ${RL_REPLAY_CAPACITY}"
        cmd+=" --n_log 50 --n_print 500"
        cmd+=" --run_evaluation --use_actor_in_eval --n_eval_chains ${N_EVAL_CHAINS} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${MEASURE_STEPS}"
        cmd+=" --eval_init_mode ${EVAL_INIT_MODE} --jit_chunk_size ${JIT_CHUNK} --eloc_chunk_size ${ELOC_CHUNK}"
        cmd+=" --save_walkers_max_batch ${SAVE_WB} --save_production_energy_mode step_mean"
        cmd+=" --results_out_dir \"${out_dir}\" --run_name \"${SYS_TAG}__${mkey}\""
        cmd+=" --csv_collect_dir \"${CSV_DIR}/raw_runs\" --reference_casscf_npz \"${NPZ_PATH}\" --pipeline_stage surgical_ablation"
        add_job "${SYS_TAG}/${mkey}" "$N" "$h5" "$jlog" "$cmd"
    done
done

TOTAL_JOBS="${#JOB_LABELS[@]}"
log_msg "INFO" "Cola construida: ${TOTAL_JOBS} jobs totales."

if [[ "$DRY_RUN" -eq 1 ]]; then
    for ((i = 0; i < TOTAL_JOBS; i++)); do
        printf '[DRY %02d/%02d] %-38s -> %s\n' "$((i + 1))" "$TOTAL_JOBS" "${JOB_LABELS[$i]}" "${JOB_CMDS[$i]}"
    done
    exit 0
fi

# ==============================================================================
# 5. MOTOR DE COLA MULTI-GPU CON PROTECCIÓN PARA N=10
# ==============================================================================
ACTIVE_PIDS=()
ACTIVE_GPUS=()
ACTIVE_NS=()
ACTIVE_LABELS=()
ACTIVE_LOGS=()

count_gpu_active() {
    local g="$1" c=0 i
    for ((i = 0; i < ${#ACTIVE_GPUS[@]}; i++)); do
        [[ "${ACTIVE_GPUS[$i]}" == "$g" ]] && c=$((c + 1))
    done
    echo "$c"
}

gpu_has_n10() {
    local g="$1" i
    for ((i = 0; i < ${#ACTIVE_GPUS[@]}; i++)); do
        if [[ "${ACTIVE_GPUS[$i]}" == "$g" && "${ACTIVE_NS[$i]}" -ge 10 ]]; then
            return 0
        fi
    done
    return 1
}

reap_finished() {
    local new_pids=() new_gpus=() new_ns=() new_lbls=() new_logs=()
    local i rc
    for ((i = 0; i < ${#ACTIVE_PIDS[@]}; i++)); do
        local pid_i="${ACTIVE_PIDS[$i]}"
        [[ -z "$pid_i" ]] && continue
        if kill -0 "$pid_i" 2>/dev/null; then
            new_pids+=("$pid_i")
            new_gpus+=("${ACTIVE_GPUS[$i]}")
            new_ns+=("${ACTIVE_NS[$i]}")
            new_lbls+=("${ACTIVE_LABELS[$i]}")
            new_logs+=("${ACTIVE_LOGS[$i]}")
        else
            wait "$pid_i"
            rc=$?
            if [[ "$rc" -eq 0 ]]; then
                log_msg "DONE" "[GPU ${ACTIVE_GPUS[$i]}] ${ACTIVE_LABELS[$i]} (exit=0)"
            else
                log_msg "ERROR" "[GPU ${ACTIVE_GPUS[$i]}] ${ACTIVE_LABELS[$i]} FALLÓ (exit=${rc}) -> ${ACTIVE_LOGS[$i]}"
                printf '%s | GPU=%s | %s | rc=%s | %s\n' "$(ts)" "${ACTIVE_GPUS[$i]}" "${ACTIVE_LABELS[$i]}" "$rc" "${ACTIVE_LOGS[$i]}" >> "$FAILED_LOG"
            fi
        fi
    done
    if [[ "${#new_pids[@]}" -gt 0 ]]; then
        ACTIVE_PIDS=("${new_pids[@]}")
        ACTIVE_GPUS=("${new_gpus[@]}")
        ACTIVE_NS=("${new_ns[@]}")
        ACTIVE_LABELS=("${new_lbls[@]}")
        ACTIVE_LOGS=("${new_logs[@]}")
    else
        ACTIVE_PIDS=()
        ACTIVE_GPUS=()
        ACTIVE_NS=()
        ACTIVE_LABELS=()
        ACTIVE_LOGS=()
    fi
}

SKIPPED=0
LAUNCHED=0

for ((idx = 0; idx < TOTAL_JOBS; idx++)); do
    lbl="${JOB_LABELS[$idx]}"
    n_cur="${JOB_N[$idx]}"
    h5_cur="${JOB_H5[$idx]}"
    log_cur="${JOB_LOGS[$idx]}"
    cmd_cur="${JOB_CMDS[$idx]}"

    if [[ "$FORCE_RERUN" -eq 0 ]] && is_bundle_complete "$h5_cur"; then
        SKIPPED=$((SKIPPED + 1))
        log_msg "SKIP" "($((idx + 1))/${TOTAL_JOBS}) ${lbl} ya completo."
        continue
    fi

    # Esperar slot libre en alguna GPU
    chosen_gpu=""
    while [[ -z "$chosen_gpu" ]]; do
        reap_finished
        for g in "${GPU_ARRAY[@]}"; do
            occ="$(count_gpu_active "$g")"
            if [[ "$n_cur" -ge 10 ]]; then
                if [[ "$occ" -lt "$N10_JOBS_PER_GPU" ]]; then
                    chosen_gpu="$g"
                    break
                fi
            else
                if ! gpu_has_n10 "$g" && [[ "$occ" -lt "$JOBS_PER_GPU" ]]; then
                    chosen_gpu="$g"
                    break
                fi
            fi
        done
        [[ -z "$chosen_gpu" ]] && sleep 3
    done

    mkdir -p "$(dirname "$h5_cur")"
    LAUNCHED=$((LAUNCHED + 1))
    log_msg "START" "($((idx + 1))/${TOTAL_JOBS}) [GPU ${chosen_gpu}] ${lbl}"
    if [[ "$chosen_gpu" == "cpu" ]]; then
        (CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu eval "$cmd_cur") > "$log_cur" 2>&1 &
    else
        (CUDA_VISIBLE_DEVICES="$chosen_gpu" eval "$cmd_cur") > "$log_cur" 2>&1 &
    fi
    pid=$!
    ACTIVE_PIDS+=("$pid")
    ACTIVE_GPUS+=("$chosen_gpu")
    ACTIVE_NS+=("$n_cur")
    ACTIVE_LABELS+=("$lbl")
    ACTIVE_LOGS+=("$log_cur")
done

while [[ "${#ACTIVE_PIDS[@]}" -gt 0 ]]; do
    reap_finished
    [[ "${#ACTIVE_PIDS[@]}" -gt 0 ]] && sleep 3
done

log_msg "INFO" "Ejecución finalizada: lanzados=${LAUNCHED}, omitidos=${SKIPPED}."

# ==============================================================================
# 6. POST-PROCESAMIENTO AUTOMÁTICO (CSVs + FIGURAS + DESCOMPOSICIÓN DE RECOMPENSAS)
# ==============================================================================
log_msg "INFO" "Iniciando post-procesamiento global del experimento quirúrgico..."
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu "$PYTHON_BIN" scripts/analyze_surgical_rl_ablation.py \
    --mode postprocess \
    --base_out "$BASE_OUT_DIR" \
    --systems "${SYS_TAGS_ARR[@]}" \
    --formats "$PLOT_FORMATS" \
    --dpi "$PLOT_DPI" \
    > "${LOGS_DIR}/postprocess_surgical.log" 2>&1 \
    && log_msg "INFO" "Post-procesamiento completado -> ${CSV_DIR}/ y ${FIG_DIR}/" \
    || log_msg "ERROR" "Post-procesamiento falló (ver ${LOGS_DIR}/postprocess_surgical.log)"

log_msg "INFO" "EXPERIMENTO QUIRÚRGICO FINALIZADO."
