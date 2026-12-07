#!/usr/bin/env bash
# ==============================================================================
# run_right_wing_exploration.sh
# ==============================================================================
# EXPLORACIÓN COMPACTA DEL ALA DERECHA (sigma > 1.0) + RL-MALA DESBLOQUEADO
#
# Diseñado como complemento rápido y directo de `results_prb1_definitive_production`
# (que cubrió sigma <= 1.0 y RL con techo conservador sigma_max = 1.20–1.55 a0):
#
#   1. Sistemas (8 sistemas por defecto):
#        N in {4, 6}  x  g in {0.5, 1.0, 3.0, 5.0}   (omega = 0.1, a = 0.1)
#   2. Controles clásicos en el ala derecha (7 modelos/sistema):
#        - MALA: sigma in {1.5, 2.0, 2.5}       [tau = sigma^2 / 2]
#          -> verifica congelamiento de espín + sesgo / sub-varianza near-nodal
#             y colapso definitivo de MALA al aumentar tau.
#        - RWMH: sigma in {1.5, 2.0, 2.71, 3.5}
#          -> mapea el mínimo y el rebote en "U" de D_KL^spin y tau_int(E).
#   3. RL-MALA desbloqueado SIN techo conservador (2 modelos/sistema):
#        - RL_resMALA_unlocked  (residual_mala, tau_0 = 0.10)
#        - RL_fullGauss_unlocked (full_gaussian, sin freno nodal fijo +tau_0*F_Q)
#      Ambos con:
#        * scale_clip_max = 2.50, sigma_action_scale = 2.50 -> sigma_max = 5.45 a0
#        * scale_clip_min = -0.35 -> sigma_min = 0.315 a0 (> 0.242 a0, impide
#          matemáticamente el colapso por entropía negativa de CDLB)
#        * actor_amplitude = 1.00, --parity_equivariant, --unclip_sigma_action
#        * regSoft validado en Baker (confinement_weight=0.10, outward_drift_penalty=0.15)
#        * cosine LR decay + reward centering + --no-rl_best_checkpoint (evita
#          la trampa del checkpoint temprano en paso 1,000)
#   4. Presupuesto de pasos calibrado empíricamente (3.1x–4.8x más rápido que PRB1):
#        - RL TD3: burn-in 1,000 + train 4,500 pasos (en Baker 6/6 regSoft
#          estabilizan en rama inward en pasos 3,500–4,000 y se aplanan tras 4,500)
#        - Evaluación MH congelada: 2 cadenas independientes x B = 128 caminantes,
#          eval_burn_in = 2,000, y pasos adaptativos según g:
#            * g <= 1.0 (0.5, 1.0): 15,000 sweeps/cadena (3.84M configs/modelo)
#            * g >= 3.0 (3.0, 5.0): 25,000 sweeps/cadena (6.40M configs/modelo)
#          (Sobrescribible con --measure-steps M y --eval-chains C.)
#
# Estimación de tiempo (72 jobs = 8 sistemas x 9 modelos):
#   - 3 GPUs x 2 jobs/GPU (6 slots, Ayler): ~2.5 - 3.5 horas
#   - 2 GPUs x 2 jobs/GPU (4 slots, Baker): ~3.5 - 5.0 horas
#
# Uso típico:
#   chmod +x run_right_wing_exploration.sh
#   nohup ./run_right_wing_exploration.sh --gpus "0 1 2" --jobs-per-gpu 2 \
#       > launch_right_wing.out 2>&1 &
#
# Pruebas rápidas / inspección:
#   ./run_right_wing_exploration.sh --dry-run
#   ./run_right_wing_exploration.sh --quick-test --systems "4:1.0"
#   ./run_right_wing_exploration.sh --postprocess-only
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
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_cache_right_wing_${USER:-rlvmc}"
mkdir -p "$MPLCONFIGDIR"

# ==============================================================================
# 1. CONFIGURACIÓN GENERAL
# ==============================================================================
BASE_OUT_DIR="${BASE_OUT_DIR:-results_right_wing_exploration}"
PRB1_REF_DIR="${PRB1_REF_DIR:-results_prb1_definitive_production}"
SYSTEMS_LIST="${SYSTEMS_LIST:-4:0.5 4:1.0 4:3.0 4:5.0 6:0.5 6:1.0 6:3.0 6:5.0}"
OMEGA="${OMEGA:-0.1}"
SOFTENING="${SOFTENING:-0.1}"

MALA_SIGMAS="${MALA_SIGMAS:-1.5 2.0 2.5}"
RWMH_SIGMAS="${RWMH_SIGMAS:-1.5 2.0 2.71 3.5}"

# Presupuesto calibrado por convergencia empírica
N_WALKERS="${N_WALKERS:-128}"
RL_BURN_IN="${RL_BURN_IN:-1000}"
RL_TRAIN_STEPS="${RL_TRAIN_STEPS:-4500}"
N_EVAL_CHAINS="${N_EVAL_CHAINS:-2}"
EVAL_BURN_IN="${EVAL_BURN_IN:-2000}"
MEASURE_STEPS_LOW_G="${MEASURE_STEPS_LOW_G:-15000}"    # g <= 1.5
MEASURE_STEPS_HIGH_G="${MEASURE_STEPS_HIGH_G:-25000}"  # g > 1.5
MEASURE_STEPS_FIXED=""                                  # si se pasa --measure-steps
SEED_BASE="${SEED_BASE:-42}"

RL_INIT_MODE="${RL_INIT_MODE:-randomized_wigner}"
EVAL_INIT_MODE="${EVAL_INIT_MODE:-spin_ordered_offset}"

# Hiperparámetros RL-MALA desbloqueado (sin techo conservador) + regSoft Baker
TAU_RL_BASE="${TAU_RL_BASE:-0.10}"             # sigma_base = sqrt(2*0.10) = 0.4472 a0
ACTOR_AMP="${ACTOR_AMP:-1.00}"                 # deriva neuronal libre hasta +-1.0 a0
SCALE_CLIP_MIN="${SCALE_CLIP_MIN:--0.35}"      # sigma_min = 0.315 a0 > 0.242 a0 (anti-colapso)
SCALE_CLIP_MAX="${SCALE_CLIP_MAX:-2.50}"       # sigma_max = 5.45 a0 (sin techo conservador)
SIGMA_ACTION_SCALE="${SIGMA_ACTION_SCALE:-2.50}"
PENALTY_FACTOR="${PENALTY_FACTOR:-0.25}"
CONF_WEIGHT="${CONF_WEIGHT:-0.10}"
OUTWARD_PENALTY="${OUTWARD_PENALTY:-0.15}"
LR_ACTOR="${LR_ACTOR:-1e-4}"
LR_CRITIC="${LR_CRITIC:-3e-4}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-300}"
LR_MIN_RATIO="${LR_MIN_RATIO:-0.05}"
RL_BATCH_SIZE="${RL_BATCH_SIZE:-256}"
RL_REPLAY_CAPACITY="${RL_REPLAY_CAPACITY:-100000}"

GPUS_ARG=""
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
DRY_RUN=0
QUICK_TEST=0
FORCE_RERUN=0
POSTPROCESS_ONLY=0
RUN_CLASSICAL=1
RUN_RL=1
PLOT_FORMATS="${PLOT_FORMATS:-pdf,png}"
PLOT_DPI="${PLOT_DPI:-300}"

usage() {
    cat <<'EOF'
Uso: ./run_right_wing_exploration.sh [opciones]

Opciones:
  --gpus "0 1 2"          GPUs a usar (auto-detecta con nvidia-smi si se omite).
  --jobs-per-gpu K        Jobs simultáneos por GPU (default: 2).
  --systems "4:0.5 ..."   Lista N:g (default: "4:0.5 4:1.0 4:3.0 4:5.0 6:0.5 6:1.0 6:3.0 6:5.0").
  --mala-sigmas "1.5 ..." Grilla MALA ala derecha (default: "1.5 2.0 2.5").
  --rwmh-sigmas "1.5 ..." Grilla RWMH ala derecha (default: "1.5 2.0 2.71 3.5").
  --out-dir DIR           Carpeta de resultados (default: results_right_wing_exploration).
  --train-steps T         Pasos TD3 de entrenamiento RL (default: 4500).
  --eval-chains C         Cadenas independientes de evaluación (default: 2).
  --eval-burn-in B        Burn-in MCMC por cadena (default: 2000).
  --measure-steps M       Fija M sweeps para TODOS los g (anula adaptativo 15k/25k).
  --rl-only               Solo corre los modelos RL-MALA desbloqueados.
  --classical-only        Solo corre MALA y RWMH del ala derecha.
  --quick-test            Prueba rápida de humo (120 pasos RL, 1x300 eval, B=32).
  --dry-run               Imprime la cola de comandos y tiempos estimados sin ejecutar.
  --force-rerun           Re-ejecuta aunque run_bundle.h5 ya esté completo.
  --postprocess-only      Solo corre análisis CSV + figuras fusionadas con PRB1.
  -h, --help              Muestra esta ayuda.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus) GPUS_ARG="$2"; shift 2 ;;
        --jobs-per-gpu) JOBS_PER_GPU="$2"; shift 2 ;;
        --systems) SYSTEMS_LIST="$2"; shift 2 ;;
        --mala-sigmas) MALA_SIGMAS="$2"; shift 2 ;;
        --rwmh-sigmas) RWMH_SIGMAS="$2"; shift 2 ;;
        --out-dir) BASE_OUT_DIR="$2"; shift 2 ;;
        --train-steps) RL_TRAIN_STEPS="$2"; shift 2 ;;
        --eval-chains) N_EVAL_CHAINS="$2"; shift 2 ;;
        --eval-burn-in) EVAL_BURN_IN="$2"; shift 2 ;;
        --measure-steps) MEASURE_STEPS_FIXED="$2"; shift 2 ;;
        --rl-only) RUN_CLASSICAL=0; RUN_RL=1; shift ;;
        --classical-only) RUN_CLASSICAL=1; RUN_RL=0; shift ;;
        --quick-test) QUICK_TEST=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --force-rerun) FORCE_RERUN=1; shift ;;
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
    MEASURE_STEPS_FIXED=300
    RL_BATCH_SIZE=64
    LR_WARMUP_STEPS=20
fi

CASSCF_DIR="${BASE_OUT_DIR}/casscf_refs"
RUNS_DIR="${BASE_OUT_DIR}/runs"
CSV_DIR="${BASE_OUT_DIR}/csv"
LOGS_DIR="${BASE_OUT_DIR}/logs"
FIG_DIR="${BASE_OUT_DIR}/figures"
mkdir -p "$CASSCF_DIR" "$RUNS_DIR" "$CSV_DIR/raw_runs" "$LOGS_DIR/jobs" "$FIG_DIR"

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
if [[ "$GPU_STR" == "cpu" ]]; then
    JOBS_PER_GPU=1
fi

SYS_TAGS_ARR=()
for tok in $SYSTEMS_LIST; do
    N_tok="${tok%%:*}"
    G_tok="${tok##*:}"
    SYS_TAGS_ARR+=("N${N_tok}_w${OMEGA}_g${G_tok}")
done

log_msg "INFO" "======================================================================"
log_msg "INFO" "EXPLORACIÓN ALA DERECHA (MALA/RWMH sigma>1.0) + RL-MALA DESBLOQUEADO"
log_msg "INFO" "======================================================================"
log_msg "INFO" "Python      : ${PYTHON_BIN}"
log_msg "INFO" "Salida      : ${BASE_OUT_DIR}"
log_msg "INFO" "Sistemas    : ${SYSTEMS_LIST} (omega=${OMEGA}, a=${SOFTENING})"
log_msg "INFO" "MALA sigmas : ${MALA_SIGMAS} | RWMH sigmas: ${RWMH_SIGMAS}"
log_msg "INFO" "RL unlocked : tau=${TAU_RL_BASE}, A=${ACTOR_AMP}, scale=[${SCALE_CLIP_MIN}, ${SCALE_CLIP_MAX}] (sigma_max=5.45 a0), regSoft=(${CONF_WEIGHT}, ${OUTWARD_PENALTY})"
log_msg "INFO" "Dispositivos: ${GPU_STR} (slots/GPU: ${JOBS_PER_GPU})"
if [[ -n "$MEASURE_STEPS_FIXED" ]]; then
    log_msg "INFO" "Pasos       : RL=${RL_TRAIN_STEPS} (burn=${RL_BURN_IN}) | Eval=${N_EVAL_CHAINS}x${MEASURE_STEPS_FIXED} (burn=${EVAL_BURN_IN}, B=${N_WALKERS})"
else
    log_msg "INFO" "Pasos       : RL=${RL_TRAIN_STEPS} (burn=${RL_BURN_IN}) | Eval=${N_EVAL_CHAINS}x(${MEASURE_STEPS_LOW_G} [g<=1.5] / ${MEASURE_STEPS_HIGH_G} [g>1.5]), burn=${EVAL_BURN_IN}, B=${N_WALKERS}"
fi

# ==============================================================================
# 2. UTILIDADES DE RESOLUCIÓN CASSCF, OFFSETS Y VALIDACIÓN HDF5
# ==============================================================================
find_casscf_npz() {
    local N="$1" G="$2" SYS_TAG="$3"
    local dst="${CASSCF_DIR}/${SYS_TAG}/casscf_state.npz"
    if [[ -f "$dst" ]]; then
        echo "$dst"
        return 0
    fi
    "$PYTHON_BIN" - "$N" "$G" "$SCRIPT_DIR" "$dst" "$PRB1_REF_DIR" <<'PYEOF'
import shutil, sys
from pathlib import Path

N, g = int(sys.argv[1]), float(sys.argv[2])
root = Path(sys.argv[3])
dst = Path(sys.argv[4])
prb1_dir = root / sys.argv[5]

g_variants = [f"{g:.1f}", f"{g:g}"]
cands = []
for folder in [prb1_dir / "casscf_refs", root / "CASSCF_csv"]:
    if not folder.exists():
        continue
    for p in sorted(folder.rglob("*.npz")):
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
# Dominio amplio para evitar truncamiento de picos externos (ej. N=6, g=5.0)
xmax = max(16.0, float(math.ceil(4.6 / math.sqrt(max(w, 0.01)) + 1.5 * math.sqrt(max(g, 0.0)) + 0.6 * max(N - 4, 0))))
ref = compute_exact_casscf_1body_density(npz, x_min=-xmax, x_max=xmax, n_grid=800)
xg = np.asarray(ref["x"], dtype=np.float64)
pt = np.asarray(ref["p_total"], dtype=np.float64)
x_rms = math.sqrt(max(float(np.sum((xg ** 2) * pt) * float(xg[1] - xg[0])), 0.25))
d_adj = round(float(max(0.65, min(x_rms * math.sqrt(12.0 / max(N * N - 1, 1)), 8.5))), 4)
base = round(-0.5 * float(N - 1) * d_adj, 4)
print(f"{base} {d_adj}")
PYEOF
}

is_bundle_complete() {
    local h5="$1"
    [[ -f "$h5" ]] || return 1
    "$PYTHON_BIN" - "$h5" <<'PYEOF' >/dev/null 2>&1
import sys, h5py, numpy as np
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

measure_steps_for_g() {
    local G="$1"
    if [[ -n "$MEASURE_STEPS_FIXED" ]]; then
        echo "$MEASURE_STEPS_FIXED"
        return 0
    fi
    "$PYTHON_BIN" -c "import sys; g=float(sys.argv[1]); print(sys.argv[2] if g <= 1.5 else sys.argv[3])" \
        "$G" "$MEASURE_STEPS_LOW_G" "$MEASURE_STEPS_HIGH_G"
}

if [[ "$POSTPROCESS_ONLY" -eq 1 ]]; then
    log_msg "INFO" "Flag --postprocess-only activo: generando tablas y figuras fusionadas..."
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu "$PYTHON_BIN" scripts/postprocess_right_wing_exploration.py \
        --base_out "$BASE_OUT_DIR" \
        --prb1_dir "$PRB1_REF_DIR" \
        --systems "${SYS_TAGS_ARR[@]}" \
        --formats "$PLOT_FORMATS" \
        --dpi "$PLOT_DPI" | tee -a "$ORCH_LOG"
    exit 0
fi

# ==============================================================================
# 3. CONSTRUCCIÓN DE LA COLA DE TRABAJOS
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

sys_idx=0
for tok in $SYSTEMS_LIST; do
    sys_idx=$((sys_idx + 1))
    N="${tok%%:*}"
    G="${tok##*:}"
    N_UP=$((N / 2))
    N_DN=$((N - N_UP))
    SYS_TAG="N${N}_w${OMEGA}_g${G}"
    SYS_SEED=$((SEED_BASE + N * 100 + sys_idx))

    NPZ_PATH="$(find_casscf_npz "$N" "$G" "$SYS_TAG" || true)"
    if [[ -z "$NPZ_PATH" || ! -f "$NPZ_PATH" ]]; then
        log_msg "ERROR" "No se encontró casscf_state.npz para ${SYS_TAG}. Saltando."
        continue
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        WIG_BASE="-5.0"
        WIG_STEP="2.5"
    else
        read -r WIG_BASE WIG_STEP <<< "$(get_wigner_offsets "$NPZ_PATH" "$N" "$G")"
    fi

    M_STEPS="$(measure_steps_for_g "$G")"
    ELOC_CHUNK=20000
    JIT_CHUNK=500
    SAVE_WB=64
    if [[ "$N" -ge 6 ]]; then
        ELOC_CHUNK=4096
        JIT_CHUNK=500
    fi

    # 3A. RL-MALA DESBLOQUEADO (primero en cola porque incluye entrenamiento TD3)
    if [[ "$RUN_RL" -eq 1 ]]; then
        RL_MODES=(
            "RL_resMALA_unlocked|residual_mala"
            "RL_fullGauss_unlocked|full_gaussian"
        )
        for spec in "${RL_MODES[@]}"; do
            IFS='|' read -r mkey pmode <<< "$spec"
            out_dir="${RUNS_DIR}/${SYS_TAG}/${mkey}"
            h5="${out_dir}/run_bundle.h5"
            jlog="${LOGS_DIR}/jobs/${SYS_TAG}__${mkey}.log"

            cmd="${PYTHON_BIN} -u cli/run_1d.py"
            cmd+=" --n_elec ${N} --n_up ${N_UP} --n_dn ${N_DN} --omega ${OMEGA} --g ${G} --softening ${SOFTENING}"
            cmd+=" --ansatz_type casscf_npz --casscf_npz_path \"${NPZ_PATH}\" --no-casscf_trainable"
            cmd+=" --proposal_type neural_deepset --proposal_mode ${pmode}"
            cmd+=" --tau ${TAU_RL_BASE} --legacy_drift_factor --max_drift_clip 10.0"
            cmd+=" --actor_amplitude ${ACTOR_AMP} --sigma_action_scale ${SIGMA_ACTION_SCALE}"
            cmd+=" --scale_clip_min ${SCALE_CLIP_MIN} --scale_clip_max ${SCALE_CLIP_MAX}"
            cmd+=" --parity_equivariant --unclip_sigma_action"
            cmd+=" --batch_size ${N_WALKERS} --n_burn_in ${RL_BURN_IN}"
            cmd+=" --init_mode ${RL_INIT_MODE} --init_offset_base ${WIG_BASE} --init_offset_step ${WIG_STEP}"
            cmd+=" --train_mode rl_only --train_steps ${RL_TRAIN_STEPS} --rl_algorithm td3 --seed ${SYS_SEED}"
            cmd+=" --reward_type cdlb --cdlb_exact_entropy --no-cdlb_per_electron"
            cmd+=" --penalty_factor ${PENALTY_FACTOR} --w_exploit 1.0 --w_entropy 1.0 --w_explore 1.0 --w_esjd 0.0"
            cmd+=" --confinement_weight ${CONF_WEIGHT} --outward_drift_penalty ${OUTWARD_PENALTY}"
            cmd+=" --lr_actor ${LR_ACTOR} --lr_critic ${LR_CRITIC}"
            cmd+=" --use_lr_scheduler --lr_scheduler_type cosine --lr_warmup_steps ${LR_WARMUP_STEPS} --lr_min_ratio ${LR_MIN_RATIO}"
            cmd+=" --use_reward_centering --no-rl_best_checkpoint"
            cmd+=" --rl_batch_size ${RL_BATCH_SIZE} --rl_replay_capacity ${RL_REPLAY_CAPACITY}"
            cmd+=" --n_log 50 --n_print 500"
            cmd+=" --run_evaluation --use_actor_in_eval --n_eval_chains ${N_EVAL_CHAINS} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${M_STEPS}"
            cmd+=" --eval_init_mode ${EVAL_INIT_MODE} --jit_chunk_size ${JIT_CHUNK} --eloc_chunk_size ${ELOC_CHUNK}"
            cmd+=" --save_walkers_max_batch ${SAVE_WB} --save_production_energy_mode step_mean --no-export_legacy_files"
            cmd+=" --results_out_dir \"${out_dir}\" --run_name \"${SYS_TAG}__${mkey}\""
            cmd+=" --csv_collect_dir \"${CSV_DIR}/raw_runs\" --reference_casscf_npz \"${NPZ_PATH}\" --pipeline_stage right_wing_exploration"
            add_job "${SYS_TAG}/${mkey} (${N_EVAL_CHAINS}x${M_STEPS})" "$N" "$h5" "$jlog" "$cmd"
        done
    fi

    # 3B. CONTROLES CLÁSICOS EN EL ALA DERECHA (MALA & RWMH)
    if [[ "$RUN_CLASSICAL" -eq 1 ]]; then
        for sig in $MALA_SIGMAS; do
            mkey="MALA_sig${sig}"
            tau_m="$(sigma_to_tau "$sig")"
            out_dir="${RUNS_DIR}/${SYS_TAG}/${mkey}"
            h5="${out_dir}/run_bundle.h5"
            jlog="${LOGS_DIR}/jobs/${SYS_TAG}__${mkey}.log"

            cmd="${PYTHON_BIN} -u cli/run_1d.py"
            cmd+=" --n_elec ${N} --n_up ${N_UP} --n_dn ${N_DN} --omega ${OMEGA} --g ${G} --softening ${SOFTENING}"
            cmd+=" --ansatz_type casscf_npz --casscf_npz_path \"${NPZ_PATH}\" --no-casscf_trainable"
            cmd+=" --proposal_type mala --tau ${tau_m} --legacy_drift_factor --max_drift_clip 10.0"
            cmd+=" --batch_size ${N_WALKERS} --train_mode eval_only --seed ${SYS_SEED}"
            cmd+=" --init_mode ${EVAL_INIT_MODE} --init_offset_base ${WIG_BASE} --init_offset_step ${WIG_STEP}"
            cmd+=" --run_evaluation --n_eval_chains ${N_EVAL_CHAINS} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${M_STEPS}"
            cmd+=" --eval_init_mode ${EVAL_INIT_MODE} --jit_chunk_size ${JIT_CHUNK} --eloc_chunk_size ${ELOC_CHUNK}"
            cmd+=" --save_walkers_max_batch ${SAVE_WB} --save_production_energy_mode step_mean --no-export_legacy_files"
            cmd+=" --results_out_dir \"${out_dir}\" --run_name \"${SYS_TAG}__${mkey}\""
            cmd+=" --csv_collect_dir \"${CSV_DIR}/raw_runs\" --reference_casscf_npz \"${NPZ_PATH}\" --pipeline_stage right_wing_exploration"
            add_job "${SYS_TAG}/${mkey} (${N_EVAL_CHAINS}x${M_STEPS})" "$N" "$h5" "$jlog" "$cmd"
        done

        for sig in $RWMH_SIGMAS; do
            mkey="RWMH_sig${sig}"
            out_dir="${RUNS_DIR}/${SYS_TAG}/${mkey}"
            h5="${out_dir}/run_bundle.h5"
            jlog="${LOGS_DIR}/jobs/${SYS_TAG}__${mkey}.log"

            cmd="${PYTHON_BIN} -u cli/run_1d.py"
            cmd+=" --n_elec ${N} --n_up ${N_UP} --n_dn ${N_DN} --omega ${OMEGA} --g ${G} --softening ${SOFTENING}"
            cmd+=" --ansatz_type casscf_npz --casscf_npz_path \"${NPZ_PATH}\" --no-casscf_trainable"
            cmd+=" --proposal_type metropolis --rw_sigma ${sig}"
            cmd+=" --batch_size ${N_WALKERS} --train_mode eval_only --seed ${SYS_SEED}"
            cmd+=" --init_mode ${EVAL_INIT_MODE} --init_offset_base ${WIG_BASE} --init_offset_step ${WIG_STEP}"
            cmd+=" --run_evaluation --n_eval_chains ${N_EVAL_CHAINS} --eval_burn_in ${EVAL_BURN_IN} --measure_steps ${M_STEPS}"
            cmd+=" --eval_init_mode ${EVAL_INIT_MODE} --jit_chunk_size ${JIT_CHUNK} --eloc_chunk_size ${ELOC_CHUNK}"
            cmd+=" --save_walkers_max_batch ${SAVE_WB} --save_production_energy_mode step_mean --no-export_legacy_files"
            cmd+=" --results_out_dir \"${out_dir}\" --run_name \"${SYS_TAG}__${mkey}\""
            cmd+=" --csv_collect_dir \"${CSV_DIR}/raw_runs\" --reference_casscf_npz \"${NPZ_PATH}\" --pipeline_stage right_wing_exploration"
            add_job "${SYS_TAG}/${mkey} (${N_EVAL_CHAINS}x${M_STEPS})" "$N" "$h5" "$jlog" "$cmd"
        done
    fi
done

TOTAL_JOBS="${#JOB_LABELS[@]}"
log_msg "INFO" "Cola construida: ${TOTAL_JOBS} jobs totales."

if [[ "$DRY_RUN" -eq 1 ]]; then
    for ((i = 0; i < TOTAL_JOBS; i++)); do
        printf '[DRY %02d/%02d] %-46s -> %s\n' "$((i + 1))" "$TOTAL_JOBS" "${JOB_LABELS[$i]}" "${JOB_CMDS[$i]}"
    done
    exit 0
fi

# ==============================================================================
# 4. MOTOR DE COLA MULTI-GPU
# ==============================================================================
ACTIVE_PIDS=()
ACTIVE_GPUS=()
ACTIVE_LABELS=()
ACTIVE_LOGS=()

count_gpu_active() {
    local g="$1" c=0 i
    for ((i = 0; i < ${#ACTIVE_GPUS[@]}; i++)); do
        [[ "${ACTIVE_GPUS[$i]}" == "$g" ]] && c=$((c + 1))
    done
    echo "$c"
}

reap_finished() {
    local new_pids=() new_gpus=() new_lbls=() new_logs=()
    local i rc
    for ((i = 0; i < ${#ACTIVE_PIDS[@]}; i++)); do
        local pid_i="${ACTIVE_PIDS[$i]}"
        [[ -z "$pid_i" ]] && continue
        if kill -0 "$pid_i" 2>/dev/null; then
            new_pids+=("$pid_i")
            new_gpus+=("${ACTIVE_GPUS[$i]}")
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
        ACTIVE_LABELS=("${new_lbls[@]}")
        ACTIVE_LOGS=("${new_logs[@]}")
    else
        ACTIVE_PIDS=()
        ACTIVE_GPUS=()
        ACTIVE_LABELS=()
        ACTIVE_LOGS=()
    fi
}

SKIPPED=0
LAUNCHED=0

for ((idx = 0; idx < TOTAL_JOBS; idx++)); do
    lbl="${JOB_LABELS[$idx]}"
    h5_cur="${JOB_H5[$idx]}"
    log_cur="${JOB_LOGS[$idx]}"
    cmd_cur="${JOB_CMDS[$idx]}"

    if [[ "$FORCE_RERUN" -eq 0 ]] && is_bundle_complete "$h5_cur"; then
        SKIPPED=$((SKIPPED + 1))
        log_msg "SKIP" "($((idx + 1))/${TOTAL_JOBS}) ${lbl} ya completo."
        continue
    fi

    chosen_gpu=""
    while [[ -z "$chosen_gpu" ]]; do
        reap_finished
        for g in "${GPU_ARRAY[@]}"; do
            occ="$(count_gpu_active "$g")"
            if [[ "$occ" -lt "$JOBS_PER_GPU" ]]; then
                chosen_gpu="$g"
                break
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
    ACTIVE_LABELS+=("$lbl")
    ACTIVE_LOGS+=("$log_cur")
done

while [[ "${#ACTIVE_PIDS[@]}" -gt 0 ]]; do
    reap_finished
    [[ "${#ACTIVE_PIDS[@]}" -gt 0 ]] && sleep 3
done

log_msg "INFO" "Ejecución finalizada: lanzados=${LAUNCHED}, omitidos=${SKIPPED}."

# ==============================================================================
# 5. POST-PROCESAMIENTO AUTOMÁTICO Y FUSIÓN CON PRB1 (sigma <= 1.0)
# ==============================================================================
log_msg "INFO" "Iniciando post-procesamiento y fusión con ${PRB1_REF_DIR}..."
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu "$PYTHON_BIN" scripts/postprocess_right_wing_exploration.py \
    --base_out "$BASE_OUT_DIR" \
    --prb1_dir "$PRB1_REF_DIR" \
    --systems "${SYS_TAGS_ARR[@]}" \
    --formats "$PLOT_FORMATS" \
    --dpi "$PLOT_DPI" \
    > "${LOGS_DIR}/postprocess_right_wing.log" 2>&1 \
    && log_msg "INFO" "Post-procesamiento completado -> ${CSV_DIR}/ y ${FIG_DIR}/" \
    || log_msg "ERROR" "Post-procesamiento falló (revisar ${LOGS_DIR}/postprocess_right_wing.log)"

log_msg "INFO" "EXPLORACIÓN ALA DERECHA FINALIZADA."
