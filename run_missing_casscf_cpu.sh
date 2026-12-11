#!/usr/bin/env bash
# ==============================================================================
# run_missing_casscf_cpu.sh
# ==============================================================================
# Genera en CPU pura (CUDA_VISIBLE_DEVICES="", cero uso de GPU/VRAM) las
# referencias CASSCF faltantes, completamente seguro en paralelo con corridas GPU.
#
# Por defecto genera N=2 (g = 0.1, 0.5, 1.0, 2.0, 3.0, 5.0) con hiperparámetros
# seguros del asesor (n_basis=36, quad=100, c0-a4; ~2-3 min totales en CPU).
# Opcionalmente (--include-n10-lowg) genera N=10 g=0.1, 0.5 (n_core=3, a5, b=48).
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

OUT_ROOT="${OUT_ROOT:-results_prb_final_closure_91226/casscf_refs}"
THREADS="${THREADS:-4}"
INCLUDE_N10_LOWG=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-root) OUT_ROOT="$2"; shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --include-n10-lowg) INCLUDE_N10_LOWG=1; shift ;;
        *) echo "Uso: $0 [--out-root DIR] [--threads 4] [--include-n10-lowg]"; exit 1 ;;
    esac
done

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_cache_casscf_cpu"
mkdir -p "$OUT_ROOT" "$MPLCONFIGDIR"

echo "[CASSCF-CPU] Iniciando en CPU pura (threads=${THREADS}, CUDA_VISIBLE_DEVICES='') -> ${OUT_ROOT}"

for g in 0.1 0.5 1.0 2.0 3.0 5.0; do
    dest="${OUT_ROOT}/N2_w0.1_g${g}"
    if [[ -f "${dest}/casscf_state.npz" ]]; then
        echo "[SKIP] N2_w0.1_g${g} ya existe."
        continue
    fi
    echo "[RUN ] N=2, g=${g} (b=36, quad=100, c0-a4)..."
    "$PYTHON_BIN" -u cli/run_casscf_1d.py \
        --n_elec 2 --omega 0.1 --g "$g" --softening 0.1 \
        --outdir "$dest"
done

if [[ "$INCLUDE_N10_LOWG" -eq 1 ]]; then
    for g in 0.1 0.5; do
        dest="${OUT_ROOT}/N10_w0.1_g${g}"
        if [[ -f "${dest}/casscf_state.npz" ]]; then
            echo "[SKIP] N10_w0.1_g${g} ya existe."
            continue
        fi
        echo "[RUN ] N=10, g=${g} (n_core=3, n_active=5, b=48, quad=140)..."
        "$PYTHON_BIN" -u cli/run_casscf_1d.py \
            --n_elec 10 --omega 0.1 --g "$g" --softening 0.1 \
            --n_core 3 --n_active_orbitals 5 --n_basis 48 --quadrature_order 140 \
            --outdir "$dest"
    done
fi

echo "[DONE] Todas las referencias CASSCF solicitadas están listas en ${OUT_ROOT}."
