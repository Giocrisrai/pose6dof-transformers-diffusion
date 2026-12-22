#!/bin/bash
# =============================================================
# Descarga los datasets simulados de la Diffusion Policy (sim_pick_v1 … v9clut)
# desde Hugging Face y verifica cada archivo con SHA-256.
#
# Dataset: https://huggingface.co/datasets/giocrisrai/pose6dof-sim-pick
# Uso:     bash scripts/download_sim_datasets.sh [version ...]
#          bash scripts/download_sim_datasets.sh                 # todas (~10.3 GB)
#          bash scripts/download_sim_datasets.sh sim_pick_v3     # solo Iter 3 (~2.5 GB)
# Requiere huggingface_hub (`hf`), o uv (`uvx`) para usarlo sin instalar.
# =============================================================

set -euo pipefail

REPO_ID="giocrisrai/pose6dof-sim-pick"
# Revisión fija: exactamente los archivos usados en la tesis.
REVISION="e7d905baa484534ce7f6ecabe20cfcf82e7b1f80"

cd "$(dirname "$0")/.."
DATA_DIR="data/datasets"
mkdir -p "${DATA_DIR}"

if command -v hf >/dev/null 2>&1; then
    HF=(hf)
elif command -v uvx >/dev/null 2>&1; then
    HF=(uvx --from huggingface_hub hf)
else
    echo "Falta 'hf' (pip install huggingface_hub) o 'uvx' (uv)." >&2
    exit 1
fi

INCLUDE=(--include "SHA256SUMS")
if [ "$#" -eq 0 ]; then
    INCLUDE+=(--include "sim_pick_v*/*.pt")
else
    for v in "$@"; do INCLUDE+=(--include "${v}/*.pt"); done
fi

"${HF[@]}" download "${REPO_ID}" --repo-type dataset --revision "${REVISION}" \
    --local-dir "${DATA_DIR}" "${INCLUDE[@]}"

echo ""
echo "=== Verificando SHA-256 ==="
cd "${DATA_DIR}"
# Solo las líneas de los archivos presentes (permite descargar versiones sueltas).
while read -r sum file; do
    [ -f "${file}" ] && echo "${sum}  ${file}"
done < SHA256SUMS | shasum -a 256 -c -
echo "Listo: datasets en ${DATA_DIR}/"
