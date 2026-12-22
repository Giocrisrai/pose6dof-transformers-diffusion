#!/bin/bash
# =============================================================
# Download BOP datasets for TFM evaluation
# Usage: bash scripts/download_datasets.sh [tless|ycbv|all]
# =============================================================

set -e

DATA_DIR="data/datasets"
mkdir -p "${DATA_DIR}"

HF_BASE="https://huggingface.co/datasets/bop-benchmark"

# Revisiones fijas de los repos de Hugging Face (verificadas 2026-12-17) y
# SHA-256 de cada zip: garantiza que se descargan exactamente los mismos datos
# usados en la tesis. T-LESS: CC BY 4.0 · YCB-Video: MIT (según bop-benchmark).
REV_TLESS="5fd309a04476a842d93abfb584fba9ee7caecdf1"
REV_YCBV="5c2c4aa229800355648cd268040aa814f8dc94f0"

sha256_de() {
    case "$1" in
        tless_base.zip)                echo dd70ca884b7c471a530a952f70c5ab2c212f3d2c2f371be86397442b97d70a7e ;;
        tless_models.zip)              echo 6a29c59766b8d2af05e62e71739f0ca7243ad81bc3c7f9a24925504a8cb37928 ;;
        tless_test_primesense_all.zip) echo ee2cbf634158cf940383247b45ab663cd6bd9dbe79e45f90eabd79aed5a04f9c ;;
        ycbv_base.zip)                 echo 98440f8bd403100b21cf11a6729fabe8b3d5ce714472edc57a18b7f1fcd4bb18 ;;
        ycbv_models.zip)               echo 1e517a9b513cadb8eaf406ac3ce3c5f1d6fc4a80161c866b4e2a73d13de5e554 ;;
        ycbv_test_all.zip)             echo fea2ab5f18aba1857acd320827cec10d9dbf258e4940ea4b52f5dd51cb2356a7 ;;
    esac
}

# fetch <dataset> <revision> <archivo> <destino>: descarga (reanudable) y verifica SHA-256.
fetch() {
    local ds="$1" rev="$2" f="$3" dst="$4"
    curl -L -C - --fail -o "${dst}/${f}" "${HF_BASE}/${ds}/resolve/${rev}/${f}"
    echo "$(sha256_de "$f")  ${dst}/${f}" | shasum -a 256 -c -
}

download_tless() {
    echo "=== Downloading T-LESS ==="
    local DIR="${DATA_DIR}/tless"
    mkdir -p "${DIR}"

    echo "  [1/3] Base (camera, GT annotations)..."
    fetch tless "${REV_TLESS}" tless_base.zip "${DIR}"

    echo "  [2/3] 3D Models..."
    fetch tless "${REV_TLESS}" tless_models.zip "${DIR}"

    echo "  [3/3] Test images (Primesense)..."
    fetch tless "${REV_TLESS}" tless_test_primesense_all.zip "${DIR}"

    echo "  Extracting..."
    cd "${DIR}"
    unzip -qo tless_base.zip
    unzip -qo tless_models.zip
    unzip -qo tless_test_primesense_all.zip
    # BOP zips pueden extraer en subcarpeta <name>/ ; aplanar para que test_targets_bop19.json
    # y camera.json queden en la raiz del dataset (donde el loader los busca).
    if [ -d "tless" ] && [ -f "tless/test_targets_bop19.json" ] && [ ! -f "test_targets_bop19.json" ]; then
        cp -f tless/test_targets_bop19.json . 2>/dev/null || true
        cp -f tless/camera*.json . 2>/dev/null || true
    fi
    cd -

    echo "  ✓ T-LESS ready"
}

download_ycbv() {
    echo "=== Downloading YCB-Video ==="
    local DIR="${DATA_DIR}/ycbv"
    mkdir -p "${DIR}"

    echo "  [1/3] Base (camera, GT annotations)..."
    fetch ycbv "${REV_YCBV}" ycbv_base.zip "${DIR}"

    echo "  [2/3] 3D Models..."
    fetch ycbv "${REV_YCBV}" ycbv_models.zip "${DIR}"

    echo "  [3/3] Test images..."
    fetch ycbv "${REV_YCBV}" ycbv_test_all.zip "${DIR}"

    echo "  Extracting..."
    cd "${DIR}"
    unzip -qo ycbv_base.zip
    unzip -qo ycbv_models.zip
    unzip -qo ycbv_test_all.zip
    # Aplanar subcarpeta ycbv/ si el zip la creo.
    if [ -d "ycbv" ] && [ -f "ycbv/test_targets_bop19.json" ] && [ ! -f "test_targets_bop19.json" ]; then
        cp -f ycbv/test_targets_bop19.json . 2>/dev/null || true
        cp -f ycbv/camera*.json . 2>/dev/null || true
    fi
    cd -

    echo "  ✓ YCB-Video ready"
}

case "${1:-all}" in
    tless) download_tless ;;
    ycbv)  download_ycbv ;;
    all)
        download_tless
        download_ycbv
        ;;
    *)
        echo "Usage: $0 [tless|ycbv|all]"
        exit 1
        ;;
esac

echo ""
echo "=== Verifying datasets ==="
cd "$(dirname "$0")/.."
source .venv/bin/activate 2>/dev/null || true
python -m src.utils.dataset_loader "${DATA_DIR}/tless" test
python -m src.utils.dataset_loader "${DATA_DIR}/ycbv" test
echo "Done!"
