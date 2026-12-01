#!/usr/bin/env python3
"""Descarga reproducible de pesos y predicciones desde Google Drive.

Uso:
    python scripts/download_drive_assets.py [--what foundationpose|checkpoints|all]

Requiere `gdown`:
    pip install gdown

Los pesos de FoundationPose se descargan de la carpeta oficial enlazada en el
README de NVlabs/FoundationPose, no de una copia propia. Son de NVIDIA y su
licencia solo permite uso no comercial (investigación o evaluación).

Las predicciones (`checkpoints`) ya están versionadas en el repositorio: el
script las omite si existen. Sus IDs apuntan al Drive del autor del TFM y no
son públicos; si faltan, se recuperan con `git checkout -- <ruta>`.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FP_OFICIAL = "https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i"
FP_LICENCIA = "https://github.com/NVlabs/FoundationPose/blob/main/LICENSE"

# ─── Manifest de assets en Drive ──────────────────────────────────
ASSETS: dict = {
    "foundationpose_scorer": {
        "drive_id": "1Zdjnkn4EHOI5_k08apofwRgTjWpai4E4",
        "dest": "data/models/foundationpose/2024-01-11-20-02-45/model_best.pth",
        "size_mb": 181.4,
        "size_bytes": 190_229_389,
        "description": "FoundationPose scorer (Wen et al., 2024)",
    },
    "foundationpose_refiner": {
        "drive_id": "1E9FPB5WFIBMLrOJqZLpoVOK4Mjzrrxhv",
        "dest": "data/models/foundationpose/2023-10-28-18-33-37/model_best.pth",
        "size_mb": 65.1,
        "size_bytes": 68_220_109,
        "description": "FoundationPose refiner (Wen et al., 2024)",
    },
    "fp_checkpoint_ycbv": {
        "drive_id": "1iTKcleHqU5QTyR9Y69FmzDiiDIDMyBXx",
        "dest": "experiments/checkpoints/fp_ycbv_checkpoint.json",
        "size_mb": 0.4,
        "description": "Predicciones FP YCB-V (run 2026-04-27, 1098 instancias)",
    },
    "fp_checkpoint_tless": {
        "drive_id": "1ppPRkiB1ERIqsireVVyyQFy_sAfetwo7",
        "dest": "experiments/checkpoints/fp_tless_checkpoint.json",
        "size_mb": 0.4,
        "description": "Predicciones FP T-LESS (run 2026-04-27, 1012 instancias)",
    },
}

GROUPS = {
    "foundationpose": ["foundationpose_scorer", "foundationpose_refiner"],
    "checkpoints": ["fp_checkpoint_ycbv", "fp_checkpoint_tless"],
    "all": list(ASSETS.keys()),
}


def ensure_gdown():
    try:
        import gdown  # noqa: F401
    except ImportError:
        print("[setup] instalando gdown ...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown>=5.2"])
        except subprocess.CalledProcessError:
            # Los entornos creados con uv no traen pip.
            sys.exit("[!] No se pudo instalar gdown. Prueba: uv pip install 'gdown>=5.2'")


def verificar_tamano(asset: dict, ruta: Path) -> None:
    """Lanza ValueError si el archivo no tiene el tamaño exacto esperado."""
    esperado = asset.get("size_bytes")
    real = ruta.stat().st_size
    if esperado is not None and real != esperado:
        raise ValueError(
            f"tamaño inesperado en {ruta}: {real} bytes (se esperaban {esperado}); "
            "bórralo y vuelve a descargarlo"
        )


def sugerencia(name: str) -> str:
    """Indica cómo conseguir a mano un asset que no se pudo descargar."""
    if name in GROUPS["foundationpose"]:
        return f"descarga manual desde la carpeta oficial de NVIDIA: {FP_OFICIAL}"
    return f"está versionado en el repositorio: git checkout -- {ASSETS[name]['dest']}"


def download_asset(name: str) -> bool:
    asset = ASSETS[name]
    dest = REPO_ROOT / asset["dest"]
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        try:
            verificar_tamano(asset, dest)
        except ValueError as e:
            print(f"  [error] {name}: {e}")
            return False
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"  [skip] {name}: ya existe ({size_mb:.1f} MB) en {dest.relative_to(REPO_ROOT)}")
        return True

    import gdown
    url = f"https://drive.google.com/uc?id={asset['drive_id']}"
    print(f"  [download] {name} ({asset['size_mb']} MB) ...")
    print(f"    desde: {url}")
    print(f"    hacia: {dest.relative_to(REPO_ROOT)}")
    try:
        # Por `id` y sin `fuzzy`: gdown 6 retiró esa opción.
        gdown.download(id=asset["drive_id"], output=str(dest), quiet=False)
        verificar_tamano(asset, dest)
        actual_mb = dest.stat().st_size / (1024 * 1024)
        print(f"    OK: {actual_mb:.1f} MB descargados")
        return True
    except Exception as e:
        print(f"    FALLO: {e}")
        print(f"    Sugerencia: {sugerencia(name)}")
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--what",
        choices=list(GROUPS.keys()),
        default="all",
        help="Qué descargar (default: all)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Listar assets disponibles sin descargar",
    )
    args = parser.parse_args()

    if args.list:
        print(f"Manifest de assets ({len(ASSETS)} entradas):")
        for name, a in ASSETS.items():
            print(f"  - {name}: {a['size_mb']} MB — {a['description']}")
            print(f"      → {a['dest']}")
        return

    targets = GROUPS[args.what]
    print(f"[download_drive_assets] descargando grupo '{args.what}' ({len(targets)} assets)...")
    if set(targets) & set(GROUPS["foundationpose"]):
        print(f"[licencia] pesos FoundationPose de NVIDIA, solo uso no comercial: {FP_LICENCIA}")
    if any(not (REPO_ROOT / ASSETS[n]["dest"]).exists() for n in targets):
        ensure_gdown()

    failed = []
    for name in targets:
        if not download_asset(name):
            failed.append(name)

    print()
    if failed:
        print(f"[!] {len(failed)} fallo(s): {failed}")
        sys.exit(1)
    print(f"[OK] grupo '{args.what}' descargado completo.")


if __name__ == "__main__":
    main()
