"""Pruebas sin red del script de descarga de pesos."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "download_drive_assets", RAIZ / "scripts" / "download_drive_assets.py"
    )
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    monkeypatch.setattr(modulo, "REPO_ROOT", tmp_path)
    for nombre in modulo.GROUPS["foundationpose"]:
        monkeypatch.setitem(modulo.ASSETS[nombre], "size_bytes", 8)
    return modulo


def simular_gdown(monkeypatch, contenido):
    """Sustituye gdown; contenido None imita una descarga que no crea archivo."""

    def download(id, output, quiet):  # noqa: A002
        if contenido is not None:
            Path(output).write_bytes(contenido)

    monkeypatch.setitem(sys.modules, "gdown", types.SimpleNamespace(download=download))


def test_descarga_correcta(script, monkeypatch):
    simular_gdown(monkeypatch, b"12345678")
    assert script.download_asset("foundationpose_scorer")


@pytest.mark.parametrize("contenido", [b"<html>", None])
def test_descarga_mala_falla_y_sugiere_fuente_oficial(script, monkeypatch, capsys, contenido):
    simular_gdown(monkeypatch, contenido)
    assert not script.download_asset("foundationpose_refiner")
    assert script.FP_OFICIAL in capsys.readouterr().out


def test_archivo_existente_incompleto_no_se_acepta(script, tmp_path):
    destino = tmp_path / script.ASSETS["foundationpose_scorer"]["dest"]
    destino.parent.mkdir(parents=True)
    destino.write_bytes(b"123")
    assert not script.download_asset("foundationpose_scorer")
    assert destino.read_bytes() == b"123"


def test_checkpoints_estan_en_el_repositorio(script):
    for nombre in script.GROUPS["checkpoints"]:
        assert (RAIZ / script.ASSETS[nombre]["dest"]).is_file()
        assert "git checkout" in script.sugerencia(nombre)


def test_sin_descargas_pendientes_no_exige_gdown(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "REPO_ROOT", RAIZ)
    monkeypatch.setitem(sys.modules, "gdown", None)
    monkeypatch.setattr(sys, "argv", ["download_drive_assets.py", "--what", "checkpoints"])
    script.main()
    assert "completo" in capsys.readouterr().out
