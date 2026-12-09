#!/usr/bin/env python3
"""Regenera docs/assets/og_dashboard.jpg (imagen para compartir, 1200 x 630).

Captura la cabecera de docs/dashboard_executive.html con Chrome sin ventana:
título, veredictos de las hipótesis y las tres cifras de resultados. La tarjeta
"Guaranteed in CI" se oculta a propósito: el número de tests cambia con cada
commit y la imagen quedaría desactualizada. check_public_counts.py vigila esa
cifra en el texto de los dashboards, no en imágenes.

Uso:
    python scripts/make_og_image.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
PAGINA = REPO / "docs/dashboard_executive.html"
SALIDA = REPO / "docs/assets/og_dashboard.jpg"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
ANCHO, ALTO = 1200, 630
MAX_KB = 120

# Solo la cabecera, centrada en el lienzo; sin la tarjeta del número de tests
# ni el enlace de idioma.
CSS = """
main, footer, .lang { display: none !important; }
html, body, header { background: #fff !important; }
header { min-height: 630px; display: flex; align-items: center; border: 0; }
header > .wrap { width: 100%; }
.kpis { grid-template-columns: repeat(3, 1fr) !important; }
.kpis > .kpi:last-child { display: none !important; }
"""


def capturar(html: Path, destino: Path) -> None:
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
         "--force-device-scale-factor=1", "--force-prefers-reduced-motion",
         f"--window-size={ANCHO},{ALTO}", "--virtual-time-budget=4000",
         f"--screenshot={destino}", html.as_uri()],
        check=True, capture_output=True,
    )


def main() -> int:
    if not Path(CHROME).exists():
        print("No se encontró Google Chrome", file=sys.stderr)
        return 1
    html = PAGINA.read_text(encoding="utf-8")
    if 'class="kpi"' not in html or "Guaranteed in CI" not in html:
        print("La cabecera del dashboard cambió; revisar el CSS de este script", file=sys.stderr)
        return 1
    base = f'<base href="{PAGINA.parent.as_uri()}/">'
    html = html.replace('<html lang="en">', '<html lang="en" data-theme="light">', 1)
    html = html.replace("<head>", f"<head>{base}", 1)
    html = html.replace("</body>", f"<style>{CSS}</style></body>", 1)
    with tempfile.TemporaryDirectory() as tmp:
        copia = Path(tmp) / "og.html"
        copia.write_text(html, encoding="utf-8")
        captura = Path(tmp) / "og.png"
        capturar(copia, captura)
        imagen = Image.open(captura).convert("RGB")
    if imagen.size != (ANCHO, ALTO):
        imagen = imagen.crop((0, 0, ANCHO, ALTO))
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    imagen.save(SALIDA, "JPEG", quality=88, optimize=True, progressive=True)
    kb = SALIDA.stat().st_size / 1024
    print(f"{SALIDA.relative_to(REPO)}: {imagen.size[0]}x{imagen.size[1]}, {kb:.0f} KB")
    return 0 if kb < MAX_KB else 1


if __name__ == "__main__":
    raise SystemExit(main())
