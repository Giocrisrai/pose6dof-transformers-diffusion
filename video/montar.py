"""Sirve la página que dibuja el video, recibe el resultado y escribe el MP4.

    python video/montar.py SALIDA.mp4      # y abrir http://127.0.0.1:8440/

Usa las grabaciones de `video/recordings/`, así que no hace falta el simulador.
Necesita ffmpeg y un navegador con WebCodecs (Chrome, Edge o Brave).
"""
from __future__ import annotations

import subprocess
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

AQUI = Path(__file__).resolve().parent
PUERTO = 8440
FPS = 60


class Video:
    """El video crudo, con los trozos en orden aunque lleguen desordenados."""

    def __init__(self, archivo: Path) -> None:
        self.candado = threading.Lock()
        self.espera: dict[int, bytes] = {}
        self.siguiente = 0
        self.hecho = threading.Event()
        self.salida = archivo.open("wb")

    def poner(self, n: int, total: int, trozo: bytes) -> None:
        with self.candado:
            self.espera[n] = trozo
            while self.siguiente in self.espera:
                self.salida.write(self.espera.pop(self.siguiente))
                self.siguiente += 1
            if self.siguiente == total and not self.hecho.is_set():
                self.salida.close()
                self.hecho.set()


class Manejador(SimpleHTTPRequestHandler):
    def __init__(self, *args, video: Video, **kwargs) -> None:
        self.video = video
        super().__init__(*args, directory=str(AQUI), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self) -> None:
        trozo = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        # Solo la propia página puede escribir, no otra web abierta en el navegador.
        propio = self.headers.get("Origin") == f"http://127.0.0.1:{PUERTO}"
        partes = self.path.strip("/").split("/")
        if not propio or len(partes) != 3 or partes[0] != "chunk":
            self.send_error(403)
            return
        self.video.poner(int(partes[1]), int(partes[2]), trozo)
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *_: object) -> None:
        pass


def main(salida: Path) -> None:
    crudo = salida.with_suffix(".h264")
    video = Video(crudo)
    servidor = ThreadingHTTPServer(("127.0.0.1", PUERTO), partial(Manejador, video=video))
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    print(f"Abre http://127.0.0.1:{PUERTO}/ y espera", flush=True)
    video.hecho.wait()
    servidor.shutdown()
    print("Cuadros recibidos; comprimiendo", flush=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "h264", "-framerate", str(FPS), "-i", str(crudo),
         "-c:v", "libx264", "-preset", "medium", "-crf", "25", "-maxrate", "6M", "-bufsize", "12M",
         "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
         "-color_primaries", "bt709", "-color_trc", "bt709",
         "-movflags", "+faststart", str(salida)],
        check=True,
    )
    crudo.unlink()
    print("video", salida, salida.stat().st_size // 1024, "kB", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
