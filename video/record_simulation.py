"""Graba un pick-and-place de CoppeliaSim como geometría y movimiento, no como imagen.

El simulador decide todo lo que se mueve (cinemática inversa, control de las
articulaciones, caída de la pieza); aquí se guarda la pose de cada cuerpo en cada
paso y su malla. Con eso, `video/` lo dibuja después a la resolución que haga falta.

    coppeliaSim -h                                   # en otra terminal
    python video/record_simulation.py SALIDA

Escribe `SALIDA/bracket.json` y `SALIDA/objects.json`.
"""
from __future__ import annotations

import json
import logging
import sys
import tempfile
from pathlib import Path

import trimesh

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.simulation import pick_sequence as ps  # noqa: E402
from src.simulation.coppeliasim_bridge import CoppeliaSimBridge  # noqa: E402

BRACKET = REPO / "experiments/results/exp27_text_to_cad/assets/test_bracket.stl"


class PickError(RuntimeError):
    """El agarre no fue válido: un video de eso mostraría algo que no ocurrió."""


def meshes(sim, handle: int) -> list[dict]:
    """Las piezas visibles de un cuerpo, en su propio sistema de referencia."""
    parts = []
    for index in range(1000):
        try:
            viz = sim.getShapeViz(handle, index)
        except Exception:
            break
        if not viz or not viz.get("vertices"):
            break
        parts.append({
            "vertices": [round(float(v), 5) for v in viz["vertices"]],
            "indices": [int(i) for i in viz["indices"]],
            "color": [round(float(c), 3) for c in viz["colors"][:3]],
        })
    return parts


def visible(sim, handle: int) -> bool:
    return bool(sim.getObjectInt32Param(handle, sim.objintparam_visible))


class Phases(logging.Handler):
    """Las fases que anuncia `run_pick_sequence`, con el paso en que empiezan."""

    def __init__(self, frames: list) -> None:
        super().__init__(logging.INFO)
        self.frames, self.found = frames, []

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage().strip()
        if text.startswith("→"):
            self.found.append([len(self.frames), text[1:].split("(")[0].strip()])


def record(bridge: CoppeliaSimBridge, target: str, out: Path) -> None:
    sim = bridge.sim
    handles = [h for h in sim.getObjectsInTree(sim.handle_scene, sim.object_shape_type) if visible(sim, h)]
    bodies = [{"name": sim.getObjectAlias(h, 2), "parts": meshes(sim, h)} for h in handles]
    if not any(b["parts"] for b in bodies):
        raise SystemExit("El simulador no devolvió ninguna malla")

    frames: list[list[float]] = []
    times: list[float] = []

    def capture(_bridge, _dir, _index) -> None:
        times.append(round(float(sim.getSimulationTime()), 4))
        frames.append([round(float(v), 5) for h in handles for v in sim.getObjectPose(h, -1)])

    phases = Phases(frames)
    ps.logger.addHandler(phases)
    ps.logger.setLevel(logging.INFO)
    original, ps._capture_frame = ps._capture_frame, capture
    try:
        result = ps.run_pick_sequence(bridge, None, target_object=target)
    finally:
        ps._capture_frame = original
        ps.logger.removeHandler(phases)

    good = result.grasp_plausible and result.deposit_plausible and result.ik_converged
    if not good:  # se guarda aparte, solo para ver qué pasó
        out = out.with_name(f"{out.stem}_rechazado.json")
    out.write_text(json.dumps({
        "bodies": bodies, "times": times, "poses": frames, "phases": phases.found, "target": target,
        "result": {
            "grasp_proximity_cm": round(result.tip_grasp_proximity_m * 100, 2),
            "deposit_error_cm": round(result.deposit_error_m * 100, 1),
            "moved_cm": round(result.obj_moved_m * 100, 1),
        },
    }))
    if not good:
        raise PickError(f"{target}: el pick no salió bien ({out.name}): {result}")
    print(f"{out.name}: {len(frames)} pasos, {times[-1]:.1f} s simulados, {len(bodies)} cuerpos, "
          f"{phases.found}, distancia al agarrar {result.tip_grasp_proximity_m * 100:.2f} cm", flush=True)


def add_bracket(sim) -> str:
    """La escuadra en L de la exploración 27, en el lugar de `/object_1` dentro de la bandeja.

    La exploración 27 la puso en (-0.05, -0.22) porque se midió con la escena
    reguardada en junio de 2026, con el brazo en otra postura (exploración 15). Con la
    escena restaurada ese punto queda a 29 cm de la pinza; el de la bandeja es el que
    mide 0.8 cm en `pick_battery`.
    """
    place = sim.getObjectPosition(sim.getObject("/object_1"), -1)
    for i in range(1, 6):
        h = sim.getObject(f"/object_{i}", {"noError": True})
        if h != -1:
            sim.removeObjects([h])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "bracket.obj")
        trimesh.load(BRACKET).export(path)
        h = sim.importShape(0, str(path), 0, 0.0001, 0.001)
    sim.setObjectAlias(h, "bracket_t2c")
    sim.setObjectInt32Param(h, sim.shapeintparam_static, 0)
    sim.setObjectInt32Param(h, sim.shapeintparam_respondable, 1)
    sim.computeMassAndInertia(h, 2700)
    sim.setObjectColor(h, 0, sim.colorcomponent_ambient_diffuse, [0.85, 0.15, 0.10])
    sim.setObjectPosition(h, -1, [place[0], place[1], place[2] + 0.005])
    sim.setObjectOrientation(h, -1, [0.0, 0.0, 0.4])
    return "/bracket_t2c"


def main(folder: str) -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    with CoppeliaSimBridge() as bridge:
        for name in ("objects", "bracket"):
            bridge.set_stepping(True)
            bridge.load_scene(REPO / "data/scenes/bin_base.ttt")
            target = add_bracket(bridge.sim) if name == "bracket" else "/object_1"
            try:
                record(bridge, target, out / f"{name}.json")
            except PickError as error:
                failed.append(name)
                print(error, flush=True)
    if failed:
        raise SystemExit(f"Sin grabar: {', '.join(failed)}")


if __name__ == "__main__":
    main(sys.argv[1])
