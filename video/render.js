/**
 * Dibuja el video de la tesis a partir de lo que grabó `record_simulation.py`.
 *
 * El movimiento es el del simulador: aquí no se anima ningún cuerpo, solo se
 * interpola entre dos pasos grabados. El tiempo lo pone el número de cuadro y no el
 * reloj, así que salen 60 cuadros por segundo exactos aunque dibujar tarde más.
 *
 *   /            renderiza el video entero y lo manda a `montar.py`
 *   /?at=12.5    dibuja solo ese segundo, para revisarlo
 */
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";

const FPS = 60;
const STEP_S = 0.05; // paso del simulador
const W = 2560, H = 1440;

// ── Guion: comienzo de cada escena, en segundos ─────────────────────────────
const T = { title: 0, how: 6, pick: 24, results: 54, bracket: 66, limits: 85, run: 96, end: 106, total: 111 };
const PICK_SPEED = 1.5, BRACKET_SPEED = 2.4;

const status = document.querySelector("#status");
const out = document.querySelector("#out");
const g = out.getContext("2d");
g.scale(2, 2); // se compone en puntos de 1280x720

const ease = (x) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
const shown = (s, a, b, d = 0.5) => ease((s - a) / d) * ease((b - s) / d);
const mix = (a, b, t) => a + (b - a) * t;

// ── Escena 3D ───────────────────────────────────────────────────────────────
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setSize(W, H, false);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;

const scene = new THREE.Scene();
const BACK = new THREE.Color("#0b121d");
scene.background = BACK;
scene.fog = new THREE.Fog(BACK, 2.6, 5.5);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.42;
const camera = new THREE.PerspectiveCamera(34, W / H, 0.02, 30);
camera.up.set(0, 0, 1);

const key = new THREE.DirectionalLight("#fff1df", 3.1);
key.position.set(1.3, -1.9, 2.6);
key.target.position.set(0.05, -0.15, 0.2);
key.castShadow = true;
key.shadow.mapSize.set(4096, 4096);
Object.assign(key.shadow.camera, { left: -1.1, right: 1.1, top: 1.1, bottom: -1.1, near: 0.5, far: 6 });
key.shadow.bias = -0.0002;
key.shadow.normalBias = 0.004;
key.shadow.radius = 5;
const rim = new THREE.DirectionalLight("#5aa9ff", 1.5);
rim.position.set(-2, 1.6, 1.4);
scene.add(key, key.target, rim);

const floor = new THREE.Mesh(
  new THREE.CircleGeometry(9, 96),
  new THREE.MeshStandardMaterial({ color: "#1a2433", roughness: 0.62, metalness: 0.1 })
);
floor.receiveShadow = true;
scene.add(floor);
const grid = new THREE.GridHelper(8, 80, "#3a516e", "#26364b");
grid.rotation.x = Math.PI / 2;
grid.position.z = 0.0006;
grid.material.transparent = true;
grid.material.opacity = 0.4;
scene.add(grid);

function outline(x, y, side, color) {
  const h = side / 2;
  const shape = new THREE.Shape([[-h, -h], [h, -h], [h, h], [-h, h]].map((p) => new THREE.Vector2(...p)));
  const i = h - 0.004;
  shape.holes.push(new THREE.Path([[-i, -i], [-i, i], [i, i], [i, -i]].map((p) => new THREE.Vector2(...p))));
  const mesh = new THREE.Mesh(new THREE.ShapeGeometry(shape), new THREE.MeshBasicMaterial({ color }));
  mesh.position.set(x, y, 0.0012);
  scene.add(mesh);
}
outline(0.46, -0.1, 0.3, "#d9a35c"); // huella de la bandeja en la escena
outline(-0.3, -0.3, 0.2, "#5fe0c4"); // objetivo del depósito

const PALETTE = { object_1: "#e5372f", object_2: "#2fb765", object_3: "#2f6fe0", object_4: "#b9c1cc", object_5: "#f0bd2c", bracket_t2c: "#e5482f" };

async function load(name) {
  const file = await fetch(`recordings/${name}.json.gz`);
  const text = await new Response(file.body.pipeThrough(new DecompressionStream("gzip"))).text();
  const rec = JSON.parse(text);
  const group = new THREE.Group();
  group.visible = false;
  const bodies = rec.bodies.map(({ name: path, parts }) => {
    const body = new THREE.Group();
    const own = PALETTE[path.slice(1)];
    if (!path.startsWith("/Floor") && path !== "/bin") for (const part of parts) {
      let geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(part.vertices, 3));
      geo.setIndex(part.indices);
      geo = toCreasedNormals(geo, 0.6);
      const color = new THREE.Color();
      if (own) color.set(own); else color.setRGB(...part.color, THREE.SRGBColorSpace);
      const mesh = new THREE.Mesh(geo, new THREE.MeshPhysicalMaterial({
        color, side: THREE.DoubleSide,
        roughness: own ? 0.42 : 0.34, metalness: own ? 0.05 : 0.35,
        clearcoat: own ? 0.35 : 0.5, clearcoatRoughness: 0.3,
      }));
      mesh.castShadow = mesh.receiveShadow = true;
      body.add(mesh);
    }
    group.add(body);
    return body;
  });
  scene.add(group);
  const index = (end) => rec.bodies.findIndex((b) => b.name.endsWith(end));
  const target = index(rec.target);
  const tips = [index("leftLink/leftLink1_visible"), index("rightLink/rightLink1_visible")];
  const a = new THREE.Vector3(), b = new THREE.Vector3(), qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
  const read = (step, i, p, q) => {
    const v = rec.poses[step], k = i * 7;
    p.set(v[k], v[k + 1], v[k + 2]);
    q?.set(v[k + 3], v[k + 4], v[k + 5], v[k + 6]);
  };
  const last = rec.poses.length - 1;
  /** Coloca todos los cuerpos en el instante simulado `t`. */
  const pose = (t) => {
    const x = Math.min(last, Math.max(0, t / STEP_S)), s0 = Math.floor(x), s1 = Math.min(last, s0 + 1);
    bodies.forEach((body, i) => {
      read(s0, i, a, qa); read(s1, i, b, qb);
      body.position.lerpVectors(a, b, x - s0);
      body.quaternion.slerpQuaternions(qa, qb, x - s0);
    });
  };
  // Recorrido de la pinza: punto medio entre las puntas de los dos dedos.
  const path = rec.poses.map((_, s) => {
    read(s, tips[0], a); read(s, tips[1], b);
    return a.clone().add(b).multiplyScalar(0.5);
  });
  // Fracción de la longitud ya recorrida en cada paso, hasta soltar la pieza: la línea se
  // dibuja por longitud, así que con el tiempo a secas se adelantaría a la pinza.
  const until = 720, along = [0];
  for (let s = 1; s < until; s++) along.push(along[s - 1] + path[s].distanceTo(path[s - 1]));
  const travelled = (t) => {
    const x = Math.min(until - 1, Math.max(0, t / STEP_S)), s0 = Math.floor(x), s1 = Math.min(until - 1, s0 + 1);
    return mix(along[s0], along[s1], x - s0) / along[until - 1];
  };
  return { rec, group, bodies, target: bodies[target], pose, path, travelled };
}

/** Línea gruesa que se puede dibujar hasta un punto. */
function ribbon(points, color, radius = 0.0022, opacity = 1) {
  const clean = points.filter((p, i) => i === 0 || p.distanceTo(points[i - 1]) > 0.0008);
  const curve = new THREE.CatmullRomCurve3(clean);
  const segments = 500, radial = 8;
  const mesh = new THREE.Mesh(
    new THREE.TubeGeometry(curve, segments, radius, radial),
    new THREE.MeshBasicMaterial({ color, transparent: true, opacity, toneMapped: false })
  );
  mesh.visible = false;
  scene.add(mesh);
  mesh.upTo = (f) => {
    mesh.visible = f > 0.001;
    mesh.geometry.setDrawRange(0, Math.floor(segments * Math.min(1, f)) * radial * 6);
  };
  return mesh;
}

function axes(length) {
  const group = new THREE.Group();
  [["#ff5a52", [1, 0, 0]], ["#51e07c", [0, 1, 0]], ["#4f9bff", [0, 0, 1]]].forEach(([color, d]) => {
    const material = new THREE.MeshBasicMaterial({ color, toneMapped: false, depthTest: false, transparent: true });
    const dir = new THREE.Vector3(...d), turn = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.0016, 0.0016, length, 12), material);
    const tip = new THREE.Mesh(new THREE.ConeGeometry(0.005, 0.015, 20), material);
    rod.quaternion.copy(turn); tip.quaternion.copy(turn);
    rod.position.copy(dir).multiplyScalar(length / 2);
    tip.position.copy(dir).multiplyScalar(length);
    rod.renderOrder = tip.renderOrder = 5;
    group.add(rod, tip);
  });
  group.visible = false;
  scene.add(group);
  return group;
}

/** Generador con semilla: el video sale igual cada vez. */
function seeded(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ── Texto en pantalla ───────────────────────────────────────────────────────
const FONT = '-apple-system, "SF Pro Display", Inter, system-ui, sans-serif';
const MONO = 'ui-monospace, "SF Mono", Menlo, monospace';
const TEAL = "#5fe0c4", SOFT = "#cfd9e6";
function text(str, x, y, size, { weight = 500, color = "#f2f5fa", align = "left", font = FONT } = {}) {
  g.font = `${weight} ${size}px ${font}`;
  g.fillStyle = color;
  g.textAlign = align;
  g.fillText(str, x, y);
}
function panel(x, y, w, h, fill = "rgba(10,16,26,0.84)") {
  g.beginPath();
  g.roundRect(x, y, w, h, 14);
  g.fillStyle = fill;
  g.fill();
  g.strokeStyle = "rgba(160,190,220,0.22)";
  g.lineWidth = 1;
  g.stroke();
}
function veil(alpha) { g.fillStyle = `rgba(7,11,18,${alpha})`; g.fillRect(0, 0, 1280, 720); }
function fade(alpha, draw) {
  if (alpha <= 0) return;
  g.save(); g.globalAlpha = alpha; draw(); g.restore();
}
function caption(lines) {
  g.font = `500 25px ${FONT}`;
  const w = Math.max(...lines.map((l) => g.measureText(l).width)) + 56, h = 20 + lines.length * 34;
  panel(640 - w / 2, 34, w, h);
  lines.forEach((l, i) => text(l, 640, 70 + i * 34, 25, { align: "center" }));
}
function note(str) {
  g.font = `500 14px ${FONT}`;
  const w = g.measureText(str).width + 32;
  panel(640 - w / 2, 682, w, 28);
  text(str, 640, 701, 14, { align: "center", color: "#e1eaf5" });
}

const HOW = [
  ["1", "See", "A camera reads colour and depth", "over the parts."],
  ["2", "Estimate", "FoundationPose, a Transformer, finds", "where the part is and how it is turned."],
  ["3", "Plan", "A diffusion model turns random noise", "into a path for the gripper."],
  ["4", "Pick", "Inverse kinematics moves the six joints", "along that path."],
];
const HOW_S = 4.5;
const PHASES = ["Approach", "Descend", "Grasp", "Lift", "Deposit", "Release", "Home"];
const PHASE_TEXT = [
  "The arm moves 30 cm above the part.",
  "It goes down to the part.",
  "The gripper closes and the part is attached to it.",
  "The part is lifted clear of its neighbours.",
  "The arm carries it to the drop area.",
  "The part is released and falls under gravity.",
  "The arm goes back to its start position.",
];
const RESULTS = [
  ["0.908", "AUC ADD-S on YCB-V", "pose accuracy, 1 is perfect"],
  ["0.957", "AUC ADD-S on T-LESS", "industrial parts without texture"],
  ["6.3–6.7 s", "full cycle, p95", "goal: under 10 seconds"],
  ["3.9 ms", "to plan a path, median", "after the thesis; 118 ms before"],
];
const LIMITS = [
  ["Simulation only.", "No real robot has run this yet."],
  ["The grasp is not physical.", "The part is attached to the gripper; finger friction is not simulated."],
  ["This recording follows waypoints.", "It uses the true part pose, not the two learned models."],
  ["One goal was only partly met.", "In the thesis, planning took 118 ms against a 50 ms goal."],
];
const COMMANDS = [
  "git clone https://github.com/Giocrisrai/pose6dof-transformers-diffusion",
  "cd pose6dof-transformers-diffusion",
  "docker compose -f docker/docker-compose.yml up api",
];

function stepper(rec, t) {
  const step = t / STEP_S;
  let now = 0;
  rec.phases.forEach(([start], i) => { if (step >= start) now = i; });
  PHASES.forEach((name, i) => {
    const x = 92 + i * 158;
    panel(x, 622, 148, 42, i === now ? "rgba(34,110,98,0.95)" : "rgba(10,16,26,0.84)");
    text(name, x + 74, 649, 18, { align: "center", weight: i === now ? 650 : 500, color: i <= now ? "#f2f5fa" : "#8c9bb0" });
  });
  return now;
}
function readouts(rec, now) {
  const rows = [[now >= 2, "GRIPPER TO PART, AT GRASP", `${rec.result.grasp_proximity_cm.toFixed(1)} cm`],
                [now >= 6, "PART TO DROP TARGET", `${rec.result.deposit_error_cm.toFixed(1)} cm`]];
  rows.forEach(([ready, label, value], i) => {
    if (!ready) return;
    panel(1000, 128 + i * 88, 248, 76);
    text(label, 1020, 154 + i * 88, 12.5, { weight: 650, color: TEAL });
    text(value, 1020, 188 + i * 88, 27, { weight: 650 });
  });
}

function overlay(s, takes) {
  fade(shown(s, 0.3, T.how), () => {
    veil(0.42);
    text("Teaching a robot to pick parts from a bin", 640, 322, 56, { weight: 700, align: "center" });
    text("6-DoF pose estimation with Transformers and diffusion models", 640, 374, 28, { align: "center", color: SOFT });
    text("MSc thesis · Giocrisrai Godoy Bonillo and José Miguel Carrasco · UNIR 2026", 640, 418, 20, { align: "center", color: SOFT });
  });
  HOW.forEach(([n, title, one, two], i) => {
    const a = T.how + i * HOW_S;
    fade(shown(s, a, a + HOW_S, 0.4), () => {
      panel(56, 484, 520, 158, "rgba(10,16,26,0.9)");
      text(n, 84, 548, 44, { weight: 700, color: TEAL });
      text(title, 126, 547, 38, { weight: 680 });
      text(one, 84, 590, 22, { color: SOFT });
      text(two, 84, 620, 22, { color: SOFT });
    });
  });
  fade(shown(s, T.how, T.how + 4 * HOW_S), () => note("Illustration of the method on the recorded scene"));

  fade(shown(s, T.pick, T.results), () => {
    const { rec } = takes.objects, now = stepper(rec, (s - T.pick) * PICK_SPEED);
    caption([PHASE_TEXT[now]]);
    readouts(rec, now);
    note(`CoppeliaSim recording, ${PICK_SPEED}× speed`);
  });
  fade(shown(s, T.results, T.bracket), () => {
    veil(0.66);
    text("Results", 640, 150, 50, { weight: 700, align: "center" });
    RESULTS.forEach(([big, one, two], i) => fade(ease((s - T.results - 0.5 - i * 0.7) / 0.5), () => {
      const x = 52 + i * 298;
      panel(x, 210, 282, 178, "rgba(14,22,35,0.92)");
      text(big, x + 24, 280, 46, { weight: 700, color: TEAL });
      text(one, x + 24, 326, 21, { weight: 600 });
      text(two, x + 24, 358, 17, { color: SOFT });
    }));
    fade(ease((s - T.results - 4) / 0.6), () => {
      text("Pick-and-place with random shapes and colours: 36% → 92% in simulation", 640, 470, 25, { align: "center", weight: 600 });
      text("after the thesis, by releasing parts gently into a tray · 88% with other parts around · 25 picks each", 640, 508, 21, { align: "center", color: SOFT });
    });
  });
  fade(shown(s, T.bracket, T.limits), () => {
    const { rec } = takes.bracket, now = stepper(rec, (s - T.bracket) * BRACKET_SPEED);
    caption(["The same cycle with an L-shaped bracket"]);
    readouts(rec, now);
    note(`CoppeliaSim recording, ${BRACKET_SPEED}× speed`);
  });
  fade(shown(s, T.limits, T.run), () => {
    veil(0.7);
    text("What this does not show", 640, 150, 50, { weight: 700, align: "center" });
    LIMITS.forEach(([one, two], i) => fade(ease((s - T.limits - 0.5 - i * 0.9) / 0.5), () => {
      panel(170, 200 + i * 98, 940, 84, "rgba(14,22,35,0.92)");
      text(one, 200, 236 + i * 98, 24, { weight: 650 });
      text(two, 200, 266 + i * 98, 20, { color: SOFT });
    }));
  });
  fade(shown(s, T.run, T.end), () => {
    veil(0.7);
    text("Run it", 640, 160, 50, { weight: 700, align: "center" });
    panel(150, 206, 980, 196, "rgba(8,12,20,0.95)");
    COMMANDS.forEach((c, i) => fade(ease((s - T.run - 0.6 - i * 0.8) / 0.4), () => {
      text("$", 186, 264 + i * 50, 21, { font: MONO, color: TEAL });
      text(c, 212, 264 + i * 50, 21, { font: MONO });
    }));
    fade(ease((s - T.run - 3.2) / 0.5), () => {
      text("Dashboard at http://localhost:8000 · no GPU and no simulator needed", 640, 466, 25, { align: "center" });
      text("How this video was recorded and drawn: the video/ folder of the repository", 640, 508, 21, { align: "center", color: SOFT });
    });
  });
  fade(ease((s - T.end) / 0.6), () => {
    veil(0.62);
    text("6-DoF pose for robotic bin picking", 640, 306, 52, { weight: 700, align: "center" });
    text("github.com/Giocrisrai/pose6dof-transformers-diffusion", 640, 360, 27, { align: "center", color: TEAL });
    text("DOI 10.5281/zenodo.24719056 · MIT license · giocrisrai.com", 640, 402, 21, { align: "center", color: SOFT });
  });
  fade(1 - ease(s / 0.6), () => veil(1));
  fade(ease((s - T.total + 0.6) / 0.55), () => veil(1));
}

// ── Cámara: [segundo, posición, a dónde mira] ───────────────────────────────
const SHOTS = [
  [0, [1.75, -1.55, 0.95], [0.08, -0.15, 0.42]],
  [6, [1.55, -1.75, 0.85], [0.1, -0.15, 0.4]],
  [7.8, [0.95, -0.72, 0.42], [0.42, -0.08, 0.03]],
  [10.5, [0.88, -0.68, 0.36], [0.42, -0.08, 0.02]],
  [12.2, [0.76, -0.5, 0.24], [0.43, -0.1, 0.0]],
  [15, [0.72, -0.53, 0.25], [0.43, -0.1, 0.0]],
  [16.8, [1.25, -1.75, 0.85], [0.02, -0.2, 0.34]],
  [24, [1.45, -1.5, 0.75], [0.12, -0.15, 0.36]],
  [31, [1.25, -1.0, 0.45], [0.32, -0.12, 0.2]],
  [36, [1.02, -0.86, 0.34], [0.4, -0.1, 0.1]],
  [41, [1.2, -1.3, 0.55], [0.22, -0.15, 0.24]],
  [46, [0.45, -1.75, 0.6], [-0.08, -0.22, 0.25]],
  [54, [0.2, -1.85, 0.8], [-0.05, -0.2, 0.35]],
  [66, [1.35, -1.4, 0.6], [0.18, -0.13, 0.3]],
  [72.5, [0.98, -0.86, 0.36], [0.4, -0.1, 0.1]],
  [76, [1.15, -1.35, 0.55], [0.18, -0.15, 0.24]],
  [80, [0.35, -1.6, 0.5], [-0.12, -0.22, 0.2]],
  [85, [0.1, -1.8, 0.75], [-0.05, -0.2, 0.32]],
  [111, [-0.9, -1.75, 0.9], [0, -0.15, 0.35]],
];
function aim(s) {
  let i = SHOTS.findIndex(([t]) => t > s);
  i = i < 0 ? SHOTS.length - 1 : i;
  const [t0, p0, c0] = SHOTS[i - 1], [t1, p1, c1] = SHOTS[i];
  const k = ease((s - t0) / (t1 - t0));
  camera.position.set(...p0.map((v, n) => mix(v, p1[n], k)));
  camera.lookAt(...c0.map((v, n) => mix(v, c1[n], k)));
}

async function main() {
  const takes = { objects: await load("objects"), bracket: await load("bracket") };
  const frame6 = axes(0.075);
  const trails = Object.fromEntries(Object.entries(takes).map(([k, t]) => [k, ribbon(t.path.slice(0, 720), TEAL, 0.0018, 0.75)]));

  // Paso 1: puntos sobre las piezas y el suelo, como los daría una cámara de profundidad.
  takes.objects.pose(0);
  scene.updateMatrixWorld(true);
  const rand = seeded(7), ray = new THREE.Raycaster(), pts = [], cols = [];
  const parts = takes.objects.bodies.filter((_, i) => PALETTE[takes.objects.rec.bodies[i].name.slice(1)]);
  const eye = new THREE.Vector3(0.46, -0.1, 1.1);
  for (let i = 0; i < 9000; i++) {
    const at = new THREE.Vector3(0.46 + (rand() - 0.5) * 0.34, -0.1 + (rand() - 0.5) * 0.34, 0);
    ray.set(eye, at.sub(eye).normalize());
    const hit = ray.intersectObjects([...parts, floor], true)[0];
    if (!hit) continue;
    pts.push(hit.point.x, hit.point.y, hit.point.z + 0.0012);
    const c = new THREE.Color().setHSL(mix(0.62, 0.05, Math.min(1, hit.point.z / 0.06)), 0.95, 0.6);
    cols.push(c.r, c.g, c.b);
  }
  const cloudGeo = new THREE.BufferGeometry();
  cloudGeo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
  cloudGeo.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
  const cloud = new THREE.Points(cloudGeo, new THREE.PointsMaterial({ size: 0.0026, vertexColors: true, transparent: true, toneMapped: false }));
  scene.add(cloud);

  // Paso 3: caminos con ruido que se ordenan hasta el recorrido grabado.
  const plan = takes.objects.path.slice(20, 660).filter((_, i) => i % 10 === 0);
  const noise = Array.from({ length: 9 }, () => plan.map(() => new THREE.Vector3(rand() - 0.5, rand() - 0.5, rand() - 0.5)));
  const noisy = noise.map((_, k) => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(plan.length * 3), 3));
    const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: k ? "#7fb4ff" : TEAL, transparent: true, toneMapped: false }));
    line.frustumCulled = false;
    scene.add(line);
    return line;
  });
  const planRibbon = ribbon(plan, TEAL, 0.0028);

  function draw(s) {
    const second = s >= T.bracket, take = second ? takes.bracket : takes.objects;
    takes.objects.group.visible = !second;
    takes.bracket.group.visible = second;
    const howS = s - T.how;
    let t = 0;
    if (s >= T.pick) t = second ? (s - T.bracket) * BRACKET_SPEED : (s - T.pick) * PICK_SPEED;
    else if (howS > 3 * HOW_S) t = ease((howS - 3 * HOW_S) / HOW_S) * 8.5;
    // El corte entre el paso 4 y el pick completo devuelve el brazo al inicio; lo tapa un fundido.
    take.pose(t);

    cloud.visible = howS > 0.9 && howS < 2 * HOW_S;
    if (cloud.visible) {
      cloudGeo.setDrawRange(0, Math.floor(ease((howS - 0.9) / 2.2) * (pts.length / 3)));
      cloud.material.opacity = 1 - ease((howS - HOW_S - 0.4) / 0.9);
    }
    frame6.visible = howS > HOW_S + 0.3 && s < T.results || second && s < T.limits;
    frame6.position.copy(take.target.position);
    frame6.quaternion.copy(take.target.quaternion);
    frame6.scale.setScalar(second ? 1 : Math.max(0.001, ease((howS - HOW_S - 0.3) / 0.8)));

    const planS = howS - 2 * HOW_S, order = ease((planS - 0.5) / 2.6);
    noisy.forEach((line, k) => {
      line.visible = planS > 0 && planS < HOW_S - 0.3;
      if (!line.visible) return;
      const pos = line.geometry.attributes.position, amp = 0.5 * (1 - order);
      plan.forEach((p, i) => pos.setXYZ(i, p.x + noise[k][i].x * amp, p.y + noise[k][i].y * amp, Math.max(0.005, p.z + noise[k][i].z * amp)));
      pos.needsUpdate = true;
      line.material.opacity = ease(planS / 0.4) * (k ? 0.55 * (1 - ease((planS - 2.7) / 0.6)) : 0.9);
    });
    planRibbon.upTo(s < T.pick ? ease((planS - 2.7) / 1) : 0);
    const f = take.travelled(t);
    trails.objects.upTo(s >= T.pick && !second ? f : 0);
    trails.bracket.upTo(second && s < T.limits ? f : 0);

    aim(s);
    renderer.render(scene, camera);
    g.globalAlpha = 1;
    g.drawImage(renderer.domElement, 0, 0, 1280, 720);
    fade(1 - ease(Math.abs(s - T.pick) / 0.35), () => veil(1));
    fade(1 - ease(Math.abs(s - T.bracket) / 0.35), () => veil(1));
    overlay(s, takes);
  }

  const at = new URLSearchParams(location.search).get("at");
  window.drawAt = draw;
  if (at !== null) { draw(Number(at)); status.textContent = `second ${at}`; return; }

  const total = Math.round(T.total * FPS), sends = [];
  let sent = 0, failure = null;
  const encoder = new VideoEncoder({
    output: (chunk) => {
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      sends.push(fetch(`/chunk/${sent++}/${total}`, { method: "POST", body: data })
        .then((r) => { if (!r.ok) throw new Error(`server said ${r.status}`); })
        .catch((e) => { failure = e; }));
    },
    error: (e) => { failure = e; },
  });
  encoder.configure({
    codec: "avc1.640034", width: W, height: H, framerate: FPS, bitrate: 80_000_000,
    avc: { format: "annexb" }, hardwareAcceleration: "prefer-hardware",
  });
  const began = performance.now();
  for (let n = 0; n < total; n++) {
    draw(n / FPS);
    const photo = new VideoFrame(out, { timestamp: Math.round((n * 1e6) / FPS) });
    encoder.encode(photo, { keyFrame: n % 120 === 0 });
    photo.close();
    // Se espera por eventos y no con `setTimeout`, que una pestaña tapada frena.
    while (encoder.encodeQueueSize > 4) await new Promise((r) => encoder.addEventListener("dequeue", r, { once: true }));
    if (sends.length > 30) await sends.shift();
    if (failure) throw failure;
    if (n % 60 === 0) status.textContent = `${n}/${total}`;
  }
  await encoder.flush();
  await Promise.all(sends);
  if (failure) throw failure;
  encoder.close();
  status.textContent = `done in ${((performance.now() - began) / 1000).toFixed(0)} s`;
}
main().catch((e) => { status.textContent = `ERROR ${e?.stack ?? e}`; });
