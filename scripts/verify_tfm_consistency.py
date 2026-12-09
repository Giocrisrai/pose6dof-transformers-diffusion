#!/usr/bin/env python3
"""
Verificador de consistencia del TFM COMPLETO — garantía re-ejecutable.

Cruza los números canónicos de las hipótesis (fuente de verdad = los reports
JSON de experiments/results) contra dónde se citan: el depósito del TFM, la
versión base del pipeline y el dashboard. Garantiza que NO hay contradicciones
en la tesis.

Claims verificados:
  H1 (precisión): AUC ADD-S 0.908/0.957 [IC95], recall 95.8%/99.7%, Δ+3.0/+3.6pp
  H3 (viabilidad sin GPU): cycle p95 6.29 s / 6.68 s (< 10 s)

Salida: informe PASS/FAIL. Código 0 si todo coherente.
"""
import json
import re
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "experiments/results"

# ── Fuente de verdad: reports JSON ──────────────────────────────────
metrics = json.loads((RES / "local_metrics_with_bootstrap.json").read_text())
e2e = json.loads((RES / "pipeline_e2e/e2e_live_metrics.json").read_text())
yc = metrics["datasets"]["ycbv"]
tl = metrics["datasets"]["tless"]
lb = metrics["reference_leaderboard"]

CANON = {
    "auc_ycbv": round(yc["auc_adds_50mm"], 3),          # 0.908
    "auc_tless": round(tl["auc_adds_50mm"], 3),         # 0.957
    "rec_ycbv": round(yc["recall_adds_10mm"] * 100, 1),  # 95.8
    "rec_tless": round(tl["recall_adds_10mm"] * 100, 1),  # 99.7
    "dpp_ycbv": round(lb["delta_mean_ar_pp"]["ycbv"], 1),  # 3.0
    "dpp_tless": round(lb["delta_mean_ar_pp"]["tless"], 1),  # 3.6
    "p95_ycbv": round(e2e["datasets"]["ycbv"]["total_ms"]["p95"] / 1000, 2),  # 6.29
    "p95_tless": round(e2e["datasets"]["tless"]["total_ms"]["p95"] / 1000, 2),  # 6.68
    "ci_ycbv_lo": round(yc["auc_adds_50mm_ci95"]["lo"], 3),  # 0.901
    "ci_ycbv_hi": round(yc["auc_adds_50mm_ci95"]["hi"], 3),  # 0.916
}

checks: list[tuple[str, bool, str]] = []
def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))

def num_in(text, value, decimals):
    """¿Aparece `value` (con . o , decimal) en text?"""
    dot = f"{value:.{decimals}f}"
    return dot in text or dot.replace(".", ",") in text

def docx_text(path):
    if not path.exists():
        return None
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8", "ignore")
    return re.sub(r"<[^>]+>", "", xml)

# ── 1. Fuente de verdad internamente coherente ──────────────────────
check("1.AUC en rango [0,1]", 0.5 < CANON["auc_ycbv"] < 1 and 0.5 < CANON["auc_tless"] < 1)
check("1.p95 < umbral H3 (10 s)", CANON["p95_ycbv"] < 10 and CANON["p95_tless"] < 10,
      f"p95={CANON['p95_ycbv']}/{CANON['p95_tless']}s")
check("1.CI95 contiene el punto", yc["auc_adds_50mm_ci95"]["lo"] <= yc["auc_adds_50mm"] <= yc["auc_adds_50mm_ci95"]["hi"])
check("1.FP supera baseline (Δ>0)", CANON["dpp_ycbv"] > 0 and CANON["dpp_tless"] > 0)

# ── 2/3. El depósito y la versión base del pipeline citan los mismos números ─
for tag, docx in [("DEP", REPO / "docs/deposito/TFM_UNIR_Godoy_Carrasco.docx"),
                  ("BASE", REPO / "docs/defensa/TFM_version_base_pipeline.docx")]:
    t = docx_text(docx)
    if t is None:
        check(f"{tag}.docx presente", False, "no encontrado")
        continue
    check(f"{tag}.AUC 0.908/0.957", num_in(t, CANON["auc_ycbv"], 3) and num_in(t, CANON["auc_tless"], 3))
    check(f"{tag}.cycle p95 6.29/6.68 s", num_in(t, CANON["p95_ycbv"], 2) and num_in(t, CANON["p95_tless"], 2))
    check(f"{tag}.recall 95.8/99.7 %", num_in(t, CANON["rec_ycbv"], 1) and num_in(t, CANON["rec_tless"], 1))
    check(f"{tag}.H1 y H3 aceptadas", ("H1" in t and "H3" in t and "aceptada" in t.lower()))

# ── 4. Dashboard coincide ───────────────────────────────────────────
dash = (REPO / "dashboard.py").read_text()
check("4.dash AUC 0.908/0.957", num_in(dash, CANON["auc_ycbv"], 3) and num_in(dash, CANON["auc_tless"], 3))
check("4.dash cycle p95 6.29/6.68", num_in(dash, CANON["p95_ycbv"], 2) and num_in(dash, CANON["p95_tless"], 2))
check("4.dash recall 95.8/99.7", num_in(dash, CANON["rec_ycbv"], 1) and num_in(dash, CANON["rec_tless"], 1))
check("4.dash Δ +3.0/+3.6 pp", num_in(dash, CANON["dpp_ycbv"], 1) and num_in(dash, CANON["dpp_tless"], 1))
check("4.dash CI95 0.901–0.916", num_in(dash, CANON["ci_ycbv_lo"], 3) and num_in(dash, CANON["ci_ycbv_hi"], 3))

# ── 4b. README coherente (mismos números canónicos) ─────────────────
readme = (REPO / "README.md").read_text()
check("README.AUC 0.908/0.957", num_in(readme, CANON["auc_ycbv"], 3) and num_in(readme, CANON["auc_tless"], 3))
check("README.cycle p95 6.29/6.68", num_in(readme, CANON["p95_ycbv"], 2) and num_in(readme, CANON["p95_tless"], 2))

# ── 5. H2 (diversidad de trayectorias) + robustez (Iter8) + clutter (Iter9) ─
# La tabla E2E del README en español cita los p95 por etapa del mismo JSON
readme_es = (REPO / "README.es.md").read_text()
e2e_p95 = [str(round(e2e["datasets"][d][k]["p95"]))
           for d in ("ycbv", "tless") for k in ("fp_ms", "diff_ms", "sim_ms", "total_ms")]
check("README.es tabla E2E = e2e_live_metrics.json",
      all(f"{v} ms" in readme_es for v in e2e_p95), "/".join(e2e_p95))

div = json.loads((RES / "exp8_diversity/exp8_results.json").read_text())
rob = json.loads((RES / "pick_with_diffusion/eval_v8_robustez.json").read_text())
clt = json.loads((RES / "pick_with_diffusion/eval_v9_clutter.json").read_text())
prof = json.loads((RES / "exp10_profiling/exp10_results.json").read_text())

# H2: cifra de la memoria (>=2 modos, agrupando escenas) y más dispersión que la heurística
n_modes = div["best_n_modes_silhouette"]
diff_std = div["diffusion_jerk_rms"]["std"]
heur_std = div["heuristic_jerk_rms"]["std"]
check("H2.modos de la memoria (>=2, agrupando escenas)", n_modes >= 2, f"modos={n_modes}")
# El veredicto publicado de H2 sigue al de la memoria: parcialmente aceptada,
# porque el muestreo DDIM-25 supera los 50 ms y hay menos de 3 modos.
h2_parcial = round(prof["diffusion_profiles_by_steps"]["25"]["full_sample_ms"]["mean"]) >= 50 or n_modes < 3
publicado_parcial = all(
    palabra in (REPO / archivo).read_text()
    for archivo, palabra in [("README.md", "◐ partial"), ("README.es.md", "◐ parcial"),
                             ("docs/dashboard_executive.html", "H2 partial"),
                             ("docs/dashboard_ejecutivo.html", "H2 parcial")])
# Avance posterior a la tesis: el muestreador destilado cumple el umbral de 50 ms,
# y la cifra publicada es la del benchmark versionado.
lat = json.loads((RES / "sampling_latency/latency.json").read_text())
rapido = lat["models"]["ultra_fast"]
check("H2.destilado cumple el umbral de muestreo (p95 < 50 ms)",
      rapido["p95_ms"] < lat["h2_threshold_ms"], f"p95={rapido['p95_ms']} ms")
check("H2.latencia del destilado publicada = latency.json",
      all(f"{rapido['median_ms']:.1f} ms" in (REPO / a).read_text()
          for a in ("README.md", "README.es.md", "docs/dashboard_executive.html",
                    "docs/dashboard_ejecutivo.html")),
      f"mediana={rapido['median_ms']:.1f} ms")
# Ciclo en vivo con el destilado: la planificación cumple el umbral y H3 se mantiene.
e2e_rapido = json.loads((RES / "pipeline_e2e/e2e_live_ultra_fast_metrics.json").read_text())["datasets"]
check("E2E destilado.planificación p95 < 50 ms y H3 se mantiene",
      all(d["diff_ms"]["p95"] < lat["h2_threshold_ms"] and d["h3_acceptance"]["passed"]
          for d in e2e_rapido.values()),
      ", ".join(f"{k}: {d['diff_ms']['p95']:.1f} ms" for k, d in e2e_rapido.items()))
check("E2E destilado.mediana de planificación publicada = JSON",
      all(f"{d['diff_ms']['median']:.1f} ms" in (REPO / a).read_text()
          for d in e2e_rapido.values() for a in ("README.md", "README.es.md")),
      ", ".join(f"{d['diff_ms']['median']:.1f} ms" for d in e2e_rapido.values()))
# Multimodalidad por pose (exp28): cifra publicada = resultado versionado, y el
# destilado es al menos tan preciso como DDIM-25.
mm = json.loads((RES / "exp28_multimodality/exp28_results.json").read_text())["models"]
err = {k: v["summary"]["grasp_point_error_cm_median"] for k, v in mm.items()}
check("exp28.error de agarre publicado = exp28_results.json",
      all(f"{err['ultra_fast']:.1f} cm" in (REPO / a).read_text()
          for a in ("README.md", "README.es.md", "docs/dashboard_executive.html",
                    "docs/dashboard_ejecutivo.html",
                    "docs/exploraciones/14_multimodality_per_pose.md")),
      f"destilado={err['ultra_fast']:.1f} cm")
check("exp28.destilado no pierde precisión frente a DDIM-25",
      err["ultra_fast"] <= err["ultra"], f"{err['ultra_fast']:.1f} <= {err['ultra']:.1f} cm")
check("exp28.destilado sin modos por encima del azar",
      mm["ultra_fast"]["summary"]["poses_with_modes"]
      <= 2 * mm["ultra_fast"]["summary"]["poses_with_modes_expected_by_chance"])
check("H2.veredicto publicado = parcial mientras no se cumplan los umbrales",
      publicado_parcial == h2_parcial, f"DDIM-25 y modos={n_modes}")
check("H2.diffusion > heurística en diversidad", diff_std > heur_std * 1e6,
      f"std={diff_std:.3f} vs heurística≈{heur_std:.0e}")

# Robustez (Iter8): la domain randomization MEJORA la precisión de agarre
def prox(c):
    return rob["condiciones"][c]["resumen"]["mean_grasp_proximity_m"]
check("robustez.randomización mejora precisión (v8<v7a)",
      prox("v8_randomized__cubo_rojo") < prox("v7a_phase2__cubo_rojo"),
      f"{prox('v8_randomized__cubo_rojo')*100:.1f}cm < {prox('v7a_phase2__cubo_rojo')*100:.1f}cm")
check("robustez.sin errores en todas las condiciones",
      all(c["resumen"]["errores"] == 0 for c in rob["condiciones"].values()))

# Depósito (exploración 15): cifras publicadas = resultados versionados
bdj = json.loads((RES / "pick_with_diffusion/eval_v9_bandeja.json").read_text())["condiciones"]
pp_antes = {c: clt["condiciones"][c]["resumen"]["pick_place_pct"] for c in bdj}
pp_despues = {c: bdj[c]["resumen"]["pick_place_pct"] for c in bdj}
check("depósito.bandeja y soltado suave mejoran el pick-and-place sin perder agarre",
      all(pp_despues[c] > pp_antes[c] and bdj[c]["resumen"]["grasp_pct"] == 100.0 for c in bdj),
      ", ".join(f"{pp_antes[c]:.0f}→{pp_despues[c]:.0f} %" for c in bdj))
_con = "v9_clutter__con_distractores"
_sin = "v9_clutter__sin_distractores"
check("depósito.cifras publicadas = eval_v9_bandeja.json",
      all(f"{pp_despues[c]:.0f}%" in (REPO / "README.md").read_text() for c in (_sin, _con))
      and f">{pp_despues[_con]:.0f}%<" in (REPO / "docs/dashboard_executive.html").read_text()
      and f">{pp_despues[_con]:.0f} %<" in (REPO / "docs/dashboard_ejecutivo.html").read_text()
      and f">{pp_antes[_con]:.0f}%<" in (REPO / "docs/dashboard_executive.html").read_text(),
      f"{pp_despues[_sin]:.0f} % / {pp_despues[_con]:.0f} %")

# Ablación solo pose (exploración 16)
_pp = RES / "pick_with_diffusion"
solo = json.loads((_pp / "eval_v9_pose_only.json").read_text())["condiciones"]
regu = json.loads((_pp / "eval_v9_escena_reguardada.json").read_text())["condiciones"]
check("solo pose.no pierde frente a la visual (agarre y pick-and-place)",
      all(solo[c.replace("v9_clutter", "v9_pose_only")]["resumen"][k] >= bdj[c]["resumen"][k]
          for c in bdj for k in ("grasp_pct", "pick_place_pct")),
      ", ".join(f"{v['resumen']['pick_place_pct']:.0f} %" for v in solo.values()))
_rv = regu["v9_clutter__sin_distractores"]["resumen"]["grasp_pct"]
_rp = regu["v9_pose_only__sin_distractores"]["resumen"]["grasp_pct"]
check("solo pose.inmune a la escena re-guardada; cifras publicadas = JSON",
      _rp == 100.0 and _rv < _rp and f"{_rv:.0f}% grasp" in (REPO / "README.md").read_text()
      and f"{_rv:.0f} %" in (REPO / "docs/exploraciones/16_pose_only_ablation.md").read_text(),
      f"visual {_rv:.0f} %, solo pose {_rp:.0f} %")

# Clutter (Iter9): grasp con distractores mejora sobre v8
g_v9 = clt["condiciones"]["v9_clutter__con_distractores"]["resumen"]["grasp_pct"]
g_v8 = clt["condiciones"]["v8_randomized__con_distractores_seguro"]["resumen"]["grasp_pct"]
g_v9s = clt["condiciones"]["v9_clutter__con_distractores_seguro"]["resumen"]["grasp_pct"]
check("clutter.v9 grasp 100% con distractores", g_v9 == 100.0, f"{g_v9}%")
check("clutter.v9 mejora sobre v8 (84→100)", g_v9 > g_v8, f"v9={g_v9}% v8={g_v8}%")

# Latencia de muestreo DDIM-25 (citada en el depósito como ~118 ms)
lat25 = round(prof["diffusion_profiles_by_steps"]["25"]["full_sample_ms"]["mean"])

# El depósito cita coherentemente H2 y los números de clutter/latencia
t4 = docx_text(REPO / "docs/deposito/TFM_UNIR_Godoy_Carrasco.docx")
if t4:
    check("E4.H2 multimodal", "H2" in t4 and "multimodal" in t4.lower())
    check("E4.clutter 84/96/100 %", all(str(int(x)) in t4 for x in [g_v8, g_v9s, g_v9]))
    check("E4.latencia 118 ms (DDIM-25)", num_in(t4, lat25, 0), f"{lat25}ms")

# ── Informe ─────────────────────────────────────────────────────────
print("\n=== VERIFICACIÓN DE CONSISTENCIA — TFM COMPLETO ===")
print(f"Canónicos (fuente: reports JSON): {CANON}\n")
n_ok = sum(1 for _, ok, _ in checks if ok)
for name, ok, detail in checks:
    print(f"  [{'PASS' if ok else 'FALLA'}] {name}" + (f"  ({detail})" if detail else ""))
print(f"\n{n_ok}/{len(checks)} comprobaciones OK")
sys.exit(0 if n_ok == len(checks) else 1)
