# 6-DoF Pose Estimation with Transformers and Diffusion Models for Robotic Bin Picking

**MSc thesis** · Master's in Mathematical Engineering & Computation · UNIR 2026

**Authors:** Giocrisrai Godoy Bonillo · José Miguel Carrasco — **Supervisor:** Ivón Oristela Benítez González

🌐 **English** · [Español](README.es.md)

**A robot can only pick a part out of a cluttered bin if it knows exactly where the part is and how
it is turned.** This thesis estimates that 6-DoF pose with a Transformer (FoundationPose), plans the
grasp with a diffusion model (Diffusion Policy), and runs the whole pick cycle end to end in simulation.

[![CI](https://github.com/Giocrisrai/pose6dof-transformers-diffusion/actions/workflows/ci.yml/badge.svg)](https://github.com/Giocrisrai/pose6dof-transformers-diffusion/actions/workflows/ci.yml)
[![Live dashboard](https://img.shields.io/badge/dashboard-live-0098cd?logo=githubpages&logoColor=white)](https://giocrisrai.github.io/pose6dof-transformers-diffusion/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24719056.svg)](https://doi.org/10.5281/zenodo.24719056)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![Tests](https://img.shields.io/badge/tests-346%20passing-brightgreen)](tests/)
[![PyPI version](https://img.shields.io/pypi/v/bop-bootstrap-ci?label=PyPI%20bop-bootstrap-ci&color=blue)](https://pypi.org/project/bop-bootstrap-ci/)
[![Hugging Face model](https://img.shields.io/badge/%F0%9F%A4%97%20model-diffusion--policy-ffcc4d)](https://huggingface.co/giocrisrai/pose6dof-diffusion-policy)
[![Hugging Face dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-sim--pick-ffcc4d)](https://huggingface.co/datasets/giocrisrai/pose6dof-sim-pick)

| | Key result |
|---|---|
| **Pose accuracy** (FoundationPose) | AUC ADD-S **0.908** on YCB-V · **0.957** on T-LESS; published Mean AR leads GDR-Net++ by 3.0 / 3.6 pp |
| **Full pick cycle** (simulation) | p95 **6.29 s** on YCB-V · **6.68 s** on T-LESS, under the 10 s industrial threshold |
| **Grasp planning** (Diffusion Policy) | score 0.96 · sampling 118 ms in the thesis (partial), **3.9 ms** median after one-step distillation |

**[Watch the explainer video (1:51)](https://giocrisrai.github.io/pose6dof-transformers-diffusion/assets/explainer.mp4)** ·
**[Open the live results dashboard →](https://giocrisrai.github.io/pose6dof-transformers-diffusion/)** ·
[Run the tests](#try-it) · [Cite (DOI)](https://doi.org/10.5281/zenodo.24719056)

[![Results dashboard: pose accuracy, diffusion planning, cycle times and simulation demo](docs/media/dashboard.gif)](https://giocrisrai.github.io/pose6dof-transformers-diffusion/)

## Results by hypothesis

| Hypothesis | Criterion | Result | |
|---|---|---|:-:|
| **H1** Pose accuracy | AUC ADD-S, lead of ≥ 3 pp over GDR-Net++ | **0.908** [0.901, 0.916] on YCB-V · **0.957** [0.954, 0.959] on T-LESS | ✅ |
| **H2** Multimodal planning | score ≥ 0.95, sampling < 50 ms, ≥ 3 modes | score 0.96 · sampling 118 ms (DDIM-25) · 2 modes | ◐ partial |
| **H3** End-to-end cycle | p95 < 10 s per instance | **6.29 s** on YCB-V · **6.68 s** on T-LESS, on a MacBook Pro M1 | ✅ |

H2 was **partially accepted** in the thesis: the score criterion is met, but diffusion
sampling took 118 ms against a 50 ms threshold and the policy shows 2 distinct modes
against a target of 3.

**Since the thesis, the sampling gap is closed.** Distilling the policy to a single
denoising step brings sampling to **3.9 ms** per trajectory (median; p95 8.2 ms) on the
same MacBook Pro M1, against 79 ms for DDIM-25 measured the same way, with no loss in
trajectory error against the reference. Reproduce it with
`python experiments/bench_sampling_latency.py`. In the live cycle against CoppeliaSim
(30 instances per dataset) the planning stage drops to a median of 7.6 ms on YCB-V and
6.3 ms on T-LESS, both under the 50 ms threshold at p95. The full cycle stays at about
6.6 s at p95, because recorded perception time (about 4.1 s) dominates it
(`python experiments/run_e2e_live.py --model ultra_fast`). Multimodality was then re-examined
per pose, and that changes the picture:

- The thesis counted 2 modes by pooling five scenes. Measured per pose, with each model's
  training-time conditioning and against a reference that has no modes by construction,
  **no model shows alternative grasp strategies**
  ([write-up](docs/exploraciones/14_multimodality_per_pose.md), in Spanish).
- That is what deterministic demonstrations should give: one correct trajectory per pose.
  Studying real multimodality needs demonstrations that contain alternatives, which is
  part of the real-robot work ahead.
- What does differ between models is accuracy. The distilled sampler reaches the grasp
  point within **1.2 cm**, against 3.0 cm for DDIM-25 and 33.8 cm for the original
  thesis model.

Intervals are 95% bootstrap confidence intervals (B = 1000). The lead over GDR-Net++
is +3.0 pp (YCB-V) and +3.6 pp (T-LESS) in Mean AR on the BOP leaderboard.

Two things worth knowing beyond the headline numbers:

- **Robustness.** On T-LESS, 70% occlusion costs only 1 pp of AUC ADD-S.
- **The bottleneck is named.** FoundationPose accounts for about 80% of the cycle time.

The [live dashboard](https://giocrisrai.github.io/pose6dof-transformers-diffusion/)
shows all of this with charts, an interactive 3D viewer and the simulation video.

## Approach

In industrial bin picking the parts lie in arbitrary poses, partly hidden by each other.
The pipeline compares two pose estimators and adds a learned grasp planner:

- **FoundationPose** (Wen et al., CVPR 2024): 6-DoF pose estimation with 2D-3D cross-attention on SE(3).
- **GDR-Net++** (Wang et al., CVPR 2021): the baseline, direct geometry regression.
- **Diffusion Policy** (Chi et al., RSS 2023): grasp trajectories generated by iterative denoising.

## Try it

```bash
git clone https://github.com/Giocrisrai/pose6dof-transformers-diffusion.git
cd pose6dof-transformers-diffusion

uv sync --all-extras              # or: pip install -e ".[dev,colab]"

uv run pytest tests/ packages/bop_bootstrap_ci/tests/ -q  # 346 passing (no GPU, no simulator)
```

The test suite needs neither a GPU nor the simulator. Tests marked `integration`
talk to CoppeliaSim on `localhost:23000` and are skipped when it is not running.

### The web app: dashboard and REST API

```bash
docker compose -f docker/docker-compose.yml up api      # CPU image, no GPU, no ROS
# Dashboard   http://localhost:8000/
# API docs    http://localhost:8000/docs
# Pipeline    POST /plan-grasp · POST /e2e · GET /metrics
```

Without Docker: `uv run uvicorn --app-dir scripts api_server:app --port 8000`.
The image in `docker/api.Dockerfile` deploys to any container host; see
[`docker/README-API.md`](docker/README-API.md).

### The explainer video

The arm in the [video](https://giocrisrai.github.io/pose6dof-transformers-diffusion/assets/explainer.mp4)
moves exactly as CoppeliaSim simulated it: `video/recordings/` holds the pose of every body at
every step, and a browser draws it in 3D at 2560×1440. You can redraw it without the simulator:

```bash
python video/montar.py explainer.mp4     # then open http://127.0.0.1:8440/ (needs ffmpeg)
```

To record new picks, start `coppeliaSim -h` and run `python video/record_simulation.py OUTPUT`.
The recording uses the true part pose and scripted waypoints, and the part is attached to the
gripper rather than held by friction.

### Other entry points

| What | Extra | Run |
|---|---|---|
| Results dashboard (Streamlit) | `dashboard` | `streamlit run dashboard.py` |
| Talk demo (Gradio + CoppeliaSim) | `demo` | `python scripts/demo_charla.py` |
| REST API (FastAPI) | `api` | `python scripts/api_server.py` |

### GPU evaluation on Google Colab

FoundationPose and GDR-Net++ inference need CUDA. The notebooks run on a free Colab T4:

| Notebook | Purpose |
|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/pose6dof-transformers-diffusion/blob/main/notebooks/colab/00_colab_setup.ipynb) | Environment, BOP datasets, Google Drive |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/pose6dof-transformers-diffusion/blob/main/notebooks/colab/01_foundationpose_eval.ipynb) | FoundationPose on YCB-V and T-LESS |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/pose6dof-transformers-diffusion/blob/main/notebooks/colab/02_gdrnet_eval.ipynb) | GDR-Net++ baseline and comparison table |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/pose6dof-transformers-diffusion/blob/main/notebooks/colab/03_results_analysis.ipynb) | Metric aggregation and final figures |

[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) covers the other routes: Kaggle, a GPU
container with pinned versions (`docker/inference-gpu.Dockerfile`), and local
analysis on a Mac without a GPU.

## How the numbers are kept honest

The figures in the thesis, the reports and the dashboards are checked on every push:

- **`scripts/verify_tfm_consistency.py`** compares the published results against the
  JSON reports they come from (41 checks).
- **`scripts/check_public_counts.py`** compares the test, check and type-checking
  counts printed in this README and in the dashboards with what the run just measured.
- **ruff** and **mypy** run clean, and the API image is built.

The raw evidence behind chapter 6 is versioned for audit under
[`experiments/results/foundationpose_eval/`](experiments/results/foundationpose_eval/):
the run card (commit, date, GPU, fixes applied), aggregated metrics and per-frame
predictions.

The bootstrap confidence intervals are released as a standalone package,
[`bop-bootstrap-ci`](https://pypi.org/project/bop-bootstrap-ci/)
(`pip install bop-bootstrap-ci`), which reproduces the thesis intervals bit for bit.

## Beyond the thesis

**Diffusion Policy retrained on simulator data.** Seven iterations, each evaluated on
50 picks in CoppeliaSim with a fixed seed. Supervised learning reached 60% full
pick-and-place success (Iter 5). Reinforcement-learning fine-tuning then *broke* the
grasp (28%), a negative result that is reported as such; a curriculum, best-of-N
trajectory selection and an inverse-kinematics fix brought it to **84%** (Iter 7c),
with IK convergence at 100%.

**Why deposit failed with random shapes, fixed.** With randomized appearance the grasp
succeeded but full pick-and-place stayed at 36–40%. Measuring where the part is at the
moment the gripper opens showed the policy was not at fault: it releases the part inside
the deposit zone, and spheres and cylinders then got ejected by the closing fingers or
rolled away. Holding the part still while the gripper opens and depositing into a tray
with walls brings pick-and-place to **92%** without distractors and **88%** with them
(same seeds, 25 picks each, policy unchanged). The same work found that the base scene
had been re-saved with the arm in a different pose, which silently cut the grasp rate
from 100% to 72% or lower; the scene is restored and now guarded by a test
([write-up](docs/exploraciones/15_deposit_and_scene.md), in Spanish).

**The image was not helping the grasp policy.** An ablation trained on the same data
with the object pose alone, no image, grasps as well or better: 100% grasp and **92%**
pick-and-place with and without distractors, at 1.4 cm grasp error against 2.0 cm for
the visual policy. On the re-saved scene the visual policy drops to 72% grasp while the
pose-only one stays at 100%. Its training data (under 1 MB) and weights are in the
repository, so it retrains in about five minutes
([write-up](docs/exploraciones/16_pose_only_ablation.md), in Spanish).

The weights of the visual policies (Iter 8 and Iter 9) are too large for the repository;
`scripts/download_sim_weights.sh` fetches them from the
[`weights-sim-v9` release](https://github.com/Giocrisrai/pose6dof-transformers-diffusion/releases/tag/weights-sim-v9)
and checks their hashes.

**Language-guided picking.** The pipeline can choose the object from an instruction
such as "give me the red cube on the left" instead of an index. The default parser
is deterministic (Spanish and English, no network, no weights); LLM backends plug in.

```python
from src.language import make_parser, Grounder
from src.language.schema import ObjectView

instr = make_parser("deterministic").parse("pick the red cube on the left")
objs = [ObjectView(0, (-0.2, 0.0, 0.5), {"color": "red", "shape": "cube"}),
        ObjectView(1, ( 0.2, 0.0, 0.5), {"color": "red", "shape": "cube"})]
Grounder(method="attribute").ground(instr, objs).target_obj_id   # 0, the left one
```

**Thirteen follow-up explorations**, each with a numeric success criterion, including
one-step distillation of the diffusion sampler, a study of open-licence replacements for FoundationPose
(a simulated estimate from published error levels puts an Apache-2.0 estimator about 3 pp of
AUC lower; none has been run end to end yet) and CLIP-based visual grounding.
Each has its own write-up in [`docs/exploraciones/`](docs/exploraciones/) (in Spanish).

The Spanish README has the full tables for all of these: [README.es.md](README.es.md).

## Repository layout

```
src/
├── perception/    FoundationPose, GDR-Net++ baseline, BOP evaluator
├── planning/      Diffusion Policy (DDPM + conditional 1D U-Net), grasp sampling
├── control/       Position-based visual servoing
├── language/      Instruction parser and grounding
├── simulation/    CoppeliaSim bridge, ROS 2 interface
└── utils/         SE(3)/SO(3) Lie groups, rotations, BOP metrics
packages/          bop-bootstrap-ci (published on PyPI)
experiments/       Evaluation scripts and versioned results
notebooks/         Colab notebooks and an end-to-end tutorial
docker/            API image, GPU inference image, ROS 2 + MoveIt 2
tests/             pytest suite
```

**Mathematical foundations:** Lie groups SE(3) and SO(3) with exponential and
logarithmic maps; rotation representations (unit quaternions, the continuous 6D
representation); multi-head attention; stochastic differential equations, score
matching and Langevin dynamics.

**Datasets:** T-LESS (30 texture-less industrial objects, the main benchmark) and
YCB-Video (21 household objects, for comparison with the literature), both RGB-D,
evaluated with the BOP metrics (VSD, MSSD, MSPD, ADD / ADD-S).

## Licence and citation

The code in this repository is released under the **MIT** licence
([`LICENSE`](LICENSE)). Third-party models, datasets and tools keep their own
licences, listed in `LICENSE`. Note in particular that FoundationPose is under the
NVIDIA Source Code License (academic, non-commercial use) and that the BOP datasets
are Creative Commons, some of them non-commercial.

If you use this code or its results, please cite the thesis as described in
[`CITATION.cff`](CITATION.cff).

## Main references

1. Wen et al. (2024). *FoundationPose: Unified 6D Pose Estimation and Tracking*. CVPR.
2. Wang et al. (2021). *GDR-Net: Geometry-Guided Direct Regression Network*. CVPR.
3. Chi et al. (2023). *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*. RSS.
4. Hodan et al. (2025). *BOP Challenge 2024*. CVPRW.
5. Liu et al. (2025). *Deep Learning-Based Object Pose Estimation: A Comprehensive Survey*. IJCV.
6. Cordeiro et al. (2025). *A Review of Visual Perception for Robotic Bin-Picking*. R&AS.
