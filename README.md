# Throwing Robotic Arm

Teaching a simulated robotic arm to **pick up a box and throw it to a target distance**, using [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim) / [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) as the physics engine.

The repo explores two independent solutions to the same problem:

1. **Model-free RL** — a hand-rolled PyTorch Soft Actor-Critic (SAC) agent that controls the throw directly inside the live Isaac Sim physics loop.
2. **Model-based planning** — collect throws offline, fit a neural *world model* that predicts landing distance from an action, then use the **Cross-Entropy Method (CEM)** to plan a throw for any target distance without touching the simulator.

Every variant drives the arm through the same state machine:

```
INIT → APPROACH → DESCEND → CLOSE (grasp) → LIFT → THROW → FOLLOW_THROUGH → WAIT_LAND → WAIT_RESET
```

## Demos

Animated previews below autoplay/loop inline on GitHub as you scroll; click a caption for the original full-quality `.webm` recording.

| Single-arm throw (RX160) | Kinova ballistic throw |
|---|---|
| ![Single-arm throw](media/demos/single_arm_throw.gif) | ![Kinova ballistic throw](media/demos/kinova_ballistic_throw.gif) |
| [full-quality .webm](media/demos/single_arm_throw.webm) | [full-quality .webm](media/demos/kinova_ballistic_throw.webm) |

| Multi-arm parallel training (run 1) | Multi-arm parallel training (run 2) |
|---|---|
| ![Multi-arm parallel training run 1](media/demos/multi_arm_parallel_training_1.gif) | ![Multi-arm parallel training run 2](media/demos/multi_arm_parallel_training_2.gif) |
| [full-quality .webm](media/demos/multi_arm_parallel_training_1.webm) | [full-quality .webm](media/demos/multi_arm_parallel_training_2.webm) |

## Robots

| Robot | Where | Status |
|---|---|---|
| **Stäubli RX160** (6-DOF industrial arm + parallel gripper) | top-level scripts | Primary, most mature pipeline |
| **Kinova JACO2** (`j2n7s300`, 7-DOF + 3-finger gripper) | [`kinova/`](kinova/) | Earlier prototyping track |
| **Franka FR3** | [`kinova/ball.py`](kinova/ball.py) | One-off `stable-baselines3` reach-task demo |

## Pipeline

```
GRIP.py            sanity check: spawn RX160 + box, pick it up with IK (no throw, no learning)
      │
data_collect.py     run 1500 randomized throws, save (action, release_step, joint_state, landing_dist)
      │
      ├── test.py / sac.py / velsac.py     live-simulation SAC training (3 iterations, see below)
      │
      └── world.py → testworld.py          offline world-model + CEM planning, validated in-sim
                                            │
check.py / convert.py                      data integrity checks + numpy→pickle/json conversion
```

### Model-free RL track

| Script | Notes |
|---|---|
| [`test.py`](test.py) | Earliest SAC trainer. State `[d_target, q3_t, t_norm]`, action `[delta_q3, trigger]` (position-delta control). Single environment. |
| [`sac.py`](sac.py) | Most refined version. Parallel multi-env training (`InteractiveScene`), a `FOLLOW_THROUGH` phase, TensorBoard + CSV logging, periodic checkpointing to [`sac_throw_models/`](sac_throw_models/). |
| [`velsac.py`](velsac.py) | Same as `sac.py` but the throw is **velocity-controlled** (`[vel_q3, trigger]`) instead of position-delta. |

### Model-based planning track

| Script | Notes |
|---|---|
| [`data_collect.py`](data_collect.py) | Collects the offline throw dataset used by `world.py` (randomized swing velocity + release step, filtered by landing zone). |
| [`world.py`](world.py) | Pure PyTorch, **no Isaac Sim required**. Trains a world model + inverse model on the collected data, then runs CEM to build an `action_table` mapping target distance → planned action. |
| [`testworld.py`](testworld.py) | Loads the CEM-planned action table and executes it for real inside Isaac Sim, comparing predicted vs. actual landing distance (produces a diagnostic plot + summary report). |

### Utilities

| Script | Notes |
|---|---|
| [`check.py`](check.py) | Sanity-checks a collected `throw_data.npy` (shape, dtype, first/last entries, "looks safe / looks overwritten" verdict). |
| [`convert.py`](convert.py) | Converts `action_table.npy` into a numpy-version-independent `.pkl` + human-readable `.json`, since Isaac Sim's bundled Python can lag behind the system Python used to train the world model. Run with **system Python**, not Isaac Sim's. |
| [`GRIP.py`](GRIP.py) | Minimal pick-and-place demo for the RX160 — good first script to verify your Isaac Lab + asset setup works before running anything else. |

### `kinova/` — Kinova JACO2 prototyping track

Earlier experimentation on a Kinova JACO2 arm, kept for reference:

- `armi.py` — spawn/visualization sanity check.
- `simple_ik.py`, `complex_ik.py`, `iktest.py` — IK chain-building experiments (via [`ikpy`](https://github.com/Phylliade/ikpy)).
- `ball_throw.py`, `multi_throw.py`, `multithrow.py`, `maul.py`, `simpledthrow.py` — SAC throwing trainers/testers using a fixed analytic ballistic launch angle (`ballistics.py`).
- `maxspeed.py`, `pose.py`, `diagnostic.py` — joint-limit and pose diagnostics.
- `eval.py` — plots SAC training curves from a results CSV.
- `convert_revolute.py` — one-off URDF fixer (Isaac Lab doesn't import `continuous` joints, so this rewrites them as `revolute` with explicit limits).
- `ball.py` — unrelated one-off: a Franka FR3 reach task using `gymnasium` + `stable_baselines3.SAC`.
- `robot_info.pdf` — hand-collected reference dump of the JACO2's USD/URDF joint names, body names, and joint limits.
- `results_simple.csv` — sample training log matching the schema `eval.py` expects.

## Requirements

There is no `requirements.txt` / `environment.yml` yet — dependencies are inferred from imports:

- **[Isaac Sim](https://developer.nvidia.com/isaac-sim) + [Isaac Lab](https://isaac-sim.github.io/IsaacLab/)** — required for every script except `world.py` and `check.py`/`convert.py`. Scripts must be launched through Isaac Lab's own Python wrapper, e.g.:
  ```bash
  cd ~/IsaacLab
  ./isaaclab.sh -p /path/to/sac.py
  ```
- `torch` (incl. `torch.utils.tensorboard`)
- `numpy`
- [`ikpy`](https://github.com/Phylliade/ikpy) — analytic IK for approach/descend/lift poses
- `matplotlib` (`testworld.py` only, headless `Agg` backend)
- `gymnasium` + `stable-baselines3` (`kinova/ball.py`, `kinova/simpledthrow.py` only)

## ⚠️ Before you run anything

Every script in this repo currently hardcodes absolute filesystem paths from the original development machine (asset paths, dataset paths, checkpoint/log directories — all under `/home/guruubuntu/...`). **Search each script you intend to run and update these constants to match your own environment** — asset locations (`RX160_USD`/`RX160_URDF`, `JACO2_USD`/`JACO2_URDF`, `FR3_USD`), and I/O paths (`SAVE_PATH`, `SAVE_DIR`, `DATA_PATH`, `MODEL_PATH`, etc.) at the top of each file.

A few naming/path inconsistencies worth knowing about while doing this:
- `check.py` reads `throw_data.npy` from `~/Downloads/`, while `data_collect.py` saves it directly to `~/`.
- `world.py`'s docstring refers to itself as `train_world_model.py`, and `testworld.py`'s docstring calls itself `evaluate_cem_vs_real.py` — the docstrings weren't updated when the files were renamed.
- The Kinova scripts don't agree on a single `JACO2_URDF` path — check each file individually.

## Suggested order of operations

1. Run [`GRIP.py`](GRIP.py) to confirm your Isaac Lab install and RX160 assets are wired up correctly.
2. Run [`data_collect.py`](data_collect.py) to build a throw dataset.
3. Either:
   - Train a live SAC agent with [`sac.py`](sac.py) (or `velsac.py` for velocity control), watching progress in TensorBoard, **or**
   - Train the offline world model with [`world.py`](world.py), then validate it against the real simulator with [`testworld.py`](testworld.py).
4. Use [`check.py`](check.py) and [`convert.py`](convert.py) as needed to sanity-check or port data between environments.
