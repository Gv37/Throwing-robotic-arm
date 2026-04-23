"""
evaluate_cem_vs_real.py — Comprehensive CEM vs Real Throw Evaluation
=====================================================================
Tests CEM-predicted actions against actual simulation throws and
produces detailed metrics + plots.

Usage (inside Isaac Sim):
  python3 evaluate_cem_vs_real.py

Outputs:
  /home/guruubuntu/cem_eval_results.pkl   — raw results
  /home/guruubuntu/cem_eval_report.png    — full diagnostic plot (6 panels)
  /home/guruubuntu/cem_eval_summary.txt   — printable text report
"""

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

import numpy as np
import torch
import torch.nn as nn
import pickle
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from ikpy.chain import Chain
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_PATH       = "/home/guruubuntu/world_model.pt"
ACTION_TABLE     = "/home/guruubuntu/action_table.pkl"
THROW_DATA_PATH  = "/home/guruubuntu/throw_data.npy"
SAVE_RESULTS     = "/home/guruubuntu/cem_eval_results.pkl"
SAVE_PLOT        = "/home/guruubuntu/cem_eval_report.png"
SAVE_SUMMARY     = "/home/guruubuntu/cem_eval_summary.txt"
RX160_USD        = "/home/guruubuntu/urdf_files_dataset/urdf_files/ros-industrial/staubli/staubli_rx160_support/urdf/rx160/configuration/rx160_robot.usd"
RX160_URDF       = "/home/guruubuntu/urdf_files_dataset/urdf_files/ros-industrial/staubli/staubli_rx160_support/urdf/rx160.urdf"

# ── Constants ─────────────────────────────────────────────────────────────────
ROBOT_POS         = np.array([0.0, 0.0, 0.0])
BOX_SIZE          = 0.05
BOX_POSITION      = np.array([0.5, 0.4, 0.05])
APPROACH_HEIGHT   = 0.35
ARM_JOINTS        = ["joint_1","joint_2","joint_3","joint_4","joint_5","joint_6"]
GRIPPER_JOINTS    = ["finger_joint","right_outer_knuckle_joint",
                      "left_inner_finger_joint","right_inner_finger_joint",
                      "left_inner_finger_knuckle_joint","right_inner_finger_knuckle_joint"]
THROW_STEPS       = 40
FOLLOW_THROUGH    = 15
VEL_LIMITS        = np.array([2.62, 3.32, 4.54])
ROBOT_FOOTPRINT_R = 0.4
MIN_FORWARD_DIST  = 0.3
N_REPEATS         = 3        # throws per target for statistics
SUCCESS_THRESH    = 0.10     # 10 cm = "success"

# Thresholds for grading
GRADE_A = 0.05   # ≤5 cm
GRADE_B = 0.10   # ≤10 cm
GRADE_C = 0.15   # ≤15 cm

# Target subdivisions — 30 evenly spaced targets per band = 90 total
BANDS = [
    {"name": "Short",  "lo": 0.50, "hi": 1.25, "color": "#00d4ff"},  # cyan
    {"name": "Mid",    "lo": 1.25, "hi": 1.75, "color": "#69f0ae"},  # green
    {"name": "Long",   "lo": 1.75, "hi": 2.25, "color": "#ff7043"},  # orange
]
N_TARGETS_PER_BAND = 30

def get_band(target):
    for b in BANDS:
        if b["lo"] <= target <= b["hi"]:
            return b["name"]
    return "Unknown"

def get_band_color(target):
    for b in BANDS:
        if b["lo"] <= target <= b["hi"]:
            return b["color"]
    return "#ffffff"

INIT, APPROACH, DESCEND, CLOSE, LIFT, THROW, WAIT_LAND, WAIT_RESET = range(8)


# ══════════════════════════════════════════════════════════════════════════════
# World Model (identical to training definition)
# ══════════════════════════════════════════════════════════════════════════════
class WorldModel(nn.Module):
    def __init__(self, input_dim=10, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),    nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden//2), nn.ReLU(),
            nn.Linear(hidden//2, 1),
        )
        self.register_buffer('input_mean',  torch.zeros(input_dim))
        self.register_buffer('input_std',   torch.ones(input_dim))
        self.register_buffer('output_mean', torch.zeros(1))
        self.register_buffer('output_std',  torch.ones(1))

    def forward(self, x):
        return self.net((x - self.input_mean) / (self.input_std + 1e-8))

    def predict(self, action, release_step, joint_state):
        x = torch.tensor(
            np.concatenate([action, [release_step], joint_state]),
            dtype=torch.float32
        ).unsqueeze(0)
        with torch.no_grad():
            y = self.forward(x)
            return (y * self.output_std + self.output_mean).item()


# ══════════════════════════════════════════════════════════════════════════════
# Robot helpers (unchanged from your pipeline)
# ══════════════════════════════════════════════════════════════════════════════
def build_ik_chain(urdf_path):
    test_chain = Chain.from_urdf_file(urdf_path, base_elements=["base_link"])
    n = len(test_chain.links)
    mask = [False] + [True]*6 + [False]*(n-7)
    return Chain.from_urdf_file(urdf_path, base_elements=["base_link"], active_links_mask=mask)

def ik_solve(chain, target_pos, robot_base, current_joints):
    target_local = target_pos - robot_base
    n = len(chain.links)
    initial = [0.0]*n
    initial[1:7] = current_joints[:6].tolist()
    sol = chain.inverse_kinematics(
        target_position=target_local,
        target_orientation=np.array([[1,0,0],[0,-1,0],[0,0,-1]]),
        initial_position=initial, max_iter=2000, orientation_mode="all",
    )
    return np.array(sol[1:7])

def get_joint_ids(robot, names):
    return [robot.joint_names.index(n) for n in names if n in robot.joint_names]

def set_arm(robot, angles, device):
    ids = get_joint_ids(robot, ARM_JOINTS)
    t = robot.data.joint_pos_target[0].clone()
    for i, idx in enumerate(ids):
        if i < len(angles): t[idx] = float(angles[i])
    robot.set_joint_position_target(t.unsqueeze(0)); robot.write_data_to_sim()

def set_gripper(robot, open=True, device="cuda"):
    ids = get_joint_ids(robot, GRIPPER_JOINTS)
    t = robot.data.joint_pos_target[0].clone()
    val = 0.0 if open else 0.4
    for idx in ids: t[idx] = val
    robot.set_joint_position_target(t.unsqueeze(0)); robot.write_data_to_sim()

def switch_vel(robot, device):
    ids = get_joint_ids(robot, ARM_JOINTS)
    s = robot.data.joint_stiffness[0].clone(); d = robot.data.joint_damping[0].clone()
    for idx in ids: s[idx] = 0.0; d[idx] = 5000.0
    robot.write_joint_stiffness_to_sim(s.unsqueeze(0)); robot.write_joint_damping_to_sim(d.unsqueeze(0))

def switch_pos(robot, device):
    ids = get_joint_ids(robot, ARM_JOINTS)
    s = robot.data.joint_stiffness[0].clone(); d = robot.data.joint_damping[0].clone()
    for idx in ids: s[idx] = 50000.0; d[idx] = 10000.0
    robot.write_joint_stiffness_to_sim(s.unsqueeze(0)); robot.write_joint_damping_to_sim(d.unsqueeze(0))

def set_arm_vel(robot, v2, v3, v5, device):
    ids = get_joint_ids(robot, ARM_JOINTS)
    vt = torch.zeros(robot.data.joint_vel_target[0].shape, device=device)
    vt[ids[1]] = float(v2); vt[ids[2]] = float(v3); vt[ids[4]] = float(v5)
    robot.set_joint_velocity_target(vt.unsqueeze(0)); robot.write_data_to_sim()

def reset_box(box, device):
    box.write_root_velocity_to_sim(torch.zeros_like(box.data.root_vel_w))
    pos = torch.tensor([[BOX_POSITION[0], BOX_POSITION[1], BOX_POSITION[2]]],
                        dtype=torch.float32, device=device)
    rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    box.write_root_pose_to_sim(torch.cat([pos, rot], dim=-1))
    box.reset()


# ══════════════════════════════════════════════════════════════════════════════
# Single throw (returns landing distance or None)
# ══════════════════════════════════════════════════════════════════════════════
def execute_throw(sim, robot, box, device,
                  ik_approach, ik_descend, ik_lift,
                  action, release_step):
    action = np.array(action, dtype=float)
    state = APPROACH; hold_count = 0; throw_step = 0
    released = False; land_count = 0; box_touched_ground = False
    j1_angle_throw = 0.0; prev_state = None

    set_arm(robot, ik_approach, device)
    set_gripper(robot, open=True, device=device)

    for _ in range(12000):
        if state != prev_state:
            if state == CLOSE: set_gripper(robot, open=False, device=device)
            prev_state = state

        if   state == APPROACH: set_arm(robot, ik_approach, device)
        elif state == DESCEND:  set_arm(robot, ik_descend,  device)
        elif state == CLOSE:    set_arm(robot, ik_descend,  device)
        elif state == LIFT:     set_arm(robot, ik_lift,     device)
        elif state == THROW:
            set_arm_vel(robot, action[0], action[1], action[2], device)
            if throw_step == release_step and not released:
                set_gripper(robot, open=True, device=device); released = True
            if not released and box.data.root_pos_w[0].cpu().numpy()[2] < 0.04:
                box_touched_ground = True

        sim.step(); robot.update(sim.get_physics_dt()); box.update(sim.get_physics_dt())
        hold_count += 1

        if   state == APPROACH and hold_count >= 150: state = DESCEND;  hold_count = 0
        elif state == DESCEND  and hold_count >= 150: state = CLOSE;    hold_count = 0
        elif state == CLOSE    and hold_count >=  80: state = LIFT;     hold_count = 0
        elif state == LIFT     and hold_count >= 150:
            j1_angle_throw = robot.data.joint_pos[
                0, get_joint_ids(robot, ARM_JOINTS)[0]].cpu().item()
            switch_vel(robot, device)
            throw_step = 0; released = False; box_touched_ground = False
            state = THROW; hold_count = 0
        elif state == THROW:
            throw_step += 1
            if throw_step >= THROW_STEPS + FOLLOW_THROUGH:
                if not released:
                    set_gripper(robot, open=True, device=device); released = True
                set_arm_vel(robot, 0, 0, 0, device); switch_pos(robot, device)
                land_count = 0; state = WAIT_LAND; hold_count = 0
        elif state == WAIT_LAND:
            land_count += 1
            bp = box.data.root_pos_w[0].cpu().numpy()
            bv = box.data.root_vel_w[0].cpu().numpy()
            if (bp[2] < 0.05 and np.linalg.norm(bv[:3]) < 0.05) or land_count >= 600:
                if box_touched_ground:  return None
                if bp[2] > 0.1:         return None
                fx = np.cos(j1_angle_throw); fy = np.sin(j1_angle_throw)
                fwd  = bp[0]*fx + bp[1]*fy
                perp = abs(bp[0]*(-fy) + bp[1]*fx)
                r2d  = np.sqrt(bp[0]**2 + bp[1]**2)
                if r2d < ROBOT_FOOTPRINT_R: return None
                if fwd < MIN_FORWARD_DIST:  return None
                return float(fwd)

    return None


# ══════════════════════════════════════════════════════════════════════════════
# Offline CEM quality check (no sim needed — uses world model)
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_cem_offline(action_table, world_model, throw_data):
    """
    For each CEM entry, query the world model across a sweep of release_steps
    and velocities to measure how well CEM found the optimum.
    Also computes coverage against the training data distribution.
    """
    print("\n[OFFLINE] Evaluating CEM solution quality vs world model...")
    joint_state = np.mean([d['joint_state'] for d in throw_data], axis=0)

    offline_results = []
    for entry in action_table:
        target       = float(entry['target'])
        action       = np.array(entry['action'])
        release_step = int(entry['release_step'])
        pred_landing = float(entry['pred_landing'])

        # Brute-force search: random sample 500 actions and find best model prediction
        best_pred_err = np.inf
        n_samples = 500
        rand_actions  = np.random.uniform(-VEL_LIMITS, VEL_LIMITS, (n_samples, 3))
        rand_releases = np.random.randint(0, 40, n_samples)
        for ra, rr in zip(rand_actions, rand_releases):
            p = world_model.predict(ra, rr, joint_state)
            e = abs(p - target)
            if e < best_pred_err:
                best_pred_err = e

        cem_pred_err = abs(pred_landing - target)
        optimality_gap = cem_pred_err - best_pred_err  # should be ~0 if CEM found optimum

        offline_results.append({
            'target'          : target,
            'cem_pred_err'    : cem_pred_err,
            'brute_best_err'  : best_pred_err,
            'optimality_gap'  : optimality_gap,
            'action_norm'     : np.linalg.norm(action / VEL_LIMITS),
            'release_step'    : release_step,
        })
        print(f"  target={target:.2f}m  CEM={cem_pred_err*100:.1f}cm  "
              f"brute={best_pred_err*100:.1f}cm  gap={optimality_gap*100:+.1f}cm")

    return offline_results


# ══════════════════════════════════════════════════════════════════════════════
# Plots
# ══════════════════════════════════════════════════════════════════════════════
def make_evaluation_plots(sim_results, offline_results, save_path):
    targets      = np.array([r['target']                   for r in sim_results])
    pred_lands   = np.array([r['pred_landing']             for r in sim_results])
    actual_means = np.array([np.mean(r['actual_landings']) for r in sim_results])
    actual_stds  = np.array([np.std (r['actual_landings']) for r in sim_results])
    pred_errs    = np.abs(pred_lands   - targets)
    actual_errs  = np.abs(actual_means - targets)
    model_bias   = pred_lands - actual_means
    success_mask = actual_errs <= SUCCESS_THRESH
    band_colors  = np.array([get_band_color(r['target']) for r in sim_results])

    o_targets  = np.array([r['target']         for r in offline_results])
    o_cem_err  = np.array([r['cem_pred_err']   for r in offline_results])
    o_brute    = np.array([r['brute_best_err'] for r in offline_results])
    o_gap      = np.array([r['optimality_gap'] for r in offline_results])

    fig = plt.figure(figsize=(22, 16))
    fig.patch.set_facecolor('#0f1117')
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.38)

    DARK   = '#0f1117'
    PANEL  = '#1a1d27'
    CYAN   = '#00d4ff'
    ORANGE = '#ff7043'
    GREEN  = '#69f0ae'
    YELLOW = '#ffeb3b'
    RED    = '#ff5252'
    GRAY   = '#8892a4'

    BAND_COLORS = {b["name"]: b["color"] for b in BANDS}

    def style_ax(ax, title):
        ax.set_facecolor(PANEL)
        for sp in ax.spines.values(): sp.set_color('#2a2d3e')
        ax.tick_params(colors=GRAY, labelsize=8)
        ax.xaxis.label.set_color(GRAY)
        ax.yaxis.label.set_color(GRAY)
        ax.set_title(title, color='white', fontsize=10, fontweight='bold', pad=8)
        ax.grid(True, alpha=0.15, color='white')

    def add_band_spans(ax):
        for band in BANDS:
            ax.axvspan(band["lo"], band["hi"], alpha=0.06, color=band["color"])
            ax.text((band["lo"]+band["hi"])/2, ax.get_ylim()[1]*0.97,
                    band["name"], ha='center', va='top',
                    color=band["color"], fontsize=7, alpha=0.8)

    # ── Panel 1: Target vs Landing (band-colored) ─────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "① Target vs Landing  (band-colored)")
    for band in BANDS:
        mask = np.array([r['band'] == band["name"] for r in sim_results])
        if not mask.any(): continue
        ax1.fill_between(targets[mask],
                         actual_means[mask] - actual_stds[mask],
                         actual_means[mask] + actual_stds[mask],
                         alpha=0.15, color=band["color"])
        ax1.plot(targets[mask], actual_means[mask], 'o-',
                 color=band["color"], lw=1.5, ms=4, label=f"{band['name']} real")
        ax1.plot(targets[mask], pred_lands[mask], '--',
                 color=band["color"], lw=1, ms=3, alpha=0.6)
    ax1.plot(targets, targets, ':', color=GRAY, lw=1.5, label='Perfect')
    ax1.set_xlabel("Target (m)"); ax1.set_ylabel("Landing (m)")
    ax1.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 2: Real error per target (band-colored bars) ───────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "② Real Error per Target")
    ax2.bar(targets, actual_errs * 100,
            width=np.diff(np.concatenate([[targets[0]], targets]))[0]*0.8,
            color=band_colors, alpha=0.85)
    ax2.axhline(10, color=RED,   linestyle='--', lw=1.5, label='10 cm')
    ax2.axhline(5,  color=GREEN, linestyle=':',  lw=1.2, label='5 cm')
    ax2.set_xlabel("Target (m)"); ax2.set_ylabel("Error (cm)")
    legend_patches = [Patch(color=b["color"], label=b["name"]) for b in BANDS]
    legend_patches += [Line2D([0],[0], color=RED,   linestyle='--', label='10cm'),
                       Line2D([0],[0], color=GREEN,  linestyle=':',  label='5cm')]
    ax2.legend(handles=legend_patches, fontsize=7,
               facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 3: World-model bias ─────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "③ World-Model Bias (pred − real)")
    ax3.bar(targets, model_bias * 100,
            width=np.diff(np.concatenate([[targets[0]], targets]))[0]*0.8,
            color=band_colors, alpha=0.85)
    ax3.axhline( 5, color=GREEN, linestyle='--', lw=1, label='±5 cm')
    ax3.axhline(-5, color=GREEN, linestyle='--', lw=1)
    ax3.axhline(0,  color='white', lw=0.8)
    ax3.set_xlabel("Target (m)"); ax3.set_ylabel("Bias (cm)")
    ax3.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 4: Per-band success rate breakdown ──────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    style_ax(ax4, "④ Per-Band Success Rate Breakdown")
    band_names = [b["name"] for b in BANDS]
    x = np.arange(len(band_names))
    w = 0.25
    for j, thresh, label, col in [
        (0, GRADE_A, '≤5cm (A)',  GREEN),
        (1, GRADE_B, '≤10cm (B)', YELLOW),
        (2, GRADE_C, '≤15cm (C)', ORANGE),
    ]:
        rates = []
        for band in BANDS:
            mask = np.array([r['band'] == band["name"] for r in sim_results])
            ae_band = actual_errs[mask]
            rates.append(np.mean(ae_band <= thresh) * 100 if len(ae_band) > 0 else 0)
        ax4.bar(x + (j-1)*w, rates, w, color=col, alpha=0.85, label=label)
    ax4.set_xticks(x); ax4.set_xticklabels(band_names, color='white')
    ax4.set_ylabel("% targets within threshold")
    ax4.set_ylim(0, 105)
    ax4.axhline(80, color='white', linestyle=':', lw=1, alpha=0.4)
    ax4.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 5: Throw consistency σ per target ───────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    style_ax(ax5, "⑤ Throw Consistency (σ per Target)")
    ax5.bar(targets, actual_stds * 100,
            width=np.diff(np.concatenate([[targets[0]], targets]))[0]*0.8,
            color=band_colors, alpha=0.85)
    ax5.axhline(5, color=RED, linestyle='--', lw=1.5, label='5 cm σ threshold')
    ax5.set_xlabel("Target (m)"); ax5.set_ylabel("Std dev (cm)")
    ax5.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 6: CEM optimality gap ───────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    style_ax(ax6, "⑥ CEM Optimality Gap vs Brute-Force")
    for band in BANDS:
        mask = np.array([r['target'] in
                         [e['target'] for e in offline_results
                          if band["lo"] <= e['target'] <= band["hi"]]
                         for r in offline_results])
        t_b = o_targets[mask]; g_b = o_gap[mask]
        ax6.plot(t_b, np.abs(g_b) * 100, 'o-',
                 color=band["color"], lw=1.5, ms=3, label=band["name"])
    ax6.axhline(1, color=GREEN, linestyle='--', lw=1, label='1 cm threshold')
    ax6.set_xlabel("Target (m)"); ax6.set_ylabel("|Gap| (cm)")
    ax6.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 7: Scatter all throws ───────────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 0])
    style_ax(ax7, "⑦ All Throws: Pred vs Actual Landing")
    all_preds = []; all_actuals = []; all_tgts = []; all_bcols = []
    for r in sim_results:
        for al in r['actual_landings']:
            all_preds.append(r['pred_landing'])
            all_actuals.append(al)
            all_tgts.append(r['target'])
            all_bcols.append(get_band_color(r['target']))
    all_preds = np.array(all_preds); all_actuals = np.array(all_actuals)
    sc = ax7.scatter(all_preds, all_actuals,
                     c=np.abs(all_actuals - np.array(all_tgts)) * 100,
                     cmap='RdYlGn_r', s=15, alpha=0.5, vmin=0, vmax=20)
    lims = [min(all_preds.min(), all_actuals.min()) - 0.05,
            max(all_preds.max(), all_actuals.max()) + 0.05]
    ax7.plot(lims, lims, '--', color=GRAY, lw=1.5)
    ax7.set_xlabel("WM predicted (m)"); ax7.set_ylabel("Actual landing (m)")
    cb = plt.colorbar(sc, ax=ax7); cb.set_label('|error| cm', color=GRAY)
    cb.ax.tick_params(colors=GRAY)

    # ── Panel 8: Release step vs target ──────────────────────────────────────
    ax8 = fig.add_subplot(gs[2, 1])
    style_ax(ax8, "⑧ CEM Release Step vs Target")
    for band in BANDS:
        mask = np.array([r['band'] == band["name"] for r in sim_results])
        t_b  = targets[mask]
        rs_b = np.array([r['release_step'] for r in sim_results])[mask]
        ax8.scatter(t_b, rs_b, color=band["color"], s=20, label=band["name"], alpha=0.8)
    ax8.set_xlabel("Target (m)"); ax8.set_ylabel("Release step")
    ax8.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 9: Summary stats ────────────────────────────────────────────────
    ax9 = fig.add_subplot(gs[2, 2]); ax9.axis('off')
    ax9.set_facecolor(PANEL)

    n = len(sim_results)
    wm_r2 = np.corrcoef(all_preds, all_actuals)[0,1]**2 if len(all_preds) > 1 else 0

    band_lines = ""
    for band in BANDS:
        mask = np.array([r['band'] == band["name"] for r in sim_results])
        ae_b = actual_errs[mask]
        if len(ae_b) == 0: continue
        sr_b = np.mean(ae_b <= SUCCESS_THRESH) * 100
        band_lines += (f"  {band['name']:6s}  err={np.mean(ae_b)*100:5.2f}cm  "
                       f"sr={sr_b:5.1f}%\n")

    summary = (
        f"{'EVALUATION REPORT':^40}\n"
        f"{'─'*40}\n"
        f"Targets : {n} (30 per band × 3)\n"
        f"Throws  : {N_REPEATS} per target\n\n"
        f"WORLD MODEL\n"
        f"  R²           : {wm_r2:.4f}\n"
        f"  Mean pred err: {np.mean(pred_errs)*100:.2f} cm\n"
        f"  Sys. bias    : {np.mean(model_bias)*100:+.2f} cm\n\n"
        f"REAL THROWS (overall)\n"
        f"  Mean error   : {np.mean(actual_errs)*100:.2f} cm\n"
        f"  Median error : {np.median(actual_errs)*100:.2f} cm\n"
        f"  Mean σ       : {np.mean(actual_stds)*100:.2f} cm\n\n"
        f"BY BAND\n"
        f"{band_lines}\n"
        f"GRADING (A≤5 B≤10 C≤15 F>15 cm)\n"
        f"  A: {np.sum(actual_errs<=GRADE_A):3d}  "
        f"B: {np.sum((actual_errs>GRADE_A)&(actual_errs<=GRADE_B)):3d}  "
        f"C: {np.sum((actual_errs>GRADE_B)&(actual_errs<=GRADE_C)):3d}  "
        f"F: {np.sum(actual_errs>GRADE_C):3d}\n\n"
        f"CEM OPTIMALITY\n"
        f"  Mean gap : {np.mean(np.abs(o_gap))*100:.2f} cm\n"
        f"  Max  gap : {np.max (np.abs(o_gap))*100:.2f} cm\n"
    )
    ax9.text(0.04, 0.97, summary, transform=ax9.transAxes, fontsize=8.5,
             verticalalignment='top', fontfamily='monospace', color='white',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#0f1117', alpha=0.9))

    fig.suptitle("CEM + World Model Evaluation  —  90 Targets across 3 Bands",
                 fontsize=15, fontweight='bold', color='white', y=0.99)
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=DARK)
    print(f"[PLOT] → {save_path}")
    plt.close()
    targets      = np.array([r['target']                   for r in sim_results])
    pred_lands   = np.array([r['pred_landing']             for r in sim_results])
    actual_means = np.array([np.mean(r['actual_landings']) for r in sim_results])
    actual_stds  = np.array([np.std (r['actual_landings']) for r in sim_results])
    pred_errs    = np.abs(pred_lands   - targets)
    actual_errs  = np.abs(actual_means - targets)
    model_bias   = pred_lands - actual_means
    success_mask = actual_errs <= SUCCESS_THRESH

    o_targets  = np.array([r['target']         for r in offline_results])
    o_cem_err  = np.array([r['cem_pred_err']   for r in offline_results])
    o_brute    = np.array([r['brute_best_err'] for r in offline_results])
    o_gap      = np.array([r['optimality_gap'] for r in offline_results])

    fig = plt.figure(figsize=(20, 14))
    fig.patch.set_facecolor('#0f1117')
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.38)

    DARK   = '#0f1117'
    PANEL  = '#1a1d27'
    CYAN   = '#00d4ff'
    ORANGE = '#ff7043'
    GREEN  = '#69f0ae'
    YELLOW = '#ffeb3b'
    RED    = '#ff5252'
    GRAY   = '#8892a4'

    def style_ax(ax, title):
        ax.set_facecolor(PANEL)
        for sp in ax.spines.values(): sp.set_color('#2a2d3e')
        ax.tick_params(colors=GRAY, labelsize=8)
        ax.xaxis.label.set_color(GRAY)
        ax.yaxis.label.set_color(GRAY)
        ax.set_title(title, color='white', fontsize=10, fontweight='bold', pad=8)
        ax.grid(True, alpha=0.15, color='white')

    # ── Panel 1: Target vs Landing ────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "① Target vs Landing Distance")
    ax1.fill_between(targets, actual_means - actual_stds, actual_means + actual_stds,
                     alpha=0.2, color=CYAN, label='±1σ real')
    ax1.plot(targets, actual_means, 'o-',  color=CYAN,   lw=2,  ms=6, label='Real (mean)')
    ax1.plot(targets, pred_lands,   's--', color=ORANGE, lw=2,  ms=5, label='WM pred')
    ax1.plot(targets, targets,      ':',   color=GRAY,   lw=1.5,      label='Perfect')
    ax1.scatter(targets[success_mask],  actual_means[success_mask],
                s=80, color=GREEN,  zorder=5, marker='*', label='✓ ≤10cm')
    ax1.scatter(targets[~success_mask], actual_means[~success_mask],
                s=80, color=RED,    zorder=5, marker='x', label='✗ >10cm')
    ax1.set_xlabel("Target (m)"); ax1.set_ylabel("Landing (m)")
    ax1.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 2: Error comparison bar chart ───────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "② Pred vs Real Error per Target")
    x = np.arange(len(targets)); w = 0.35
    bars1 = ax2.bar(x - w/2, pred_errs   * 100, w, color=ORANGE, alpha=0.85, label='WM pred error')
    bars2 = ax2.bar(x + w/2, actual_errs * 100, w, color=CYAN,   alpha=0.85, label='Real error')
    ax2.axhline(10, color=RED,   linestyle='--', lw=1.5, label='10 cm')
    ax2.axhline(5,  color=GREEN, linestyle=':',  lw=1.2, label='5 cm')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{t:.2f}" for t in targets], rotation=45, ha='right', fontsize=7)
    ax2.set_xlabel("Target (m)"); ax2.set_ylabel("Error (cm)")
    ax2.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 3: World model bias ─────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "③ World-Model Bias (pred − real)")
    colors3 = [GREEN if abs(b) <= 0.05 else RED for b in model_bias]
    ax3.bar(targets, model_bias * 100, width=(targets[1]-targets[0])*0.7,
            color=colors3, alpha=0.85)
    ax3.axhline( 5, color=GREEN, linestyle='--', lw=1, label='±5 cm band')
    ax3.axhline(-5, color=GREEN, linestyle='--', lw=1)
    ax3.axhline(0,  color='white', lw=0.8)
    ax3.set_xlabel("Target (m)"); ax3.set_ylabel("Bias (cm)")
    ax3.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 4: Throw consistency (std dev per target) ───────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    style_ax(ax4, "④ Throw Consistency (σ per Target)")
    ax4.bar(targets, actual_stds * 100,
            width=(targets[1]-targets[0])*0.7, color=YELLOW, alpha=0.85)
    ax4.axhline(5,  color=RED,   linestyle='--', lw=1.5, label='5 cm σ threshold')
    ax4.set_xlabel("Target (m)"); ax4.set_ylabel("Std dev (cm)")
    ax4.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 5: CEM optimality (gap vs brute force) ──────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    style_ax(ax5, "⑤ CEM Optimality Gap vs Brute-Force")
    ax5.plot(o_targets, o_cem_err  * 100, 's-', color=ORANGE, lw=2, ms=5, label='CEM error')
    ax5.plot(o_targets, o_brute    * 100, 'o-', color=CYAN,   lw=2, ms=5, label='Brute-force best')
    ax5.fill_between(o_targets, o_brute*100, o_cem_err*100,
                     alpha=0.2, color=RED, label='Optimality gap')
    ax5.set_xlabel("Target (m)"); ax5.set_ylabel("Error (cm)")
    ax5.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 6: Success rate graded ─────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    style_ax(ax6, "⑥ Per-Target Success Rate")
    success_rates = []
    for r in sim_results:
        lands = np.array(r['actual_landings'])
        rate  = np.mean(np.abs(lands - r['target']) <= SUCCESS_THRESH) * 100
        success_rates.append(rate)
    success_rates = np.array(success_rates)
    colors6 = [GREEN if s >= 80 else YELLOW if s >= 50 else RED for s in success_rates]
    ax6.bar(targets, success_rates,
            width=(targets[1]-targets[0])*0.7, color=colors6, alpha=0.85)
    ax6.axhline(80, color=GREEN,  linestyle='--', lw=1.2, label='80% target')
    ax6.axhline(50, color=YELLOW, linestyle=':',  lw=1.0, label='50% target')
    ax6.set_ylim(0, 105)
    ax6.set_xlabel("Target (m)"); ax6.set_ylabel("Success rate (%)")
    ax6.legend(fontsize=7, facecolor=PANEL, labelcolor='white', framealpha=0.7)

    # ── Panel 7: Scatter — pred vs actual (all individual throws) ─────────────
    ax7 = fig.add_subplot(gs[2, 0])
    style_ax(ax7, "⑦ All Throws: Pred vs Actual Landing")
    all_preds   = []
    all_actuals = []
    all_tgts    = []
    for r in sim_results:
        for al in r['actual_landings']:
            all_preds.append(r['pred_landing'])
            all_actuals.append(al)
            all_tgts.append(r['target'])
    all_preds   = np.array(all_preds)
    all_actuals = np.array(all_actuals)
    sc = ax7.scatter(all_preds, all_actuals,
                     c=np.abs(all_actuals - np.array(all_tgts)) * 100,
                     cmap='RdYlGn_r', s=30, alpha=0.7, vmin=0, vmax=20)
    lims = [min(all_preds.min(), all_actuals.min()) - 0.05,
            max(all_preds.max(), all_actuals.max()) + 0.05]
    ax7.plot(lims, lims, '--', color=GRAY, lw=1.5, label='y=x')
    ax7.set_xlabel("WM predicted landing (m)"); ax7.set_ylabel("Actual landing (m)")
    cb = plt.colorbar(sc, ax=ax7); cb.set_label('|error| cm', color=GRAY)
    cb.ax.yaxis.set_tick_params(color=GRAY); cb.ax.tick_params(colors=GRAY)
    ax7.legend(fontsize=7, facecolor=PANEL, labelcolor='white')

    # ── Panel 8: Release step distribution ───────────────────────────────────
    ax8 = fig.add_subplot(gs[2, 1])
    style_ax(ax8, "⑧ CEM Release Step Distribution")
    rel_steps = [r['release_step'] for r in sim_results]
    ax8.scatter(targets, rel_steps, color=CYAN, s=60, zorder=3)
    ax8.set_xlabel("Target (m)"); ax8.set_ylabel("Release step")
    for t, rs, err in zip(targets, rel_steps, actual_errs):
        color = GREEN if err <= SUCCESS_THRESH else RED
        ax8.plot([t, t], [0, rs], color=color, alpha=0.4, lw=1.5)

    # ── Panel 9: Summary stats text ───────────────────────────────────────────
    ax9 = fig.add_subplot(gs[2, 2]); ax9.axis('off')
    ax9.set_facecolor(PANEL)

    n = len(sim_results)
    grade_a = np.sum(actual_errs <= GRADE_A)
    grade_b = np.sum((actual_errs > GRADE_A) & (actual_errs <= GRADE_B))
    grade_c = np.sum((actual_errs > GRADE_B) & (actual_errs <= GRADE_C))
    grade_f = np.sum(actual_errs  > GRADE_C)
    mean_sr  = np.mean(success_rates)
    wm_r2    = np.corrcoef(all_preds, all_actuals)[0,1]**2

    summary = (
        f"{'EVALUATION REPORT':^38}\n"
        f"{'─'*38}\n"
        f"Targets : {n}   Repeats/target : {N_REPEATS}\n\n"
        f"WORLD MODEL\n"
        f"  R²               : {wm_r2:.4f}\n"
        f"  Mean pred err    : {np.mean(pred_errs)*100:.2f} cm\n"
        f"  Sys. bias        : {np.mean(model_bias)*100:+.2f} cm\n\n"
        f"REAL THROWS\n"
        f"  Mean error       : {np.mean(actual_errs)*100:.2f} cm\n"
        f"  Median error     : {np.median(actual_errs)*100:.2f} cm\n"
        f"  Mean σ           : {np.mean(actual_stds)*100:.2f} cm\n"
        f"  Avg success rate : {mean_sr:.1f}%\n\n"
        f"GRADING (mean real error)\n"
        f"  A (≤5 cm)  : {grade_a}/{n}\n"
        f"  B (≤10 cm) : {grade_b}/{n}\n"
        f"  C (≤15 cm) : {grade_c}/{n}\n"
        f"  F (>15 cm) : {grade_f}/{n}\n\n"
        f"CEM OPTIMALITY\n"
        f"  Mean gap vs brute: {np.mean(np.abs(o_gap))*100:.2f} cm\n"
        f"  Max  gap vs brute: {np.max (np.abs(o_gap))*100:.2f} cm\n"
    )
    ax9.text(0.05, 0.97, summary, transform=ax9.transAxes, fontsize=9,
             verticalalignment='top', fontfamily='monospace', color='white',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#0f1117', alpha=0.9))

    fig.suptitle("CEM + World Model Evaluation Report",
                 fontsize=16, fontweight='bold', color='white', y=0.98)
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=DARK)
    print(f"[PLOT] → {save_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Text summary
# ══════════════════════════════════════════════════════════════════════════════
def write_summary(sim_results, offline_results, save_path):
    targets      = np.array([r['target']                   for r in sim_results])
    pred_lands   = np.array([r['pred_landing']             for r in sim_results])
    actual_means = np.array([np.mean(r['actual_landings']) for r in sim_results])
    actual_stds  = np.array([np.std (r['actual_landings']) for r in sim_results])
    pred_errs    = np.abs(pred_lands   - targets)
    actual_errs  = np.abs(actual_means - targets)
    model_bias   = pred_lands - actual_means
    o_gap        = np.array([r['optimality_gap'] for r in offline_results])

    lines = []
    lines.append("=" * 70)
    lines.append("CEM + WORLD MODEL EVALUATION REPORT — 90 TARGETS / 3 BANDS")
    lines.append("=" * 70)
    lines.append(f"Throws per target    : {N_REPEATS}")
    lines.append(f"Success threshold    : {SUCCESS_THRESH*100:.0f} cm")
    lines.append("")

    # Per-band summary
    lines.append("BAND SUMMARY")
    lines.append("-" * 70)
    lines.append(f"  {'Band':8} {'Range':12} {'N':>4} {'MeanErr':>9} {'MedianErr':>10} "
                 f"{'MeanSig':>9} {'A':>4} {'B':>4} {'C':>4} {'F':>4} {'SR%':>6}")
    lines.append("-" * 70)
    for band in BANDS:
        mask = np.array([r['band'] == band["name"] for r in sim_results])
        ae_b = actual_errs[mask]; sig_b = actual_stds[mask]
        if len(ae_b) == 0: continue
        a = np.sum(ae_b <= GRADE_A)
        b = np.sum((ae_b > GRADE_A) & (ae_b <= GRADE_B))
        c = np.sum((ae_b > GRADE_B) & (ae_b <= GRADE_C))
        f = np.sum(ae_b > GRADE_C)
        sr = np.mean(ae_b <= SUCCESS_THRESH) * 100
        rng = f"{band['lo']:.2f}–{band['hi']:.2f}m"
        lines.append(f"  {band['name']:8} {rng:12} {len(ae_b):>4} "
                     f"{np.mean(ae_b)*100:>8.2f}cm {np.median(ae_b)*100:>9.2f}cm "
                     f"{np.mean(sig_b)*100:>8.2f}cm {a:>4} {b:>4} {c:>4} {f:>4} {sr:>5.1f}%")
    lines.append("")

    # Per-target table per band
    for band in BANDS:
        lines.append(f"{'─'*70}")
        lines.append(f"  {band['name'].upper()} BAND  ({band['lo']:.2f}–{band['hi']:.2f}m)")
        lines.append(f"{'─'*70}")
        hdr = (f"  {'Target':>8} {'Pred':>8} {'Real(μ)':>9} {'σ':>7} "
               f"{'PredErr':>9} {'RealErr':>9} {'Bias':>8} {'Gr':>4}")
        lines.append(hdr)
        lines.append(f"  {'-'*66}")
        for i, r in enumerate(sim_results):
            if r['band'] != band["name"]: continue
            ae = actual_errs[i]
            if ae <= GRADE_A:   grade = "A"
            elif ae <= GRADE_B: grade = "B"
            elif ae <= GRADE_C: grade = "C"
            else:               grade = "F"
            lines.append(
                f"  {r['target']:>8.3f} {r['pred_landing']:>8.3f} "
                f"{actual_means[i]:>9.3f} {actual_stds[i]*100:>6.2f}cm "
                f"{pred_errs[i]*100:>7.2f}cm {ae*100:>7.2f}cm "
                f"{model_bias[i]*100:>+7.2f}cm {grade:>4}"
            )
        lines.append("")

    lines.append("=" * 70)
    lines.append("AGGREGATE METRICS")
    lines.append("-" * 70)
    lines.append(f"  Total targets        : {len(sim_results)}")
    lines.append(f"  World model R²       : "
                 f"{np.corrcoef(pred_lands, actual_means)[0,1]**2:.4f}")
    lines.append(f"  Mean WM pred error   : {np.mean(pred_errs)*100:.2f} cm")
    lines.append(f"  Mean real error      : {np.mean(actual_errs)*100:.2f} cm")
    lines.append(f"  Median real error    : {np.median(actual_errs)*100:.2f} cm")
    lines.append(f"  Mean σ               : {np.mean(actual_stds)*100:.2f} cm")
    lines.append(f"  Systematic WM bias   : {np.mean(model_bias)*100:+.2f} cm")
    lines.append(f"  Within 5 cm  (A)     : {np.sum(actual_errs<=GRADE_A)}/{len(sim_results)}")
    lines.append(f"  Within 10 cm (B)     : {np.sum(actual_errs<=GRADE_B)}/{len(sim_results)}")
    lines.append(f"  Within 15 cm (C)     : {np.sum(actual_errs<=GRADE_C)}/{len(sim_results)}")
    lines.append(f"  CEM mean |opt gap|   : {np.mean(np.abs(o_gap))*100:.2f} cm")
    lines.append(f"  CEM max  |opt gap|   : {np.max(np.abs(o_gap))*100:.2f} cm")
    lines.append("=" * 70)

    report = "\n".join(lines)
    print(report)
    with open(save_path, 'w') as f:
        f.write(report)
    print(f"[REPORT] → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# CEM optimizer (runs on world model — no sim needed)
# ══════════════════════════════════════════════════════════════════════════════
def cem_optimize(world_model, joint_state, target_dist,
                 n_samples=200, n_elite_frac=0.2, n_iters=50,
                 std_min=0.01, release_min=0, release_max=40):
    n_elite  = max(2, int(n_samples * n_elite_frac))
    mean_act = np.zeros(3)
    std_act  = VEL_LIMITS * 0.3
    mean_rel = float(release_min + release_max) / 2
    std_rel  = float(release_max - release_min) / 4
    best_action  = mean_act.copy()
    best_release = int(mean_rel)
    best_reward  = -np.inf

    for _ in range(n_iters):
        samples_act = np.clip(
            np.random.normal(mean_act, std_act, (n_samples, 3)),
            -VEL_LIMITS, VEL_LIMITS)
        samples_rel = np.clip(
            np.random.normal(mean_rel, std_rel, n_samples),
            release_min, release_max).astype(int)

        rewards = np.array([
            -abs(world_model.predict(sa, sr, joint_state) - target_dist)
            for sa, sr in zip(samples_act, samples_rel)
        ])

        elite_idx = np.argsort(rewards)[-n_elite:]
        mean_act  = samples_act[elite_idx].mean(axis=0)
        std_act   = samples_act[elite_idx].std(axis=0) + 1e-5
        mean_rel  = samples_rel[elite_idx].mean()
        std_rel   = samples_rel[elite_idx].std() + 1e-5

        if rewards[elite_idx[-1]] > best_reward:
            best_reward  = rewards[elite_idx[-1]]
            best_action  = samples_act[elite_idx[-1]].copy()
            best_release = int(samples_rel[elite_idx[-1]])

        if std_act.max() < std_min and std_rel < 1.0:
            break

    pred = world_model.predict(best_action, best_release, joint_state)
    return best_action, best_release, pred


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Load world model ──────────────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] {MODEL_PATH} not found."); app.close(); return
    world_model = WorldModel(input_dim=10, hidden=128)
    world_model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    world_model.eval()
    print("[INFO] World model loaded")

    # ── Load throw data (for reference joint state) ───────────────────────────
    if not os.path.exists(THROW_DATA_PATH):
        print(f"[ERROR] {THROW_DATA_PATH} not found."); app.close(); return
    throw_data = list(np.load(THROW_DATA_PATH, allow_pickle=True))
    print(f"[INFO] Loaded {len(throw_data)} training throws")
    joint_state = np.mean([d['joint_state'] for d in throw_data], axis=0)
    print(f"[INFO] Reference joint state: {np.round(joint_state, 3)}")

    # ── Build 90-target list: 30 per band ─────────────────────────────────────
    all_targets = []
    for band in BANDS:
        targets_in_band = np.linspace(band["lo"], band["hi"], N_TARGETS_PER_BAND)
        for t in targets_in_band:
            all_targets.append({"target": round(float(t), 4), "band": band["name"]})
    print(f"\n[INFO] Generated {len(all_targets)} targets across {len(BANDS)} bands:")
    for band in BANDS:
        n = sum(1 for t in all_targets if t["band"] == band["name"])
        print(f"       {band['name']:6s} ({band['lo']:.2f}–{band['hi']:.2f}m) : {n} targets")

    # ── Run CEM for every target (pure world-model, no sim) ───────────────────
    print(f"\n{'='*60}")
    print("Running CEM on all 90 targets...")
    print(f"{'='*60}")
    action_table = []
    for i, entry in enumerate(all_targets):
        target = entry["target"]
        action, release_step, pred = cem_optimize(
            world_model, joint_state, target)
        pred_error = abs(pred - target)
        action_table.append({
            "target"      : target,
            "band"        : entry["band"],
            "action"      : action,
            "release_step": release_step,
            "pred_landing": round(float(pred), 4),
            "pred_error"  : round(float(pred_error), 4),
        })
        print(f"  [{i+1:2d}/90] {entry['band']:6s} target={target:.3f}m  "
              f"pred={pred:.3f}m  err={pred_error*100:.1f}cm  rel={release_step}")

    # ── Offline CEM quality check (brute-force comparison) ────────────────────
    offline_results = evaluate_cem_offline(action_table, world_model, throw_data)

    # ── Isaac Sim setup ───────────────────────────────────────────────────────
    sim    = SimulationContext(SimulationCfg(dt=1/60))
    device = sim.device

    sim_utils.DomeLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0))

    from pxr import UsdPhysics, UsdShade
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    plane = stage.DefinePrim("/World/GroundPlane", "Plane")
    UsdPhysics.CollisionAPI.Apply(plane)
    mat = UsdShade.Material.Define(stage, "/World/GroundMaterial")
    pb  = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pb.CreateRestitutionAttr(0.0)
    pb.CreateStaticFrictionAttr(1.0)
    pb.CreateDynamicFrictionAttr(1.0)
    UsdShade.MaterialBindingAPI.Apply(
        stage.GetPrimAtPath("/World/GroundPlane")
    ).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=RX160_USD, activate_contact_sensors=False),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(ROBOT_POS), joint_pos={n: 0.0 for n in ARM_JOINTS}),
        actuators={
            **{f"rx160_joint{i+1}": ImplicitActuatorCfg(
                joint_names_expr=[f"joint_{i+1}"],
                effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0)
               for i in range(6)},
            "rx160_gripper": ImplicitActuatorCfg(
                joint_names_expr=GRIPPER_JOINTS,
                effort_limit_sim=20.0, stiffness=500.0, damping=50.0),
        },
    )
    robot = Articulation(robot_cfg)

    box_cfg = RigidObjectCfg(
        prim_path="/World/Box",
        spawn=sim_utils.CuboidCfg(
            size=(BOX_SIZE,)*3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, enable_gyroscopic_forces=True,
                solver_position_iteration_count=8, solver_velocity_iteration_count=4,
                max_depenetration_velocity=1.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True, contact_offset=0.005, rest_offset=0.001),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.5, dynamic_friction=1.5, restitution=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(BOX_POSITION), rot=(1,0,0,0)),
    )
    box = RigidObject(box_cfg)

    sim.reset()
    robot.update(sim.get_physics_dt()); box.update(sim.get_physics_dt())
    for _ in range(30):
        sim.step(); robot.update(sim.get_physics_dt()); box.update(sim.get_physics_dt())

    print("[IK] Building chain...")
    chain       = build_ik_chain(RX160_URDF)
    bp0         = box.data.root_pos_w[0].cpu().numpy()
    cur_j       = robot.data.joint_pos[0, get_joint_ids(robot, ARM_JOINTS)].cpu().numpy()
    ik_approach = ik_solve(chain, bp0 + [0, 0, APPROACH_HEIGHT],      ROBOT_POS, cur_j)
    ik_descend  = ik_solve(chain, bp0 + [0, 0, 0.15],                 ROBOT_POS, ik_approach)
    ik_lift     = ik_solve(chain, bp0 + [0, 0, APPROACH_HEIGHT + 0.2], ROBOT_POS, ik_descend)

    # ── Real throw loop ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Running 90 targets × {N_REPEATS} real throws  (270 total throws)")
    print(f"{'='*60}\n")

    sim_results = []
    for i, entry in enumerate(action_table):
        target       = float(entry['target'])
        band         = entry['band']
        action       = list(entry['action'])
        release_step = int(entry['release_step'])
        pred_landing = float(entry['pred_landing'])

        actual_landings = []; attempts = 0
        print(f"\n[{i+1:2d}/90] {band:6s}  target={target:.3f}m  "
              f"pred={pred_landing:.3f}m  rel={release_step}")

        while len(actual_landings) < N_REPEATS and attempts < N_REPEATS * 3:
            attempts += 1
            reset_box(box, device)
            landing = execute_throw(sim, robot, box, device,
                                    ik_approach, ik_descend, ik_lift,
                                    action, release_step)
            if landing is not None:
                actual_landings.append(landing)
                err = abs(landing - target) * 100
                print(f"   [{len(actual_landings)}/{N_REPEATS}] actual={landing:.3f}m  "
                      f"err={err:.1f}cm  {'✓' if err<=10 else '✗'}")
            else:
                print(f"   attempt {attempts}: invalid — retrying")

        if not actual_landings:
            print(f"   [WARN] No valid throws for {target:.3f}m — skipping"); continue

        mean_a = np.mean(actual_landings)
        sim_results.append({
            'target'         : target,
            'band'           : band,
            'action'         : action,
            'release_step'   : release_step,
            'pred_landing'   : pred_landing,
            'actual_landings': actual_landings,
            'mean_actual'    : round(float(mean_a), 4),
            'real_error'     : round(float(abs(mean_a - target)), 4),
            'model_bias'     : round(float(pred_landing - mean_a), 4),
            'n_throws'       : len(actual_landings),
        })

    # ── Save, plot, report ────────────────────────────────────────────────────
    with open(SAVE_RESULTS, 'wb') as f:
        pickle.dump({'sim_results': sim_results, 'offline_results': offline_results}, f)
    print(f"\n[DATA] Results → {SAVE_RESULTS}")

    make_evaluation_plots(sim_results, offline_results, SAVE_PLOT)
    write_summary(sim_results, offline_results, SAVE_SUMMARY)

    app.close()


if __name__ == "__main__":
    main()