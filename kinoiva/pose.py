"""
JACO2 Joint Pose Tester — move to specified joint angles and hold.

Gravity is disabled on the robot so it won't collapse.
Prints body positions so you can see the arm configuration.

Usage:
    ~/IsaacLab/isaaclab.sh -p ~/kinova_reach/test_pose.py

Edit DESIRED_JOINTS below to test different configurations.
"""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
import numpy as np
import math

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

# ============================================================
# EDIT THESE — target joint angles in radians
# ============================================================
DESIRED_JOINTS = {
    "j2n7s300_joint_1": 0.61,       # base rotation (atan2 toward target)
    "j2n7s300_joint_2": 4.28,       # shoulder
    "j2n7s300_joint_3": -0.60,      # elbow
    "j2n7s300_joint_4": 1.20,       # forearm roll
    "j2n7s300_joint_5": math.pi,    # wrist 1 — straightened
    "j2n7s300_joint_6": math.pi,    # wrist 2 — straightened
    "j2n7s300_joint_7": 0.0,        # wrist 3
}

FINGER_VAL = 1.5   # 0.0 = open, 1.5 = closed

ROBOT_POS = (0.1, -0.05, 0.0)
JACO2_USD = "/home/guruubuntu/kinova_usd/j2n7s300_instanceable.usd"

# ============================================================
# SIM SETUP
# ============================================================
def build_sim():
    sim = SimulationContext(SimulationCfg(dt=1/60))
    device = sim.device
    sim_utils.DomeLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0))

    from pxr import UsdPhysics, Gf
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    plane = stage.DefinePrim("/World/GroundPlane", "Plane")
    UsdPhysics.CollisionAPI.Apply(plane)
    if plane.HasAttribute("xformOp:scale"):
        plane.GetAttribute("xformOp:scale").Set(Gf.Vec3f(100.0, 100.0, 1.0))

    # Init state uses safe values within joint limits
    # j2: [0.524, 5.760], j4: [0.524, 5.760]
    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=JACO2_USD, activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True)),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=ROBOT_POS,
            joint_pos={
                "j2n7s300_joint_1": 0.0,
                "j2n7s300_joint_2": 0.6,
                "j2n7s300_joint_3": 0.0,
                "j2n7s300_joint_4": 5.6,
                "j2n7s300_joint_5": 0.0,
                "j2n7s300_joint_6": 1.5,
                "j2n7s300_joint_7": 0.0,
                **{f"j2n7s300_joint_finger_{i}": 0.0 for i in range(1, 4)},
                **{f"j2n7s300_joint_finger_tip_{i}": 0.0 for i in range(1, 4)},
            },
        ),
        actuators={
            "jaco2_arm": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_[1-7]"],
                effort_limit_sim=200.0, stiffness=800.0, damping=80.0),
            "jaco2_hand": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_[1-3]"],
                effort_limit_sim=10.0, stiffness=1e3, damping=1e2),
            "jaco2_finger_tips": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_tip_[1-3]"],
                effort_limit_sim=10.0, stiffness=1e3, damping=1e2),
        },
    )
    robot = Articulation(robot_cfg)
    return sim, robot, device

# ============================================================
# MAIN
# ============================================================
def main():
    sim, robot, device = build_sim()

    # Reset sim
    sim.reset()
    robot.update(sim.get_physics_dt())

    # Force-write initial joint positions to avoid USD defaults
    desired = robot.data.default_joint_pos[0].clone()
    robot.write_joint_position_to_sim(desired.unsqueeze(0))
    robot.write_joint_velocity_to_sim(torch.zeros_like(desired).unsqueeze(0))
    sim.step(); robot.update(sim.get_physics_dt())

    # Settle at init
    for _ in range(30):
        robot.write_joint_position_to_sim(desired.unsqueeze(0))
        robot.write_joint_velocity_to_sim(torch.zeros_like(desired).unsqueeze(0))
        sim.step(); robot.update(sim.get_physics_dt())

    print(f"\n{'='*60}")
    print(f"JACO2 Pose Tester")
    print(f"{'='*60}")
    print(f"Target joints:")
    for name, val in DESIRED_JOINTS.items():
        print(f"  {name}: {val:.4f} rad ({math.degrees(val):.1f} deg)")
    print(f"Fingers: {FINGER_VAL}")
    print(f"{'='*60}\n")

    print("[PHASE 1] Moving to target pose (slow interpolation, 500 steps)...")

    for step in range(500):
        targets = robot.data.joint_pos_target[0].clone()
        current = robot.data.joint_pos[0]

        for jname, jval in DESIRED_JOINTS.items():
            idx = robot.joint_names.index(jname)
            targets[idx] = current[idx] + 0.3 * (torch.tensor(jval, device=device) - current[idx])

        for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
            targets[robot.joint_names.index(name)] = FINGER_VAL

        robot.set_joint_position_target(targets.unsqueeze(0))
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())

        if step % 100 == 0:
            print(f"  step {step}/500...")

    print("[PHASE 2] Holding at exact target (200 steps)...")

    for step in range(200):
        targets = robot.data.joint_pos_target[0].clone()
        for jname, jval in DESIRED_JOINTS.items():
            idx = robot.joint_names.index(jname)
            targets[idx] = jval
        for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
            targets[robot.joint_names.index(name)] = FINGER_VAL
        robot.set_joint_position_target(targets.unsqueeze(0))
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())

    # ======== PRINT RESULTS ========
    print(f"\n{'='*60}")
    print(f"FINAL JOINT POSITIONS")
    print(f"{'='*60}")
    print(f"{'Joint':<40s} {'Target':>10s} {'Actual':>10s} {'Error':>10s}")
    print(f"{'-'*70}")
    for jname, jval in DESIRED_JOINTS.items():
        idx = robot.joint_names.index(jname)
        actual = robot.data.joint_pos[0, idx].item()
        err = abs(actual - jval)
        print(f"{jname:<40s} {jval:>10.4f} {actual:>10.4f} {err:>10.4f}")

    print(f"\n{'='*60}")
    print(f"BODY POSITIONS (world frame)")
    print(f"{'='*60}")
    for i, name in enumerate(robot.body_names):
        pos = robot.data.body_pos_w[0, i].cpu().numpy()
        print(f"  body[{i:2d}] {name:40s}: [{pos[0]:8.4f}, {pos[1]:8.4f}, {pos[2]:8.4f}]")

    # Print link4 → EE alignment
    link4_pos = robot.data.body_pos_w[0, 4].cpu().numpy()
    ee_pos    = robot.data.body_pos_w[0, 8].cpu().numpy()
    l4_to_ee  = ee_pos - link4_pos
    l4_to_ee_norm = np.linalg.norm(l4_to_ee)
    l4_to_ee_dir  = l4_to_ee / (l4_to_ee_norm + 1e-8)

    target = np.array([0.6, 0.3, 0.0])
    l4_to_tgt = target - link4_pos
    l4_to_tgt_dir = l4_to_tgt / (np.linalg.norm(l4_to_tgt) + 1e-8)
    dot = np.dot(l4_to_ee_dir, l4_to_tgt_dir)

    print(f"\n{'='*60}")
    print(f"ALIGNMENT CHECK (link4 → EE vs link4 → target[0.6, 0.3, 0.0])")
    print(f"{'='*60}")
    print(f"  link4:         {link4_pos.round(4)}")
    print(f"  EE:            {ee_pos.round(4)}")
    print(f"  target:        {target}")
    print(f"  link4→EE:      {l4_to_ee.round(4)} (len={l4_to_ee_norm:.4f})")
    print(f"  link4→EE dir:  {l4_to_ee_dir.round(4)}")
    print(f"  link4→TGT dir: {l4_to_tgt_dir.round(4)}")
    print(f"  DOT PRODUCT:   {dot:.4f}  (1.0 = perfect alignment)")
    print(f"{'='*60}\n")

    # ======== HOLD INDEFINITELY so you can view in Isaac Sim ========
    print("[HOLDING] Arm is at target pose. Press Ctrl+C to exit.\n")
    try:
        while simulation_app.is_running():
            targets = robot.data.joint_pos_target[0].clone()
            for jname, jval in DESIRED_JOINTS.items():
                idx = robot.joint_names.index(jname)
                targets[idx] = jval
            for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
                targets[robot.joint_names.index(name)] = FINGER_VAL
            robot.set_joint_position_target(targets.unsqueeze(0))
            robot.write_data_to_sim()
            sim.step()
            robot.update(sim.get_physics_dt())
    except KeyboardInterrupt:
        print("\n[EXIT] Shutting down.")

    simulation_app.close()

if __name__ == "__main__":
    main()