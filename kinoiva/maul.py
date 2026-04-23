"""
Manual Throw Tester — JACO2.

Specify swing speed and release time, watch the throw.
No RL, no training. Just grasp → pose → throw → result.

Usage:
    ~/IsaacLab/isaaclab.sh -p ~/kinova_reach/manual_throw.py --swing -6.0 --release 0.5
    ~/IsaacLab/isaaclab.sh -p ~/kinova_reach/manual_throw.py --swing -8.0 --release 0.4 --num_throws 5
    ~/IsaacLab/isaaclab.sh -p ~/kinova_reach/manual_throw.py --swing -5.8 --release 0.5 --headless
"""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--swing", type=float, required=True, help="Swing speed in rad/s (negative = toward target)")
parser.add_argument("--release", type=float, required=True, help="Release time in seconds")
parser.add_argument("--num_throws", type=int, default=3)
parser.add_argument("--pause", type=float, default=2.0, help="Pause between throws (GUI only)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
import numpy as np
import math
import time

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from ikpy.chain import Chain

# ============================================================
# CONSTANTS
# ============================================================
JACO2_USD   = "/home/guruubuntu/kinova_usd/j2n7s300_instanceable.usd"
JACO2_URDF  = "/home/guruubuntu/kinova_reach/jaco2/j2n7s300_fixed.urdf"
BOX_SIZE    = 0.05
ROBOT_POS   = np.array([0.1, -0.05, 0.0])
BOX_SPAWN_Z = 0.1
EE_BODY_IDX = 8
HOLD_STEPS  = 80
MAX_THROW_STEPS = 80

TARGET_FIXED = np.array([0.9, 0.4, 0.0])

THROW_POSE = {
    "j2n7s300_joint_2": 3.6,
    "j2n7s300_joint_3": -0.60,
    "j2n7s300_joint_4": 4.6,
    "j2n7s300_joint_5": 1.57,
    "j2n7s300_joint_6": math.pi,
    "j2n7s300_joint_7": 0.0,
}

APPROACH, DESCEND, CLOSE = range(3)

# ============================================================
# IK
# ============================================================
def build_ik_chain(urdf_path):
    correct_mask = [False, False, True, True, True, True, True, True, True, False, False]
    return Chain.from_urdf_file(urdf_path, base_elements=["root"],
        last_link_vector=[0, 0, 0], active_links_mask=correct_mask)

def clamp_to_bounds(chain, joints_7):
    active_links = [l for l, m in zip(chain.links, chain.active_links_mask) if m]
    clamped = joints_7.copy()
    for i, link in enumerate(active_links):
        clamped[i] = np.clip(clamped[i], *link.bounds)
    return clamped

def ik_solve(chain, target_world, robot_base, current_joints):
    current_joints = clamp_to_bounds(chain, current_joints)
    initial_pos = [0.0] * 11
    initial_pos[2:9] = current_joints.tolist()
    sol = chain.inverse_kinematics(target_position=target_world - robot_base,
        initial_position=initial_pos, max_iter=500, orientation_mode=None)
    return np.array(sol[2:9])

def arm_ids(robot):
    return [robot.joint_names.index(f"j2n7s300_joint_{i}") for i in range(1, 8)]

# ============================================================
# CONTROL
# ============================================================
def set_arm_slow(robot, joint_angles, device, finger_val=None):
    ids = arm_ids(robot)
    current = robot.data.joint_pos[0]
    targets = robot.data.joint_pos_target[0].clone()
    for i, idx in enumerate(ids):
        targets[idx] = current[idx] + 0.3 * (
            torch.tensor(joint_angles[i], device=device) - current[idx])
    if finger_val is not None:
        for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
            targets[robot.joint_names.index(name)] = finger_val
        for name in [f"j2n7s300_joint_finger_tip_{i}" for i in range(1, 4)]:
            targets[robot.joint_names.index(name)] = 2.0
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()

def open_fingers(robot, device):
    joint_pos = robot.data.joint_pos[0].clone()
    for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
        joint_pos[robot.joint_names.index(name)] = 0.0
    for name in [f"j2n7s300_joint_finger_tip_{i}" for i in range(1, 4)]:
        joint_pos[robot.joint_names.index(name)] = 0.0
    robot.write_joint_position_to_sim(joint_pos.unsqueeze(0))
    targets = robot.data.joint_pos_target[0].clone()
    for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
        targets[robot.joint_names.index(name)] = 0.0
    for name in [f"j2n7s300_joint_finger_tip_{i}" for i in range(1, 4)]:
        targets[robot.joint_names.index(name)] = 0.0
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()

def joints_settled(robot, target, tol=0.25):
    current = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
    return np.sum(np.abs(current - target) < tol) >= len(target) - 1

def set_j4_position_mode(robot):
    j4_idx = robot.joint_names.index("j2n7s300_joint_4")
    stiffness = robot.data.joint_stiffness[0].clone()
    damping = robot.data.joint_damping[0].clone()
    stiffness[j4_idx] = 800.0
    damping[j4_idx] = 80.0
    robot.write_joint_stiffness_to_sim(stiffness.unsqueeze(0))
    robot.write_joint_damping_to_sim(damping.unsqueeze(0))

def boost_arm_for_throw(robot, device):
    num_joints = len(robot.joint_names)
    indices = torch.tensor([0], dtype=torch.long, device="cpu")
    robot.root_physx_view.set_dof_max_velocities(
        torch.full((1, num_joints), 25.0, device="cpu"), indices)
    robot.root_physx_view.set_dof_max_forces(
        torch.full((1, num_joints), 200.0, device="cpu"), indices)
    ids = arm_ids(robot)
    j4_idx = robot.joint_names.index("j2n7s300_joint_4")
    stiffness = robot.data.joint_stiffness[0].clone()
    damping = robot.data.joint_damping[0].clone()
    for idx in ids:
        if idx == j4_idx:
            stiffness[idx] = 0.0
            damping[idx] = 200.0
        else:
            stiffness[idx] = 5000.0
            damping[idx] = 500.0
    for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
        fidx = robot.joint_names.index(name)
        stiffness[fidx] = 5000.0
        damping[fidx] = 500.0
    for name in [f"j2n7s300_joint_finger_tip_{i}" for i in range(1, 4)]:
        fidx = robot.joint_names.index(name)
        stiffness[fidx] = 5000.0
        damping[fidx] = 500.0
    robot.write_joint_stiffness_to_sim(stiffness.unsqueeze(0))
    robot.write_joint_damping_to_sim(damping.unsqueeze(0))

def move_to_pose(sim, robot, box, device, joint_dict, steps=300, finger_val=1.5):
    for _ in range(steps):
        targets = robot.data.joint_pos_target[0].clone()
        current = robot.data.joint_pos[0]
        for jname, jval in joint_dict.items():
            idx = robot.joint_names.index(jname)
            targets[idx] = current[idx] + 0.3 * (torch.tensor(jval, device=device) - current[idx])
        if finger_val is not None:
            for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
                targets[robot.joint_names.index(name)] = finger_val
            for name in [f"j2n7s300_joint_finger_tip_{i}" for i in range(1, 4)]:
                targets[robot.joint_names.index(name)] = 2.0
        robot.set_joint_position_target(targets.unsqueeze(0))
        robot.write_data_to_sim()
        sim.step(); robot.update(sim.get_physics_dt()); box.update(sim.get_physics_dt())

def hold_pose(sim, robot, box, device, joint_dict, steps=100, finger_val=1.5):
    for _ in range(steps):
        targets = robot.data.joint_pos_target[0].clone()
        for jname, jval in joint_dict.items():
            idx = robot.joint_names.index(jname)
            targets[idx] = jval
        if finger_val is not None:
            for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
                targets[robot.joint_names.index(name)] = finger_val
            for name in [f"j2n7s300_joint_finger_tip_{i}" for i in range(1, 4)]:
                targets[robot.joint_names.index(name)] = 2.0
        robot.set_joint_position_target(targets.unsqueeze(0))
        robot.write_data_to_sim()
        sim.step(); robot.update(sim.get_physics_dt()); box.update(sim.get_physics_dt())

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

    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=JACO2_USD, activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True)),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(ROBOT_POS), joint_pos={
            "j2n7s300_joint_1": 0.0, "j2n7s300_joint_2": 2.9,
            "j2n7s300_joint_3": 0.0, "j2n7s300_joint_4": 1.3,
            "j2n7s300_joint_5": 0.0, "j2n7s300_joint_6": 1.5, "j2n7s300_joint_7": 0.0,
            **{f"j2n7s300_joint_finger_{i}": 0.0 for i in range(1, 4)},
            **{f"j2n7s300_joint_finger_tip_{i}": 0.0 for i in range(1, 4)},
        }),
        actuators={
            "jaco2_arm_pos": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_[1-3]", "j2n7s300_joint_[5-7]"],
                effort_limit_sim=200.0, stiffness=800.0, damping=80.0),
            "jaco2_j4": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_4"],
                effort_limit_sim=200.0, stiffness=800.0, damping=80.0),
            "jaco2_hand": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_[1-3]"],
                effort_limit_sim=200.0, stiffness=1e3, damping=1e2),
            "jaco2_finger_tips": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_tip_[1-3]"],
                effort_limit_sim=200.0, stiffness=1e3, damping=1e2),
        },
    )
    robot = Articulation(robot_cfg)

    BOX_WORLD_POS = np.array([0.3, 0.3, BOX_SPAWN_Z])
    box_cfg = RigidObjectCfg(prim_path="/World/Box",
        spawn=sim_utils.CuboidCfg(size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, kinematic_enabled=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=5.0, dynamic_friction=5.0, restitution=0.0)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(BOX_WORLD_POS), rot=(1.0, 0.0, 0.0, 0.0)))
    box = RigidObject(box_cfg)

    sim_utils.SphereCfg(radius=0.04,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0))
    ).func("/World/Target", sim_utils.SphereCfg(radius=0.04,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0))),
        translation=tuple(TARGET_FIXED))

    return sim, robot, box, device, BOX_WORLD_POS

# ============================================================
# RESET
# ============================================================
def reset_episode(sim, robot, box, device):
    sim.reset()
    robot.update(sim.get_physics_dt())
    box.update(sim.get_physics_dt())
    desired = robot.data.default_joint_pos[0].clone()
    robot.write_joint_position_to_sim(desired.unsqueeze(0))
    robot.write_joint_velocity_to_sim(torch.zeros_like(desired).unsqueeze(0))
    sim.step(); robot.update(sim.get_physics_dt())
    for _ in range(30):
        init_pos = robot.data.default_joint_pos[0].clone()
        robot.write_joint_position_to_sim(init_pos.unsqueeze(0))
        robot.write_joint_velocity_to_sim(torch.zeros_like(init_pos).unsqueeze(0))
        sim.step(); robot.update(sim.get_physics_dt()); box.update(sim.get_physics_dt())
    set_j4_position_mode(robot)

# ============================================================
# GRASP
# ============================================================
def run_grasp(sim, robot, box, chain, device):
    settled_box = box.data.root_pos_w[0].cpu().numpy().copy()
    approach_pos = settled_box + np.array([0.0, -0.05, 0.20])
    descend_pos = settled_box + np.array([0.0, 0.0, 0.02])
    current = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
    ik_approach = ik_solve(chain, approach_pos, ROBOT_POS, current)
    ik_descend = ik_solve(chain, descend_pos, ROBOT_POS, ik_approach)
    state = APPROACH; hold_count = 0

    for _ in range(4000):
        if state == APPROACH: set_arm_slow(robot, ik_approach, device)
        elif state == DESCEND: set_arm_slow(robot, ik_descend, device)
        elif state == CLOSE: set_arm_slow(robot, ik_descend, device, finger_val=1.5)
        sim.step(); robot.update(sim.get_physics_dt()); box.update(sim.get_physics_dt())

        if state == APPROACH and joints_settled(robot, ik_approach):
            hold_count += 1
            if hold_count >= HOLD_STEPS: state = DESCEND; hold_count = 0
        elif state == DESCEND and joints_settled(robot, ik_descend):
            hold_count += 1
            if hold_count >= HOLD_STEPS: state = CLOSE; hold_count = 0
        elif state == CLOSE:
            hold_count += 1
            if hold_count >= HOLD_STEPS * 2:
                break

    move_to_pose(sim, robot, box, device, THROW_POSE, steps=400, finger_val=1.5)
    hold_pose(sim, robot, box, device, THROW_POSE, steps=100, finger_val=1.5)

    ee_pos = robot.data.body_pos_w[0, EE_BODY_IDX].cpu().numpy()
    windup_joints = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy().tolist()
    boost_arm_for_throw(robot, device)
    return ee_pos, windup_joints

# ============================================================
# THROW
# ============================================================
def run_throw(sim, robot, box, device, swing_speed, release_sec, windup_joints):
    j4_idx = robot.joint_names.index("j2n7s300_joint_4")
    num_joints = len(robot.joint_names)
    release_step = int(release_sec * 60.0)
    release_step = max(1, min(release_step, MAX_THROW_STEPS - 1))

    released = False

    for step in range(MAX_THROW_STEPS):
        if not released:
            # Swing j4
            vel_targets = torch.zeros((1, num_joints), device=device)
            vel_targets[0, j4_idx] = swing_speed
            robot.set_joint_velocity_target(vel_targets)

            # Hold other joints + fingers closed
            pos_targets = robot.data.joint_pos_target[0].clone().unsqueeze(0)
            for i, idx in enumerate(arm_ids(robot)):
                if idx != j4_idx:
                    pos_targets[0, idx] = torch.tensor(windup_joints[i], device=device)
            for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
                pos_targets[0, robot.joint_names.index(name)] = 1.5
            for name in [f"j2n7s300_joint_finger_tip_{i}" for i in range(1, 4)]:
                pos_targets[0, robot.joint_names.index(name)] = 2.0
            robot.set_joint_position_target(pos_targets)
            robot.write_data_to_sim()

            # Teleport box to EE — perfect grip
            ee_pos_now = robot.data.body_pos_w[0, EE_BODY_IDX].cpu().numpy()
            box.write_root_pose_to_sim(torch.tensor(
                [[ee_pos_now[0], ee_pos_now[1], ee_pos_now[2], 1, 0, 0, 0]],
                dtype=torch.float32, device=device))
            box.write_root_velocity_to_sim(torch.zeros((1, 6), device=device))

        if step == release_step and not released:
            released = True
            open_fingers(robot, device)
            # Give box the EE velocity
            ee_vel = robot.data.body_lin_vel_w[0, EE_BODY_IDX].cpu().numpy()
            ee_ang_vel = robot.data.body_ang_vel_w[0, EE_BODY_IDX].cpu().numpy()
            box.write_root_velocity_to_sim(torch.tensor(
                [[ee_vel[0], ee_vel[1], ee_vel[2],
                  ee_ang_vel[0], ee_ang_vel[1], ee_ang_vel[2]]],
                dtype=torch.float32, device=device))

            j4_vel = robot.data.joint_vel[0, j4_idx].item()
            print(f"    Released at step {step} ({step/60:.2f}s)")
            print(f"    EE pos: {ee_pos_now.round(3)}")
            print(f"    EE vel: {ee_vel.round(3)} (mag={np.linalg.norm(ee_vel):.3f})")
            print(f"    j4 vel: {j4_vel:.2f} rad/s")

        if released and step > release_step + 3:
            vel_targets = torch.zeros((1, num_joints), device=device)
            robot.set_joint_velocity_target(vel_targets)
            hold = robot.data.joint_pos_target[0].clone()
            for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
                hold[robot.joint_names.index(name)] = 0.0
            robot.set_joint_position_target(hold.unsqueeze(0))
            robot.write_data_to_sim()

        sim.step(); robot.update(sim.get_physics_dt()); box.update(sim.get_physics_dt())

        box_pos = box.data.root_pos_w[0].cpu().numpy()
        if (box_pos[2] < 0.05) and released:
            break

    # Wait for landing
    for _ in range(300):
        sim.step(); box.update(sim.get_physics_dt())
        if box.data.root_pos_w[0, 2].item() < 0.05: break

    box_final = box.data.root_pos_w[0].cpu().numpy()
    error = np.linalg.norm(box_final[:2] - TARGET_FIXED[:2])
    return error, box_final

# ============================================================
# MAIN
# ============================================================
def main():
    sim, robot, box, device, box_world_pos = build_sim()
    chain = build_ik_chain(JACO2_URDF)

    print(f"\n{'='*60}")
    print(f"Manual Throw Tester")
    print(f"  Swing speed:  {args.swing:.2f} rad/s")
    print(f"  Release time: {args.release:.2f}s (step {int(args.release * 60)})")
    print(f"  Target:       {TARGET_FIXED}")
    print(f"  Throws:       {args.num_throws}")
    print(f"{'='*60}\n")

    errors = []

    for t in range(args.num_throws):
        if not simulation_app.is_running(): break

        print(f"[Throw {t+1}/{args.num_throws}] Grasping...")
        reset_episode(sim, robot, box, device)

        result = run_grasp(sim, robot, box, chain, device)
        if result[0] is None:
            print(f"  Grasp failed"); continue
        ee_pos, windup_joints = result
        print(f"  Ready — EE={ee_pos.round(3)}")

        print(f"  Throwing: swing={args.swing:.2f} rad/s, release={args.release:.2f}s")
        error, box_final = run_throw(sim, robot, box, device, args.swing, args.release, windup_joints)

        success = "SUCCESS" if error < 0.15 else "MISS"
        print(f"  [{success}] error={error:.3f}m  box_landed={box_final.round(3)}")
        errors.append(error)

        # Pause for viewing
        if args.pause > 0:
            pause_start = time.time()
            while time.time() - pause_start < args.pause:
                sim.step()
                if not simulation_app.is_running(): break

        print()

    if errors:
        print(f"{'='*60}")
        print(f"RESULTS ({len(errors)} throws)")
        print(f"  Avg error:  {np.mean(errors):.3f}m")
        print(f"  Best error: {min(errors):.3f}m")
        print(f"  Worst error:{max(errors):.3f}m")
        print(f"  Std dev:    {np.std(errors):.3f}m")
        print(f"  Successes:  {sum(1 for e in errors if e < 0.15)}/{len(errors)}")
        print(f"{'='*60}")

    simulation_app.close()

if __name__ == "__main__":
    main()