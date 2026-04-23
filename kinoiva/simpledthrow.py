"""
Simplified SAC Throwing — JACO2 — Option A: Single Action.
After grasping, moves j2-j7 to THROW_POSE. j1 is left as-is from grasp.
TensorBoard logging + model checkpoints every 500 episodes.

Usage:
    ~/IsaacLab/isaaclab.sh -p ~/kinova_reach/train_sac_simple.py

TensorBoard:
    tensorboard --logdir ~/kinova_reach/sac_throw_logs/
"""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_episodes", type=int, default=3000)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
import numpy as np
import math
import csv
import os
import time
import gymnasium as gym
from gymnasium import spaces
from collections import deque

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from ikpy.chain import Chain
from stable_baselines3 import SAC
from torch.utils.tensorboard import SummaryWriter

# ============================================================
# CONSTANTS
# ============================================================
JACO2_USD   = "/home/guruubuntu/kinova_usd/j2n7s300_instanceable.usd"
JACO2_URDF  = "/home/guruubuntu/kinova_reach/jaco2/j2n7s300_fixed.urdf"
BOX_SIZE    = 0.06
ROBOT_POS   = np.array([0.1, -0.05, 0.0])
LIFT_HEIGHT = 0.4
BOX_SPAWN_Z = 0.1
EE_BODY_IDX = 8
G           = 9.81
THETA_DEG   = 45.0
HOLD_STEPS  = 40
BOX_WIDTH   = 0.05   # narrow enough to fit between fingers
BOX_LENGTH  = 0.05
BOX_HEIGHT  = 0.06   # tall so fingers wrap around it

TARGET_FIXED = np.array([0.9, 0.4, 0.0])

# ============================================================
# THROW POSE — joints 2-7 only. j1 stays from grasp.
# ============================================================
THROW_POSE = {
    "j2n7s300_joint_2": 3.6,
    "j2n7s300_joint_3": -0.60,
    "j2n7s300_joint_4": 4.6,
    "j2n7s300_joint_5": 1.57,
    "j2n7s300_joint_6": math.pi,
    "j2n7s300_joint_7": 0.0,
}

# RL
OBS_DIM          = 6
ACT_DIM          = 2
MAX_THROW_STEPS  = 80
MIN_RELEASE_STEP = 0
MAX_RELEASE_STEP = 60
SUCCESS_THRESH   = 0.1
MAX_SWING_SPEED  = 10.0

# Logging
LOG_DIR   = os.path.expanduser("~/kinova_reach/sac_throw_logs")
SAVE_DIR  = os.path.expanduser("~/kinova_reach/sac_throw_models")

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
# BALLISTIC
# ============================================================
def compute_ballistic(release_pos, target_pos, theta_deg=45.0):
    dx = target_pos[0] - release_pos[0]
    dy = target_pos[1] - release_pos[1]
    d  = math.sqrt(dx**2 + dy**2)
    dz = target_pos[2] - release_pos[2]
    direction = math.atan2(dy, dx)
    theta = math.radians(theta_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    denom = d * math.tan(theta) - dz
    if denom <= 0:
        return None
    v0 = math.sqrt((G * d**2) / (2 * cos_t**2 * denom))
    return {"v0": v0, "t": d / (v0 * cos_t),
            "vx": v0 * cos_t * math.cos(direction),
            "vy": v0 * cos_t * math.sin(direction),
            "vz": v0 * sin_t, "direction": direction}

# ============================================================
# CONTROL HELPERS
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
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()

def open_fingers(robot, device):
    # Force-write finger positions to 0 instantly (not position target)
    joint_pos = robot.data.joint_pos[0].clone()
    for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
        joint_pos[robot.joint_names.index(name)] = 0.0
    robot.write_joint_position_to_sim(joint_pos.unsqueeze(0))
    
    # Also set position target to 0 to keep them open
    targets = robot.data.joint_pos_target[0].clone()
    for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
        targets[robot.joint_names.index(name)] = 0.0
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()

def joints_settled(robot, target, tol=0.25):
    current = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
    return np.sum(np.abs(current - target) < tol) >= len(target) - 1

def set_j4_position_mode(robot):
    j4_idx = robot.joint_names.index("j2n7s300_joint_4")
    stiffness = robot.data.joint_stiffness[0].clone()
    damping   = robot.data.joint_damping[0].clone()
    stiffness[j4_idx] = 800.0
    damping[j4_idx]   = 80.0
    robot.write_joint_stiffness_to_sim(stiffness.unsqueeze(0))
    robot.write_joint_damping_to_sim(damping.unsqueeze(0))

def boost_arm_for_throw(robot, device):
    num_joints = len(robot.joint_names)
    indices = torch.tensor([0], dtype=torch.long, device="cpu")
    robot.root_physx_view.set_dof_max_velocities(
        torch.full((1, num_joints), 15.0, device="cpu"), indices)
    robot.root_physx_view.set_dof_max_forces(
        torch.full((1, num_joints), 200.0, device="cpu"), indices)
    ids = arm_ids(robot)
    j4_idx = robot.joint_names.index("j2n7s300_joint_4")
    stiffness = robot.data.joint_stiffness[0].clone()
    damping   = robot.data.joint_damping[0].clone()
    for idx in ids:
        if idx == j4_idx:
            stiffness[idx] = 0.0
            damping[idx]   = 200.0
        else:
            stiffness[idx] = 5000.0
            damping[idx]   = 500.0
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
        robot.set_joint_position_target(targets.unsqueeze(0))
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())

def hold_pose(sim, robot, box, device, joint_dict, steps=100, finger_val=1.5):
    for _ in range(steps):
        targets = robot.data.joint_pos_target[0].clone()
        for jname, jval in joint_dict.items():
            idx = robot.joint_names.index(jname)
            targets[idx] = jval
        if finger_val is not None:
            for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
                targets[robot.joint_names.index(name)] = finger_val
        robot.set_joint_position_target(targets.unsqueeze(0))
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())

# ============================================================
# OBSERVATION
# ============================================================
def get_obs(robot, target_pos):
    j4_idx  = robot.joint_names.index("j2n7s300_joint_4")
    j4_pos  = robot.data.joint_pos[0, j4_idx].item()
    j4_vel  = robot.data.joint_vel[0, j4_idx].item()
    ee_vel  = robot.data.body_lin_vel_w[0, EE_BODY_IDX].cpu().numpy()
    ee_pos  = robot.data.body_pos_w[0, EE_BODY_IDX].cpu().numpy()
    dist    = np.linalg.norm(ee_pos[:2] - target_pos[:2])
    return np.array([j4_pos, j4_vel, *ee_vel, dist], dtype=np.float32)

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
    from pxr import UsdShade
    material_path = "/World/GroundMaterial"
    UsdShade.Material.Define(stage, material_path)
    mat_prim = stage.GetPrimAtPath(material_path)
    phys_mat = UsdPhysics.MaterialAPI.Apply(mat_prim)
    phys_mat.CreateRestitutionAttr(0.0)
    phys_mat.CreateStaticFrictionAttr(5.0)
    phys_mat.CreateDynamicFrictionAttr(5.0)
    from pxr import PhysxSchema
    binding = UsdShade.MaterialBindingAPI.Apply(plane)
    binding.Bind(UsdShade.Material(mat_prim))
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
        spawn=sim_utils.CuboidCfg(size=(BOX_WIDTH, BOX_LENGTH, BOX_HEIGHT),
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
# GRASP → THROW POSE (j2-j7 only, j1 untouched)
# ============================================================
def run_grasp_pipeline(sim, robot, box, chain, device):
    settled_box = box.data.root_pos_w[0].cpu().numpy().copy()
    approach_pos = settled_box + np.array([0.0, -0.05, 0.20])
    descend_pos  = settled_box + np.array([0.0,  0.0,  0.02])
    current = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
    ik_approach = ik_solve(chain, approach_pos, ROBOT_POS, current)
    ik_descend  = ik_solve(chain, descend_pos,  ROBOT_POS, ik_approach)
    state = APPROACH; hold_count = 0

    for _ in range(4000):
        if   state == APPROACH: set_arm_slow(robot, ik_approach, device)
        elif state == DESCEND:  set_arm_slow(robot, ik_descend,  device)
        elif state == CLOSE:    set_arm_slow(robot, ik_descend,  device, finger_val=2.0)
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

    # Move j2-j7 to throw pose, j1 untouched
    move_to_pose(sim, robot, box, device, THROW_POSE, steps=400, finger_val=2.0)
    hold_pose(sim, robot, box, device, THROW_POSE, steps=100, finger_val=2.0)

    ee_pos = robot.data.body_pos_w[0, EE_BODY_IDX].cpu().numpy()
    windup_joints = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy().tolist()
    boost_arm_for_throw(robot, device)
    return ee_pos, windup_joints

# ============================================================
# RL THROW
# ============================================================
def run_throw_episode(sim, robot, box, device, model, target_pos, windup_joints, deterministic=False):
    obs = get_obs(robot, target_pos)
    j4_idx = robot.joint_names.index("j2n7s300_joint_4")
    num_joints = len(robot.joint_names)

    action, _ = model.predict(obs, deterministic=deterministic)
    action = np.clip(action, -1.0, 1.0)

    swing_speed  = action[0] * MAX_SWING_SPEED
    release_step = int(MIN_RELEASE_STEP + (action[1] + 1.0) / 2.0 * (MAX_RELEASE_STEP - MIN_RELEASE_STEP))
    release_step = np.clip(release_step, MIN_RELEASE_STEP, MAX_RELEASE_STEP)

    released = False
    release_ee_vel = None

    for step in range(MAX_THROW_STEPS):
        if not released:
            vel_targets = torch.zeros((1, num_joints), device=device)
            vel_targets[0, j4_idx] = swing_speed
            robot.set_joint_velocity_target(vel_targets)

            pos_targets = robot.data.joint_pos_target[0].clone().unsqueeze(0)
            for i, idx in enumerate(arm_ids(robot)):
                if idx != j4_idx:
                    pos_targets[0, idx] = torch.tensor(windup_joints[i], device=device)
            for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
                pos_targets[0, robot.joint_names.index(name)] = 2.0
            robot.set_joint_position_target(pos_targets)
            robot.write_data_to_sim()

        if step == release_step and not released:
            released = True
            open_fingers(robot, device)
            release_ee_vel = robot.data.body_lin_vel_w[0, EE_BODY_IDX].cpu().numpy()
            # DON'T zero j4 velocity here — let it keep swinging

        if released and step > release_step + 25:
            # Brake j4 a few steps AFTER release
            vel_targets = torch.zeros((1, num_joints), device=device)
            robot.set_joint_velocity_target(vel_targets)
            hold = robot.data.joint_pos_target[0].clone()
            for name in [f"j2n7s300_joint_finger_{i}" for i in range(1, 4)]:
                hold[robot.joint_names.index(name)] = 0.0
            robot.set_joint_position_target(hold.unsqueeze(0))
            robot.write_data_to_sim()

        sim.step(); robot.update(sim.get_physics_dt()); box.update(sim.get_physics_dt())
        box_pos = box.data.root_pos_w[0].cpu().numpy()
        landed  = (box_pos[2] < 0.05) and released
        if landed:
            break

    if released:
        for _ in range(200):
            sim.step(); box.update(sim.get_physics_dt())
            if box.data.root_pos_w[0, 2].item() < 0.05: break

    box_pos = box.data.root_pos_w[0].cpu().numpy()
    error   = np.linalg.norm(box_pos[:2] - target_pos[:2])

    if not released:
        reward = -5.0
    else:
        if error <= 1.0:
            reward = 10.0 * math.exp(-error / 0.15) - 5.0 * math.log(1.0 + error)
        else:
            reward = 10.0 * math.exp(-error / 0.15) - 5.0 * math.log(1.0 + error) - 3.0 * (error - 1.0)

    return obs, action, reward, error, error < SUCCESS_THRESH, swing_speed, release_step, release_ee_vel

# ============================================================
# MAIN
# ============================================================
def main():
    sim, robot, box, device, box_world_pos = build_sim()
    chain = build_ik_chain(JACO2_URDF)

    # Create log and model directories
    run_name = time.strftime("run_%Y%m%d_%H%M%S")
    tb_dir = os.path.join(LOG_DIR, run_name)
    model_dir = os.path.join(SAVE_DIR, run_name)
    os.makedirs(tb_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=tb_dir)

    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32)
    act_space = spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)

    class DummyEnv(gym.Env):
        observation_space = obs_space
        action_space      = act_space
        def reset(self, **kwargs): return obs_space.sample(), {}
        def step(self, a): return obs_space.sample(), 0.0, False, False, {}

    model = SAC("MlpPolicy", DummyEnv(),
        learning_rate=3e-4, buffer_size=50_000,
        learning_starts=100, batch_size=256,
        tau=0.005, gamma=0.99, ent_coef=1.0,
        policy_kwargs=dict(net_arch=[128, 128]),
        device="cuda:0", verbose=0)

    from stable_baselines3.common.utils import configure_logger
    model.set_logger(configure_logger(0, None, "SAC", False))

    success_buf = deque(maxlen=50)
    csv_path = os.path.join(tb_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["episode", "error_m", "success", "sr_50",
                                 "reward", "swing_speed", "release_step"])

    print(f"{'='*60}")
    print(f"SAC Throw Training")
    print(f"  Target:     {TARGET_FIXED}")
    print(f"  Episodes:   {args.num_episodes}")
    print(f"  TensorBoard: {tb_dir}")
    print(f"  Models:      {model_dir}")
    print(f"  CSV:         {csv_path}")
    print(f"{'='*60}")

    release_pos = box_world_pos + np.array([0.0, 0.0, LIFT_HEIGHT])
    ballistic = compute_ballistic(release_pos, TARGET_FIXED, THETA_DEG)
    if ballistic:
        print(f"  Ballistic v0={ballistic['v0']:.2f} m/s needed")
    print(f"{'='*60}\n")

    best_error = float('inf')
    #ent = 0.1 
    #ent = model.ent_coef_tensor.item()
    try:
        ent = model.log_ent_coef.exp().item()
    except AttributeError:
        ent = 0.1 
    for ep in range(args.num_episodes):
        if not simulation_app.is_running(): break

        reset_episode(sim, robot, box, device)

        result = run_grasp_pipeline(sim, robot, box, chain, device)
        if result[0] is None:
            print(f"[EP {ep:04d}] Grasp failed — skipping")
            continue
        ee_pos, windup_joints = result

        deterministic = (ep % 10 == 0)
        obs, action, reward, error, success, swing_speed, release_step, release_ee_vel = \
            run_throw_episode(sim, robot, box, device, model, TARGET_FIXED, windup_joints, deterministic)

        # Store transition
        next_obs = get_obs(robot, TARGET_FIXED)
        model.replay_buffer.add(
            obs.reshape(1,-1), next_obs.reshape(1,-1),
            action.reshape(1,-1), np.array([reward]), np.array([True]), [{}])

        model.num_timesteps += 1
        if model.num_timesteps > model.learning_starts:
            model.train(batch_size=model.batch_size, gradient_steps=10)
            if ep < 700:
                ent = 1.0
            elif ep < 1000:
                ent = 1.0 - (1.0 - 0.3) * ((ep - 700) / 300.0)
            else:
                ent = max(0.001, 0.3 * (0.997 ** (ep - 1000)))
            model.ent_coef_tensor = torch.tensor(ent, device="cuda:0")
        else:
            ent = 1.0
        success_buf.append(float(success))
        sr = np.mean(success_buf)

        # Track best
        if error < best_error:
            best_error = error

        # ---- TensorBoard logging ----
        writer.add_scalar("throw/error_m", error, ep)
        writer.add_scalar("throw/reward", reward, ep)
        writer.add_scalar("throw/success_rate_50", sr, ep)
        writer.add_scalar("throw/swing_speed", swing_speed, ep)
        writer.add_scalar("throw/release_step", release_step, ep)
        writer.add_scalar("throw/best_error", best_error, ep)
        writer.add_scalar("throw/entropy", ent, ep)
        if release_ee_vel is not None:
            writer.add_scalar("throw/ee_vel_magnitude", np.linalg.norm(release_ee_vel), ep)

        # ---- CSV logging ----
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, round(error,4), int(success), round(sr,4),
                                     round(reward,4), round(swing_speed,2), release_step])

        # ---- Terminal output (clean) ----
        det_tag = " [det]" if deterministic else ""
        release_sec = release_step / 60.0
        print(f"[EP {ep:04d}] err={error:.3f}m  rew={reward:.3f}  "
              f"swing={swing_speed:.1f}  rel={release_sec:.2f}s  "
              f"SR={sr:.2f}  best={best_error:.3f}  ent={ent:.4f}{det_tag}")
        

        # ---- Save model every 500 episodes ----
        if ep > 0 and ep % 500 == 0:
            save_path = os.path.join(model_dir, f"sac_ep{ep}")
            model.save(save_path)
            print(f"  → Saved {save_path}.zip")

    # Final save
    final_path = os.path.join(model_dir, "sac_final")
    model.save(final_path)
    writer.close()
    print(f"\n{'='*60}")
    print(f"Training complete.")
    print(f"  Best error: {best_error:.3f}m")
    print(f"  Final model: {final_path}.zip")
    print(f"  TensorBoard: tensorboard --logdir {LOG_DIR}")
    print(f"{'='*60}")
    simulation_app.close()

if __name__ == "__main__":
    main()
