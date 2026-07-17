"""
Parallel Multi-Target SAC Throwing — JACO2 — InteractiveScene Cloner
Uses Isaac Lab's InteractiveScene with {ENV_REGEX_NS} for GPU-batched parallel.
All robot/box operations are single batched tensor calls — no Python loops.
Custom PyTorch SAC.

Usage:
    ~/IsaacLab/isaaclab.sh -p ~/kinova_reach/train_parallel.py --headless --num_envs 16
"""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_episodes", type=int, default=3000)
parser.add_argument("--num_envs", type=int, default=16)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch, torch.nn as nn, numpy as np, math, csv, os, time
from collections import deque
from isaaclab.utils import configclass

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from ikpy.chain import Chain
from torch.utils.tensorboard import SummaryWriter

# ============================================================
# CONSTANTS
# ============================================================
JACO2_USD  = "/home/guruubuntu/kinova_usd/j2n7s300_instanceable.usd"
JACO2_URDF = "/home/guruubuntu/kinova_reach/jaco2/j2n7s300_fixed.urdf"
ROBOT_POS  = (0.1, -0.05, 0.0)
EE_BODY_IDX = 8
BOX_SPAWN_Z = 0.1
NUM_ENVS    = args.num_envs

THROW_POSE_DICT = {
    "j2n7s300_joint_2": 3.6,
    "j2n7s300_joint_3": -0.60,
    "j2n7s300_joint_4": 4.6,
    "j2n7s300_joint_5": 1.57,
    "j2n7s300_joint_6": math.pi,
    "j2n7s300_joint_7": 0.0,
}

OBS_DIM = 6; ACT_DIM = 2
MAX_THROW = 80; MIN_REL = 0; MAX_REL = 60
SUCCESS_T = 0.10; MAX_SWING = 10.0
MIN_TDIST = 0.3; MAX_TDIST = 1.6
HOLD_STEPS = 40
APPROACH, DESCEND, CLOSE = range(3)

LOG_DIR  = os.path.expanduser("~/kinova_reach/sac_parallel_logs")
SAVE_DIR = os.path.expanduser("~/kinova_reach/sac_parallel_models")

# ============================================================
# SCENE CONFIG — uses cloner via {ENV_REGEX_NS}
# ============================================================
@configclass
class ThrowSceneCfg(InteractiveSceneCfg):
    """Scene with JACO2 + box, cloned across num_envs."""

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=JACO2_USD,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=ROBOT_POS,
            joint_pos={
                "j2n7s300_joint_1": 0.0, "j2n7s300_joint_2": 2.9,
                "j2n7s300_joint_3": 0.0, "j2n7s300_joint_4": 1.3,
                "j2n7s300_joint_5": 0.0, "j2n7s300_joint_6": 1.5,
                "j2n7s300_joint_7": 0.0,
                **{f"j2n7s300_joint_finger_{i}": 0.0 for i in range(1, 4)},
                **{f"j2n7s300_joint_finger_tip_{i}": 0.0 for i in range(1, 4)},
            },
        ),
        actuators={
            "arm_pos": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_[1-3]", "j2n7s300_joint_[5-7]"],
                effort_limit_sim=200.0, stiffness=800.0, damping=80.0),
            "j4": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_4"],
                effort_limit_sim=200.0, stiffness=800.0, damping=80.0),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_[1-3]"],
                effort_limit_sim=200.0, stiffness=1e3, damping=1e2),
            "tips": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_tip_[1-3]"],
                effort_limit_sim=200.0, stiffness=1e3, damping=1e2),
        },
    )
    box: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=(0.05, 0.05, 0.06),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=5.0, dynamic_friction=5.0, restitution=0.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.3, 0.3, BOX_SPAWN_Z),
        ),
    )
    # Green target marker — kinematic (no physics), just visual
    target: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Target",
        spawn=sim_utils.SphereCfg(
            radius=0.05,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True, kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.9, 0.4, 0.025),
        ),
    )

# ============================================================
# CUSTOM SAC
# ============================================================
class GaussianPolicy(nn.Module):
    def __init__(s, od, ad, h=[128, 128]):
        super().__init__()
        ls = []; p = od
        for hi in h: ls += [nn.Linear(p, hi), nn.ReLU()]; p = hi
        s.trunk = nn.Sequential(*ls)
        s.mu = nn.Linear(p, ad); s.ls = nn.Linear(p, ad)
    def forward(s, o):
        h = s.trunk(o); return s.mu(h), s.ls(h).clamp(-20, 2)
    def sample(s, o):
        m, l = s(o); std = l.exp(); n = torch.distributions.Normal(m, std)
        x = n.rsample(); a = torch.tanh(x)
        lp = (n.log_prob(x) - torch.log(1 - a.pow(2) + 1e-6)).sum(-1, keepdim=True)
        return a, lp
    def det(s, o): m, _ = s(o); return torch.tanh(m)

class TwinQ(nn.Module):
    def __init__(s, od, ad, h=[128, 128]):
        super().__init__()
        def mk():
            ls = []; p = od + ad
            for hi in h: ls += [nn.Linear(p, hi), nn.ReLU()]; p = hi
            ls.append(nn.Linear(p, 1)); return nn.Sequential(*ls)
        s.q1 = mk(); s.q2 = mk()
    def forward(s, o, a):
        x = torch.cat([o, a], -1); return s.q1(x), s.q2(x)

class ReplayBuffer:
    def __init__(s, cap, od, ad, dev):
        s.cap = cap; s.dev = dev; s.ptr = 0; s.size = 0
        s.o = torch.zeros(cap, od, device=dev); s.a = torch.zeros(cap, ad, device=dev)
        s.r = torch.zeros(cap, 1, device=dev); s.no = torch.zeros(cap, od, device=dev)
        s.d = torch.zeros(cap, 1, device=dev)
    def add_batch(s, o, a, r, no, d):
        n = o.shape[0]
        for i in range(n):
            s.o[s.ptr] = o[i]; s.a[s.ptr] = a[i]; s.r[s.ptr] = r[i]
            s.no[s.ptr] = no[i]; s.d[s.ptr] = d[i]
            s.ptr = (s.ptr + 1) % s.cap; s.size = min(s.size + 1, s.cap)
    def sample(s, bs):
        idx = torch.randint(0, s.size, (bs,), device=s.dev)
        return s.o[idx], s.a[idx], s.r[idx], s.no[idx], s.d[idx]

class SACAgent:
    def __init__(s, od, ad, dev, lr=3e-4, gamma=0.99, tau=0.005, buf=100000, bs=256):
        s.dev = dev
        s.gamma = gamma
        s.tau = tau
        s.bs = bs

        s.pi = GaussianPolicy(od, ad).to(dev)
        s.q = TwinQ(od, ad).to(dev)
        s.qt = TwinQ(od, ad).to(dev)
        s.qt.load_state_dict(s.q.state_dict())

        s.pi_opt = torch.optim.Adam(s.pi.parameters(), lr=lr)
        s.q_opt = torch.optim.Adam(s.q.parameters(), lr=lr)

        # Automatic entropy tuning
        s.log_alpha = torch.tensor(0.0, dtype=torch.float32, requires_grad=True, device=dev)
        s.alpha_opt = torch.optim.Adam([s.log_alpha], lr=lr)
        s.target_entropy = -float(ad)

        s.buf = ReplayBuffer(buf, od, ad, dev)

    @property
    def alpha(s):
        return s.log_alpha.exp()

    def act(s, obs, det=False):
        with torch.no_grad():
            return s.pi.det(obs) if det else s.pi.sample(obs)[0]

    def train(s, gs=10):
        if s.buf.size < s.bs:
            return

        for _ in range(gs):
            o, a, r, no, d = s.buf.sample(s.bs)

            # Critic update
            with torch.no_grad():
                na, nlp = s.pi.sample(no)
                q1n, q2n = s.qt(no, na)
                q_target = r + s.gamma * (1 - d) * (torch.min(q1n, q2n) - s.alpha.detach() * nlp)

            q1, q2 = s.q(o, a)
            q_loss = nn.functional.mse_loss(q1, q_target) + nn.functional.mse_loss(q2, q_target)

            s.q_opt.zero_grad()
            q_loss.backward()
            s.q_opt.step()

            # Policy update
            na2, lp2 = s.pi.sample(o)
            q1n2, q2n2 = s.q(o, na2)
            q_pi = torch.min(q1n2, q2n2)
            pi_loss = (s.alpha.detach() * lp2 - q_pi).mean()

            s.pi_opt.zero_grad()
            pi_loss.backward()
            s.pi_opt.step()

            # Alpha / entropy update
            alpha_loss = -(s.log_alpha * (lp2 + s.target_entropy).detach()).mean()

            s.alpha_opt.zero_grad()
            alpha_loss.backward()
            s.alpha_opt.step()

            # Target network update
            for p, tp in zip(s.q.parameters(), s.qt.parameters()):
                tp.data.copy_(s.tau * p.data + (1 - s.tau) * tp.data)

    def save(s, path):
        torch.save({
            "pi": s.pi.state_dict(),
            "q": s.q.state_dict(),
            "qt": s.qt.state_dict(),
            "log_alpha": s.log_alpha.detach().cpu(),
        }, path)

# ============================================================
# IK (compute once, apply to all envs via batched tensors)
# ============================================================
def build_chain(p):
    return Chain.from_urdf_file(p, base_elements=["root"], last_link_vector=[0, 0, 0],
        active_links_mask=[False, False, True, True, True, True, True, True, True, False, False])

def clamp_bounds(ch, j):
    al = [l for l, m in zip(ch.links, ch.active_links_mask) if m]
    c = j.copy()
    for i, l in enumerate(al): c[i] = np.clip(c[i], *l.bounds)
    return c

def ik_solve(ch, tw, rb, cj):
    cj = clamp_bounds(ch, cj); ip = [0.0] * 11; ip[2:9] = cj.tolist()
    return np.array(ch.inverse_kinematics(
        target_position=tw - rb, initial_position=ip, max_iter=500, orientation_mode=None)[2:9])

# ============================================================
# BATCHED HELPERS — operate on robot (N, num_joints) tensors
# ============================================================
def get_arm_ids(robot):
    """Get joint indices for arm joints 1-7."""
    return [robot.joint_names.index(f"j2n7s300_joint_{i}") for i in range(1, 8)]

def get_finger_ids(robot):
    fids = [robot.joint_names.index(f"j2n7s300_joint_finger_{i}") for i in range(1, 4)]
    tids = [robot.joint_names.index(f"j2n7s300_joint_finger_tip_{i}") for i in range(1, 4)]
    return fids, tids

def set_arm_slow_batched(robot, ik_joints_np, device, finger_val=2.0):
    """Smoothly move all N robots toward ik_joints (7,) with gain 0.3. Batched."""
    N = robot.data.joint_pos.shape[0]
    arm = get_arm_ids(robot)
    fids, tids = get_finger_ids(robot)
    targets = robot.data.joint_pos_target.clone()  # (N, num_joints)
    current = robot.data.joint_pos  # (N, num_joints)
    ik_t = torch.tensor(ik_joints_np, dtype=torch.float32, device=device)  # (7,)
    for i, idx in enumerate(arm):
        targets[:, idx] = current[:, idx] + 0.3 * (ik_t[i] - current[:, idx])
    if finger_val is not None:
        for fi in fids: targets[:, fi] = finger_val
        for ti in tids: targets[:, ti] = 0.0
    robot.set_joint_position_target(targets)
    robot.write_data_to_sim()

def move_to_pose_batched(sim, scene, robot, box, device, joint_dict, steps=300, finger_val=2.0):
    """Smoothly move all robots to joint_dict targets."""
    arm = get_arm_ids(robot)
    fids, tids = get_finger_ids(robot)
    jname_to_idx = {n: robot.joint_names.index(n) for n in joint_dict}
    for _ in range(steps):
        targets = robot.data.joint_pos_target.clone()
        current = robot.data.joint_pos
        for jname, jval in joint_dict.items():
            idx = jname_to_idx[jname]
            targets[:, idx] = current[:, idx] + 0.3 * (jval - current[:, idx])
        if finger_val is not None:
            for fi in fids: targets[:, fi] = finger_val
            for ti in tids: targets[:, ti] = 0.0
        robot.set_joint_position_target(targets)
        robot.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

def hold_pose_batched(sim, scene, robot, box, device, joint_dict, steps=100, finger_val=2.0):
    """Hold exact target for all robots."""
    arm = get_arm_ids(robot)
    fids, tids = get_finger_ids(robot)
    jname_to_idx = {n: robot.joint_names.index(n) for n in joint_dict}
    for _ in range(steps):
        targets = robot.data.joint_pos_target.clone()
        for jname, jval in joint_dict.items():
            targets[:, jname_to_idx[jname]] = jval
        if finger_val is not None:
            for fi in fids: targets[:, fi] = finger_val
            for ti in tids: targets[:, ti] = 0.0
        robot.set_joint_position_target(targets)
        robot.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

def boost_all_batched(robot, device):
    """Boost arm for throw: j4 velocity mode, others position hold, fingers strong."""
    N = robot.data.joint_pos.shape[0]
    num_joints = len(robot.joint_names)
    arm = get_arm_ids(robot)
    j4_idx = robot.joint_names.index("j2n7s300_joint_4")
    fids, tids = get_finger_ids(robot)

    indices = torch.arange(N, dtype=torch.long, device="cpu")
    robot.root_physx_view.set_dof_max_velocities(
        torch.full((N, num_joints), 15.0, device="cpu"), indices)
    robot.root_physx_view.set_dof_max_forces(
        torch.full((N, num_joints), 200.0, device="cpu"), indices)

    stiffness = robot.data.joint_stiffness.clone()
    damping = robot.data.joint_damping.clone()
    for idx in arm:
        if idx == j4_idx:
            stiffness[:, idx] = 0.0; damping[:, idx] = 200.0
        else:
            stiffness[:, idx] = 5000.0; damping[:, idx] = 500.0
    for fi in fids:
        stiffness[:, fi] = 5000.0; damping[:, fi] = 500.0
    for ti in tids:
        stiffness[:, ti] = 5000.0; damping[:, ti] = 500.0
    robot.write_joint_stiffness_to_sim(stiffness)
    robot.write_joint_damping_to_sim(damping)

def set_j4_position_mode_batched(robot):
    j4_idx = robot.joint_names.index("j2n7s300_joint_4")
    stiffness = robot.data.joint_stiffness.clone()
    damping = robot.data.joint_damping.clone()
    stiffness[:, j4_idx] = 800.0; damping[:, j4_idx] = 80.0
    robot.write_joint_stiffness_to_sim(stiffness)
    robot.write_joint_damping_to_sim(damping)

def open_fingers_batched(robot, env_mask, device):
    """Instantly open fingers for robots where env_mask is True."""
    fids, tids = get_finger_ids(robot)
    joint_pos = robot.data.joint_pos.clone()
    for fi in fids: joint_pos[env_mask, fi] = 0.0
    for ti in tids: joint_pos[env_mask, ti] = 0.0
    robot.write_joint_position_to_sim(joint_pos)
    targets = robot.data.joint_pos_target.clone()
    for fi in fids: targets[env_mask, fi] = 0.0
    for ti in tids: targets[env_mask, ti] = 0.0
    robot.set_joint_position_target(targets)
    robot.write_data_to_sim()

def settled_batched(robot, target_np, tol=0.25):
    """Check if robot 0 settled (all robots get same IK, so check one)."""
    arm = get_arm_ids(robot)
    current = robot.data.joint_pos[0, arm].cpu().numpy()
    return np.sum(np.abs(current - target_np) < tol) >= len(target_np) - 1

# ============================================================
# PARALLEL GRASP (batched)
# ============================================================
def grasp_all(sim, scene, robot, box, chain, device, targets_world, env_origins):
    """Run grasp on all robots simultaneously. No j1 rotation — targets are same direction."""
    robot_base = np.array(ROBOT_POS)
    box_pos = box.data.root_pos_w[0].cpu().numpy()
    env_origin = scene.env_origins[0].cpu().numpy()
    settled_box = box_pos

    approach_world = settled_box + np.array([0.0, -0.05, 0.20])
    descend_world = settled_box + np.array([0.0, 0.0, 0.02])
    rb_world = env_origin + robot_base

    current = robot.data.joint_pos[0, get_arm_ids(robot)].cpu().numpy()
    ik_approach = ik_solve(chain, approach_world, rb_world, current)
    ik_descend = ik_solve(chain, descend_world, rb_world, ik_approach)

    state = APPROACH; hc = 0
    for _ in range(3000):
        if state == APPROACH:
            set_arm_slow_batched(robot, ik_approach, device, finger_val=None)
        elif state == DESCEND:
            set_arm_slow_batched(robot, ik_descend, device, finger_val=None)
        elif state == CLOSE:
            set_arm_slow_batched(robot, ik_descend, device, finger_val=2.0)
        sim.step(); scene.update(sim.get_physics_dt())

        if state == APPROACH and settled_batched(robot, ik_approach):
            hc += 1
            if hc >= HOLD_STEPS: state = DESCEND; hc = 0
        elif state == DESCEND and settled_batched(robot, ik_descend):
            hc += 1
            if hc >= HOLD_STEPS: state = CLOSE; hc = 0
        elif state == CLOSE:
            hc += 1
            if hc >= HOLD_STEPS * 2: break

    # Move to throw pose (j2-j7, j1 stays from grasp IK)
    move_to_pose_batched(sim, scene, robot, box, device, THROW_POSE_DICT, steps=400, finger_val=2.0)
    hold_pose_batched(sim, scene, robot, box, device, THROW_POSE_DICT, steps=100, finger_val=2.0)

    # Windup joints — same for all robots (same IK, same j1 from grasp)
    arm = get_arm_ids(robot)
    windup = robot.data.joint_pos[:, arm].clone()  # (N, 7)

    boost_all_batched(robot, device)
    return windup

# ============================================================
# GET OBS (batched)
# ============================================================
def get_obs_batched(robot, target_dists, device):
    """Get obs (N, 6) for all robots. target_dists is (N,) tensor."""
    j4_idx = robot.joint_names.index("j2n7s300_joint_4")
    j4_pos = robot.data.joint_pos[:, j4_idx]      # (N,)
    j4_vel = robot.data.joint_vel[:, j4_idx]       # (N,)
    ee_vel = robot.data.body_lin_vel_w[:, EE_BODY_IDX]  # (N, 3)
    obs = torch.stack([j4_pos, j4_vel, ee_vel[:, 0], ee_vel[:, 1], ee_vel[:, 2],
                       target_dists], dim=1)  # (N, 6)
    return obs

# ============================================================
# PARALLEL THROW (batched)
# ============================================================
def throw_all(sim, scene, robot, box, device, sac, target_dists, env_origins, targets_world, windup, det=False):
    N = robot.data.joint_pos.shape[0]
    j4_idx = robot.joint_names.index("j2n7s300_joint_4")
    arm = get_arm_ids(robot)
    fids, tids = get_finger_ids(robot)
    num_joints = len(robot.joint_names)

    obs = get_obs_batched(robot, target_dists, device)
    actions = sac.act(obs, det=det)  # (N, 2)

    swings = actions[:, 0] * MAX_SWING           # (N,) tensor
    rel_norm = (actions[:, 1] + 1.0) / 2.0       # (N,) 0-1
    release_steps = (MIN_REL + rel_norm * (MAX_REL - MIN_REL)).long().clamp(MIN_REL, MAX_REL)

    released = torch.zeros(N, dtype=torch.bool, device=device)
    release_step_np = release_steps.cpu().numpy()

    # windup is (N, 7) tensor — per-robot joint positions including per-robot j1

    for step in range(MAX_THROW):
        # Build targets for all robots
        vel_targets = torch.zeros(N, num_joints, device=device)
        pos_targets = robot.data.joint_pos_target.clone()

        # Not-released robots: swing j4 + hold others at their per-robot windup
        not_rel = ~released
        vel_targets[not_rel, j4_idx] = swings[not_rel]
        for i, idx in enumerate(arm):
            if idx != j4_idx:
                pos_targets[not_rel, idx] = windup[not_rel, i]
        for fi in fids: pos_targets[not_rel, fi] = 2.0
        for ti in tids: pos_targets[not_rel, ti] = 0.0

        # Released robots (>25 steps after): brake
        late_rel = released & (step > (release_steps + 25))
        vel_targets[late_rel, j4_idx] = 0.0
        for fi in fids: pos_targets[late_rel, fi] = 0.0
        for ti in tids: pos_targets[late_rel, ti] = 0.0

        robot.set_joint_velocity_target(vel_targets)
        robot.set_joint_position_target(pos_targets)
        robot.write_data_to_sim()

        # Check releases this step
        newly_rel = (~released) & (torch.tensor(step, device=device) >= release_steps)
        if newly_rel.any():
            released = released | newly_rel
            open_fingers_batched(robot, newly_rel, device)

        sim.step()
        scene.update(sim.get_physics_dt())

    # Wait for boxes to land
    for _ in range(200):
        sim.step(); scene.update(sim.get_physics_dt())
        if (box.data.root_pos_w[:, 2] < 0.05).all(): break

    # Compute results
    box_pos = box.data.root_pos_w[:, :2]  # (N, 2)
    tgt_pos = targets_world[:, :2]         # (N, 2)
    errors = torch.norm(box_pos - tgt_pos, dim=1)  # (N,)

    rewards = torch.zeros(N, device=device)
    for i in range(N):
        e = errors[i].item()
        if not released[i]:
            rewards[i] = -5.0
        elif e <= 1.0:
            rewards[i] = 10.0 * math.exp(-e / 0.15) - 5.0 * math.log(1 + e)
        else:
            rewards[i] = 10.0 * math.exp(-e / 0.15) - 5.0 * math.log(1 + e) - 3.0 * (e - 1.0)

    next_obs = get_obs_batched(robot, target_dists, device)
    dones = torch.ones(N, 1, device=device)

    return (obs, actions, rewards.unsqueeze(1), next_obs, dones,
            errors.cpu().numpy(), (errors < SUCCESS_T).cpu().numpy(),
            swings.cpu().numpy(), release_step_np)

# ============================================================
# MAIN
# ============================================================
def main():
    # Create scene
    scene_cfg = ThrowSceneCfg(num_envs=NUM_ENVS, env_spacing=5.0, replicate_physics=True)
    sim = SimulationContext(SimulationCfg(dt=1 / 60))
    scene = InteractiveScene(scene_cfg)
    device = sim.device

    robot = scene["robot"]
    box = scene["box"]
    target_marker = scene["target"]
    chain = build_chain(JACO2_URDF)
    env_origins = scene.env_origins  # (N, 3)

    # Logging
    run_name = time.strftime("par_%Y%m%d_%H%M%S")
    tb_dir = os.path.join(LOG_DIR, run_name)
    model_dir = os.path.join(SAVE_DIR, run_name)
    os.makedirs(tb_dir, exist_ok=True); os.makedirs(model_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_dir)

    sac = SACAgent(OBS_DIM, ACT_DIM, device, lr=3e-4, gamma=0.99, tau=0.005, buf=100000, bs=256)

    csv_path = os.path.join(tb_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["ep", "mean_err", "mean_rew", "sr", "best", "alpha"])

    success_buf = deque(maxlen=200)
    best_error = float('inf')
    total_transitions = 0

    print(f"{'='*60}")
    print(f"Parallel SAC Throw — {NUM_ENVS} robots (InteractiveScene cloner)")
    print(f"  Target range: {MIN_TDIST}-{MAX_TDIST}m")
    print(f"  TB: {tb_dir}")
    print(f"{'='*60}\n")

    for ep in range(args.num_episodes):
        if not simulation_app.is_running(): break

        # Reset scene
        sim.reset()
        scene.reset()

        # Force-write default joint positions (USD defaults override)
        joint_pos = robot.data.default_joint_pos.clone()
        joint_vel = torch.zeros_like(joint_pos)
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        sim.step(); scene.update(sim.get_physics_dt())

        for _ in range(30):
            robot.write_joint_state_to_sim(joint_pos, joint_vel)
            sim.step(); scene.update(sim.get_physics_dt())

        set_j4_position_mode_batched(robot)

        # Random targets per env — SAME DIRECTION, different distance
        # Direction from robot base toward [0.9, 0.4] (same as single-robot script)
        # This means j1 stays from grasp — no rotation needed
        dists = torch.FloatTensor(NUM_ENVS).uniform_(MIN_TDIST, MAX_TDIST).to(device)

        # Fixed direction: unit vector from ROBOT_POS toward original target [0.9, 0.4]
        dx_fixed = 0.9 - ROBOT_POS[0]  # 0.8
        dy_fixed = 0.4 - ROBOT_POS[1]  # 0.45
        d_fixed = math.sqrt(dx_fixed**2 + dy_fixed**2)
        dir_x = dx_fixed / d_fixed
        dir_y = dy_fixed / d_fixed

        # Targets in world frame (offset by env origin + robot base)
        robot_base_t = torch.tensor(ROBOT_POS, dtype=torch.float32, device=device)
        targets_world = torch.zeros(NUM_ENVS, 3, device=device)
        targets_world[:, 0] = env_origins[:, 0] + robot_base_t[0] + dists * dir_x
        targets_world[:, 1] = env_origins[:, 1] + robot_base_t[1] + dists * dir_y
        targets_world[:, 2] = 0.0

        # Teleport green target markers to target positions
        target_pose = torch.zeros(NUM_ENVS, 7, device=device)
        target_pose[:, :3] = targets_world
        target_pose[:, 2] = 0.025  # slightly above ground so visible
        target_pose[:, 3] = 1.0    # quaternion w
        target_marker.write_root_pose_to_sim(target_pose)

        # Grasp (batched) — pass targets so j1 rotates to face each target
        windup = grasp_all(sim, scene, robot, box, chain, device, targets_world, env_origins)

        # Throw
        det = (ep % 10 == 0)
        o, a, r, no, dn, errs, sucs, sw, rl = throw_all(
            sim, scene, robot, box, device, sac, dists, env_origins, targets_world, windup, det)

        # Store + train
        sac.buf.add_batch(o, a, r, no, dn)
        total_transitions += NUM_ENVS

        if total_transitions > 256:
         sac.train(gs=10)

        # Log
        me = np.mean(errs); mr = r.mean().item()
        for s in sucs: success_buf.append(float(s))
        sr = np.mean(success_buf) if success_buf else 0.0
        eb = min(errs)
        if eb < best_error: best_error = eb

        writer.add_scalar("throw/mean_error", me, ep)
        writer.add_scalar("throw/mean_reward", mr, ep)
        writer.add_scalar("throw/sr", sr, ep)
        writer.add_scalar("throw/best", best_error, ep)
        writer.add_scalar("throw/alpha", sac.alpha.item(), ep)

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, round(me, 4), round(mr, 4),
                                    round(sr, 4), round(best_error, 4), round(sac.alpha.item(), 4)])

        dt = " [det]" if det else ""
        print(f"[EP {ep:04d}] err={me:.3f} rew={mr:.2f} SR={sr:.2f} "
            f"best={best_error:.3f} alpha={sac.alpha.item():.4f} buf={sac.buf.size}{dt}")

        if ep > 0 and ep % 500 == 0:
            sp = os.path.join(model_dir, f"sac_ep{ep}.pt")
            sac.save(sp); print(f"  → {sp}")

    fp = os.path.join(model_dir, "sac_final.pt"); sac.save(fp); writer.close()
    print(f"\n{'='*60}\nDone. best={best_error:.3f}m\nModel: {fp}\n"
          f"TB: tensorboard --logdir {LOG_DIR}\n{'='*60}")
    simulation_app.close()

if __name__ == "__main__":
    main()