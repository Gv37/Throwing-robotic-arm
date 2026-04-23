"""
SAC Throw Task — Parallel Envs + Full Pick Every Episode
=========================================================
Each episode: INIT → APPROACH → DESCEND → CLOSE → LIFT → THROW → FOLLOW_THROUGH → WAIT_LAND
State:  [d_target, q3_t, t_norm]
Action: [vel_q3, trigger]   ← velocity control during throw
Target: 0.65m to 2.10m (actual achievable range with j3 only)

Physics settings:
  Pick/Lift:      stiffness=50000, damping=10000  (stiff, stable IK)
  Throw/Follow:   stiffness=7600,  damping=675    (realistic RX160 limits)
  VEL_Q3_MAX=3.0 rad/s  (tune based on RX160 joint velocity limits)
  FOLLOW_STEPS=10    (keep swinging after release for momentum transfer)

Run:
  conda deactivate
  cd ~/IsaacLab
  ./isaaclab.sh -p /home/guruubuntu/sac_vel.py
"""

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import collections
import random
from ikpy.chain import Chain

import csv
import time
from torch.utils.tensorboard import SummaryWriter
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass

# ============================================================
# CONFIG
# ============================================================

RX160_USD  = "/home/guruubuntu/urdf_files_dataset/urdf_files/ros-industrial/staubli/staubli_rx160_support/urdf/rx160/configuration/rx160_robot.usd"
RX160_URDF = "/home/guruubuntu/urdf_files_dataset/urdf_files/ros-industrial/staubli/staubli_rx160_support/urdf/rx160.urdf"
ROBOT_POS    = np.array([0.0, 0.0, 0.0])
BOX_SIZE     = 0.05
BOX_POSITION = np.array([0.5, 0.4, 0.05])
APPROACH_HEIGHT = 0.35

ARM_JOINTS = ["joint_1","joint_2","joint_3","joint_4","joint_5","joint_6"]
GRIPPER_JOINTS = ["finger_joint","right_outer_knuckle_joint","left_inner_finger_joint",
                  "right_inner_finger_joint","left_inner_finger_knuckle_joint",
                  "right_inner_finger_knuckle_joint"]

# ── MDP ───────────────────────────────────────────────────
TARGET_MIN   = 0.6
TARGET_MAX   = 2.2
T_MAX        = 60
DT           = 1/60        # sim timestep
VEL_Q3_MAX   = 3.3         # rad/s — max joint velocity during throw
Q3_MIN       = -2.62
Q3_MAX       =  2.62

T_INIT     = 30
T_APPROACH = 150
T_DESCEND  = 150
T_CLOSE    = 80
T_LIFT     = 150
FOLLOW_STEPS = 10
MIN_THROW_STEPS = 0      # must move at least this many steps before trigger allowed

LAMBDA  = 0.0007
BETA1   = 10.0
BETA2   = 5.6
A       = 10.0
K       = 0.1
FLOOR   = -10.0
ERROR_THRESHOLD = 0.40

NUM_ENVS  = 6
ENV_SPACE = 8.0

STATE_DIM      = 3
ACTION_DIM     = 2
HIDDEN         = 256
LR_ACTOR       = 3e-4
LR_CRITIC      = 3e-4
LR_ALPHA       = 3e-4
GAMMA          = 0.99
TAU            = 0.005
BUFFER_SIZE    = 500_000
BATCH_SIZE     = 256
TARGET_ENTROPY = -4

UPDATES_PER_STEP = NUM_ENVS

SAVE_DIR     = "/home/guruubuntu/sac_throw_models"
SAVE_PATH    = "/home/guruubuntu/sac_throw_models/sac_throw_model1.pt"
LOG_DIR      = "/home/guruubuntu/sac_throw_logs"
LOG_EVERY    = 10
MAX_EPISODES = 100_000

PICK_INIT, PICK_APPROACH, PICK_DESCEND, PICK_CLOSE, PICK_LIFT, \
    SAC_THROW, FOLLOW_THROUGH, WAIT_LAND, WAIT_RESET = range(9)
STATE_NAMES = ["INIT","APPROACH","DESCEND","CLOSE","LIFT","THROW","FOLLOW","WAIT_LAND","WAIT_RESET"]

# ============================================================
# SCENE CONFIG
# ============================================================

@configclass
class ThrowSceneCfg(InteractiveSceneCfg):

    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=RX160_USD, activate_contact_sensors=False),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos={n: 0.0 for n in ARM_JOINTS}),
        actuators={
            "rx160_joint1": ImplicitActuatorCfg(joint_names_expr=["joint_1"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint2": ImplicitActuatorCfg(joint_names_expr=["joint_2"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint3": ImplicitActuatorCfg(joint_names_expr=["joint_3"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint4": ImplicitActuatorCfg(joint_names_expr=["joint_4"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint5": ImplicitActuatorCfg(joint_names_expr=["joint_5"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint6": ImplicitActuatorCfg(joint_names_expr=["joint_6"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_gripper": ImplicitActuatorCfg(
                joint_names_expr=["finger_joint","right_outer_knuckle_joint","left_inner_finger_joint",
                                   "right_inner_finger_joint","left_inner_finger_knuckle_joint",
                                   "right_inner_finger_knuckle_joint"],
                effort_limit_sim=20.0, stiffness=500.0, damping=50.0),
        },
    )

    box: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True, contact_offset=0.005, rest_offset=0.001),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=5.0, dynamic_friction=5.0, restitution=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(BOX_POSITION), rot=(1.0, 0.0, 0.0, 0.0)
        ),
    )

# ============================================================
# SAC
# ============================================================

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x): return self.net(x)


class Actor(nn.Module):
    LOG_STD_MIN = -5
    LOG_STD_MAX = 2

    def __init__(self, state_dim, action_dim, hidden=256):
        super().__init__()
        self.net     = MLP(state_dim, hidden, hidden)
        self.mean    = nn.Linear(hidden, action_dim)
        self.log_std = nn.Linear(hidden, action_dim)

    def forward(self, state):
        h        = self.net(state)
        mean     = self.mean(h)
        log_std  = self.log_std(h).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        std      = log_std.exp()
        dist     = torch.distributions.Normal(mean, std)
        x_t      = dist.rsample()
        action   = torch.tanh(x_t)
        log_prob = (dist.log_prob(x_t) -
                    torch.log(1 - action.pow(2) + 1e-6)).sum(-1, keepdim=True)
        return action, log_prob

    def get_action(self, state_np):
        state = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action, _ = self.forward(state)
        return action.numpy()[0]

    def get_deterministic(self, state_np):
        state = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            h = self.net(state)
            return torch.tanh(self.mean(h)).numpy()[0]


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=256):
        super().__init__()
        self.q1 = MLP(state_dim + action_dim, 1, hidden)
        self.q2 = MLP(state_dim + action_dim, 1, hidden)

    def forward(self, s, a):
        sa = torch.cat([s, a], dim=-1)
        return self.q1(sa), self.q2(sa)

    def min_q(self, s, a):
        q1, q2 = self.forward(s, a)
        return torch.min(q1, q2)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = collections.deque(maxlen=capacity)

    def push(self, s, a, r, ns, d):
        self.buf.append((s, a, r, ns, d))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            torch.tensor(np.array(s),  dtype=torch.float32),
            torch.tensor(np.array(a),  dtype=torch.float32),
            torch.tensor(np.array(r),  dtype=torch.float32).unsqueeze(1),
            torch.tensor(np.array(ns), dtype=torch.float32),
            torch.tensor(np.array(d),  dtype=torch.float32).unsqueeze(1),
        )

    def __len__(self): return len(self.buf)


class SAC:
    def __init__(self):
        self.actor         = Actor(STATE_DIM, ACTION_DIM, HIDDEN)
        self.critic        = Critic(STATE_DIM, ACTION_DIM, HIDDEN)
        self.critic_target = Critic(STATE_DIM, ACTION_DIM, HIDDEN)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_opt  = optim.Adam(self.actor.parameters(),  lr=LR_ACTOR)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=LR_CRITIC)
        self.log_alpha  = torch.zeros(1, requires_grad=True)
        self.alpha_opt  = optim.Adam([self.log_alpha], lr=LR_ALPHA)
        self.buffer     = ReplayBuffer(BUFFER_SIZE)
        self.steps      = 0

    @property
    def alpha(self): return self.log_alpha.exp()

    def update(self):
        if len(self.buffer) < BATCH_SIZE:
            return {}
        s, a, r, ns, d = self.buffer.sample(BATCH_SIZE)
        with torch.no_grad():
            na, lp = self.actor(ns)
            q_tgt  = r + GAMMA*(1-d)*(self.critic_target.min_q(ns,na) - self.alpha*lp)
        q1, q2 = self.critic(s, a)
        closs  = nn.MSELoss()(q1, q_tgt) + nn.MSELoss()(q2, q_tgt)
        self.critic_opt.zero_grad(); closs.backward(); self.critic_opt.step()
        na, lp = self.actor(s)
        aloss  = (self.alpha.detach()*lp - self.critic.min_q(s,na)).mean()
        self.actor_opt.zero_grad(); aloss.backward(); self.actor_opt.step()
        alpha_loss = -(self.log_alpha*(lp+TARGET_ENTROPY).detach()).mean()
        self.alpha_opt.zero_grad(); alpha_loss.backward(); self.alpha_opt.step()
        for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
            pt.data.copy_(TAU*p.data + (1-TAU)*pt.data)
        self.steps += 1
        return {'closs': closs.item(), 'aloss': aloss.item(), 'alpha': self.alpha.item()}

    def save(self, path):
        torch.save({'actor': self.actor.state_dict(),
                    'critic': self.critic.state_dict(),
                    'log_alpha': self.log_alpha}, path)
        print(f"[SAC] Saved -> {path}")

    def load(self, path):
        ckpt = torch.load(path)
        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        self.log_alpha = ckpt['log_alpha']
        print(f"[SAC] Loaded <- {path}")

# ============================================================
# REWARD + HELPERS
# ============================================================

def reward_fn(vel_q3, prev_vel_q3, t, released=False, error=None):
    # penalize jerk (change in velocity) for smooth throw trajectory
    jerk_penalty = -LAMBDA * (vel_q3 - prev_vel_q3)**2 if t > 0 else 0.0
    if not released:
        return jerk_penalty
    if error <= ERROR_THRESHOLD:
        acc = A * np.exp(-BETA1 * error**2)
    else:
        acc = max(-K * np.exp(BETA2 * (error - ERROR_THRESHOLD)), FLOOR)
    return jerk_penalty + acc

def scale_action(raw):
    # raw[0] in [-1,1] → vel_q3 in [-VEL_Q3_MAX, VEL_Q3_MAX] rad/s
    vel_q3  = raw[0] * VEL_Q3_MAX
    # raw[1] in [-1,1] → trigger in [0,1]
    trigger = (raw[1] + 1.0) / 2.0
    return vel_q3, trigger

def normalize_state(d_target, q3, t):
    d_norm = (d_target - TARGET_MIN) / (TARGET_MAX - TARGET_MIN) * 2 - 1
    q_norm = q3 / Q3_MAX
    t_norm = t / T_MAX * 2 - 1
    return np.array([d_norm, q_norm, t_norm], dtype=np.float32)

def get_joint_ids(robot, names):
    return [robot.joint_names.index(n) for n in names if n in robot.joint_names]

def set_arm_env(robot, angles, env_id):
    ids = get_joint_ids(robot, ARM_JOINTS)
    tgt = robot.data.joint_pos_target.clone()
    for i, idx in enumerate(ids):
        if i < len(angles): tgt[env_id, idx] = float(angles[i])
    robot.set_joint_position_target(tgt)
    robot.write_data_to_sim()

def set_gripper_env(robot, open_flag, env_id):
    ids = get_joint_ids(robot, GRIPPER_JOINTS)
    val = 0.0 if open_flag else 0.4
    tgt = robot.data.joint_pos_target.clone()
    for idx in ids: tgt[env_id, idx] = val
    robot.set_joint_position_target(tgt)
    robot.write_data_to_sim()

def set_joint3_env(robot, q3_val, env_id):
    ids = get_joint_ids(robot, ARM_JOINTS)
    tgt = robot.data.joint_pos_target.clone()
    tgt[env_id, ids[2]] = float(q3_val)
    robot.set_joint_position_target(tgt)
    robot.write_data_to_sim()

def get_q3_env(robot, env_id):
    ids = get_joint_ids(robot, ARM_JOINTS)
    return robot.data.joint_pos[env_id, ids[2]].cpu().item()

def switch_to_pick_stiffness(robot, env_id):
    ids = get_joint_ids(robot, ARM_JOINTS)
    s = robot.data.joint_stiffness.clone()
    d = robot.data.joint_damping.clone()
    for idx in ids:
        s[env_id, idx] = 50000.0
        d[env_id, idx] = 10000.0
    robot.write_joint_stiffness_to_sim(s)
    robot.write_joint_damping_to_sim(d)

def switch_to_throw_stiffness(robot, env_id):
    ids = get_joint_ids(robot, ARM_JOINTS)
    s = robot.data.joint_stiffness.clone()
    d = robot.data.joint_damping.clone()
    for idx in ids:
        s[env_id, idx] = 7600.0
        d[env_id, idx] = 675.0
    robot.write_joint_stiffness_to_sim(s)
    robot.write_joint_damping_to_sim(d)

def reset_box_env(box, env_id, env_origin, device):
    pos = box.data.root_pos_w.clone()
    rot = box.data.root_quat_w.clone()
    vel = box.data.root_vel_w.clone()
    pos[env_id] = torch.tensor([
        env_origin[0] + BOX_POSITION[0],
        env_origin[1] + BOX_POSITION[1],
        BOX_POSITION[2]
    ], dtype=torch.float32, device=device)
    rot[env_id] = torch.tensor([1.0,0.0,0.0,0.0], dtype=torch.float32, device=device)
    vel[env_id] = 0.0
    box.write_root_pose_to_sim(torch.cat([pos, rot], dim=-1))
    box.write_root_velocity_to_sim(vel)

def get_box_local(box, env_id, env_origin):
    pos = box.data.root_pos_w[env_id].cpu().numpy().copy()
    pos[0] -= env_origin[0]
    pos[1] -= env_origin[1]
    return pos

# ============================================================
# VISUALIZATION HELPERS
# ============================================================

def create_ground_plane(stage):
    from pxr import UsdGeom, UsdPhysics, Gf, UsdShade, Sdf
    plane = stage.DefinePrim("/World/Ground", "Mesh")
    mesh = UsdGeom.Mesh(plane)
    size = 50.0
    mesh.CreatePointsAttr([
        (-size, -size, 0), (size, -size, 0),
        (size,  size, 0), (-size,  size, 0)
    ])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([(0, 0, 1)])
    UsdPhysics.CollisionAPI.Apply(plane)
    mat_path = "/World/Ground/Mat"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, mat_path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.4, 0.4, 0.4))
    shader.CreateInput("roughness",    Sdf.ValueTypeNames.Float).Set(0.8)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(plane).Bind(mat)

def create_target_marker(stage, env_origin, target_dist, env_id, dir_x, dir_y, color=(0.0, 1.0, 0.0)):
    from pxr import UsdGeom, Gf, UsdShade, Sdf
    prim_path = f"/World/TargetMarker_env{env_id}"
    if stage.GetPrimAtPath(prim_path):
        stage.RemovePrim(prim_path)
    tx = env_origin[0] + target_dist * dir_x
    ty = env_origin[1] + target_dist * dir_y
    cylinder = UsdGeom.Cylinder.Define(stage, prim_path)
    cylinder.CreateRadiusAttr(0.15)
    cylinder.CreateHeightAttr(0.01)
    cylinder.CreateAxisAttr("Z")
    cylinder.AddTranslateOp().Set(Gf.Vec3f(float(tx), float(ty), 0.005))
    mat_path = prim_path + "/Mat"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, mat_path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor",  Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(color[0]*0.5, color[1]*0.5, color[2]*0.5))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(cylinder).Bind(mat)

# ============================================================
# MAIN
# ============================================================

def main():
    sim    = SimulationContext(SimulationCfg(dt=DT))
    device = sim.device

    from pxr import UsdPhysics
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    create_ground_plane(stage)

    scene_cfg = ThrowSceneCfg(num_envs=NUM_ENVS, env_spacing=ENV_SPACE)
    scene     = InteractiveScene(scene_cfg)
    sim.reset()
    scene.update(sim.get_physics_dt())

    robot = scene["robot"]
    box   = scene["box"]

    for _ in range(30):
        sim.step(); scene.update(sim.get_physics_dt())

    env_origins = scene.env_origins.cpu().numpy()

    test_chain = Chain.from_urdf_file(RX160_URDF, base_elements=["base_link"])
    n    = len(test_chain.links)
    mask = [False] + [True]*6 + [False]*(n-7)
    chain = Chain.from_urdf_file(RX160_URDF, base_elements=["base_link"], active_links_mask=mask)

    bp  = np.array(BOX_POSITION)
    ori = np.array([[1,0,0],[0,-1,0],[0,0,-1]])

    def ik(pos, init_joints=None):
        i = [0.0]*n
        if init_joints is not None: i[1:7] = init_joints[:6].tolist()
        sol = chain.inverse_kinematics(
            target_position=pos, target_orientation=ori,
            initial_position=i, max_iter=2000, orientation_mode="all"
        )
        return np.array(sol[1:7])

    ik_approach = ik(bp + [0,0,APPROACH_HEIGHT])
    ik_descend  = ik(bp + [0,0,0.13], ik_approach)
    ik_lift     = ik(bp + [0,0,APPROACH_HEIGHT+0.2], ik_descend)

    throw_dir_x = BOX_POSITION[0] / np.sqrt(BOX_POSITION[0]**2 + BOX_POSITION[1]**2)
    throw_dir_y = BOX_POSITION[1] / np.sqrt(BOX_POSITION[0]**2 + BOX_POSITION[1]**2)
    env_colors = [(0.0,1.0,0.0), (0.0,0.5,1.0), (1.0,0.5,0.0), (1.0,0.0,1.0)]

    os.makedirs(SAVE_DIR, exist_ok=True)

    sac = SAC()
    if os.path.exists(SAVE_PATH):
        sac.load(SAVE_PATH)

    run_name = time.strftime("run_%Y%m%d_%H%M%S")
    tb_dir   = os.path.join(LOG_DIR, run_name)
    os.makedirs(tb_dir, exist_ok=True)
    writer   = SummaryWriter(log_dir=tb_dir)
    csv_path = os.path.join(tb_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["ep","target","landed","error","reward","steps","buf","alpha","closs","aloss"])
    print(f"[LOG] TensorBoard: tensorboard --logdir {LOG_DIR}")
    print(f"[LOG] CSV: {csv_path}")

    states            = [PICK_INIT] * NUM_ENVS
    hold_counts       = [0]         * NUM_ENVS
    d_targets         = [np.random.uniform(TARGET_MIN, TARGET_MAX) for _ in range(NUM_ENVS)]
    for e in range(NUM_ENVS):
        c = env_colors[e % len(env_colors)]
        create_target_marker(stage, env_origins[e], d_targets[e], e, throw_dir_x, throw_dir_y, color=c)
    t_steps           = [0]         * NUM_ENVS
    prev_vels         = [0.0]       * NUM_ENVS   # was prev_dq3s, now tracks prev velocity
    episode_bufs      = [[]         for _ in range(NUM_ENVS)]
    released          = [False]     * NUM_ENVS
    land_counts       = [0]         * NUM_ENVS
    last_raw          = [np.zeros(ACTION_DIM) for _ in range(NUM_ENVS)]
    first_landing_pos = [None]      * NUM_ENVS

    episode_count  = 0
    reward_history = collections.deque(maxlen=100)
    error_history  = collections.deque(maxlen=100)
    last_logs      = {'closs': 0.0, 'aloss': 0.0}

    print(f"\n{'='*60}")
    print(f"SAC Training — {NUM_ENVS} parallel envs  [VELOCITY CONTROL]")
    print(f"Target: {TARGET_MIN}m to {TARGET_MAX}m")
    print(f"VEL_Q3_MAX={VEL_Q3_MAX} rad/s  FOLLOW_STEPS={FOLLOW_STEPS}")
    print(f"MIN_THROW_STEPS={MIN_THROW_STEPS}  UPDATES_PER_STEP={UPDATES_PER_STEP}")
    print(f"TARGET_ENTROPY={TARGET_ENTROPY}  LR_ALPHA={LR_ALPHA}")
    print(f"{'='*60}\n")

    sim_utils.DomeLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0)
    )

    while app.is_running() and episode_count < MAX_EPISODES:

        # ── per-env actions ──────────────────────────────────
        for e in range(NUM_ENVS):
            s = states[e]

            if s == PICK_INIT:
                set_arm_env(robot, [0.0]*6, e)
                set_gripper_env(robot, True, e)
            elif s == PICK_APPROACH:
                set_arm_env(robot, ik_approach, e)
            elif s == PICK_DESCEND:
                set_arm_env(robot, ik_descend, e)
            elif s == PICK_CLOSE:
                set_arm_env(robot, ik_descend, e)
                set_gripper_env(robot, False, e)
            elif s == PICK_LIFT:
                set_arm_env(robot, ik_lift, e)

            elif s == SAC_THROW:
                q3_obs = get_q3_env(robot, e)
                state  = normalize_state(d_targets[e], q3_obs, t_steps[e])

                raw = sac.actor.get_action(state)
                last_raw[e] = raw

                # scale: raw[0]->vel_q3 (rad/s), raw[1]->trigger [0,1]
                vel_q3, trigger = scale_action(raw)

                # enforce minimum steps before trigger is honoured
                can_release = t_steps[e] >= MIN_THROW_STEPS

                if (trigger > 0.5 and can_release) or t_steps[e] >= T_MAX - 1:
                    # release — open gripper and transition to follow-through
                    set_gripper_env(robot, True, e)
                    released[e]    = True
                    states[e]      = FOLLOW_THROUGH
                    hold_counts[e] = 0
                    ns = normalize_state(d_targets[e], q3_obs, t_steps[e]+1)
                    # reward will be filled in at landing
                    episode_bufs[e].append((state, raw, 0.0, ns, True))
                else:
                    # integrate velocity → new position target
                    q3_new = np.clip(q3_obs + vel_q3 * DT, Q3_MIN, Q3_MAX)
                    set_joint3_env(robot, q3_new, e)
                    # jerk penalty on velocity change
                    r  = reward_fn(vel_q3, prev_vels[e], t_steps[e])
                    ns = normalize_state(d_targets[e], q3_new, t_steps[e]+1)
                    episode_bufs[e].append((state, raw, r, ns, False))
                    prev_vels[e] = vel_q3
                    t_steps[e]  += 1

            elif s == FOLLOW_THROUGH:
                # keep swinging at max velocity for FOLLOW_STEPS after release
                q3_obs = get_q3_env(robot, e)
                q3_new = np.clip(q3_obs - VEL_Q3_MAX * DT, Q3_MIN, Q3_MAX)
                set_joint3_env(robot, q3_new, e)

            elif s == WAIT_LAND:
                pass
            elif s == WAIT_RESET:
                pass

        # ── sim step ─────────────────────────────────────────
        sim.step()
        scene.update(sim.get_physics_dt())

        # ── SAC updates every sim step ───────────────────────
        for _ in range(UPDATES_PER_STEP):
            logs = sac.update()
            if logs:
                last_logs = logs

        # ── state transitions + episode bookkeeping ──────────
        for e in range(NUM_ENVS):
            hold_counts[e] += 1
            s = states[e]

            if s == PICK_INIT and hold_counts[e] >= T_INIT:
                states[e] = PICK_APPROACH; hold_counts[e] = 0

            elif s == PICK_APPROACH and hold_counts[e] >= T_APPROACH:
                states[e] = PICK_DESCEND; hold_counts[e] = 0

            elif s == PICK_DESCEND and hold_counts[e] >= T_DESCEND:
                states[e] = PICK_CLOSE; hold_counts[e] = 0

            elif s == PICK_CLOSE and hold_counts[e] >= T_CLOSE:
                states[e] = PICK_LIFT; hold_counts[e] = 0

            elif s == PICK_LIFT and hold_counts[e] >= T_LIFT:
                switch_to_throw_stiffness(robot, e)
                states[e]       = SAC_THROW
                hold_counts[e]  = 0
                t_steps[e]      = 0
                prev_vels[e]    = 0.0
                episode_bufs[e] = []
                released[e]     = False

            elif s == FOLLOW_THROUGH and hold_counts[e] >= FOLLOW_STEPS:
                switch_to_pick_stiffness(robot, e)
                land_counts[e]       = 0
                first_landing_pos[e] = None
                states[e]            = WAIT_LAND
                hold_counts[e]       = 0

            elif s == WAIT_LAND:
                land_counts[e] += 1
                bp_local = get_box_local(box, e, env_origins[e])
                bv       = box.data.root_vel_w[e].cpu().numpy()
                landed   = (bp_local[2] < 0.05 and np.linalg.norm(bv[:3]) < 0.05)

                if first_landing_pos[e] is None and bp_local[2] < 0.08:
                    first_landing_pos[e] = bp_local.copy()

                if landed or land_counts[e] >= 400:
                    hit_pos       = first_landing_pos[e] if first_landing_pos[e] is not None else bp_local
                    landing_dist  = np.sqrt(hit_pos[0]**2 + hit_pos[1]**2)
                    landing_error = abs(landing_dist - d_targets[e])

                    # backfill release reward into last transition
                    vel_q3, _ = scale_action(last_raw[e])
                    r_release = reward_fn(vel_q3, prev_vels[e], t_steps[e],
                                          released=True, error=landing_error)
                    if episode_bufs[e]:
                        s_, a_, _, ns_, d_ = episode_bufs[e][-1]
                        episode_bufs[e][-1] = (s_, a_, r_release, ns_, d_)

                    for tr in episode_bufs[e]:
                        sac.buffer.push(*tr)

                    ep_reward = sum(tr[2] for tr in episode_bufs[e])
                    reward_history.append(ep_reward)
                    error_history.append(landing_error)
                    episode_count += 1

                    closs = last_logs.get('closs', 0.0)
                    aloss = last_logs.get('aloss', 0.0)
                    alpha = sac.alpha.item()

                    print(f"[Ep {episode_count:5d}] "
                          f"target={d_targets[e]:.2f}m  landed={landing_dist:.3f}m  "
                          f"error={landing_error:.3f}m  reward={ep_reward:+.3f}  "
                          f"steps={t_steps[e]}  buf={len(sac.buffer)}  "
                          f"alpha={alpha:.3f}  closs={closs:.4f}")

                    writer.add_scalar("sac/reward",      ep_reward,      episode_count)
                    writer.add_scalar("sac/error",       landing_error,  episode_count)
                    writer.add_scalar("sac/landed",      landing_dist,   episode_count)
                    writer.add_scalar("sac/target",      d_targets[e],   episode_count)
                    writer.add_scalar("sac/steps",       t_steps[e],     episode_count)
                    writer.add_scalar("sac/alpha",       alpha,          episode_count)
                    writer.add_scalar("sac/buffer_size", len(sac.buffer),episode_count)
                    writer.add_scalar("sac/critic_loss", closs,          episode_count)
                    writer.add_scalar("sac/actor_loss",  aloss,          episode_count)

                    if episode_count % LOG_EVERY == 0:
                        writer.add_scalar("sac/mean_reward", np.mean(reward_history), episode_count)
                        writer.add_scalar("sac/mean_error",  np.mean(error_history),  episode_count)
                        print(f"  >> Mean {LOG_EVERY} eps: "
                              f"reward={np.mean(reward_history):+.3f}  "
                              f"error={np.mean(error_history):.3f}m  "
                              f"alpha={alpha:.3f}")

                    with open(csv_path, "a", newline="") as f:
                        csv.writer(f).writerow([
                            episode_count, round(d_targets[e],3), round(landing_dist,3),
                            round(landing_error,3), round(ep_reward,3), t_steps[e],
                            len(sac.buffer), round(alpha,4), round(closs,4), round(aloss,4)
                        ])

                    if episode_count % 500 == 0:
                        sac.save(SAVE_PATH)
                        ckpt = os.path.join(SAVE_DIR, f"sac_ep{episode_count}.pt")
                        sac.save(ckpt)

                    switch_to_pick_stiffness(robot, e)
                    first_landing_pos[e] = None
                    reset_box_env(box, e, env_origins[e], device)
                    d_targets[e] = np.random.uniform(TARGET_MIN, TARGET_MAX)
                    c = env_colors[e % len(env_colors)]
                    create_target_marker(stage, env_origins[e], d_targets[e], e, throw_dir_x, throw_dir_y, color=c)
                    states[e]      = PICK_APPROACH
                    hold_counts[e] = 0

            elif s == WAIT_RESET and hold_counts[e] >= 60:
                states[e] = PICK_INIT; hold_counts[e] = 0

    sac.save(SAVE_PATH)
    writer.close()
    app.close()

if __name__ == "__main__":
    main()