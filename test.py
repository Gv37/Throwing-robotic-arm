"""
SAC Throw Task — Parallel Envs + Full Pick Every Episode
=========================================================
Each episode: INIT → APPROACH → DESCEND → CLOSE → LIFT → THROW → WAIT_LAND
State:  [d_target, q3_t, t_norm]
Action: [delta_q3, trigger]
Target: continuous 0.3m to 3.0m

Realistic RX160 Joint Settings:
  stiffness=7600, damping=675, effort_limit=760
  DELTA_Q3_MAX=0.40 (saturation point from empirical test)

Run:
  conda deactivate
  cd ~/IsaacLab
  ./isaaclab.sh -p /home/guruubuntu/sac.py
"""

from isaacsim import SimulationApp
app = SimulationApp({"headless": False})

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import collections
import random
from ikpy.chain import Chain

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
APPROACH_HEIGHT = 0.5

ARM_JOINTS = ["joint_1","joint_2","joint_3","joint_4","joint_5","joint_6"]
GRIPPER_JOINTS = ["finger_joint","right_outer_knuckle_joint","left_inner_finger_joint",
                  "right_inner_finger_joint","left_inner_finger_knuckle_joint",
                  "right_inner_finger_knuckle_joint"]

# ── MDP ───────────────────────────────────────────────────
TARGET_MIN   = 0.3
TARGET_MAX   = 3.0
T_MAX        = 45
DELTA_Q3_MAX = 0.40   # saturation point (empirically found with stiffness=7600)
Q3_MIN       = -2.62
Q3_MAX       =  2.62

T_INIT     = 30
T_APPROACH = 150
T_DESCEND  = 150
T_CLOSE    = 80
T_LIFT     = 150

LAMBDA  = 0.0007
BETA1   = 10.0
BETA2   = 5.6
A       = 10.0
K       = 0.1
FLOOR   = -10.0
ERROR_THRESHOLD = 0.40

NUM_ENVS  = 1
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
START_STEPS    = 500
TARGET_ENTROPY = -ACTION_DIM

SAVE_PATH  = "/home/guruubuntu/sac_throw_model.pt"
LOG_EVERY  = 10
MAX_EPISODES = 40        # test: release at t=0,1,...,39

PICK_INIT, PICK_APPROACH, PICK_DESCEND, PICK_CLOSE, PICK_LIFT, \
    SAC_THROW, FOLLOW_THROUGH, WAIT_LAND, WAIT_RESET = range(9)
STATE_NAMES = ["INIT","APPROACH","DESCEND","CLOSE","LIFT","THROW","FOLLOW","WAIT_LAND","WAIT_RESET"]
FOLLOW_STEPS = 10   # swing 10 more steps after release to transfer momentum

# ============================================================
# SCENE CONFIG  — realistic RX160 PD gains
# ============================================================

@configclass
class ThrowSceneCfg(InteractiveSceneCfg):

    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=RX160_USD, activate_contact_sensors=False),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos={n: 0.0 for n in ARM_JOINTS}),
        actuators={
            # Realistic RX160 joints:
            #   stiffness=7600  → 760 Nm torque at 0.1 rad error (matches datasheet)
            #   damping=675     → critically damped: 2*sqrt(7600*15)
            #   effort_limit=760 → real joint torque limit
            "rx160_joint1": ImplicitActuatorCfg(joint_names_expr=["joint_1"], effort_limit_sim=760.0, stiffness=7600.0, damping=675.0),
            "rx160_joint2": ImplicitActuatorCfg(joint_names_expr=["joint_2"], effort_limit_sim=760.0, stiffness=7600.0, damping=675.0),
            "rx160_joint3": ImplicitActuatorCfg(joint_names_expr=["joint_3"], effort_limit_sim=760.0, stiffness=7600.0, damping=675.0),
            "rx160_joint4": ImplicitActuatorCfg(joint_names_expr=["joint_4"], effort_limit_sim=760.0, stiffness=7600.0, damping=675.0),
            "rx160_joint5": ImplicitActuatorCfg(joint_names_expr=["joint_5"], effort_limit_sim=760.0, stiffness=7600.0, damping=675.0),
            "rx160_joint6": ImplicitActuatorCfg(joint_names_expr=["joint_6"], effort_limit_sim=760.0, stiffness=7600.0, damping=675.0),
            "rx160_gripper": ImplicitActuatorCfg(
                joint_names_expr=["finger_joint","right_outer_knuckle_joint","left_inner_finger_joint",
                                   "right_inner_finger_joint","left_inner_finger_knuckle_joint","right_inner_finger_knuckle_joint"],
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
                static_friction=1.5, dynamic_friction=1.5, restitution=0.0),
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
        print(f"[SAC] Saved → {path}")

    def load(self, path):
        ckpt = torch.load(path)
        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        self.log_alpha = ckpt['log_alpha']
        print(f"[SAC] Loaded ← {path}")

# ============================================================
# REWARD + HELPERS
# ============================================================

def reward_fn(delta_q3, prev_delta_q3, t, released=False, error=None):
    smooth = -LAMBDA * (delta_q3 - prev_delta_q3)**2 if t > 0 else 0.0
    if not released:
        return smooth
    if error <= ERROR_THRESHOLD:
        acc = A * np.exp(-BETA1 * error**2)
    else:
        acc = max(-K * np.exp(BETA2 * (error - ERROR_THRESHOLD)), FLOOR)
    return smooth + acc

def scale_action(raw):
    delta_q3 = raw[0] * DELTA_Q3_MAX
    trigger  = (raw[1] + 1.0) / 2.0
    return delta_q3, trigger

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
    # High stiffness for accurate IK tracking during pick/lift
    ids = get_joint_ids(robot, ARM_JOINTS)
    s = robot.data.joint_stiffness.clone()
    d = robot.data.joint_damping.clone()
    for idx in ids:
        s[env_id, idx] = 50000.0
        d[env_id, idx] = 10000.0
    robot.write_joint_stiffness_to_sim(s)
    robot.write_joint_damping_to_sim(d)

def switch_to_throw_stiffness(robot, env_id):
    # Realistic stiffness for throw - matches RX160 physical limits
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
# MAIN
# ============================================================

def main():
    sim    = SimulationContext(SimulationCfg(dt=1/60))
    device = sim.device

    from pxr import UsdPhysics
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    plane = stage.DefinePrim("/World/GroundPlane", "Plane")
    UsdPhysics.CollisionAPI.Apply(plane)

    scene_cfg = ThrowSceneCfg(num_envs=NUM_ENVS, env_spacing=ENV_SPACE)
    scene     = InteractiveScene(scene_cfg)
    sim.reset()
    scene.update(sim.get_physics_dt())

    robot = scene["robot"]
    box   = scene["box"]

    for _ in range(30):
        sim.step(); scene.update(sim.get_physics_dt())

    env_origins = scene.env_origins.cpu().numpy()
    print(f"[INFO] Env origins: {np.round(env_origins, 2)}")

    print("[IK] Building chain...")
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
    print(f"[IK] lift={np.round(ik_lift,3)}")

    sac = SAC()
    if os.path.exists(SAVE_PATH):
        sac.load(SAVE_PATH)

    states        = [PICK_INIT] * NUM_ENVS
    hold_counts   = [0]         * NUM_ENVS
    d_targets     = [np.random.uniform(TARGET_MIN, TARGET_MAX) for _ in range(NUM_ENVS)]
    t_steps       = [0]         * NUM_ENVS
    prev_dq3s     = [0.0]       * NUM_ENVS
    episode_bufs  = [[]         for _ in range(NUM_ENVS)]
    released      = [False]     * NUM_ENVS
    land_counts   = [0]         * NUM_ENVS
    last_raw      = [np.zeros(ACTION_DIM) for _ in range(NUM_ENVS)]

    episode_count  = 0
    reward_history = collections.deque(maxlen=100)
    error_history  = collections.deque(maxlen=100)

    print(f"\n{'='*60}")
    print(f"SAC Training — {NUM_ENVS} parallel envs")
    print(f"Target: {TARGET_MIN}m to {TARGET_MAX}m continuous")
    print(f"DELTA_Q3_MAX={DELTA_Q3_MAX}  stiffness=7600  damping=675")
    print(f"Full pick every episode!")
    print(f"{'='*60}\n")

    sim_utils.DomeLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0)
    )

    while app.is_running() and episode_count < MAX_EPISODES:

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

                # MANUAL TEST: delta=-0.40 always, release at t=0..10
                release_at_t = episode_count % 40
                if t_steps[e] >= release_at_t:
                    raw = np.array([-1.0, 1.0])    # delta=-0.40, trigger=1
                else:
                    raw = np.array([-1.0, -1.0])   # delta=-0.40, no release
                last_raw[e] = raw

                delta_q3, trigger = scale_action(raw)

                if trigger > 0.5 or t_steps[e] >= T_MAX - 1:
                    set_gripper_env(robot, True, e)
                    released[e]    = True
                    states[e]      = FOLLOW_THROUGH
                    hold_counts[e] = 0
                    ns = normalize_state(d_targets[e], q3_obs, t_steps[e]+1)
                    episode_bufs[e].append((state, raw, 0.0, ns, True))
                    print(f"  [env{e}] t={t_steps[e]:2d} q3={q3_obs:.3f} RELEASE! -> FOLLOW_THROUGH")
                else:
                    q3_new = np.clip(q3_obs + delta_q3, Q3_MIN, Q3_MAX)
                    set_joint3_env(robot, q3_new, e)
                    r  = reward_fn(delta_q3, prev_dq3s[e], t_steps[e])
                    ns = normalize_state(d_targets[e], q3_new, t_steps[e]+1)
                    episode_bufs[e].append((state, raw, r, ns, False))
                    prev_dq3s[e] = delta_q3
                    t_steps[e]  += 1

            elif s == FOLLOW_THROUGH:
                # Keep swinging delta_q3_max for FOLLOW_STEPS to transfer momentum
                q3_obs = get_q3_env(robot, e)
                q3_new = np.clip(q3_obs - DELTA_Q3_MAX, Q3_MIN, Q3_MAX)
                set_joint3_env(robot, q3_new, e)

            elif s == WAIT_LAND:
                pass
            elif s == WAIT_RESET:
                pass

        sim.step()
        scene.update(sim.get_physics_dt())

        for e in range(NUM_ENVS):
            hold_counts[e] += 1
            s = states[e]

            if s == PICK_INIT and hold_counts[e] >= T_INIT:
                states[e] = PICK_APPROACH; hold_counts[e] = 0
                print(f"[env{e}] → APPROACH  target={d_targets[e]:.2f}m")

            elif s == PICK_APPROACH and hold_counts[e] >= T_APPROACH:
                states[e] = PICK_DESCEND; hold_counts[e] = 0

            elif s == PICK_DESCEND and hold_counts[e] >= T_DESCEND:
                states[e] = PICK_CLOSE; hold_counts[e] = 0

            elif s == PICK_CLOSE and hold_counts[e] >= T_CLOSE:
                states[e] = PICK_LIFT; hold_counts[e] = 0

            elif s == PICK_LIFT and hold_counts[e] >= T_LIFT:
                print(f"[env{e}] → SAC_THROW (q3={get_q3_env(robot,e):.3f})")
                switch_to_throw_stiffness(robot, e)
                states[e]       = SAC_THROW
                hold_counts[e]  = 0
                t_steps[e]      = 0
                prev_dq3s[e]    = 0.0
                episode_bufs[e] = []
                released[e]     = False

            elif s == FOLLOW_THROUGH and hold_counts[e] >= FOLLOW_STEPS:
                switch_to_pick_stiffness(robot, e)
                land_counts[e] = 0
                states[e]      = WAIT_LAND
                hold_counts[e] = 0
                print(f"  [env{e}] follow-through done -> WAIT_LAND")

            elif s == WAIT_LAND:
                land_counts[e] += 1
                bp_local = get_box_local(box, e, env_origins[e])
                bv       = box.data.root_vel_w[e].cpu().numpy()
                landed   = (bp_local[2] < 0.05 and np.linalg.norm(bv[:3]) < 0.05)

                if landed or land_counts[e] >= 400:
                    landing_dist  = np.sqrt(bp_local[0]**2 + bp_local[1]**2)
                    landing_error = abs(landing_dist - d_targets[e])

                    delta_q3, _ = scale_action(last_raw[e])
                    r_release   = reward_fn(
                        delta_q3, prev_dq3s[e], t_steps[e],
                        released=True, error=landing_error
                    )
                    if episode_bufs[e]:
                        s_, a_, _, ns_, d_ = episode_bufs[e][-1]
                        episode_bufs[e][-1] = (s_, a_, r_release, ns_, d_)

                    for tr in episode_bufs[e]:
                        sac.buffer.push(*tr)

                    ep_reward = sum(tr[2] for tr in episode_bufs[e])
                    reward_history.append(ep_reward)
                    error_history.append(landing_error)
                    episode_count += 1

                    print(f"\n[Ep {episode_count:5d}] "
                          f"target={d_targets[e]:.2f}m  "
                          f"landed={landing_dist:.3f}m  "
                          f"error={landing_error:.3f}m  "
                          f"reward={ep_reward:+.3f}  "
                          f"buf={len(sac.buffer)}  "
                          f"steps={t_steps[e]}")

                    if episode_count % LOG_EVERY == 0:
                        logs = sac.update() if len(sac.buffer) >= BATCH_SIZE else {}
                        print(f"  ── Mean {LOG_EVERY} eps ──  "
                              f"reward={np.mean(reward_history):+.3f}  "
                              f"error={np.mean(error_history):.3f}m  "
                              f"alpha={sac.alpha.item():.3f}  "
                              f"closs={logs.get('closs',0):.4f}")

                    if episode_count % 500 == 0:
                        sac.save(SAVE_PATH)

                    switch_to_pick_stiffness(robot, e)
                    reset_box_env(box, e, env_origins[e], device)
                    d_targets[e]   = np.random.uniform(TARGET_MIN, TARGET_MAX)
                    states[e]      = PICK_APPROACH
                    hold_counts[e] = 0

            elif s == WAIT_RESET and hold_counts[e] >= 60:
                states[e] = PICK_INIT; hold_counts[e] = 0

        # Update SAC every step once buffer is ready
        if len(sac.buffer) >= BATCH_SIZE:
            sac.update()

    sac.save(SAVE_PATH)
    app.close()

if __name__ == "__main__":
    main()