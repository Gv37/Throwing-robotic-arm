"""
FR3 Reach Task — SAC + Stable Baselines3
Single environment, simple setup

Install deps:
    pip install stable-baselines3 tensorboard

Run training:
    python fr3_sac_reach.py

Run evaluation:
    python fr3_sac_reach.py --eval
"""

from isaacsim import SimulationApp
app = SimulationApp({"headless": False})

import argparse
import os
import torch
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg

# ── paths & constants ─────────────────────────────────────────────────────────
FR3_USD   = "/home/guruubuntu/fr3_usd/fr3.usd"
ROBOT_POS = np.array([0.0, 0.0, 0.0])
BOX_POS   = np.array([0.4, 0.0, 0.2])
BOX_SIZE  = 0.05

MAX_STEPS      = 300
DIST_THRESHOLD = 0.05   # 5cm success radius
VEL_LIMIT      = 1.0    # rad/s max joint velocity action

# FR3 has 7 arm joints: panda_joint1 ... panda_joint7
ARM_JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
NUM_JOINTS      = 7


# ─────────────────────────────────────────────────────────────────────────────
# Gymnasium environment
# ─────────────────────────────────────────────────────────────────────────────
class FR3ReachEnv(gym.Env):
    """
    Observation (20,):
        joint_pos  [7]  current joint angles
        joint_vel  [7]  current joint velocities
        ee_pos     [3]  end-effector world position
        box_pos    [3]  box world position

    Action (7,):
        joint velocity targets for joints 1-7 clipped to ±VEL_LIMIT

    Reward:
        -dist(EE, box)          dense distance reward every step
        -0.01                   time penalty
        -0.001 * sum(action²)   smoothness penalty
        +10.0                   success bonus when dist < threshold
    """

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(20,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-VEL_LIMIT, high=VEL_LIMIT, shape=(NUM_JOINTS,), dtype=np.float32
        )

        self.sim = SimulationContext(SimulationCfg(dt=1/60))
        self.device = self.sim.device
        self._build_scene()
        self.sim.reset()
        self._warmup()
        self.step_count  = 0
        self._arm_idx    = None   # cached after first reset

    # ── scene ─────────────────────────────────────────────────────────────────
    def _build_scene(self):
        # dark background
        sim_utils.DomeLightCfg(intensity=100.0, color=(0.0, 0.0, 0.0)).func(
            "/World/Light", sim_utils.DomeLightCfg(intensity=100.0, color=(0.0, 0.0, 0.0))
        )

        # add a subtle directional light so the arm is still visible
        sim_utils.DistantLightCfg(intensity=2000.0, color=(1.0, 1.0, 1.0)).func(
            "/World/DirectLight", sim_utils.DistantLightCfg(intensity=2000.0, color=(1.0, 1.0, 1.0))
        )

        # raw PhysX ground plane — no Nucleus needed
        from pxr import UsdPhysics
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        plane = stage.DefinePrim("/World/GroundPlane", "Plane")
        UsdPhysics.CollisionAPI.Apply(plane)

        robot_cfg = ArticulationCfg(
            prim_path="/World/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=FR3_USD,
                activate_contact_sensors=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(ROBOT_POS),
                joint_pos={
                    "fr3_joint1":  0.0,
                    "fr3_joint2": -0.785,
                    "fr3_joint3":  0.0,
                    "fr3_joint4": -2.356,
                    "fr3_joint5":  0.0,
                    "fr3_joint6":  1.571,
                    "fr3_joint7":  0.785,
                },
            ),
            actuators={
                "fr3_arm": ImplicitActuatorCfg(
                    joint_names_expr=["fr3_joint[1-7]"],
                    effort_limit_sim=87.0,
                    stiffness=0.0,
                    damping=200.0,
                ),
            },
        )
        self.robot = Articulation(robot_cfg)

        box_cfg = RigidObjectCfg(
            prim_path="/World/Box",
            spawn=sim_utils.CuboidCfg(
                size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    kinematic_enabled=True,   # fixed — arm just needs to reach it
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(BOX_POS), rot=(1.0, 0.0, 0.0, 0.0)
            ),
        )
        self.box = RigidObject(box_cfg)

    def _warmup(self, steps=30):
        for _ in range(steps):
            self.sim.step()
            self.robot.update(self.sim.get_physics_dt())
            self.box.update(self.sim.get_physics_dt())

    # ── helpers ───────────────────────────────────────────────────────────────
    def _get_arm_ids(self):
        if self._arm_idx is None:
            self._arm_idx = [
                self.robot.joint_names.index(n) for n in ARM_JOINT_NAMES
            ]
        return self._arm_idx

    def _get_ee_body_id(self):
        if not hasattr(self, "_ee_id"):
            for candidate in ["fr3_hand_tcp", "fr3_hand", "fr3_link8"]:
                if candidate in self.robot.body_names:
                    self._ee_id = self.robot.body_names.index(candidate)
                    print(f"[INFO] Using EE body: {candidate}")
                    break
            else:
                self._ee_id = -1
                print(f"[WARN] No EE body found, using body[-1]. "
                      f"Available: {self.robot.body_names}")
        return self._ee_id

    def _get_obs(self):
        ids   = self._get_arm_ids()
        ee_id = self._get_ee_body_id()
        j_pos = self.robot.data.joint_pos[0, ids].cpu().numpy().astype(np.float32)
        j_vel = self.robot.data.joint_vel[0, ids].cpu().numpy().astype(np.float32)
        ee    = self.robot.data.body_pos_w[0, ee_id].cpu().numpy().astype(np.float32)
        box   = self.box.data.root_pos_w[0].cpu().numpy().astype(np.float32)
        return np.concatenate([j_pos, j_vel, ee, box])   # (20,)

    # ── gym interface ─────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.robot.reset()
        self.box.reset()
        for _ in range(10):
            self.sim.step()
            self.robot.update(self.sim.get_physics_dt())
            self.box.update(self.sim.get_physics_dt())
        self.step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        ids = self._get_arm_ids()
        vel = self.robot.data.joint_vel[0].clone()
        for i, idx in enumerate(ids):
            vel[idx] = float(action[i])
        self.robot.write_joint_velocity_to_sim(vel.unsqueeze(0))

        self.sim.step()
        self.robot.update(self.sim.get_physics_dt())
        self.box.update(self.sim.get_physics_dt())
        self.step_count += 1

        ee_id   = self._get_ee_body_id()
        ee_pos  = self.robot.data.body_pos_w[0, ee_id].cpu().numpy()
        box_pos = self.box.data.root_pos_w[0].cpu().numpy()
        dist    = np.linalg.norm(ee_pos - box_pos)

        reward  = -dist
        reward -= 0.01
        reward -= 0.001 * np.sum(np.square(action))

        success = dist < DIST_THRESHOLD
        if success:
            reward += 10.0

        terminated = bool(success)
        truncated  = self.step_count >= MAX_STEPS
        info       = {"dist": dist, "success": success}

        return self._get_obs(), reward, terminated, truncated, info

    def close(self):
        app.close()


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
def train():
    env = FR3ReachEnv()

    os.makedirs("./checkpoints", exist_ok=True)
    os.makedirs("./tb_logs",     exist_ok=True)

    checkpoint_cb = CheckpointCallback(
        save_freq=10_000,
        save_path="./checkpoints/",
        name_prefix="fr3_sac",
    )

    model = SAC(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        buffer_size=100_000,
        learning_starts=1_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        verbose=1,
        tensorboard_log="./tb_logs/",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    print("[INFO] Starting SAC training for FR3 reach task...")
    model.learn(
        total_timesteps=500_000,
        callback=checkpoint_cb,
        progress_bar=True,
    )

    model.save("fr3_sac_final")
    print("[INFO] Saved model to fr3_sac_final.zip")
    env.close()


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────
def evaluate():
    env   = FR3ReachEnv()
    model = SAC.load("fr3_sac_final", env=env)

    obs, _ = env.reset()
    for step in range(500):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"[step {step:03d}]  dist={info['dist']:.3f}  "
              f"reward={reward:.3f}  success={info['success']}")
        if terminated or truncated:
            print("[INFO] Episode done")
            break

    env.close()


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eval", action="store_true")
    args = p.parse_args()

    if args.eval:
        evaluate()
    else:
        train()
