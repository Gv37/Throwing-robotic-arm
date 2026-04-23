from isaacsim import SimulationApp
app = SimulationApp({"headless": False})

import torch
import numpy as np
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from ikpy.chain import Chain

JACO2_USD  = "/home/guruubuntu/kinova_usd/j2n7s300_instanceable.usd"
JACO2_URDF = "/home/guruubuntu/kinova_reach/jaco2/j2n7s300_fixed.urdf"
ROBOT_POS  = np.array([0.1, -0.05, 0.0])
EE_BODY_IDX = 8

# Two poses: start and end — arm will swing from one to the other
POSE_A = [0.0, 2.9, 0.0, 1.3, 0.0, 1.5, 0.0]     # rest pose
POSE_B = [-2.0, 4.0, 1.5, 0.8, -1.0, 3.0, 0.0]    # extended forward pose


def arm_ids(robot):
    return [robot.joint_names.index(f"j2n7s300_joint_{i}") for i in range(1, 8)]


def set_arm_targets(robot, joint_angles, device, finger_val=0.0):
    ids = arm_ids(robot)
    targets = robot.data.joint_pos_target[0].clone()
    for i, idx in enumerate(ids):
        targets[idx] = torch.tensor(joint_angles[i], device=device)
    for name in ["j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2", "j2n7s300_joint_finger_3"]:
        targets[robot.joint_names.index(name)] = finger_val
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()


def main():
    sim = SimulationContext(SimulationCfg(dt=1/60))
    device = sim.device

    sim_utils.DomeLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0)
    )
    from pxr import UsdPhysics, Gf
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    plane_prim = stage.DefinePrim("/World/GroundPlane", "Plane")
    UsdPhysics.CollisionAPI.Apply(plane_prim)
    plane_prim.GetAttribute("xformOp:scale").Set(Gf.Vec3f(100.0, 100.0, 1.0)) \
        if plane_prim.HasAttribute("xformOp:scale") else None

    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=JACO2_USD, activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(ROBOT_POS),
            joint_pos={
                f"j2n7s300_joint_{i+1}": POSE_A[i] for i in range(7)
            } | {
                **{f"j2n7s300_joint_finger_{i}": 0.0 for i in range(1, 4)},
                **{f"j2n7s300_joint_finger_tip_{i}": 0.0 for i in range(1, 4)},
            },
        ),
        actuators={
            "jaco2_arm": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_[1-7]"],
                effort_limit_sim=200.0,
                velocity_limit_sim=10.0,
                stiffness=5000.0, damping=500.0,
            ),
            "jaco2_hand": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_[1-3]"],
                effort_limit_sim=10.0, stiffness=1e3, damping=1e2,
            ),
            "jaco2_finger_tips": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_tip_[1-3]"],
                effort_limit_sim=10.0, stiffness=1e3, damping=1e2,
            ),
        },
    )
    robot = Articulation(robot_cfg)

    sim.reset()
    robot.update(sim.get_physics_dt())

    # Force-write init positions
    desired_pos = robot.data.default_joint_pos[0].clone()
    robot.write_joint_position_to_sim(desired_pos.unsqueeze(0))
    robot.write_joint_velocity_to_sim(torch.zeros_like(desired_pos).unsqueeze(0))
    sim.step()
    robot.update(sim.get_physics_dt())

    # Settle
    for _ in range(30):
        init_pos = robot.data.default_joint_pos[0].clone()
        robot.write_joint_position_to_sim(init_pos.unsqueeze(0))
        robot.write_joint_velocity_to_sim(torch.zeros_like(init_pos).unsqueeze(0))
        sim.step()
        robot.update(sim.get_physics_dt())

    ee_start = robot.data.body_pos_w[0, EE_BODY_IDX].cpu().numpy()
    print(f"[INFO] Starting EE pos: {np.round(ee_start, 3)}")
    print(f"[INFO] Sending arm to POSE_B — measuring max EE speed\n")

    # Send to POSE_B and track EE velocity
    max_ee_speed = 0.0
    max_joint_speeds = np.zeros(7)

    step = 0
    target_pose = POSE_B
    swing_done = False

    while app.is_running():
        set_arm_targets(robot, target_pose, device)
        sim.step()
        robot.update(sim.get_physics_dt())
        step += 1

        ee_pos = robot.data.body_pos_w[0, EE_BODY_IDX].cpu().numpy()
        ee_vel = robot.data.body_lin_vel_w[0, EE_BODY_IDX].cpu().numpy()
        ee_speed = np.linalg.norm(ee_vel)

        joint_vel = robot.data.joint_vel[0, arm_ids(robot)].cpu().numpy()
        joint_speeds = np.abs(joint_vel)

        if ee_speed > max_ee_speed:
            max_ee_speed = ee_speed
            max_ee_vel = ee_vel.copy()

        max_joint_speeds = np.maximum(max_joint_speeds, joint_speeds)

        if step % 10 == 0:
            print(f"[step {step:4d}] EE={np.round(ee_pos, 3)}  "
                  f"ee_vel={np.round(ee_vel, 3)}  "
                  f"speed={ee_speed:.3f} m/s  "
                  f"max={max_ee_speed:.3f} m/s")

        # Check if settled at POSE_B
        cur = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
        if np.all(np.abs(cur - np.array(target_pose)) < 0.05) and not swing_done:
            swing_done = True
            print(f"\n[INFO] Reached POSE_B at step {step}")
            print(f"  Max EE speed:     {max_ee_speed:.3f} m/s")
            print(f"  Max EE velocity:  {np.round(max_ee_vel, 3)}")
            print(f"  Max joint speeds: {np.round(max_joint_speeds, 3)} rad/s")
            print(f"  Final EE pos:     {np.round(ee_pos, 3)}")

            # Now swing back
            print(f"\n[INFO] Swinging back to POSE_A...")
            target_pose = POSE_A
            max_ee_speed = 0.0
            max_joint_speeds = np.zeros(7)

        if swing_done and np.all(np.abs(cur - np.array(POSE_A)) < 0.05):
            print(f"\n[INFO] Back at POSE_A at step {step}")
            print(f"  Max EE speed (return): {max_ee_speed:.3f} m/s")
            print(f"  Max joint speeds:      {np.round(max_joint_speeds, 3)} rad/s")
            break

    # Keep window open
    while app.is_running():
        sim.step()
        robot.update(sim.get_physics_dt())

    app.close()


if __name__ == "__main__":
    main()