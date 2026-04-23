from isaacsim import SimulationApp
app = SimulationApp({"headless": False})

import torch
import numpy as np
import math
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from ikpy.chain import Chain

# ============================================================
# CONFIG
# ============================================================
JACO2_USD  = "/home/guruubuntu/kinova_usd/j2n7s300_instanceable.usd"
JACO2_URDF = "/home/guruubuntu/kinova_reach/jaco2/j2n7s300_fixed.urdf"

BOX_SIZE    = 0.05
ROBOT_POS   = np.array([0.1, -0.05, 0.0])
LIFT_HEIGHT = 0.4
BOX_SPAWN_Z = 0.1
EE_BODY_IDX = 8
G = 9.81
THETA_DEG = 45.0

# Target landing position
TARGET_LAND = np.array([0.4, 0.5, 0.0])  # 1m ahead in X, same Y as box

# State machine
APPROACH, DESCEND, CLOSE, LIFT, THROW, RELEASE, DONE = range(7)
STATE_NAMES = ["APPROACH", "DESCEND", "CLOSE", "LIFT", "THROW", "RELEASE", "DONE"]
HOLD_STEPS = 80

# ============================================================
# IK
# ============================================================
def build_ik_chain(urdf_path: str) -> Chain:
    correct_mask = [False, False, True, True, True, True, True, True, True, False, False]
    chain = Chain.from_urdf_file(
        urdf_path, base_elements=["root"],
        last_link_vector=[0, 0, 0], active_links_mask=correct_mask,
    )
    return chain

def clamp_to_bounds(chain, joints_7):
    active_links = [l for l, m in zip(chain.links, chain.active_links_mask) if m]
    clamped = joints_7.copy()
    for i, link in enumerate(active_links):
        lo, hi = link.bounds
        if clamped[i] < lo or clamped[i] > hi:
            clamped[i] = np.clip(clamped[i], lo, hi)
    return clamped

def ik_solve(chain, target_world, robot_base, current_joints):
    current_joints = clamp_to_bounds(chain, current_joints)
    target_local = target_world - robot_base
    initial_pos = [0.0] * 11
    initial_pos[2:9] = current_joints.tolist()
    sol = chain.inverse_kinematics(
        target_position=target_local, initial_position=initial_pos,
        max_iter=500, orientation_mode=None,
    )
    return np.array(sol[2:9])

def arm_ids(robot):
    return [robot.joint_names.index(f"j2n7s300_joint_{i}") for i in range(1, 8)]

# ============================================================
# BALLISTIC MATH
# ============================================================
def compute_ballistic(release_pos, target_pos, theta_deg=45.0):
    release_pos = np.array(release_pos, dtype=float)
    target_pos  = np.array(target_pos, dtype=float)

    dx = target_pos[0] - release_pos[0]
    dy = target_pos[1] - release_pos[1]
    d  = math.sqrt(dx**2 + dy**2)
    dz = target_pos[2] - release_pos[2]
    direction = math.atan2(dy, dx)

    theta = math.radians(theta_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    denominator = d * math.tan(theta) - dz
    if denominator <= 0:
        print(f"[WARN] Target unreachable at {theta_deg}°")
        return None

    v0 = math.sqrt((G * d**2) / (2 * cos_t**2 * denominator))
    t  = d / (v0 * cos_t)

    vx = v0 * cos_t * math.cos(direction)
    vy = v0 * cos_t * math.sin(direction)
    vz = v0 * sin_t

    print(f"[BALLISTIC] d={d:.3f} dz={dz:.3f} v0={v0:.3f} t={t:.3f}")
    print(f"  vx={vx:.3f} vy={vy:.3f} vz={vz:.3f}")
    return {"v0": v0, "t": t, "vx": vx, "vy": vy, "vz": vz}

# ============================================================
# JACOBIAN → JOINT VELOCITIES
# ============================================================
def compute_joint_velocities(robot, v_desired, device):
    jacobian = robot.root_physx_view.get_jacobians()
    ee_jacobi_idx = EE_BODY_IDX - 1
    J = jacobian[0, ee_jacobi_idx, :, :7]

    v_target = torch.tensor(v_desired, dtype=torch.float32, device=device)

    lambda_val = 0.05
    JJT = J @ J.T
    J_pinv = J.T @ torch.inverse(JJT + lambda_val**2 * torch.eye(6, device=device))
    q_dot = J_pinv @ v_target

    print(f"[JACOBIAN] q_dot = {q_dot.cpu().numpy().round(3)}")
    return q_dot

# ============================================================
# CONTROL
# ============================================================
def compute_joint_velocities_silent(robot, v_desired, device):
    """Same as compute_joint_velocities but no print."""
    jacobian = robot.root_physx_view.get_jacobians()
    ee_jacobi_idx = EE_BODY_IDX - 1
    J = jacobian[0, ee_jacobi_idx, :, :7]
    v_target = torch.tensor(v_desired, dtype=torch.float32, device=device)
    lambda_val = 0.05
    JJT = J @ J.T
    J_pinv = J.T @ torch.inverse(JJT + lambda_val**2 * torch.eye(6, device=device))
    return J_pinv @ v_target


def boost_arm_for_throw(robot, device):
    """Increase velocity limits, effort limits, and PD gains for throwing."""
    num_joints = len(robot.joint_names)
    indices = torch.tensor([0], dtype=torch.long, device="cpu")
    # Increase velocity limits — must be on CPU
    vel_limits = torch.full((1, num_joints), 10.0, device="cpu")
    robot.root_physx_view.set_dof_max_velocities(vel_limits, indices)
    # Increase effort limits
    effort_limits = torch.full((1, num_joints), 200.0, device="cpu")
    robot.root_physx_view.set_dof_max_forces(effort_limits, indices)
    # Increase stiffness and damping
    ids = arm_ids(robot)
    stiffness = robot.data.joint_stiffness[0].clone()
    damping = robot.data.joint_damping[0].clone()
    for idx in ids:
        stiffness[idx] = 5000.0
        damping[idx] = 500.0
    robot.write_joint_stiffness_to_sim(stiffness.unsqueeze(0))
    robot.write_joint_damping_to_sim(damping.unsqueeze(0))
    print("[INFO] Boosted arm for throw — high speed enabled")


def set_arm_slow(robot, joint_angles, device, finger_val=None):
    """Smooth motion with interpolation for grasp phases."""
    ids = arm_ids(robot)
    current = robot.data.joint_pos[0]
    targets = robot.data.joint_pos_target[0].clone()
    for i, idx in enumerate(ids):
        target_val = torch.tensor(joint_angles[i], device=device)
        targets[idx] = current[idx] + 0.3 * (target_val - current[idx])
    if finger_val is not None:
        for name in ["j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2", "j2n7s300_joint_finger_3"]:
            targets[robot.joint_names.index(name)] = finger_val
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()


def set_arm_fast(robot, joint_angles, device, finger_val=None):
    """Direct target for fast motion."""
    ids = arm_ids(robot)
    targets = robot.data.joint_pos_target[0].clone()
    for i, idx in enumerate(ids):
        targets[idx] = torch.tensor(joint_angles[i], device=device)
    if finger_val is not None:
        for name in ["j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2", "j2n7s300_joint_finger_3"]:
            targets[robot.joint_names.index(name)] = finger_val
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()

def throw_step(robot, q_dot, device, dt=1.0/60.0):
    """Advance joint position targets by q_dot * dt each step — PD controller chases moving target."""
    ids = arm_ids(robot)
    targets = robot.data.joint_pos_target[0].clone()
    for i, idx in enumerate(ids):
        targets[idx] = targets[idx] + q_dot[i] * dt
    # Keep fingers closed during throw
    for name in ["j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2", "j2n7s300_joint_finger_3"]:
        targets[robot.joint_names.index(name)] = 1.5
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()

def open_fingers(robot, device):
    targets = robot.data.joint_pos_target[0].clone()
    for name in ["j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2", "j2n7s300_joint_finger_3"]:
        targets[robot.joint_names.index(name)] = 0.0
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()

def joints_settled(robot, target, tol=0.25):
    current = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
    diffs = np.abs(current - target)
    return np.sum(diffs < tol) >= len(target) - 1

# ============================================================
# MAIN
# ============================================================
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
                "j2n7s300_joint_1": 0.0, "j2n7s300_joint_2": 2.9,
                "j2n7s300_joint_3": 0.0, "j2n7s300_joint_4": 1.3,
                "j2n7s300_joint_5": 0.0, "j2n7s300_joint_6": 1.5,
                "j2n7s300_joint_7": 0.0,
                **{f"j2n7s300_joint_finger_{i}": 0.0 for i in range(1, 4)},
                **{f"j2n7s300_joint_finger_tip_{i}": 0.0 for i in range(1, 4)},
            },
        ),
        actuators={
            "jaco2_arm": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_[1-7]"],
                effort_limit_sim=80.0, stiffness=2000.0, damping=200.0,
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

    BOX_WORLD_POS = np.array([0.3, 0.3, BOX_SPAWN_Z])
    box_cfg = RigidObjectCfg(
        prim_path="/World/Box",
        spawn=sim_utils.CuboidCfg(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, kinematic_enabled=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=2.0, dynamic_friction=2.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(BOX_WORLD_POS), rot=(1.0, 0.0, 0.0, 0.0)
        ),
    )
    box = RigidObject(box_cfg)

    # Target marker
    marker_cfg = sim_utils.SphereCfg(
        radius=0.03,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
    )
    marker_cfg.func("/World/Target", marker_cfg, translation=tuple(TARGET_LAND))

    sim.reset()
    robot.update(sim.get_physics_dt())
    box.update(sim.get_physics_dt())

    # Force-write desired initial positions
    desired_pos = robot.data.default_joint_pos[0].clone()
    robot.write_joint_position_to_sim(desired_pos.unsqueeze(0))
    robot.write_joint_velocity_to_sim(torch.zeros_like(desired_pos).unsqueeze(0))
    sim.step()
    robot.update(sim.get_physics_dt())

    # Settling loop
    for i in range(30):
        init_pos = robot.data.default_joint_pos[0].clone()
        robot.write_joint_position_to_sim(init_pos.unsqueeze(0))
        robot.write_joint_velocity_to_sim(torch.zeros_like(init_pos).unsqueeze(0))
        sim.step()
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())

    settled_box_pos = box.data.root_pos_w[0].cpu().numpy().copy()
    print(f"[INFO] Settled box pos: {np.round(settled_box_pos, 3)}")

    chain = build_ik_chain(JACO2_URDF)

    # IK targets
    approach_pos = settled_box_pos + np.array([0.0, -0.05, 0.20])
    descend_pos  = settled_box_pos + np.array([0.0,  0.0,  0.02])
    lift_pos     = settled_box_pos + np.array([0.0,  0.0,  LIFT_HEIGHT])

    current_joints = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
    ik_approach = ik_solve(chain, approach_pos, ROBOT_POS, current_joints)
    ik_descend  = ik_solve(chain, descend_pos,  ROBOT_POS, ik_approach)
    ik_lift     = ik_solve(chain, lift_pos,     ROBOT_POS, ik_descend)

    # Ballistic solution (approximate release pos = lift pos)
    ballistic = compute_ballistic(lift_pos, TARGET_LAND, THETA_DEG)
    if ballistic is None:
        print("[ERROR] Cannot compute ballistic solution")
        app.close()
        return

    # State machine
    state = APPROACH
    hold_count = 0
    throw_steps = 0
    q_dot_throw = None

    print(f"[INFO] State: {STATE_NAMES[state]}")

    step = 0
    while app.is_running():

        # --- Control ---
        if state == APPROACH:
            set_arm_slow(robot, ik_approach, device)
        elif state == DESCEND:
            set_arm_slow(robot, ik_descend, device)
        elif state == CLOSE:
            set_arm_slow(robot, ik_descend, device, finger_val=1.5)
        elif state == LIFT:
            set_arm_fast(robot, ik_lift, device, finger_val=1.5)
        elif state == THROW:
            throw_step(robot, q_dot_throw, device)
        elif state in (RELEASE, DONE):
            pass

        sim.step()
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())
        step += 1

        # --- Logging ---
        if step % 100 == 0:
            ee = robot.data.body_pos_w[0, EE_BODY_IDX].cpu().numpy()
            box_pos = box.data.root_pos_w[0].cpu().numpy()
            print(f"[step {step}] state={STATE_NAMES[state]}  EE={np.round(ee, 3)}  box={np.round(box_pos, 3)}")

        # --- Transitions ---
        if state == APPROACH:
            if joints_settled(robot, ik_approach):
                hold_count += 1
                if hold_count >= HOLD_STEPS:
                    state = DESCEND
                    hold_count = 0
                    print(f"[INFO] State: {STATE_NAMES[state]}")

        elif state == DESCEND:
            if joints_settled(robot, ik_descend):
                hold_count += 1
                if hold_count >= HOLD_STEPS:
                    state = CLOSE
                    hold_count = 0
                    print(f"[INFO] State: {STATE_NAMES[state]}")

        elif state == CLOSE:
            hold_count += 1
            if hold_count >= HOLD_STEPS * 2:
                # Re-solve lift IK from current position
                live_box_pos = box.data.root_pos_w[0].cpu().numpy()
                lift_pos = live_box_pos + np.array([0.0, 0.0, LIFT_HEIGHT])
                ik_lift = ik_solve(chain, lift_pos, ROBOT_POS,
                                   robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy())
                ee = robot.data.body_pos_w[0, EE_BODY_IDX].cpu().numpy()
                box_pos = box.data.root_pos_w[0].cpu().numpy()
                dist = np.linalg.norm(ee - box_pos)
                print(f"[GRASP] EE={np.round(ee,3)} box={np.round(box_pos,3)} dist={dist:.3f}")
                state = LIFT
                hold_count = 0
                print(f"[INFO] State: {STATE_NAMES[state]}")

        elif state == LIFT:
            if joints_settled(robot, ik_lift, tol=0.20):
                hold_count += 1
                if hold_count >= HOLD_STEPS:
                    # Boost arm for fast throw
                    boost_arm_for_throw(robot, device)
                    # Compute joint velocities for throw
                    v_desired = [ballistic["vx"], ballistic["vy"], ballistic["vz"], 0, 0, 0]
                    q_dot_throw = compute_joint_velocities(robot, v_desired, device)
                    state = THROW
                    throw_steps = 0
                    hold_count = 0
                    print(f"[INFO] State: {STATE_NAMES[state]}")
                    print(f"  Desired EE vel: [{ballistic['vx']:.3f}, {ballistic['vy']:.3f}, {ballistic['vz']:.3f}]")

        elif state == THROW:
            throw_steps += 1
            
            # Recompute Jacobian every step for accuracy
            v_desired = [ballistic["vx"], ballistic["vy"], ballistic["vz"], 0, 0, 0]
            q_dot_throw = compute_joint_velocities_silent(robot, v_desired, device)
            throw_step(robot, q_dot_throw, device)
            
            ee_vel = robot.data.body_lin_vel_w[0, EE_BODY_IDX].cpu().numpy()
            v_target = np.array([ballistic["vx"], ballistic["vy"], ballistic["vz"]])
            vel_error = np.linalg.norm(ee_vel - v_target)

            if throw_steps % 5 == 0:
                print(f"  [throw step {throw_steps}] ee_vel={np.round(ee_vel, 3)} "
                      f"target={np.round(v_target, 3)} err={vel_error:.3f}")

            # Release when velocity is close enough or after max steps
            if vel_error < 0.1 or throw_steps > 60:
                open_fingers(robot, device)
                state = RELEASE
                hold_count = 0
                print(f"[INFO] State: {STATE_NAMES[state]} — box released!")
                print(f"  EE vel at release: {np.round(ee_vel, 3)}")
                print(f"  Vel error: {vel_error:.3f}")

        elif state == RELEASE:
            hold_count += 1
            box_pos = box.data.root_pos_w[0].cpu().numpy()
            # Wait until box lands or timeout
            if box_pos[2] < 0.05 or hold_count > 300:
                landing_error = np.linalg.norm(box_pos[:2] - TARGET_LAND[:2])
                print(f"\n[RESULT] Box landed at: {np.round(box_pos, 3)}")
                print(f"  Target:        {np.round(TARGET_LAND, 3)}")
                print(f"  Landing error: {landing_error:.3f} m")
                state = DONE
                print(f"[INFO] State: {STATE_NAMES[state]}")

    app.close()


if __name__ == "__main__":
    main()