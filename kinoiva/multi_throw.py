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
LIFT_HEIGHT = 0.4
BOX_SPAWN_Z = 0.1
EE_BODY_IDX = 8
G = 9.81
THETA_DEG = 45.0

NUM_ROBOTS = 40
GRID_COLS  = 8          # 8x5 grid
SPACING    = 4.0        # meters between each robot

# State machine
APPROACH, DESCEND, CLOSE, LIFT, THROW, RELEASE, DONE = range(7)
STATE_NAMES = ["APPROACH", "DESCEND", "CLOSE", "LIFT", "THROW", "RELEASE", "DONE"]
HOLD_STEPS = 80

# ============================================================
# GENERATE 40 DIFFERENT TARGETS
# ============================================================
def generate_targets(num):
    """Generate diverse target positions — varying distance and direction.
    First two are fixed verification targets (0.6m and 0.8m straight ahead),
    rest are random.
    """
    targets = []

    # Fixed verification targets — straight ahead (positive X)
    targets.append(np.array([0.6, 0.0, 0.0]))   # Robot 0: 0.6m
    targets.append(np.array([0.8, 0.0, 0.0]))   # Robot 1: 0.8m

    # Random targets for the rest
    np.random.seed(42)  # reproducible
    for i in range(num - 2):
        distance = np.random.uniform(0.5, 1.5)
        angle = np.random.uniform(-math.pi/3, math.pi/3)
        tx = distance * math.cos(angle)
        ty = distance * math.sin(angle)
        targets.append(np.array([tx, ty, 0.0]))
    return targets

# ============================================================
# IK (same as before)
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
        return None
    v0 = math.sqrt((G * d**2) / (2 * cos_t**2 * denominator))
    t  = d / (v0 * cos_t)
    vx = v0 * cos_t * math.cos(direction)
    vy = v0 * cos_t * math.sin(direction)
    vz = v0 * sin_t
    return {"v0": v0, "t": t, "vx": vx, "vy": vy, "vz": vz}

# ============================================================
# JACOBIAN
# ============================================================
def compute_joint_velocities_for_env(robot, env_idx, v_desired, device):
    """Compute joint velocities for a specific robot in the batch."""
    jacobian = robot.root_physx_view.get_jacobians()
    ee_jacobi_idx = EE_BODY_IDX - 1
    J = jacobian[env_idx, ee_jacobi_idx, :, :7]
    v_target = torch.tensor(v_desired, dtype=torch.float32, device=device)
    lambda_val = 0.05
    JJT = J @ J.T
    J_pinv = J.T @ torch.inverse(JJT + lambda_val**2 * torch.eye(6, device=device))
    return J_pinv @ v_target

# ============================================================
# PER-ROBOT STATE
# ============================================================
class RobotState:
    def __init__(self, idx, robot_pos, box_world_pos, target_land):
        self.idx = idx
        self.robot_pos = robot_pos
        self.box_world_pos = box_world_pos
        self.target_land = target_land
        self.state = APPROACH
        self.hold_count = 0
        self.throw_steps = 0
        self.q_dot_throw = None
        self.ballistic = None
        self.ik_approach = None
        self.ik_descend = None
        self.ik_lift = None
        self.landing_error = None

# ============================================================
# HELPER: arm joint indices
# ============================================================
def arm_ids(robot):
    return [robot.joint_names.index(f"j2n7s300_joint_{i}") for i in range(1, 8)]

# ============================================================
# MAIN
# ============================================================
def main():
    sim = SimulationContext(SimulationCfg(dt=1/60))
    device = sim.device

    # Lighting
    sim_utils.DomeLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0)
    )

    # Ground plane
    from pxr import UsdPhysics, Gf
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    plane_prim = stage.DefinePrim("/World/GroundPlane", "Plane")
    UsdPhysics.CollisionAPI.Apply(plane_prim)
    if plane_prim.HasAttribute("xformOp:scale"):
        plane_prim.GetAttribute("xformOp:scale").Set(Gf.Vec3f(200.0, 200.0, 1.0))

    # Generate grid positions and targets
    relative_targets = generate_targets(NUM_ROBOTS)
    robot_states = []

    for i in range(NUM_ROBOTS):
        row = i // GRID_COLS
        col = i % GRID_COLS
        # Robot base position in world
        robot_pos = np.array([col * SPACING, row * SPACING, 0.0])
        # Box position relative to robot (same offset as original)
        box_world_pos = robot_pos + np.array([0.2, 0.35, BOX_SPAWN_Z])
        # Target in world coords = robot pos + relative target
        target_land = robot_pos + np.array([0.2, 0.35, 0.0]) + relative_targets[i]

        robot_states.append(RobotState(i, robot_pos, box_world_pos, target_land))

    # ----------------------------------------------------------
    # Spawn all robots using cloner pattern (single ArticulationCfg
    # with regex prim path for N envs)
    # ----------------------------------------------------------
    # Build environment prim paths
    env_prim_paths = []
    for i in range(NUM_ROBOTS):
        row = i // GRID_COLS
        col = i % GRID_COLS
        env_path = f"/World/Env_{i}"
        env_prim_paths.append(env_path)

    # Spawn robots — one per env using individual ArticulationCfg
    robots = []
    boxes = []

    for i, rs in enumerate(robot_states):
        # Robot
        rcfg = ArticulationCfg(
            prim_path=f"/World/Env_{i}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=JACO2_USD, activate_contact_sensors=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(rs.robot_pos),
                joint_pos={
                    "j2n7s300_joint_1": 0.0, "j2n7s300_joint_2": 2.9,
                    "j2n7s300_joint_3": 0.0, "j2n7s300_joint_4": 1.3,
                    "j2n7s300_joint_5": 0.0, "j2n7s300_joint_6": 1.5,
                    "j2n7s300_joint_7": 0.0,
                    **{f"j2n7s300_joint_finger_{j}": 0.0 for j in range(1, 4)},
                    **{f"j2n7s300_joint_finger_tip_{j}": 0.0 for j in range(1, 4)},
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
        robots.append(Articulation(rcfg))

        # Box
        bcfg = RigidObjectCfg(
            prim_path=f"/World/Env_{i}/Box",
            spawn=sim_utils.CuboidCfg(
                size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False, kinematic_enabled=False
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=2.0, dynamic_friction=2.0
                ),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(rs.box_world_pos), rot=(1.0, 0.0, 0.0, 0.0)
            ),
        )
        boxes.append(RigidObject(bcfg))

        # Target marker (green sphere)
        mcfg = sim_utils.SphereCfg(
            radius=0.03,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
        )
        mcfg.func(f"/World/Env_{i}/Target", mcfg, translation=tuple(rs.target_land))

    # ----------------------------------------------------------
    # Reset and settle
    # ----------------------------------------------------------
    sim.reset()
    for i in range(NUM_ROBOTS):
        robots[i].update(sim.get_physics_dt())
        boxes[i].update(sim.get_physics_dt())

    # Settling loop
    for _ in range(30):
        for i in range(NUM_ROBOTS):
            init_pos = robots[i].data.default_joint_pos[0].clone()
            robots[i].write_joint_position_to_sim(init_pos.unsqueeze(0))
            robots[i].write_joint_velocity_to_sim(torch.zeros_like(init_pos).unsqueeze(0))
        sim.step()
        for i in range(NUM_ROBOTS):
            robots[i].update(sim.get_physics_dt())
            boxes[i].update(sim.get_physics_dt())

    # ----------------------------------------------------------
    # Compute IK and ballistic for each robot
    # ----------------------------------------------------------
    chain = build_ik_chain(JACO2_URDF)

    for i, rs in enumerate(robot_states):
        settled_box = boxes[i].data.root_pos_w[0].cpu().numpy().copy()

        approach_pos = settled_box + np.array([0.0, -0.05, 0.20])
        descend_pos  = settled_box + np.array([0.0,  0.0,  0.02])
        lift_pos     = settled_box + np.array([0.0,  0.0,  LIFT_HEIGHT])

        current_joints = robots[i].data.joint_pos[0, arm_ids(robots[i])].cpu().numpy()
        rs.ik_approach = ik_solve(chain, approach_pos, rs.robot_pos, current_joints)
        rs.ik_descend  = ik_solve(chain, descend_pos,  rs.robot_pos, rs.ik_approach)
        rs.ik_lift     = ik_solve(chain, lift_pos,     rs.robot_pos, rs.ik_descend)
        rs.lift_pos    = lift_pos

        rs.ballistic = compute_ballistic(lift_pos, rs.target_land, THETA_DEG)
        if rs.ballistic is None:
            print(f"[WARN] Robot {i}: target unreachable, skipping throw")
            rs.state = DONE

        print(f"[Robot {i:2d}] target_offset={np.round(relative_targets[i], 2)}  "
              f"v0={rs.ballistic['v0']:.2f}" if rs.ballistic else f"[Robot {i:2d}] SKIP")

    # ----------------------------------------------------------
    # Helper functions (per-robot)
    # ----------------------------------------------------------
    def set_arm_slow(robot, joint_angles, dev, finger_val=None):
        ids = arm_ids(robot)
        current = robot.data.joint_pos[0]
        targets = robot.data.joint_pos_target[0].clone()
        for j, idx in enumerate(ids):
            t = torch.tensor(joint_angles[j], device=dev)
            targets[idx] = current[idx] + 0.3 * (t - current[idx])
        if finger_val is not None:
            for name in ["j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2",
                         "j2n7s300_joint_finger_3"]:
                targets[robot.joint_names.index(name)] = finger_val
        robot.set_joint_position_target(targets.unsqueeze(0))
        robot.write_data_to_sim()

    def set_arm_fast(robot, joint_angles, dev, finger_val=None):
        ids = arm_ids(robot)
        targets = robot.data.joint_pos_target[0].clone()
        for j, idx in enumerate(ids):
            targets[idx] = torch.tensor(joint_angles[j], device=dev)
        if finger_val is not None:
            for name in ["j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2",
                         "j2n7s300_joint_finger_3"]:
                targets[robot.joint_names.index(name)] = finger_val
        robot.set_joint_position_target(targets.unsqueeze(0))
        robot.write_data_to_sim()

    def throw_step(robot, q_dot, dev, dt=1.0/60.0):
        ids = arm_ids(robot)
        targets = robot.data.joint_pos_target[0].clone()
        for j, idx in enumerate(ids):
            targets[idx] = targets[idx] + q_dot[j] * dt
        for name in ["j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2",
                     "j2n7s300_joint_finger_3"]:
            targets[robot.joint_names.index(name)] = 1.5
        robot.set_joint_position_target(targets.unsqueeze(0))
        robot.write_data_to_sim()

    def open_fingers(robot, dev):
        targets = robot.data.joint_pos_target[0].clone()
        for name in ["j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2",
                     "j2n7s300_joint_finger_3"]:
            targets[robot.joint_names.index(name)] = 0.0
        robot.set_joint_position_target(targets.unsqueeze(0))
        robot.write_data_to_sim()

    def joints_settled(robot, target, tol=0.25):
        current = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
        diffs = np.abs(current - target)
        return np.sum(diffs < tol) >= len(target) - 1

    def boost_arm(robot, dev):
        num_joints = len(robot.joint_names)
        indices = torch.tensor([0], dtype=torch.long, device="cpu")
        vel_limits = torch.full((1, num_joints), 10.0, device="cpu")
        robot.root_physx_view.set_dof_max_velocities(vel_limits, indices)
        effort_limits = torch.full((1, num_joints), 200.0, device="cpu")
        robot.root_physx_view.set_dof_max_forces(effort_limits, indices)
        ids = arm_ids(robot)
        stiffness = robot.data.joint_stiffness[0].clone()
        damping = robot.data.joint_damping[0].clone()
        for idx in ids:
            stiffness[idx] = 5000.0
            damping[idx] = 500.0
        robot.write_joint_stiffness_to_sim(stiffness.unsqueeze(0))
        robot.write_joint_damping_to_sim(damping.unsqueeze(0))

    # ----------------------------------------------------------
    # Main loop — run all 40 state machines in parallel
    # ----------------------------------------------------------
    step = 0
    done_count = 0

    while app.is_running():

        # --- Per-robot control ---
        for i, rs in enumerate(robot_states):
            rob = robots[i]
            bx = boxes[i]

            if rs.state == APPROACH:
                set_arm_slow(rob, rs.ik_approach, device)
            elif rs.state == DESCEND:
                set_arm_slow(rob, rs.ik_descend, device)
            elif rs.state == CLOSE:
                set_arm_slow(rob, rs.ik_descend, device, finger_val=1.5)
            elif rs.state == LIFT:
                set_arm_fast(rob, rs.ik_lift, device, finger_val=1.5)
            elif rs.state == THROW:
                # Recompute Jacobian each step
                v_desired = [rs.ballistic["vx"], rs.ballistic["vy"],
                            rs.ballistic["vz"], 0, 0, 0]
                rs.q_dot_throw = compute_joint_velocities_for_env(
                    rob, 0, v_desired, device
                )
                throw_step(rob, rs.q_dot_throw, device)

        # --- Physics step ---
        sim.step()
        for i in range(NUM_ROBOTS):
            robots[i].update(sim.get_physics_dt())
            boxes[i].update(sim.get_physics_dt())
        step += 1

        # --- Per-robot transitions ---
        for i, rs in enumerate(robot_states):
            rob = robots[i]
            bx = boxes[i]

            if rs.state == APPROACH:
                if joints_settled(rob, rs.ik_approach):
                    rs.hold_count += 1
                    if rs.hold_count >= HOLD_STEPS:
                        rs.state = DESCEND
                        rs.hold_count = 0

            elif rs.state == DESCEND:
                if joints_settled(rob, rs.ik_descend):
                    rs.hold_count += 1
                    if rs.hold_count >= HOLD_STEPS:
                        rs.state = CLOSE
                        rs.hold_count = 0

            elif rs.state == CLOSE:
                rs.hold_count += 1
                if rs.hold_count >= HOLD_STEPS * 2:
                    live_box = bx.data.root_pos_w[0].cpu().numpy()
                    lift_pos = live_box + np.array([0.0, 0.0, LIFT_HEIGHT])
                    rs.ik_lift = ik_solve(chain, lift_pos, rs.robot_pos,
                                          rob.data.joint_pos[0, arm_ids(rob)].cpu().numpy())
                    rs.lift_pos = lift_pos
                    rs.state = LIFT
                    rs.hold_count = 0

            elif rs.state == LIFT:
                if joints_settled(rob, rs.ik_lift, tol=0.20):
                    rs.hold_count += 1
                    if rs.hold_count >= HOLD_STEPS:
                        boost_arm(rob, device)
                        # Recompute ballistic from actual lift position
                        rs.ballistic = compute_ballistic(
                            rs.lift_pos, rs.target_land, THETA_DEG
                        )
                        if rs.ballistic is None:
                            rs.state = DONE
                            continue
                        v_desired = [rs.ballistic["vx"], rs.ballistic["vy"],
                                    rs.ballistic["vz"], 0, 0, 0]
                        rs.q_dot_throw = compute_joint_velocities_for_env(
                            rob, 0, v_desired, device
                        )
                        rs.state = THROW
                        rs.throw_steps = 0
                        rs.hold_count = 0

            elif rs.state == THROW:
                rs.throw_steps += 1
                ee_vel = rob.data.body_lin_vel_w[0, EE_BODY_IDX].cpu().numpy()
                v_target = np.array([rs.ballistic["vx"], rs.ballistic["vy"],
                                     rs.ballistic["vz"]])
                vel_error = np.linalg.norm(ee_vel - v_target)
                speed_achieved = np.linalg.norm(ee_vel)
                speed_target = np.linalg.norm(v_target)

                # Release condition — same as single robot script
                if vel_error < 0.3 or rs.throw_steps > 60:
                    open_fingers(rob, device)
                    rs.state = RELEASE
                    rs.hold_count = 0

            elif rs.state == RELEASE:
                rs.hold_count += 1
                box_pos = bx.data.root_pos_w[0].cpu().numpy()
                if box_pos[2] < 0.05 or rs.hold_count > 300:
                    rs.landing_error = np.linalg.norm(
                        box_pos[:2] - rs.target_land[:2]
                    )
                    rs.state = DONE

        # --- Logging ---
        if step % 200 == 0:
            active = sum(1 for rs in robot_states if rs.state != DONE)
            done = NUM_ROBOTS - active
            print(f"[step {step}] Active: {active}  Done: {done}/{NUM_ROBOTS}")

        # Check if all done
        if all(rs.state == DONE for rs in robot_states):
            print("\n" + "=" * 60)
            print("ALL ROBOTS DONE — RESULTS")
            print("=" * 60)
            errors = []
            for rs in robot_states:
                if rs.landing_error is not None:
                    errors.append(rs.landing_error)
                    status = "OK" if rs.landing_error < 0.15 else "MISS"
                    print(f"  Robot {rs.idx:2d}: error={rs.landing_error:.3f}m  "
                          f"v0={rs.ballistic['v0']:.2f}  [{status}]")
                else:
                    print(f"  Robot {rs.idx:2d}: SKIPPED")

            if errors:
                print(f"\n  Mean error:   {np.mean(errors):.3f}m")
                print(f"  Median error: {np.median(errors):.3f}m")
                print(f"  Best:         {np.min(errors):.3f}m")
                print(f"  Worst:        {np.max(errors):.3f}m")
                print(f"  <15cm:        {sum(1 for e in errors if e < 0.15)}/{len(errors)}")
            break

    # Keep GUI open after done
    while app.is_running():
        sim.step()

    app.close()


if __name__ == "__main__":
    main()