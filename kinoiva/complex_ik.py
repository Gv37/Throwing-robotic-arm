from isaacsim import SimulationApp
app = SimulationApp({"headless": False})

import torch
import numpy as np
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from ikpy.chain import Chain

JACO2_USD  = "/home/guruubuntu/kinova_usd/j2n7s300_instanceable.usd"
JACO2_URDF = "/home/guruubuntu/kinova_reach/jaco2/j2n7s300_fixed.urdf"

BOX_SIZE    = 0.05
ROBOT_POS   = np.array([0.1, -0.05, 0.0])
LIFT_HEIGHT = 0.4
BOX_SPAWN_Z = 0.1

APPROACH, DESCEND, CLOSE, LIFT, DONE = 0, 1, 2, 3, 4
STATE_NAMES = ["APPROACH", "DESCEND", "CLOSE", "LIFT", "DONE"]
HOLD_STEPS  = 80

GRASP_DIST_THRESHOLD = 0.12


def build_ik_chain(urdf_path: str) -> Chain:
    correct_mask = [False, False, True, True, True, True, True, True, True, False, False]
    chain = Chain.from_urdf_file(
        urdf_path,
        base_elements=["root"],
        last_link_vector=[0, 0, 0],
        active_links_mask=correct_mask,
    )
    return chain


def clamp_to_bounds(chain, joints_7):
    """Clamp 7 arm joint values to the URDF limits IKPy expects."""
    active_links = [l for l, m in zip(chain.links, chain.active_links_mask) if m]
    clamped = joints_7.copy()
    for i, link in enumerate(active_links):
        lo, hi = link.bounds
        if clamped[i] < lo or clamped[i] > hi:
            print(f"[CLAMP] {link.name}: {clamped[i]:.3f} -> clipped to [{lo:.3f}, {hi:.3f}]")
            clamped[i] = np.clip(clamped[i], lo, hi)
    return clamped


def ik_solve(chain, target_world, robot_base, current_joints):
    current_joints = clamp_to_bounds(chain, current_joints)

    BASE_LINK_Z_OFFSET = np.array([0.0, 0.0, 0.0])
    ik_origin = robot_base + BASE_LINK_Z_OFFSET
    target_local = target_world - ik_origin

    print(f"[IK DEBUG] target_world={np.round(target_world,3)}  "
          f"ik_origin={np.round(ik_origin,3)}  "
          f"target_local={np.round(target_local,3)}")

    initial_pos = [0.0] * 11
    initial_pos[2:9] = current_joints.tolist()

    sol = chain.inverse_kinematics(
        target_position=target_local,
        initial_position=initial_pos,
        max_iter=500,
        orientation_mode=None,
    )
    return np.array(sol[2:9])


def arm_ids(robot):
    return [robot.joint_names.index(f"j2n7s300_joint_{i}") for i in range(1, 8)]


def set_arm_targets(robot, joint_angles, device):
    ids = arm_ids(robot)
    targets = robot.data.joint_pos_target[0].clone()
    for i, idx in enumerate(ids):
        targets[idx] = torch.tensor(joint_angles[i], device=device)
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()


def set_finger_targets(robot, pos_val, device):
    targets = robot.data.joint_pos_target[0].clone()
    for name in ["j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2", "j2n7s300_joint_finger_3"]:
        targets[robot.joint_names.index(name)] = pos_val
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()


def joints_settled(robot, target, tol=0.25):
    current = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
    diffs = np.abs(current - target)
    return np.sum(diffs < tol) >= len(target) - 1


def main():
    sim    = SimulationContext(SimulationCfg(dt=1/60))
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
            usd_path=JACO2_USD,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(ROBOT_POS),
            joint_pos={
                "j2n7s300_joint_1": 0.0,
                "j2n7s300_joint_2": 2.9,
                "j2n7s300_joint_3": 0.0,
                "j2n7s300_joint_4": 1.3,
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
                effort_limit_sim=80.0,
                stiffness=2000.0, damping=200.0,
            ),
            "jaco2_hand": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_[1-3]"],
                effort_limit_sim=10.0,
                stiffness=1e3, damping=1e2,
            ),
            "jaco2_finger_tips": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_tip_[1-3]"],
                effort_limit_sim=10.0,
                stiffness=1e3, damping=1e2,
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
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=5.0, dynamic_friction=5.0, friction_combine_mode="max",),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=tuple(BOX_WORLD_POS), rot=(1.0, 0.0, 0.0, 0.0)
        ),
    )
    box = RigidObject(box_cfg)

    sim.reset()
    robot.update(sim.get_physics_dt())
    box.update(sim.get_physics_dt())
    import omni.usd
    from pxr import UsdPhysics, Sdf
    stage = omni.usd.get_context().get_stage()
    for finger in ["finger_1", "finger_2", "finger_3", "finger_tip_1", "finger_tip_2", "finger_tip_3"]:
        prim_path = f"/World/Robot/j2n7s300_link_{finger}"
        prim = stage.GetPrimAtPath(prim_path)
        if prim:
            material_api = UsdPhysics.MaterialAPI.Apply(prim)
            material_api.CreateStaticFrictionAttr(5.0)
            material_api.CreateDynamicFrictionAttr(5.0)
            print(f"[INFO] Set high friction on {finger}")
    # Force-write desired initial positions
    desired_pos = robot.data.default_joint_pos[0].clone()
    robot.write_joint_position_to_sim(desired_pos.unsqueeze(0))
    robot.write_joint_velocity_to_sim(torch.zeros_like(desired_pos).unsqueeze(0))
    sim.step()
    robot.update(sim.get_physics_dt())

    print(f"[DEBUG] after force-write = {robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()}")

    # --- Settling loop: hold arm pose while box settles ---
    for i in range(30):
        init_pos = robot.data.default_joint_pos[0].clone()
        robot.write_joint_position_to_sim(init_pos.unsqueeze(0))
        robot.write_joint_velocity_to_sim(torch.zeros_like(init_pos).unsqueeze(0))
        sim.step()
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())

        if i % 5 == 0 or i == 29:
            cur = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
            print(f"[SETTLE step {i:2d}] joints = {np.round(cur, 4)}")

    settled_box_pos = box.data.root_pos_w[0].cpu().numpy().copy()
    print(f"[INFO] Settled box pos: {np.round(settled_box_pos, 3)}")
    print(f"[INFO] Joint names: {robot.joint_names}")

    chain = build_ik_chain(JACO2_URDF)

    approach_pos = settled_box_pos + np.array([0.0, -0.05, 0.20])
    descend_pos  = settled_box_pos + np.array([0.0,  0.0,  0.02])
    lift_pos     = settled_box_pos + np.array([0.0,  0.0,  LIFT_HEIGHT])

    current_joints = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
    joint_names = [f"j2n7s300_joint_{i}" for i in range(1, 8)]

    # --- Debug: current joints vs bounds ---
    print("[DEBUG] Current joints vs bounds:")
    active_links = [l for l, m in zip(chain.links, chain.active_links_mask) if m]
    for i, (name, val, link) in enumerate(zip(joint_names, current_joints, active_links)):
        lo, hi = link.bounds
        in_bounds = "OK" if lo <= val <= hi else "OUT OF BOUNDS"
        print(f"  {name}: value={val:.4f}  bounds=[{lo:.3f}, {hi:.3f}]  {in_bounds}")

    sim_limits = robot.data.joint_pos_limits[0, arm_ids(robot)].cpu().numpy()
    print("[DEBUG] Simulator limits:")
    for i, name in enumerate(joint_names):
        print(f"  {name}: [{sim_limits[i][0]:.3f}, {sim_limits[i][1]:.3f}]")

    # --- IK solves ---
    ik_approach = ik_solve(chain, approach_pos, ROBOT_POS, current_joints)
    ik_descend  = ik_solve(chain, descend_pos,  ROBOT_POS, ik_approach)
    ik_lift     = ik_solve(chain, lift_pos,     ROBOT_POS, ik_descend)

    print(f"[IK] approach: {np.round(ik_approach, 2)}")
    print(f"[IK] descend : {np.round(ik_descend, 2)}")
    print(f"[IK] lift    : {np.round(ik_lift, 2)}")

    state      = APPROACH
    hold_count = 0
    print(f"[INFO] State: {STATE_NAMES[state]}")

    step = 0
    while app.is_running():

        if state == APPROACH:
            set_arm_targets(robot, ik_approach, device)
        elif state == DESCEND:
            set_arm_targets(robot, ik_descend, device)
        elif state == CLOSE:
            set_arm_targets(robot, ik_descend, device)
        elif state in (LIFT, DONE):
            set_arm_targets(robot, ik_lift, device)

        sim.step()
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())
        step += 1

        if step % 100 == 0:
            cur = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
            ee  = robot.data.body_pos_w[0, 8].cpu().numpy()
            box_pos = box.data.root_pos_w[0].cpu().numpy()
            tgt = (ik_approach if state == APPROACH else
                   ik_descend  if state in (DESCEND, CLOSE) else ik_lift)
            diffs = np.abs(cur - tgt)
            print(f"[step {step}] state={STATE_NAMES[state]}")
            print(f"  joints : {np.round(cur, 2)}")
            print(f"  target : {np.round(tgt, 2)}")
            print(f"  |diff| : {np.round(diffs, 2)}  settled={np.sum(diffs<0.25)}/7")
            print(f"  EE={np.round(ee, 3)}  box={np.round(box_pos, 3)}")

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
                    set_finger_targets(robot, 1.2, device)
                    print(f"[INFO] State: {STATE_NAMES[state]}")

        elif state == CLOSE:
            hold_count += 1
            if hold_count >= HOLD_STEPS * 2:
                live_box_pos = box.data.root_pos_w[0].cpu().numpy()
                lift_pos = live_box_pos + np.array([0.0, 0.0, LIFT_HEIGHT])
                ik_lift  = ik_solve(chain, lift_pos, ROBOT_POS,
                                    robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy())
                ee      = robot.data.body_pos_w[0, 8].cpu().numpy()
                box_pos = box.data.root_pos_w[0].cpu().numpy()
                dist    = np.linalg.norm(ee - box_pos)
                print(f"[GRASP] EE={np.round(ee,3)} box={np.round(box_pos,3)} dist={dist:.3f}")
                state      = LIFT
                hold_count = 0
                print(f"[INFO] State: {STATE_NAMES[state]}")

        elif state == LIFT:
            if joints_settled(robot, ik_lift, tol=0.20):
                state = DONE
                print(f"[INFO] State: {STATE_NAMES[state]} — box lifted!")

    app.close()


if __name__ == "__main__":
    main()