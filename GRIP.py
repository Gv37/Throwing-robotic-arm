from isaacsim import SimulationApp
app = SimulationApp({"headless": False})

import numpy as np
import torch
from ikpy.chain import Chain

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg

RX160_USD  = "/home/guruubuntu/urdf_files_dataset/urdf_files/ros-industrial/staubli/staubli_rx160_support/urdf/rx160/configuration/rx160_robot.usd"
RX160_URDF = "/home/guruubuntu/urdf_files_dataset/urdf_files/ros-industrial/staubli/staubli_rx160_support/urdf/rx160.urdf"
ROBOT_POS  = np.array([0.0, 0.0, 0.0])
BOX_SIZE     = 0.05
BOX_POSITION = np.array([0.5, 0.4, 0.05])
APPROACH_HEIGHT = 0.35
ARM_JOINTS = ["joint_1","joint_2","joint_3","joint_4","joint_5","joint_6"]
GRIPPER_JOINTS = ["finger_joint","right_outer_knuckle_joint","left_inner_finger_joint","right_inner_finger_joint","left_inner_finger_knuckle_joint","right_inner_finger_knuckle_joint"]
INIT, APPROACH, DESCEND, CLOSE, LIFT, DONE = range(6)
STATE_NAMES = ["INIT","APPROACH","DESCEND","CLOSE","LIFT","DONE"]

def build_ik_chain(urdf_path):
    test_chain = Chain.from_urdf_file(urdf_path, base_elements=["base_link"])
    n = len(test_chain.links)
    print(f"[IK] Chain has {n} links")
    mask = [False] + [True]*6 + [False]*(n-7)
    chain = Chain.from_urdf_file(urdf_path, base_elements=["base_link"], active_links_mask=mask)
    return chain

def ik_solve(chain, target_pos, robot_base, current_joints):
    target_local = target_pos - robot_base
    n = len(chain.links)
    initial = [0.0] * n
    initial[1:7] = current_joints[:6].tolist()

    # Gripper pointing straight down
    target_orientation = np.array([
        [1,  0,  0],
        [0, -1,  0],
        [0,  0, -1],
    ])

    sol = chain.inverse_kinematics(
        target_position=target_local,
        target_orientation=target_orientation,
        initial_position=initial,
        max_iter=2000,
        orientation_mode="all",
    )
    fk = chain.forward_kinematics(sol)
    fk_pos = fk[:3, 3]
    print(f"[IK] Target : {np.round(target_local, 3)}")
    print(f"[IK] FK     : {np.round(fk_pos, 3)}")
    print(f"[IK] Error  : {np.round(np.linalg.norm(fk_pos - target_local), 4)} m")
    return np.array(sol[1:7])

def get_joint_ids(robot, names):
    return [robot.joint_names.index(n) for n in names if n in robot.joint_names]

def set_arm(robot, angles, device):
    ids = get_joint_ids(robot, ARM_JOINTS)
    targets = robot.data.joint_pos_target[0].clone()
    for i, idx in enumerate(ids):
        if i < len(angles):
            targets[idx] = float(angles[i])
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()

def set_gripper(robot, open=True, device="cuda"):
    ids = get_joint_ids(robot, GRIPPER_JOINTS)
    val = 0.0 if open else 0.4
    targets = robot.data.joint_pos_target[0].clone()
    for idx in ids:
        targets[idx] = val
    robot.set_joint_position_target(targets.unsqueeze(0))
    robot.write_data_to_sim()
    print(f"[GRIPPER] {'OPEN' if open else 'CLOSE'}")

def main():
    sim = SimulationContext(SimulationCfg(dt=1/60))
    device = sim.device

    sim_utils.DomeLightCfg(intensity=3000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=3000.0))

    from pxr import UsdPhysics, Sdf
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    plane = stage.DefinePrim("/World/GroundPlane", "Plane")
    UsdPhysics.CollisionAPI.Apply(plane)

    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=RX160_USD,
            activate_contact_sensors=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(ROBOT_POS),
            joint_pos={n: 0.0 for n in ARM_JOINTS}
        ),
        actuators={
            "rx160_joint1": ImplicitActuatorCfg(joint_names_expr=["joint_1"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint2": ImplicitActuatorCfg(joint_names_expr=["joint_2"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint3": ImplicitActuatorCfg(joint_names_expr=["joint_3"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint4": ImplicitActuatorCfg(joint_names_expr=["joint_4"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint5": ImplicitActuatorCfg(joint_names_expr=["joint_5"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint6": ImplicitActuatorCfg(joint_names_expr=["joint_6"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_gripper": ImplicitActuatorCfg(
                joint_names_expr=["finger_joint","right_outer_knuckle_joint","left_inner_finger_joint","right_inner_finger_joint","left_inner_finger_knuckle_joint","right_inner_finger_knuckle_joint"],
                effort_limit_sim=20.0, stiffness=500.0, damping=50.0
            ),
        },
    )
    robot = Articulation(robot_cfg)

    box_cfg = RigidObjectCfg(
        prim_path="/World/Box",
        spawn=sim_utils.CuboidCfg(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
                max_depenetration_velocity=1.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.005,
                rest_offset=0.001,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.5,
                dynamic_friction=1.5,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(BOX_POSITION), rot=(1.0,0.0,0.0,0.0)),
    )
    box = RigidObject(box_cfg)

    sim.reset()
    robot.update(sim.get_physics_dt())
    box.update(sim.get_physics_dt())
    for _ in range(30):
        sim.step()
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())

    print("[IK] Building IK chain...")
    chain = build_ik_chain(RX160_URDF)

    box_pos = box.data.root_pos_w[0].cpu().numpy()
    print(f"[INFO] Box at: {np.round(box_pos, 3)}")

    current_joints = robot.data.joint_pos[0, get_joint_ids(robot, ARM_JOINTS)].cpu().numpy()

    approach_pos = box_pos + np.array([0.0, 0.0, APPROACH_HEIGHT])
    descend_pos  = box_pos + np.array([0.0, 0.0, 0.15])
    lift_pos     = box_pos + np.array([0.0, 0.0, APPROACH_HEIGHT + 0.2])

    print(f"\n[IK] Solving APPROACH {np.round(approach_pos,3)}")
    ik_approach = ik_solve(chain, approach_pos, ROBOT_POS, current_joints)
    print(f"\n[IK] Solving DESCEND  {np.round(descend_pos,3)}")
    ik_descend  = ik_solve(chain, descend_pos,  ROBOT_POS, ik_approach)
    print(f"\n[IK] Solving LIFT     {np.round(lift_pos,3)}")
    ik_lift     = ik_solve(chain, lift_pos,     ROBOT_POS, ik_descend)

    print(f"\n[IK] approach: {np.round(ik_approach,3)}")
    print(f"[IK] descend : {np.round(ik_descend,3)}")
    print(f"[IK] lift    : {np.round(ik_lift,3)}")

    state      = INIT
    hold_count = 0
    step       = 0
    print(f"\n[INFO] Starting: {STATE_NAMES[state]}")

    while app.is_running():

        if state == INIT:
            set_arm(robot, [0.0]*6, device)
            set_gripper(robot, open=True, device=device)
        elif state == APPROACH:
            set_arm(robot, ik_approach, device)
        elif state == DESCEND:
            set_arm(robot, ik_descend, device)
        elif state == CLOSE:
            set_arm(robot, ik_descend, device)
            set_gripper(robot, open=False, device=device)
        elif state == LIFT:
            set_arm(robot, ik_lift, device)

        sim.step()
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())
        step += 1
        hold_count += 1

        if step % 200 == 0:
            ee  = robot.data.body_pos_w[0, -1].cpu().numpy()
            bp  = box.data.root_pos_w[0].cpu().numpy()
            ids = get_joint_ids(robot, ARM_JOINTS)
            cur = robot.data.joint_pos[0, ids].cpu().numpy()
            tgt = ik_approach if state == APPROACH else ik_descend if state in (DESCEND, CLOSE) else ik_lift if state == LIFT else [0.0]*6
            print(f"[step {step}] {STATE_NAMES[state]}")
            print(f"  EE   : {np.round(ee,3)}")
            print(f"  box  : {np.round(bp,3)}")
            print(f"  cur  : {np.round(cur,3)}")
            print(f"  tgt  : {np.round(tgt,3)}")
            print(f"  diff : {np.round(np.array(tgt)-cur,3)}")

        # Fixed time transitions
        if state == INIT and hold_count >= 60:
            state = APPROACH; hold_count = 0; print(f"[INFO] → {STATE_NAMES[state]}")

        elif state == APPROACH and hold_count >= 400:
            state = DESCEND; hold_count = 0; print(f"[INFO] → {STATE_NAMES[state]}")

        elif state == DESCEND and hold_count >= 400:
            state = CLOSE; hold_count = 0; print(f"[INFO] → {STATE_NAMES[state]}")

        elif state == CLOSE and hold_count >= 200:
            state = LIFT; hold_count = 0; print(f"[INFO] → {STATE_NAMES[state]}")

        elif state == LIFT and hold_count >= 400:
            bp = box.data.root_pos_w[0].cpu().numpy()
            print(f"\n[SUCCESS] Box picked! Position: {np.round(bp,3)}")
            state = DONE; break

    app.close()

if __name__ == "__main__":
    main()