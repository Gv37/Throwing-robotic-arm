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
BOX_SPAWN_Z = 0.1
EE_BODY_IDX = 8  # j2n7s300_end_effector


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
    target_local = target_world - robot_base

    print(f"[IK DEBUG] target_world={np.round(target_world,3)}  "
          f"ik_origin={np.round(robot_base,3)}  "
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

    BOX_WORLD_POS = np.array([0.2, 0.1, BOX_SPAWN_Z])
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

    sim.reset()
    robot.update(sim.get_physics_dt())
    box.update(sim.get_physics_dt())

    # Force-write desired initial positions
    desired_pos = robot.data.default_joint_pos[0].clone()
    robot.write_joint_position_to_sim(desired_pos.unsqueeze(0))
    robot.write_joint_velocity_to_sim(torch.zeros_like(desired_pos).unsqueeze(0))
    sim.step()
    robot.update(sim.get_physics_dt())

    # Settling loop: hold arm pose while box settles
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

    # Target = box position directly
    target_pos = settled_box_pos.copy()
    print(f"[INFO] IK target (box pos): {np.round(target_pos, 3)}")

    current_joints = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
    ik_target = ik_solve(chain, target_pos, ROBOT_POS, current_joints)
    print(f"[IK] target joints: {np.round(ik_target, 2)}")

    # Move to target
    step = 0
    while app.is_running():
        set_arm_targets(robot, ik_target, device)
        sim.step()
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())
        step += 1

        if step % 100 == 0:
            ee = robot.data.body_pos_w[0, EE_BODY_IDX].cpu().numpy()
            box_pos = box.data.root_pos_w[0].cpu().numpy()
            dist = np.linalg.norm(ee - box_pos)
            print(f"[step {step}] EE={np.round(ee, 4)}  box={np.round(box_pos, 4)}  dist={dist:.4f}")

    app.close()


if __name__ == "__main__":
    main()