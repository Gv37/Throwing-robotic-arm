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
JACO2_URDF = "/home/guruubuntu/Downloads/j2n7s300_ready.urdf"

ROBOT_POS   = np.array([0.0, 0.0, 0.0])
BOX_POS     = np.array([0.4, 0.0, 0.05])
LIFT_HEIGHT = 0.3

APPROACH, DESCEND, CLOSE, LIFT, DONE = 0, 1, 2, 3, 4
STATE_NAMES = ["APPROACH", "DESCEND", "CLOSE", "LIFT", "DONE"]
HOLD_STEPS  = 80


def build_ik_chain(urdf_path):
    correct_mask = [False, False, True, True, True, True, True, True, True, False, False]
    return Chain.from_urdf_file(
        urdf_path,
        base_elements=["root"],
        last_link_vector=[0, 0, 0.12],
        active_links_mask=correct_mask,
    )


def ik_solve(chain, target_world, current_joints):
    initial_pos      = [0.0] * 11
    initial_pos[2:9] = current_joints.tolist()
    sol = chain.inverse_kinematics(
        target_position=target_world,
        initial_position=initial_pos,
        max_iter=500,
        orientation_mode=None,
    )
    return np.array(sol[2:9])


def arm_ids(robot):
    return [robot.joint_names.index(f"j2n7s300_joint_{i}") for i in range(1, 8)]


def set_arm_targets(robot, angles, device):
    pos = robot.data.joint_pos[0].clone()
    for idx, angle in zip(arm_ids(robot), angles):
        pos[idx] = pos[idx] + 0.1 * (torch.tensor(angle, device=device) - pos[idx])
    robot.write_joint_position_to_sim(pos.unsqueeze(0))
    robot.write_joint_velocity_to_sim(torch.zeros_like(pos).unsqueeze(0))


def set_fingers(robot, val):
    pos = robot.data.joint_pos[0].clone()
    for name in ["j2n7s300_joint_finger_1", "j2n7s300_joint_finger_2", "j2n7s300_joint_finger_3"]:
        pos[robot.joint_names.index(name)] = val
    robot.write_joint_position_to_sim(pos.unsqueeze(0))


def settled(robot, target, tol=0.25):
    cur   = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
    diffs = np.abs(cur - target)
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
    if plane_prim.HasAttribute("xformOp:scale"):
        plane_prim.GetAttribute("xformOp:scale").Set(Gf.Vec3f(100.0, 100.0, 1.0))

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
                **{f"j2n7s300_joint_finger_{i}":     0.0 for i in range(1, 4)},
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

    box_cfg = RigidObjectCfg(
        prim_path="/World/Box",
        spawn=sim_utils.CuboidCfg(
            size=(0.05, 0.05, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=2.0, dynamic_friction=2.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(BOX_POS)),
    )
    box = RigidObject(box_cfg)

    sim.reset()
    robot.update(sim.get_physics_dt())
    box.update(sim.get_physics_dt())

    # Let box settle
    for _ in range(30):
        sim.step()
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())

    box_settled = box.data.root_pos_w[0].cpu().numpy().copy()
    print(f"[INFO] Box settled at: {np.round(box_settled, 3)}")

    chain = build_ik_chain(JACO2_URDF)
    cur_j = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()

    ik_approach = ik_solve(chain, box_settled + [0.0, 0.0, 0.20], cur_j)
    ik_descend  = ik_solve(chain, box_settled + [0.0, 0.0, 0.02], ik_approach)
    ik_lift     = ik_solve(chain, box_settled + [0.0, 0.0, LIFT_HEIGHT], ik_descend)

    state = APPROACH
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
            ee  = robot.data.body_pos_w[0, -1].cpu().numpy()
            bp  = box.data.root_pos_w[0].cpu().numpy()
            print(f"[step {step}] {STATE_NAMES[state]}  EE={np.round(ee,3)}  box={np.round(bp,3)}")

        if state == APPROACH and settled(robot, ik_approach):
            hold_count += 1
            if hold_count >= HOLD_STEPS:
                state = DESCEND; hold_count = 0
                print(f"[INFO] State: {STATE_NAMES[state]}")

        elif state == DESCEND and settled(robot, ik_descend):
            hold_count += 1
            if hold_count >= HOLD_STEPS:
                state = CLOSE; hold_count = 0
                set_fingers(robot, 1.2)
                print(f"[INFO] State: {STATE_NAMES[state]}")

        elif state == CLOSE:
            hold_count += 1
            if hold_count >= HOLD_STEPS * 2:
                live_box = box.data.root_pos_w[0].cpu().numpy()
                ik_lift  = ik_solve(chain, live_box + [0.0, 0.0, LIFT_HEIGHT],
                                    robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy())
                state = LIFT; hold_count = 0
                print(f"[INFO] State: {STATE_NAMES[state]}")

        elif state == LIFT and settled(robot, ik_lift, tol=0.20):
            state = DONE
            print(f"[INFO] State: {STATE_NAMES[state]} — done!")

    app.close()


if __name__ == "__main__":
    main()
