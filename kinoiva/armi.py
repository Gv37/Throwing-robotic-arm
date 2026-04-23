from isaacsim import SimulationApp
app = SimulationApp({"headless": False})

import torch
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from pxr import UsdGeom, Gf

JACO2_USD    = "/home/guruubuntu/kinova_usd/j2n7s300_instanceable.usd"
GRIDROOM_USD = "/home/guruubuntu/issac-sim/assets/props/gridroom_black.usd"

BOX_SIZE = 0.05


def get_xform_ops(stage, prim_path):
    prim = stage.GetPrimAtPath(prim_path)
    xformable = UsdGeom.Xformable(prim)
    translate_op = None
    orient_op = None
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            translate_op = op
        elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
            orient_op = op
    return translate_op, orient_op


def sync_transform(rigid_obj, translate_op, orient_op):
    pos  = rigid_obj.data.root_pos_w[0].cpu().numpy()
    quat = rigid_obj.data.root_quat_w[0].cpu().numpy()
    if translate_op:
        translate_op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    if orient_op:
        orient_op.Set(Gf.Quatd(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])))


def main():
    sim = SimulationContext(SimulationCfg(dt=1/60))

    # ── Lighting ──────────────────────────────────────────────────────────────
    sim_utils.DomeLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0)
    )

    # ── Gridroom ──────────────────────────────────────────────────────────────
    gridroom_cfg = sim_utils.UsdFileCfg(usd_path=GRIDROOM_USD)
    gridroom_cfg.func("/World/GridRoom", gridroom_cfg, translation=(0.0, 0.0, 0.0))

    # ── Jaco2 J2N7S300 ────────────────────────────────────────────────────────
    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=JACO2_USD,
            activate_contact_sensors=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.5, -0.05, 0.1),
            joint_pos={
                "j2n7s300_joint_1": 0.0,
                "j2n7s300_joint_2": 2.9,
                "j2n7s300_joint_3": 0.0,
                "j2n7s300_joint_4": 1.3,
                "j2n7s300_joint_5": 0.0,
                "j2n7s300_joint_6": 1.0,
                "j2n7s300_joint_7": 0.0,
                "j2n7s300_joint_finger_1": 0.0,
                "j2n7s300_joint_finger_2": 0.0,
                "j2n7s300_joint_finger_3": 0.0,
                "j2n7s300_joint_finger_tip_1": 0.0,
                "j2n7s300_joint_finger_tip_2": 0.0,
                "j2n7s300_joint_finger_tip_3": 0.0,
            },
        ),
        actuators={
            "jaco2_arm": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_[1-7]"],
                effort_limit=40.0,
                velocity_limit=1.0,
                stiffness=80.0,
                damping=4.0,
            ),
            "jaco2_hand": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_[1-3]"],
                effort_limit=10.0,
                velocity_limit=0.5,
                stiffness=1e3,
                damping=1e2,
            ),
            "jaco2_finger_tips": ImplicitActuatorCfg(
                joint_names_expr=["j2n7s300_joint_finger_tip_[1-3]"],
                effort_limit=10.0,
                velocity_limit=0.5,
                stiffness=1e3,
                damping=1e2,
            ),
        },
    )
    robot = Articulation(robot_cfg)

    # ── Box ───────────────────────────────────────────────────────────────────
    box_cfg = RigidObjectCfg(
        prim_path="/World/Box",
        spawn=sim_utils.CuboidCfg(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, kinematic_enabled=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=2.0,
                dynamic_friction=2.0,
                restitution=0.0,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.3, 0.1, BOX_SIZE / 2),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )
    box = RigidObject(box_cfg)

    # ── Reset ─────────────────────────────────────────────────────────────────
    sim.reset()

    box_t_op, box_r_op = get_xform_ops(sim.stage, "/World/Box")

    print("[INFO] Scene loaded.")
    print(f"[INFO] Num joints : {robot.num_joints}")
    print(f"[INFO] Joint names: {robot.joint_names}")

    while app.is_running():
        sim.step()
        box.update(sim.get_physics_dt())
        sync_transform(box, box_t_op, box_r_op)

    app.close()


if __name__ == "__main__":
    main()
