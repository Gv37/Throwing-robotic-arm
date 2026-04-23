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

TARGETS = [
    [0.2,  0.2,  0.05],   # close, low
    [0.3, -0.1,  0.10],   # medium, negative Y
    [0.4,  0.3,  0.15],   # far, high
    [0.2,  0.0,  0.30],   # close, very high
    [0.35, 0.15, 0.05],   # medium-far, low
    [0.3,  0.3,  0.20],   # medium, mid height
]

MOVE_STEPS = 300


def build_ik_chain(urdf_path):
    correct_mask = [False, False, True, True, True, True, True, True, True, False, False]
    return Chain.from_urdf_file(
        urdf_path,
        base_elements=["root"],
        last_link_vector=[0, 0, 0],
        active_links_mask=correct_mask,
    )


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


def get_grasp_center(robot):
    ft1 = robot.data.body_pos_w[0, 12].cpu().numpy()
    ft2 = robot.data.body_pos_w[0, 13].cpu().numpy()
    ft3 = robot.data.body_pos_w[0, 14].cpu().numpy()
    return (ft1 + ft2 + ft3) / 3.0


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

    sim.reset()
    robot.update(sim.get_physics_dt())

    desired_pos = robot.data.default_joint_pos[0].clone()
    robot.write_joint_position_to_sim(desired_pos.unsqueeze(0))
    robot.write_joint_velocity_to_sim(torch.zeros_like(desired_pos).unsqueeze(0))
    sim.step()
    robot.update(sim.get_physics_dt())

    for _ in range(30):
        init_pos = robot.data.default_joint_pos[0].clone()
        robot.write_joint_position_to_sim(init_pos.unsqueeze(0))
        robot.write_joint_velocity_to_sim(torch.zeros_like(init_pos).unsqueeze(0))
        sim.step()
        robot.update(sim.get_physics_dt())

    # Spawn visual markers at all target locations
    for t_idx, target in enumerate(TARGETS):
        marker_cfg = sim_utils.SphereCfg(
            radius=0.015,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
        )
        marker_cfg.func(f"/World/Marker_{t_idx}", marker_cfg, translation=tuple(target))

    # Measure offsets at rest pose
    link7 = robot.data.body_pos_w[0, 7].cpu().numpy()
    ee = robot.data.body_pos_w[0, 8].cpu().numpy()
    grasp = get_grasp_center(robot)
    print(f"\n[REST POSE OFFSETS]")
    print(f"  link_7:       {np.round(link7, 4)}")
    print(f"  end_effector: {np.round(ee, 4)}")
    print(f"  grasp_center: {np.round(grasp, 4)}")
    print(f"  link7 -> ee:    dist={np.linalg.norm(ee - link7):.4f}")
    print(f"  link7 -> grasp: dist={np.linalg.norm(grasp - link7):.4f}")
    print(f"  ee -> grasp:    dist={np.linalg.norm(grasp - ee):.4f}")

    chain = build_ik_chain(JACO2_URDF)

    # Header
    print(f"\n{'='*120}")
    print(f"{'#':>3}  {'Target':^24}  {'EE (body8)':^24}  {'Grasp Center':^24}  {'EE dist':>8}  {'Grasp dist':>10}  {'Status'}")
    print(f"{'='*120}")

    results = []

    for t_idx, target in enumerate(TARGETS):
        target = np.array(target)
        current_joints = robot.data.joint_pos[0, arm_ids(robot)].cpu().numpy()
        ik_joints = ik_solve(chain, target, ROBOT_POS, current_joints)

        for s in range(MOVE_STEPS):
            set_arm_targets(robot, ik_joints, device)
            sim.step()
            robot.update(sim.get_physics_dt())

        ee_pos = robot.data.body_pos_w[0, 8].cpu().numpy()
        grasp_pos = get_grasp_center(robot)
        ee_dist = np.linalg.norm(ee_pos - target)
        grasp_dist = np.linalg.norm(grasp_pos - target)
        status = "OK" if grasp_dist < 0.05 else "CLOSE" if grasp_dist < 0.10 else "MISS"

        print(f"{t_idx+1:>3}  [{target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}]"
              f"      [{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}]"
              f"      [{grasp_pos[0]:.3f}, {grasp_pos[1]:.3f}, {grasp_pos[2]:.3f}]"
              f"      {ee_dist:.3f}     {grasp_dist:.3f}      {status}")

        results.append({
            "target": target, "ee": ee_pos, "grasp": grasp_pos,
            "ee_dist": ee_dist, "grasp_dist": grasp_dist, "status": status
        })

    # Summary
    ee_dists = [r["ee_dist"] for r in results]
    gr_dists = [r["grasp_dist"] for r in results]
    ok    = sum(1 for r in results if r["status"] == "OK")
    close = sum(1 for r in results if r["status"] == "CLOSE")
    miss  = sum(1 for r in results if r["status"] == "MISS")

    print(f"\n{'='*120}")
    print(f"SUMMARY (grasp center): {ok} OK (<5cm) | {close} CLOSE (<10cm) | {miss} MISS (>10cm)")
    print(f"  EE mean: {np.mean(ee_dists):.3f}m | Grasp mean: {np.mean(gr_dists):.3f}m")
    print(f"  Grasp max: {np.max(gr_dists):.3f}m | Grasp min: {np.min(gr_dists):.3f}m")
    print(f"{'='*120}")

    while app.is_running():
        sim.step()
        robot.update(sim.get_physics_dt())

    app.close()


if __name__ == "__main__":
    main()
