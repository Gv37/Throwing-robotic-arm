from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

import numpy as np
import os
import torch
from ikpy.chain import Chain

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg

RX160_USD  = "/home/guruubuntu/urdf_files_dataset/urdf_files/ros-industrial/staubli/staubli_rx160_support/urdf/rx160/configuration/rx160_robot.usd"
RX160_URDF = "/home/guruubuntu/urdf_files_dataset/urdf_files/ros-industrial/staubli/staubli_rx160_support/urdf/rx160.urdf"
ROBOT_POS    = np.array([0.0, 0.0, 0.0])
BOX_SIZE     = 0.05
BOX_POSITION = np.array([0.5, 0.4, 0.05])
APPROACH_HEIGHT = 0.35
ARM_JOINTS = ["joint_1","joint_2","joint_3","joint_4","joint_5","joint_6"]
GRIPPER_JOINTS = ["finger_joint","right_outer_knuckle_joint","left_inner_finger_joint","right_inner_finger_joint","left_inner_finger_knuckle_joint","right_inner_finger_knuckle_joint"]

THROW_STEPS    = 40
FOLLOW_THROUGH = 15
RELEASE_MIN    = 0
RELEASE_MAX    = 60
VEL_LIMITS     = np.array([2.62, 3.32, 4.54])  # j2, j3, j5
N_THROWS             = 1500
CORRIDOR_HALF_WIDTH  = 0.3   # ±0.3m either side of throw line
ROBOT_FOOTPRINT_R    = 0.4   # radius around robot base = bad landing zone
ROBOT_FOOTPRINT_R    = 0.4   # radius around robot base = bad landing zone
MIN_FORWARD_DIST     = 0.3   # must land at least 0.3m in front (box starts at 0.5m)
SAVE_PATH      = "/home/guruubuntu/throw_data.npy"

INIT, APPROACH, DESCEND, CLOSE, LIFT, THROW, WAIT_LAND, WAIT_RESET = range(8)
STATE_NAMES = ["INIT","APPROACH","DESCEND","CLOSE","LIFT","THROW","WAIT_LAND","WAIT_RESET"]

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
    target_orientation = np.array([[1,0,0],[0,-1,0],[0,0,-1]])
    sol = chain.inverse_kinematics(
        target_position=target_local,
        target_orientation=target_orientation,
        initial_position=initial,
        max_iter=2000,
        orientation_mode="all",
    )
    fk = chain.forward_kinematics(sol)
    print(f"[IK] Target:{np.round(target_local,3)} FK:{np.round(fk[:3,3],3)} err:{np.linalg.norm(fk[:3,3]-target_local):.4f}m")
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

def switch_to_velocity_control(robot, device):
    ids = get_joint_ids(robot, ARM_JOINTS)
    s = robot.data.joint_stiffness[0].clone()
    d = robot.data.joint_damping[0].clone()
    for idx in ids:
        s[idx] = 0.0
        d[idx] = 5000.0
    robot.write_joint_stiffness_to_sim(s.unsqueeze(0))
    robot.write_joint_damping_to_sim(d.unsqueeze(0))

def switch_to_position_control(robot, device):
    ids = get_joint_ids(robot, ARM_JOINTS)
    s = robot.data.joint_stiffness[0].clone()
    d = robot.data.joint_damping[0].clone()
    for idx in ids:
        s[idx] = 50000.0
        d[idx] = 10000.0
    robot.write_joint_stiffness_to_sim(s.unsqueeze(0))
    robot.write_joint_damping_to_sim(d.unsqueeze(0))

def set_arm_velocity(robot, vel_j2, vel_j3, vel_j5, device):
    ids = get_joint_ids(robot, ARM_JOINTS)
    vt  = torch.zeros(robot.data.joint_vel_target[0].shape, device=device)
    vt[ids[1]] = float(vel_j2)
    vt[ids[2]] = float(vel_j3)
    vt[ids[4]] = float(vel_j5)
    robot.set_joint_velocity_target(vt.unsqueeze(0))
    robot.write_data_to_sim()

def get_joint_state(robot):
    ids = get_joint_ids(robot, ARM_JOINTS)
    pos = robot.data.joint_pos[0, ids].cpu().numpy()
    vel = robot.data.joint_vel[0, ids].cpu().numpy()
    return np.concatenate([pos[[1,2,4]], vel[[1,2,4]]])

def reset_box(box, device):
    """Teleport box back to start AND zero its velocity"""
    # Zero velocity
    vel = torch.zeros_like(box.data.root_vel_w)
    box.write_root_velocity_to_sim(vel)

    # Teleport position
    pos = torch.tensor([[BOX_POSITION[0],
                         BOX_POSITION[1],
                         BOX_POSITION[2]]], dtype=torch.float32, device=device)
    rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    box.write_root_pose_to_sim(
        torch.cat([pos, rot], dim=-1)
    )
    box.reset()
    print("[INFO] Box reset to start!")

def main():
    sim    = SimulationContext(SimulationCfg(dt=1/60))
    device = sim.device

    sim_utils.DomeLightCfg(intensity=3000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=3000.0))

    from pxr import UsdPhysics, UsdShade, Sdf, Gf
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    plane = stage.DefinePrim("/World/GroundPlane", "Plane")
    UsdPhysics.CollisionAPI.Apply(plane)

    # Ground plane physics material — no bounce!
    mat_path = "/World/GroundMaterial"
    mat      = UsdShade.Material.Define(stage, mat_path)
    pb_mat   = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pb_mat.CreateRestitutionAttr(0.0)          # no bounce
    pb_mat.CreateStaticFrictionAttr(1.0)
    pb_mat.CreateDynamicFrictionAttr(1.0)
    UsdShade.MaterialBindingAPI.Apply(
        stage.GetPrimAtPath("/World/GroundPlane")
    ).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=RX160_USD, activate_contact_sensors=False),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(ROBOT_POS), joint_pos={n: 0.0 for n in ARM_JOINTS}),
        actuators={
            "rx160_joint1": ImplicitActuatorCfg(joint_names_expr=["joint_1"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint2": ImplicitActuatorCfg(joint_names_expr=["joint_2"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint3": ImplicitActuatorCfg(joint_names_expr=["joint_3"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint4": ImplicitActuatorCfg(joint_names_expr=["joint_4"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint5": ImplicitActuatorCfg(joint_names_expr=["joint_5"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_joint6": ImplicitActuatorCfg(joint_names_expr=["joint_6"], effort_limit_sim=10000.0, stiffness=50000.0, damping=10000.0),
            "rx160_gripper": ImplicitActuatorCfg(
                joint_names_expr=["finger_joint","right_outer_knuckle_joint","left_inner_finger_joint","right_inner_finger_joint","left_inner_finger_knuckle_joint","right_inner_finger_knuckle_joint"],
                effort_limit_sim=20.0, stiffness=500.0, damping=50.0),
        },
    )
    robot = Articulation(robot_cfg)

    box_cfg = RigidObjectCfg(
        prim_path="/World/Box",
        spawn=sim_utils.CuboidCfg(
            size=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, enable_gyroscopic_forces=True,
                solver_position_iteration_count=8, solver_velocity_iteration_count=4,
                max_depenetration_velocity=1.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.005, rest_offset=0.001),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5, restitution=0.0),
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
    current_joints = robot.data.joint_pos[0, get_joint_ids(robot, ARM_JOINTS)].cpu().numpy()

    approach_pos = box_pos + np.array([0.0, 0.0, APPROACH_HEIGHT])
    descend_pos  = box_pos + np.array([0.0, 0.0, 0.15])
    lift_pos     = box_pos + np.array([0.0, 0.0, APPROACH_HEIGHT + 0.2])

    print(f"\n[IK] Solving APPROACH"); ik_approach = ik_solve(chain, approach_pos, ROBOT_POS, current_joints)
    print(f"\n[IK] Solving DESCEND");  ik_descend  = ik_solve(chain, descend_pos,  ROBOT_POS, ik_approach)
    print(f"\n[IK] Solving LIFT");     ik_lift     = ik_solve(chain, lift_pos,      ROBOT_POS, ik_descend)

    if os.path.exists(SAVE_PATH):
        data = list(np.load(SAVE_PATH, allow_pickle=True))
        print(f"\n[INFO] Loaded {len(data)} existing throws")
    else:
        data = []
        print(f"\n[INFO] Starting fresh")

    state              = INIT
    prev_state         = None
    hold_count         = 0
    step               = 0
    throw_count        = 0
    throw_step         = 0
    action             = None
    release_step       = None
    joint_state        = None
    released           = False
    land_count         = 0
    box_touched_ground = False

    print(f"\n{'='*50}")
    print(f"Collecting {N_THROWS} throws...")
    print(f"{'='*50}")
    print(f"[INFO] State: {STATE_NAMES[state]}")

    while throw_count < N_THROWS and app.is_running():

        # ── Control ───────────────────────────────────────
        if state != prev_state:
            if state == INIT:
                set_gripper(robot, open=True, device=device)
                print(f"[GRIPPER] OPEN")
            elif state == CLOSE:
                set_gripper(robot, open=False, device=device)
                print(f"[GRIPPER] CLOSE")
            prev_state = state

        if state == INIT:
            set_arm(robot, [0.0]*6, device)
        elif state == APPROACH:
            set_arm(robot, ik_approach, device)
        elif state == DESCEND:
            set_arm(robot, ik_descend, device)
        elif state == CLOSE:
            set_arm(robot, ik_descend, device)
        elif state == LIFT:
            set_arm(robot, ik_lift, device)
        elif state == THROW:
            set_arm_velocity(robot, action[0], action[1], action[2], device)
            if throw_step == release_step and not released:
                set_gripper(robot, open=True, device=device)
                print(f"[GRIPPER] OPEN (release at step {throw_step})")
                released = True
            # Detect if box dragged on floor before release
            if not released:
                bp = box.data.root_pos_w[0].cpu().numpy()
                if bp[2] < 0.04:
                    box_touched_ground = True
        elif state == WAIT_RESET and hold_count >= 60:   # 1 second pause
            state = APPROACH; hold_count = 0
            print(f"[INFO] → {STATE_NAMES[state]}")

        elif state == WAIT_LAND:
            pass
        elif state == WAIT_RESET:
            pass  # just wait so user can see landing spot

        # ── Step ──────────────────────────────────────────
        sim.step()
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())
        step       += 1
        hold_count += 1

        # ── Transitions ───────────────────────────────────
        if state == INIT and hold_count >= 30:
            state = APPROACH; hold_count = 0; print(f"[INFO] → {STATE_NAMES[state]}")

        elif state == APPROACH and hold_count >= 150:
            state = DESCEND; hold_count = 0; print(f"[INFO] → {STATE_NAMES[state]}")

        elif state == DESCEND and hold_count >= 150:
            state = CLOSE; hold_count = 0; print(f"[INFO] → {STATE_NAMES[state]}")

        elif state == CLOSE and hold_count >= 80:
            state = LIFT; hold_count = 0; print(f"[INFO] → {STATE_NAMES[state]}")

        elif state == LIFT and hold_count >= 150:
            action       = np.random.uniform(-VEL_LIMITS, VEL_LIMITS)
            release_step = np.random.randint(RELEASE_MIN, THROW_STEPS)  # always within throw window
            joint_state  = get_joint_state(robot)
            j1_angle_throw = robot.data.joint_pos[0, get_joint_ids(robot, ARM_JOINTS)[0]].cpu().item()
            released           = False
            throw_step         = 0
            box_touched_ground = False
            switch_to_velocity_control(robot, device)
            state = THROW; hold_count = 0
            print(f"[INFO] → {STATE_NAMES[state]} vel={np.round(action,2)} rel={release_step}")

        elif state == THROW:
            throw_step += 1
            if throw_step >= THROW_STEPS + FOLLOW_THROUGH:
                # Always release before stopping arm
                if not released:
                    set_gripper(robot, open=True, device=device)
                    print(f"[GRIPPER] OPEN (forced release at end of throw)")
                    released = True
                set_arm_velocity(robot, 0.0, 0.0, 0.0, device)
                switch_to_position_control(robot, device)
                land_count = 0
                state = WAIT_LAND; hold_count = 0
                print(f"[INFO] → {STATE_NAMES[state]}")

        elif state == WAIT_RESET and hold_count >= 60:   # 1 second pause
            state = APPROACH; hold_count = 0
            print(f"[INFO] → {STATE_NAMES[state]}")

        elif state == WAIT_LAND:
            land_count += 1
            box_pos = box.data.root_pos_w[0].cpu().numpy()
            box_vel = box.data.root_vel_w[0].cpu().numpy()
            landed  = (box_pos[2] < 0.05 and np.linalg.norm(box_vel[:3]) < 0.05)

            # Debug every 60 steps
            if land_count % 60 == 0:
                print(f"  [WAIT] step={land_count} z={box_pos[2]:.3f} vel={np.linalg.norm(box_vel[:3]):.3f} landed={landed}")

            if landed or land_count >= 600:

                # Skip if box dragged on floor before release
                if box_touched_ground:
                    print(f"[SKIP] Box dragged on floor — bad throw, skipping!")
                    reset_box(box, device)
                    set_arm(robot, ik_approach, device)
                    state = WAIT_RESET; hold_count = 0
                    continue

                # Skip if box never reached ground
                if box_pos[2] > 0.1:
                    print(f"[SKIP] Box never landed (z={box_pos[2]:.3f}) — skipping!")
                    reset_box(box, device)
                    set_arm(robot, ik_approach, device)
                    state = WAIT_RESET; hold_count = 0
                    continue

                # Compute forward/perp distances using j1 angle at throw start
                fwd_x = np.cos(j1_angle_throw)
                fwd_y = np.sin(j1_angle_throw)
                perp_x    = -fwd_y
                perp_y    =  fwd_x
                fwd_dist  = box_pos[0]*fwd_x  + box_pos[1]*fwd_y
                perp_dist = abs(box_pos[0]*perp_x + box_pos[1]*perp_y)
                dist_from_base = np.sqrt(box_pos[0]**2 + box_pos[1]**2)  # 2D only

                # Check: box landed on robot
                if dist_from_base < ROBOT_FOOTPRINT_R:
                    print(f"[SKIP] Box on robot dist={dist_from_base:.3f}m — reject!")
                    reset_box(box, device)
                    set_arm(robot, ik_approach, device)
                    state = WAIT_RESET; hold_count = 0
                    continue

                # Check: box landed behind robot
                if fwd_dist < MIN_FORWARD_DIST:
                    print(f"[SKIP] Box behind robot fwd={fwd_dist:.3f}m — reject!")
                    reset_box(box, device)
                    set_arm(robot, ik_approach, device)
                    state = WAIT_RESET; hold_count = 0
                    continue

                # Check: box outside corridor
                if perp_dist > CORRIDOR_HALF_WIDTH:
                    print(f"[SKIP] Box outside corridor perp={perp_dist:.3f}m — reject!")
                    reset_box(box, device)
                    set_arm(robot, ik_approach, device)
                    state = WAIT_RESET; hold_count = 0
                    continue

                # All checks passed!
                landing_dist = fwd_dist

                data.append({
                    'action':       action,
                    'release_step': release_step,
                    'joint_state':  joint_state,
                    'landing_dist': landing_dist,
                })
                throw_count += 1
                print(f"[{throw_count:4d}/{N_THROWS}] "
                      f"vel=[{action[0]:.2f},{action[1]:.2f},{action[2]:.2f}] "
                      f"rel={release_step:2d} landed={landing_dist:+.3f}m")

                if throw_count % 10 == 0:
                    np.save(SAVE_PATH, data)
                    print(f"  → Saved {len(data)} throws")

                if throw_count >= N_THROWS:
                    break

                # Reset box — position AND velocity
                reset_box(box, device)

                switch_to_position_control(robot, device)
                set_arm(robot, ik_approach, device)  # pre-position arm
                state = WAIT_RESET; hold_count = 0
                print(f"[INFO] → WAIT_RESET (pause before next episode)")

    np.save(SAVE_PATH, data)
    print(f"\nDone! {len(data)} throws saved to {SAVE_PATH}")
    app.close()

if __name__ == "__main__":
    main()