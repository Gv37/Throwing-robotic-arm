from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

import xml.etree.ElementTree as ET
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

JACO2_USD  = "/home/guruubuntu/kinova_usd/j2n7s300_instanceable.usd"
JACO2_URDF = "/home/guruubuntu/Downloads/j2n7s300_standalone(1).urdf"

def main():
    sim = SimulationContext(SimulationCfg(dt=1/60))

    sim_utils.DomeLightCfg(intensity=3000.0).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0)
    )

    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=JACO2_USD,
            activate_contact_sensors=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.1, -0.05, 0.0),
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
    sim.reset()

    # ── USD Side (Isaac Lab) ──────────────────────────────────────────────────
    print("\n=== USD JOINT NAMES (Isaac Lab) ===")
    for i, name in enumerate(robot.data.joint_names):
        print(f"  [{i}] {name}")

    print("\n=== USD BODY NAMES (Isaac Lab) ===")
    for i, name in enumerate(robot.body_names):
        print(f"  [{i}] {name}")

    print("\n=== BASE LINK POSITION (after reset) ===")
    print(f"  {robot.data.body_pos_w[0, 0]}")

    print("\n=== EE LINK POSITION (j2n7s300_link_7) ===")
    ee_idx = robot.body_names.index("j2n7s300_link_7")
    print(f"  index: {ee_idx}")
    print(f"  pos  : {robot.data.body_pos_w[0, ee_idx]}")

    print("\n=== JOINT LIMITS ===")
    limits = robot.data.soft_joint_pos_limits[0]
    for i, name in enumerate(robot.data.joint_names):
        print(f"  [{i}] {name}: [{limits[i,0]:.3f}, {limits[i,1]:.3f}]")

    # ── URDF Side (XML parser) ────────────────────────────────────────────────
    tree = ET.parse(JACO2_URDF)
    urdf_root = tree.getroot()

    urdf_links  = [l.attrib["name"] for l in urdf_root.findall("link")]
    urdf_joints = [(j.attrib["name"], j.attrib["type"]) for j in urdf_root.findall("joint")]

    print("\n=== URDF LINK NAMES ===")
    for i, name in enumerate(urdf_links):
        print(f"  [{i}] {name}")

    print("\n=== URDF JOINT NAMES + TYPES ===")
    for i, (name, jtype) in enumerate(urdf_joints):
        print(f"  [{i}] {name}  ({jtype})")

    # ── Mismatch Check ───────────────────────────────────────────────────────
    print("\n=== MISMATCH CHECK ===")
    urdf_active = [name for name, jtype in urdf_joints if jtype != "fixed"]
    usd_joints  = list(robot.data.joint_names)
    print(f"  URDF active joints : {len(urdf_active)}")
    print(f"  USD  joints        : {len(usd_joints)}")
    if len(urdf_active) == len(usd_joints):
        print("  Count matches ✓")
        for u, s in zip(urdf_active, usd_joints):
            match = "✓" if u == s else "✗ MISMATCH"
            print(f"    URDF: {u:40s}  USD: {s}  {match}")
    else:
        print("  Count MISMATCH — printing both lists for manual comparison")
        print("\n  URDF active joints:")
        for u in urdf_active:
            print(f"    {u}")
        print("\n  USD joints:")
        for s in usd_joints:
            print(f"    {s}")

    app.close()

if __name__ == "__main__":
    main()