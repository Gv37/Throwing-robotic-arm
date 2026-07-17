import math
import numpy as np

G = 9.81

def compute_ballistic(release_pos, target_pos, theta_deg=45.0):
    """
    Compute release velocity and flight time for ballistic throw.
    
    Args:
        release_pos: [x, y, z] where ball is released
        target_pos:  [x, y, z] where ball should land
        theta_deg:   launch elevation angle in degrees (fixed)
    
    Returns:
        v0:        release speed (m/s)
        t:         flight time (s)
        vx, vy, vz: release velocity components in world frame
        d:         horizontal distance (m)
        dz:        height difference (m)
        direction: XY direction angle (radians)
    """
    release_pos = np.array(release_pos, dtype=float)
    target_pos  = np.array(target_pos, dtype=float)

    # Horizontal distance
    dx = target_pos[0] - release_pos[0]
    dy = target_pos[1] - release_pos[1]
    d  = math.sqrt(dx**2 + dy**2)

    # Height difference (target - release)
    dz = target_pos[2] - release_pos[2]

    # XY direction
    direction = math.atan2(dy, dx)

    # Launch angle
    theta = math.radians(theta_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    # v0^2 = (g * d^2) / (2 * cos^2(theta) * (d * tan(theta) - dz))
    denominator = d * math.tan(theta) - dz
    if denominator <= 0:
        print(f"[WARN] Target unreachable at {theta_deg}° — denominator={denominator:.3f}")
        return None

    v0_sq = (G * d**2) / (2 * cos_t**2 * denominator)
    v0 = math.sqrt(v0_sq)

    # Flight time: t = d / (v0 * cos(theta))
    t = d / (v0 * cos_t)

    # Velocity components in world frame
    vx = v0 * cos_t * math.cos(direction)
    vy = v0 * cos_t * math.sin(direction)
    vz = v0 * sin_t

    return {
        "v0": v0,
        "t": t,
        "vx": vx,
        "vy": vy,
        "vz": vz,
        "d": d,
        "dz": dz,
        "theta_deg": theta_deg,
        "direction_deg": math.degrees(direction),
    }


# ============================================================
# TEST
# ============================================================
if __name__ == "__main__":
    # All targets straight ahead in X from release point (same Y)
    release = [0.3, 0.3, 0.4]
    tests = [
        {"release": release, "target": [0.5, 0.3, 0.0]},   # 0.2m ahead
        {"release": release, "target": [0.7, 0.3, 0.0]},   # 0.4m ahead
        {"release": release, "target": [1.0, 0.3, 0.0]},   # 0.7m ahead
        {"release": release, "target": [1.5, 0.3, 0.0]},   # 1.2m ahead
        {"release": release, "target": [2.0, 0.3, 0.0]},   # 1.7m ahead
    ]

    print(f"{'#':>3}  {'Release':^24}  {'Target':^24}  {'d':>6}  {'dz':>6}  {'v0':>6}  {'t':>6}  {'vx':>6}  {'vy':>6}  {'vz':>6}")
    print("=" * 120)

    for i, test in enumerate(tests):
        r = compute_ballistic(test["release"], test["target"])
        if r:
            print(f"{i+1:>3}  {str(test['release']):^24}  {str(test['target']):^24}"
                  f"  {r['d']:6.3f}  {r['dz']:6.3f}  {r['v0']:6.3f}  {r['t']:6.3f}"
                  f"  {r['vx']:6.3f}  {r['vy']:6.3f}  {r['vz']:6.3f}")