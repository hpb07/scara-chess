import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ==============================================================================
# 1. CONFIGURATION 
# ==============================================================================
MODE = "capture"        # "move" (simple pick & place) or "capture" (target -> graveyard, then move)
MOVE_FROM = "e4"
MOVE_TO = "d5"

# Robot link dimensions (meters)
A1 = 0.22               # Link 1 length (shoulder to elbow)
A2 = 0.22               # Link 2 length (elbow to quill)
D1 = 0.16               # Base column height

# Link & payload masses for dynamic torque sizing (kg)
M_LINK1 = 0.25          # Mass of Link 1 arm structure
M_ELBOW_MOTOR = 0.28    # Lumped mass of Joint 2 actuator at elbow
M_LINK2 = 0.20          # Mass of Link 2 arm structure
M_QUILL = 0.25          # Mass of vertical Z-quill + gripper assembly
M_PIECE = 0.06          # Mass of heaviest weighted chess piece (~60 g King)
GRAVITY = 9.81          # m/s^2

# Chessboard & Graveyard geometry (meters)
SQUARE_SIZE = 0.035     # 35 mm squares -> 280 mm x 280 mm board
BOARD_ORIGIN = (0.10, -4 * SQUARE_SIZE)  # Bottom-left corner of 'a1' in Base {0}
GRAVEYARD_ORIGIN = (0.1, -1*(5 * SQUARE_SIZE + 0.035))
GRAVEYARD_SLOT = (0, 0)

# Heights & resting posture
Z_GRASP = 0.035         # Gripper height when grabbing/releasing a piece (m)
Z_SAFE = 0.110          # Safe clearance height above tall pieces (m)
HOME_XYZ = (0.12, -0.21, Z_SAFE)
ELBOW_UP = True        # False -> theta2 < 0 (keeps elbow swung away from graveyard)

# Joint CAD primitive dimensions (meters)
CYL_RADIUS = 0.014      # Radius of R1 and R2 revolute joint cylinders
CYL_HEIGHT = 0.032      # Height of R1 and R2 cylinders
BOX_WIDTH = 0.024       # Width/depth of P3 prismatic joint housing
BOX_HEIGHT = 0.034      # Height of P3 prismatic housing

# Trajectory & GIF export settings (zero extra installs required)
PTS_PER_SEGMENT = 30    # Physics steps per straight-line segment
SEGMENT_TIME_S = 0.45   # Seconds per segment
SAVE_GIF = True         # Saves .gif next to this script when True; opens live window when False
GIF_FILENAME = "rrp_chess_move.gif"
GIF_STRIDE = 2          # Render every Nth physics step for smaller file size & faster export
GIF_FPS = 12
GIF_DPI = 95
# ==============================================================================


def fda(dh):
    """Forward Displacement Analysis (Modified DH convention)."""
    B = np.eye(4)
    pts = [B[:3, 3].copy()]

    for i in range(1, len(dh)):
        alpha, a = dh[i - 1, 2], dh[i - 1, 3]
        theta, d = dh[i, 0], dh[i, 1]
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)

        B = B @ np.array([
            [ct,     -st,      0,  a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa,  ca,  d * ca],
            [0,       0,       0,  1],
        ])
        pts.append(B[:3, 3].copy())

    return B, np.array(pts)


def jacobian_v(q, a1, a2):
    """Top 3x3 linear velocity block of the RRP SCARA Jacobian."""
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    return np.array([
        [-a1 * s1 - a2 * s12, -a2 * s12, 0],
        [ a1 * c1 + a2 * c12,  a2 * c12, 0],
        [ 0,                   0,        1],
    ])


def analytical_ik(xyz, a1, a2, d1, elbow_up=False):
    """Closed-form analytical IK for RRP SCARA: returns [theta1, theta2, d3*]."""
    x, y, z = xyz
    r_sq = x**2 + y**2
    cos_t2 = (r_sq - a1**2 - a2**2) / (2 * a1 * a2)
    if abs(cos_t2) > 1.0:
        raise ValueError(f"Target {xyz} is outside reachable workspace (r={np.sqrt(r_sq):.3f} m)")
    sin_t2 = np.sqrt(1.0 - cos_t2**2) * (1.0 if elbow_up else -1.0)
    t2 = np.arctan2(sin_t2, cos_t2)
    t1 = np.arctan2(y, x) - np.arctan2(a2 * sin_t2, a1 + a2 * cos_t2)
    d3 = z - d1
    return np.array([t1, t2, d3])


def compute_dynamics(q, qd, qdd, carrying_piece=False):
    """Compute required joint torques [tau1, tau2] (N*m) and Z-force u3 (N)."""
    m_tip = M_QUILL + (M_PIECE if carrying_piece else 0.0)
    m1_eff = 0.5 * M_LINK1 + M_ELBOW_MOTOR + 0.5 * M_LINK2
    m2_eff = 0.5 * M_LINK2 + m_tip

    I1 = (1.0 / 12.0) * M_LINK1 * A1**2
    I2 = (1.0 / 12.0) * M_LINK2 * A2**2

    c2, s2 = np.cos(q[1]), np.sin(q[1])
    alpha = I1 + I2 + m1_eff * (0.5 * A1)**2 + m2_eff * (A1**2 + A2**2)
    beta = m2_eff * A1 * A2
    delta = I2 + m2_eff * A2**2

    N11 = alpha + 2.0 * beta * c2
    N12 = delta + beta * c2
    N22 = delta

    h = -beta * s2
    c1 = h * (2.0 * qd[0] * qd[1] + qd[1]**2)
    c2_term = -h * (qd[0]**2)

    tau1 = N11 * qdd[0] + N12 * qdd[1] + c1
    tau2 = N12 * qdd[0] + N22 * qdd[1] + c2_term
    u3 = m_tip * (GRAVITY + qdd[2])
    return np.array([tau1, tau2, u3])


def square_xy(sq_name):
    """Convert algebraic square name like 'e2' into [x, y] meters in Base {0}."""
    col = ord(sq_name[0].lower()) - ord("a")
    row = int(sq_name[1]) - 1
    return [
        BOARD_ORIGIN[0] + (col + 0.5) * SQUARE_SIZE,
        BOARD_ORIGIN[1] + (row + 0.5) * SQUARE_SIZE,
    ]


def graveyard_xy(slot):
    """Return [x, y] center of a graveyard slot (col 0..7, row 0..1)."""
    return [
        GRAVEYARD_ORIGIN[0] + (slot[0] + 0.5) * SQUARE_SIZE,
        GRAVEYARD_ORIGIN[1] + (slot[1] + 0.5) * SQUARE_SIZE,
    ]


def cylinder_faces(center, radius, height, n_sides=18):
    """Build 3D polygon faces (side quads + top/bottom caps) for a vertical cylinder."""
    cx, cy, cz = center
    z_bot, z_top = cz - height / 2.0, cz + height / 2.0
    angles = np.linspace(0, 2 * np.pi, n_sides + 1)
    xs = cx + radius * np.cos(angles)
    ys = cy + radius * np.sin(angles)

    faces = []
    for k in range(n_sides):
        faces.append([
            [xs[k], ys[k], z_bot],
            [xs[k + 1], ys[k + 1], z_bot],
            [xs[k + 1], ys[k + 1], z_top],
            [xs[k], ys[k], z_top],
        ])
    faces.append([[xs[k], ys[k], z_bot] for k in range(n_sides)])
    faces.append([[xs[k], ys[k], z_top] for k in range(n_sides)])
    return faces


def box_faces(center, width, height, yaw=0.0):
    """Build 6 rectangular faces for a vertical prismatic joint housing rotated by `yaw`."""
    cx, cy, cz = center
    hw, hh = width / 2.0, height / 2.0
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])

    local_corners = np.array([[-hw, -hw], [hw, -hw], [hw, hw], [-hw, hw]])
    world_xy = local_corners @ R.T + np.array([cx, cy])
    z_bot, z_top = cz - hh, cz + hh

    bot = [[p[0], p[1], z_bot] for p in world_xy]
    top = [[p[0], p[1], z_top] for p in world_xy]

    faces = [bot, top]
    for k in range(4):
        k_next = (k + 1) % 4
        faces.append([bot[k], bot[k_next], top[k_next], top[k]])
    return faces


# ==============================================================================
# 2. FULL BOARD + GRAVEYARD WORKSPACE & ACTUATOR RANGE CHECK
# ==============================================================================
all_targets = []
for r in range(1, 9):
    for f in "abcdefgh":
        all_targets.append(square_xy(f"{f}{r}") + [Z_GRASP])
for gr in range(2):
    for gc in range(8):
        all_targets.append(graveyard_xy((gc, gr)) + [Z_GRASP])
all_targets.append(list(HOME_XYZ))

q_sweep = np.array([analytical_ik(pt, A1, A2, D1, ELBOW_UP) for pt in all_targets])
r_sweep = np.linalg.norm(np.array(all_targets)[:, :2], axis=1)

print("=" * 64)
print("FULL WORKSPACE & ACTUATOR RANGE REPORT (All 64 Squares + Graveyard)")
print("=" * 64)
print(f"Reach radius range:   {r_sweep.min()*1000:.1f} mm  to  {r_sweep.max()*1000:.1f} mm  (Max limit: {(A1+A2)*1000:.1f} mm)")
print(f"Joint 1 (theta1):     {np.rad2deg(q_sweep[:,0].min()):6.1f} deg to {np.rad2deg(q_sweep[:,0].max()):6.1f} deg  (Span: {np.rad2deg(np.ptp(q_sweep[:,0])):.1f} deg)")
print(f"Joint 2 (theta2):     {np.rad2deg(q_sweep[:,1].min()):6.1f} deg to {np.rad2deg(q_sweep[:,1].max()):6.1f} deg  (Singularity at 0 deg)")
print(f"Joint 3 (d3* stroke): {abs(Z_SAFE - D1)*1000:6.1f} mm  to {abs(Z_GRASP - D1)*1000:6.1f} mm  (Travel: {(Z_SAFE-Z_GRASP)*1000:.1f} mm)")


# ==============================================================================
# 3. BUILD TRAJECTORY FOR SELECTED MODE ("move" vs. "capture")
# ==============================================================================
src = square_xy(MOVE_FROM)
dst = square_xy(MOVE_TO)
gy = graveyard_xy(GRAVEYARD_SLOT)

if MODE == "capture":
    waypoints = [
        list(HOME_XYZ),
        [dst[0], dst[1], Z_SAFE],
        [dst[0], dst[1], Z_GRASP],
        [dst[0], dst[1], Z_SAFE],
        [gy[0],  gy[1],  Z_SAFE],
        [gy[0],  gy[1],  Z_GRASP],
        [gy[0],  gy[1],  Z_SAFE],
        [src[0], src[1], Z_SAFE],
        [src[0], src[1], Z_GRASP],
        [src[0], src[1], Z_SAFE],
        [dst[0], dst[1], Z_SAFE],
        [dst[0], dst[1], Z_GRASP],
        [dst[0], dst[1], Z_SAFE],
        list(HOME_XYZ),
    ]
    carrying_segments = {2, 3, 4, 8, 9, 10}
else:
    waypoints = [
        list(HOME_XYZ),
        [src[0], src[1], Z_SAFE],
        [src[0], src[1], Z_GRASP],
        [src[0], src[1], Z_SAFE],
        [dst[0], dst[1], Z_SAFE],
        [dst[0], dst[1], Z_GRASP],
        [dst[0], dst[1], Z_SAFE],
        list(HOME_XYZ),
    ]
    carrying_segments = {2, 3, 4}

u = np.linspace(0, 1, PTS_PER_SEGMENT)
# s_curve = 0.5 * (1.0 - np.cos(np.pi * u)) # undersizes
s_curve = 10 * u**3 - 15 * u**4 + 6 * u**5 # more accurate for peak torque

path_list = []
carry_flags = []
for seg_idx in range(len(waypoints) - 1):
    w0 = np.array(waypoints[seg_idx])
    w1 = np.array(waypoints[seg_idx + 1])
    path_list.append(w0 + np.outer(s_curve, (w1 - w0)))
    carry_flags.extend([seg_idx in carrying_segments] * PTS_PER_SEGMENT)

path = np.vstack(path_list)
n_steps = len(path)
dt = SEGMENT_TIME_S / PTS_PER_SEGMENT
time_vec = np.arange(n_steps) * dt


# ==============================================================================
# 4. CLOSED-LOOP JACOBIAN SIMULATION + PIECE TRACKING + TORQUE SIZING
# ==============================================================================
q = analytical_ik(HOME_XYZ, A1, A2, D1, elbow_up=ELBOW_UP)
dh = np.array([[0, 0, 0, 0], [q[0], D1, 0, A1], [q[1], 0, 0, A2], [0, q[2], 0, 0]], dtype=float)
_, pts0 = fda(dh)
p_actual = pts0[3]

q_hist = np.zeros((n_steps, 3))
arm_history = []
attacker_pos_hist = np.zeros((n_steps, 3))
enemy_pos_hist = np.zeros((n_steps, 3))

attacker_pos = np.array([src[0], src[1], 0.015])
enemy_pos = np.array([dst[0], dst[1], 0.015])

for i, p_target in enumerate(path):
    q = q + np.linalg.solve(jacobian_v(q, A1, A2), p_target - p_actual)
    q_hist[i] = q

    dh[1, 0], dh[2, 0], dh[3, 1] = q
    _, pts = fda(dh)
    p_actual = pts[3]

    if MODE == "capture":
        if i in range(2 * PTS_PER_SEGMENT, 5 * PTS_PER_SEGMENT):
            enemy_pos = np.array([p_actual[0], p_actual[1], max(0.015, p_actual[2] - 0.02)])
        elif i >= 5 * PTS_PER_SEGMENT:
            enemy_pos = np.array([gy[0], gy[1], 0.015])

        if i in range(8 * PTS_PER_SEGMENT, 11 * PTS_PER_SEGMENT):
            attacker_pos = np.array([p_actual[0], p_actual[1], max(0.015, p_actual[2] - 0.02)])
        elif i >= 11 * PTS_PER_SEGMENT:
            attacker_pos = np.array([dst[0], dst[1], 0.015])
    else:
        if i in range(2 * PTS_PER_SEGMENT, 5 * PTS_PER_SEGMENT):
            attacker_pos = np.array([p_actual[0], p_actual[1], max(0.015, p_actual[2] - 0.02)])
        elif i >= 5 * PTS_PER_SEGMENT:
            attacker_pos = np.array([dst[0], dst[1], 0.015])

    attacker_pos_hist[i] = attacker_pos
    enemy_pos_hist[i] = enemy_pos

    quill_top = [pts[3, 0], pts[3, 1], D1]
    arm_history.append(np.vstack([pts[0], pts[1], pts[2], quill_top, pts[3]]))

qd_hist = np.gradient(q_hist, dt, axis=0)
qdd_hist = np.gradient(qd_hist, dt, axis=0)
tau_hist = np.array([
    compute_dynamics(q_hist[i], qd_hist[i], qdd_hist[i], carrying_piece=carry_flags[i])
    for i in range(n_steps)
])

print("\n" + "=" * 64)
print(f"DYNAMIC ACTUATOR SIZING REPORT (Mode: {MODE.upper()} | {MOVE_FROM} -> {MOVE_TO})")
print("=" * 64)
print(f"Joint 1 Peak Velocity: {np.rad2deg(np.abs(qd_hist[:,0]).max()):6.1f} deg/s | Peak Torque: {np.abs(tau_hist[:,0]).max():.4f} N*m")
print(f"Joint 2 Peak Velocity: {np.rad2deg(np.abs(qd_hist[:,1]).max()):6.1f} deg/s | Peak Torque: {np.abs(tau_hist[:,1]).max():.4f} N*m")
print(f"Joint 3 Peak Velocity: {np.abs(qd_hist[:,2]).max()*1000:6.1f} mm/s  | Peak Force:  {np.abs(tau_hist[:,2]).max():.2f} N")
print("=" * 64)


# ==============================================================================
# 5. MULTI-PANEL VISUALIZATION WITH 3D JOINT SOLIDS & ZERO-INSTALL GIF EXPORT
# ==============================================================================
fig = plt.figure(figsize=(14, 8))
gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1.0])

ax3d = fig.add_subplot(gs[:, 0], projection="3d")

# Draw 8x8 Chessboard
bx = BOARD_ORIGIN[0] + np.arange(9) * SQUARE_SIZE
by = BOARD_ORIGIN[1] + np.arange(9) * SQUARE_SIZE
for gx in bx:
    ax3d.plot([gx, gx], [by[0], by[-1]], [0, 0], color="gray", lw=0.6)
for gy_line in by:
    ax3d.plot([bx[0], bx[-1]], [gy_line, gy_line], [0, 0], color="gray", lw=0.6)

# Corner labels for 'a1' and 'h8'
a1_xy = square_xy("a1")
h8_xy = square_xy("h8")
ax3d.text(a1_xy[0] - 0.028, a1_xy[1] - 0.025, 0.002, "a1", color="black", fontweight="bold", fontsize=10)
ax3d.text(h8_xy[0] + 0.012, h8_xy[1] + 0.012, 0.002, "h8", color="black", fontweight="bold", fontsize=10)

# Draw 2x8 Graveyard Zone
gx_grid = GRAVEYARD_ORIGIN[0] + np.arange(9) * SQUARE_SIZE
gy_grid = GRAVEYARD_ORIGIN[1] + np.arange(3) * SQUARE_SIZE
for gx in gx_grid:
    ax3d.plot([gx, gx], [gy_grid[0], gy_grid[-1]], [0, 0], color="#b22222", lw=0.8, alpha=0.7)
for gy_line in gy_grid:
    ax3d.plot([gx_grid[0], gx_grid[-1]], [gy_line, gy_line], [0, 0], color="#b22222", lw=0.8, alpha=0.7)
ax3d.text(GRAVEYARD_ORIGIN[0], GRAVEYARD_ORIGIN[1] + 2.3 * SQUARE_SIZE, 0, "Graveyard (2x8)", color="#b22222", fontsize=9)

ax3d.plot(path[:, 0], path[:, 1], path[:, 2], "g--", lw=0.9, alpha=0.55, label="Trajectory")
ax3d.scatter(*HOME_XYZ, color="purple", s=35, label="Home")

# Links and chess piece artists
(arm_line,) = ax3d.plot([], [], [], "-", color="#1f77b4", lw=3.2, label="Links (a1, a2, quill)")
(attacker_dot,) = ax3d.plot([], [], [], "^", color="#111111", markersize=10, label=f"Piece ({MOVE_FROM})")
(enemy_dot,) = ax3d.plot([], [], [], "^", color="#d62728", markersize=10, label=f"Target ({MOVE_TO})" if MODE == "capture" else "")

# 3D Poly3DCollections for Revolute Cylinders (R1, R2) and Prismatic Housing (P3)
r1_poly = Poly3DCollection([], facecolors="#3b7ea1", edgecolors="#1c3f52", linewidths=0.4, alpha=0.9)
r2_poly = Poly3DCollection([], facecolors="#3b7ea1", edgecolors="#1c3f52", linewidths=0.4, alpha=0.9)
p3_poly = Poly3DCollection([], facecolors="#ff8c1a", edgecolors="#7a3e00", linewidths=0.5, alpha=0.9)
ax3d.add_collection3d(r1_poly)
ax3d.add_collection3d(r2_poly)
ax3d.add_collection3d(p3_poly)

xlim, ylim, zlim = (-0.05, 0.45), (-0.25, 0.35), (0.0, 0.22)
ax3d.set(xlim=xlim, ylim=ylim, zlim=zlim, xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
ax3d.set_box_aspect([xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]])
ax3d.view_init(elev=28, azim=-55)
ax3d.set_title(f"RRP SCARA Chess Robot — Mode: {MODE.upper()} ({MOVE_FROM} -> {MOVE_TO})")
ax3d.legend(loc="upper left", fontsize=8)

# Right subplots: Actuator Range, Velocity, and Dynamic Torque/Force
ax_q = fig.add_subplot(gs[0, 1])
ax_q.plot(time_vec, np.rad2deg(q_hist[:, 0]), label=r"$\theta_1$ (deg)")
ax_q.plot(time_vec, np.rad2deg(q_hist[:, 1]), label=r"$\theta_2$ (deg)")
ax_q.axhline(np.rad2deg(q_sweep[:, 0].min()), color="C0", ls=":", lw=0.9, label=r"Board $\theta_1$ bounds")
ax_q.axhline(np.rad2deg(q_sweep[:, 0].max()), color="C0", ls=":", lw=0.9)
ax_q.axhline(np.rad2deg(q_sweep[:, 1].min()), color="C1", ls="--", lw=0.9, label=r"Board $\theta_2$ bounds")
ax_q.axhline(np.rad2deg(q_sweep[:, 1].max()), color="C1", ls="--", lw=0.9)
ax_q.set_ylabel("Angle (deg)")
ax_q.set_title("Actuator Angular Range vs. Full-Board Limits")
ax_q.grid(True, alpha=0.3)
ax_q.legend(loc="upper right", fontsize=7, ncol=2)

ax_qd = fig.add_subplot(gs[1, 1])
ax_qd.plot(time_vec, np.rad2deg(qd_hist[:, 0]), label=r"$\dot{\theta}_1$ (deg/s)")
ax_qd.plot(time_vec, np.rad2deg(qd_hist[:, 1]), label=r"$\dot{\theta}_2$ (deg/s)")
ax_qd.plot(time_vec, qd_hist[:, 2] * 1000.0, label=r"$\dot{d}_3^*$ (mm/s)")
ax_qd.set_ylabel("Velocity")
ax_qd.set_title("Joint Velocities (S-Curve Trajectory)")
ax_qd.grid(True, alpha=0.3)
ax_qd.legend(loc="upper right", fontsize=8)

ax_tau = fig.add_subplot(gs[2, 1])
ax_tau.plot(time_vec, tau_hist[:, 0], label=r"$\tau_1$ Base (N$\cdot$m)")
ax_tau.plot(time_vec, tau_hist[:, 1], label=r"$\tau_2$ Elbow (N$\cdot$m)")
ax_tau_z = ax_tau.twinx()
ax_tau_z.plot(time_vec, tau_hist[:, 2], color="C2", ls="--", label=r"$u_3$ Z-Force (N)")
ax_tau.set_xlabel("Time (s)")
ax_tau.set_ylabel(r"Torque (N$\cdot$m)")
ax_tau_z.set_ylabel("Force (N)", color="C2")
ax_tau.set_title("Dynamic Torque & Z-Force Sizing")
ax_tau.grid(True, alpha=0.3)

lines1, labels1 = ax_tau.get_legend_handles_labels()
lines2, labels2 = ax_tau_z.get_legend_handles_labels()
ax_tau.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

cursor_q = ax_q.axvline(0, color="k", lw=1)
cursor_qd = ax_qd.axvline(0, color="k", lw=1)
cursor_tau = ax_tau.axvline(0, color="k", lw=1)


def update(frame):
    pts = arm_history[frame]
    arm_line.set_data(pts[:, 0], pts[:, 1])
    arm_line.set_3d_properties(pts[:, 2])

    # Update Revolute Cylinders (R1 at shoulder, R2 at elbow)
    r1_poly.set_verts(cylinder_faces(pts[1], CYL_RADIUS, CYL_HEIGHT))
    r2_poly.set_verts(cylinder_faces(pts[2], CYL_RADIUS, CYL_HEIGHT))

    # Update Prismatic Joint Housing (P3 at end of Link 2, aligned with Link 2 yaw)
    yaw_link2 = q_hist[frame, 0] + q_hist[frame, 1]
    p3_poly.set_verts(box_faces(pts[3], BOX_WIDTH, BOX_HEIGHT, yaw=yaw_link2))

    # Update chess pieces
    ap = attacker_pos_hist[frame]
    attacker_dot.set_data([ap[0]], [ap[1]])
    attacker_dot.set_3d_properties([ap[2]])

    if MODE == "capture":
        ep = enemy_pos_hist[frame]
        enemy_dot.set_data([ep[0]], [ep[1]])
        enemy_dot.set_3d_properties([ep[2]])

    # Update time cursors
    t_now = time_vec[frame]
    cursor_q.set_xdata([t_now, t_now])
    cursor_qd.set_xdata([t_now, t_now])
    cursor_tau.set_xdata([t_now, t_now])

    return arm_line, r1_poly, r2_poly, p3_poly, attacker_dot, enemy_dot, cursor_q, cursor_qd, cursor_tau


plt.tight_layout()
frame_indices = range(0, n_steps, GIF_STRIDE)
ani = FuncAnimation(fig, update, frames=frame_indices, interval=40, blit=False)

if SAVE_GIF:
    script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    out_path = os.path.join(script_dir, GIF_FILENAME)
    print(f"\nRendering {out_path} ({len(frame_indices)} frames @ {GIF_FPS} FPS)...")
    ani.save(out_path, writer="pillow", fps=GIF_FPS, dpi=GIF_DPI)
    print(f"Done! Saved to {out_path}")
else:
    plt.show()
