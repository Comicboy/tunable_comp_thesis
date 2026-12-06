"""How big are the cube and the hand in the simulation? Compared with the real models.

Question (2026-11-27): the real 40 mm cube looks small in the real Wuji hand, while the simulated cube looks
like a 50-60 mm cube next to the simulated hand. The Wuji models say the two hands are the same size
(wuji-description: Hand 1 `hand/body/urdf/right.urdf`, Hand 2 `hand2/.../right.urdf`; finger length from
the knuckle to the tip 105 / 106 mm, knuckle spread index-little 63 / 60 mm), and the cube's physics says
42 mm (it rests with its centre 21 mm above the table). What the sim could still get wrong is what it SHOWS:
the hand could be scaled, or the cube's visual mesh could be larger than its collision box. This script
measures all of it in the IL env (one env, nothing else changed):

  1. cube: centre height at rest on the table (= half the collision edge, if the table top is at z = 0),
     the table top from its USD bounds, and the size of every geometry prim of the cube (visual and
     collision separately) with the 0.8 spawn scale included;
  2. hand kinematics: with all hand joints at 0 (straight), the knuckle (link1) and tip link origins in the
     palm-link frame, from PhysX, against the Hand 1 URDF; one overall scale factor (least squares);
  3. hand meshes: size of the visual mesh of a few links in their own link frame, against the Hand 1 STL
     files (sorted extents, so the axis order does not matter), and the world scale of the robot, hand and
     cube prims;
  4. physics geometry by raycasts (added 2026-12-06): the first run showed a 48 mm visual cube and a table
     collision top at -3 mm in the USD bounds, i.e. a 48 mm cube resting 3 mm below the env origin instead of
     a 42 mm cube on z = 0. USD bounds of collision prims can mislead (the cube's collision Cube gave 2.9 mm),
     so the collision surfaces are measured where PhysX sees them: a ray down onto the table next to the
     cube, a ray down onto the cube's top, and rays from both sides along x and y onto the cube's faces at
     the height of its centre. Scene queries are switched on for this (off by default in Isaac Lab).

    python scripts/tools/check_sizes.py --headless

Expected if everything is at the real size: cube edge ~42 mm (visual = collision), scale factor 1.00,
link meshes within ~1 mm of the STL. Prints only; nothing is written. Physics on the CPU like the IL env.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--settle_s", type=float, default=1.0, help="hold the start pose this long before reading the cube")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
import carb  # noqa: E402
from omni.physx import get_physx_scene_query_interface  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import tunable_comp_thesis.tasks  # noqa: E402,F401  (registers the gym tasks)

TASK = "Isaac-Lift-Cube-UR5Wuji-IL-v0"
FINGERS = ["thumb", "index", "middle", "ring", "little"]

# Hand 1 URDF (wuji-technology/wuji-description, hand/body/urdf/right.urdf), all joints at 0,
# link frame origins in the right_palm_link frame [mm]
URDF_LINK1 = {1: (8.4, 20.6, 28.9), 2: (-5.9, 29.4, 91.9), 3: (-10.5, 7.5, 89.5), 4: (-7.7, -13.7, 84.4),
              5: (-2.3, -34.0, 74.3)}
URDF_TIP = {1: (10.6, 125.4, 65.9), 2: (-14.1, 43.0, 194.6), 3: (-23.1, 7.5, 192.7), 4: (-19.4, -23.7, 187.2),
            5: (-12.0, -55.6, 175.4)}
# visual mesh extents of single links in their own frame, sorted large -> small [mm] (Hand 1 STL files)
URDF_MESH = {"right_palm_link": (104.8, 81.1, 31.9), "right_finger3_link2": (54.1, 15.0, 15.0),
             "right_finger3_link3": (38.4, 15.0, 15.0), "right_finger3_tip_link": (18.3, 15.0, 15.0),
             "right_finger1_link3": (38.4, 15.0, 15.0)}

ALL_PURPOSES = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide]
VISUAL_PURPOSES = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]


def mm(v) -> str:
    return "(" + ", ".join(f"{1000 * x:6.1f}" for x in v) + ")"


def world_scale(prim) -> list[float]:
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return [m.GetRow3(i).GetLength() for i in range(3)]


def find_prim(root, name: str):
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if p.GetName() == name:
            return p
    return None


def has_collision(prim, stop) -> bool:
    """Collision API on the prim or on one of its ancestors below `stop`."""
    p = prim
    while p and p.IsValid() and p != stop:
        if p.HasAPI(UsdPhysics.CollisionAPI):
            return True
        p = p.GetParent()
    return False


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=1)
    env_cfg.sim.physx.enable_scene_query_support = True  # for the raycasts in section 4
    env = gym.make(TASK, cfg=env_cfg)
    env.reset()
    uw = env.unwrapped
    robot, cube, sim = uw.scene["robot"], uw.scene["object"], uw.sim
    origin = uw.scene.env_origins[0]

    # ------------------------------------------------------------------ 1. cube at rest (physics)
    # hold every joint where it is: each action term gets the current angles of its own joints
    hold = torch.cat([robot.data.joint_pos[:, uw.action_manager.get_term(t)._joint_ids]
                      for t in uw.action_manager.active_terms], dim=-1)
    for _ in range(int(round(args_cli.settle_s / uw.step_dt))):
        env.step(hold)
    z_cube = float(cube.data.root_pos_w[0, 2] - origin[2])
    z_base = float(robot.data.root_pos_w[0, 2] - origin[2])

    stage = omni.usd.get_context().get_stage()
    env_root = stage.GetPrimAtPath("/World/envs/env_0")
    all_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ALL_PURPOSES, useExtentsHint=False, ignoreVisibility=True)
    vis_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), VISUAL_PURPOSES, useExtentsHint=False)

    print("\n=== 1. cube and table")
    print(f"robot base height above the env origin: {1000 * z_base:.1f} mm")
    table = env_root.GetChild("Table")
    if table:
        top_all = all_cache.ComputeWorldBound(table).ComputeAlignedRange().GetMax()[2] - float(origin[2])
        print(f"table top (USD bounds, all geometry): {1000 * top_all:.1f} mm")
        for p in Usd.PrimRange(table, Usd.TraverseInstanceProxies()):
            if p.IsA(UsdGeom.Gprim) and has_collision(p, table):
                top = all_cache.ComputeWorldBound(p).ComputeAlignedRange().GetMax()[2] - float(origin[2])
                print(f"  table collision {p.GetPath()}: top {1000 * top:.1f} mm")
    print(f"cube centre at rest: {1000 * z_cube:.1f} mm above the env origin -> collision edge ~ "
          f"{2000 * z_cube:.1f} mm if the table top is at 0 (CUBE_HALF_SIZE in il_env_cfg.py: 21 mm)")
    obj = env_root.GetChild("Object")
    print(f"cube prim world scale: {np.round(world_scale(obj), 4).tolist()}")
    print(f"cube visual bounds (default + render purpose, whole prim): "
          f"{mm(vis_cache.ComputeWorldBound(obj).ComputeAlignedRange().GetSize())} mm")
    for p in Usd.PrimRange(obj, Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Gprim):
            size = all_cache.ComputeWorldBound(p).ComputeAlignedRange().GetSize()
            purpose = UsdGeom.Imageable(p).ComputePurpose()
            vis = UsdGeom.Imageable(p).ComputeVisibility()
            kind = "collision" if has_collision(p, obj) else "visual only"
            print(f"  {p.GetTypeName():8s} {kind:12s} purpose={purpose:8s} visibility={vis:10s} size {mm(size)} mm"
                  f"   {p.GetPath()}")

    # ------------------------------------------------------------------ 2. hand kinematics (PhysX)
    hand_ids = robot.find_joints("right_finger.*")[0]
    q = robot.data.joint_pos.clone()
    q[:, hand_ids] = 0.0
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    sim.forward()  # link poses from the joint angles, no physics step
    view = robot.root_physx_view
    q_read = view.get_dof_positions()[0]
    off = {robot.joint_names[i]: float(q_read[i]) for i in hand_ids if abs(float(q_read[i])) > 1e-4}
    lt = view.get_link_transforms()[0]  # (links, 7): position, quaternion x, y, z, w
    palm = robot.find_bodies("right_palm_link")[0][0]
    p_palm, q_palm = lt[palm, :3], torch.cat([lt[palm, 6:7], lt[palm, 3:6]])  # -> w, x, y, z

    def in_palm(name: str) -> np.ndarray:
        i = robot.find_bodies(name)[0][0]
        return quat_apply_inverse(q_palm[None], (lt[i, :3] - p_palm)[None])[0].cpu().numpy()

    print("\n=== 2. hand kinematics, all hand joints at 0, link origins in the palm-link frame [mm]")
    if off:
        print("joints PhysX did not put at 0 (limits): " + ", ".join(f"{k} {v:+.3f}" for k, v in off.items()))
    print(f"{'link':26s}{'sim':>26s}{'Hand 1 URDF':>26s}{'|sim|/|URDF|':>14s}")
    sims, refs = [], []
    for f in range(1, 6):
        for name, ref in ((f"right_finger{f}_link1", URDF_LINK1[f]), (f"right_finger{f}_tip_link", URDF_TIP[f])):
            s, r = in_palm(name), np.array(ref) / 1000
            print(f"{name:26s}{mm(s):>26s}{mm(r):>26s}{np.linalg.norm(s) / np.linalg.norm(r):14.3f}")
            if not (f == 1 and "tip" in name):  # the thumb tip depends on joint1, which cannot reach 0
                sims.append(s)
                refs.append(r)
    sims, refs = np.concatenate(sims), np.concatenate(refs)
    scale = float(sims @ refs / (refs @ refs))
    print(f"overall scale sim / URDF (least squares over the points above, thumb tip left out): {scale:.3f}; "
          f"largest point mismatch {1000 * np.abs(sims - scale * refs).max():.1f} mm")
    s2, s5 = in_palm("right_finger2_link1"), in_palm("right_finger5_link1")
    m3, t3 = in_palm("right_finger3_link1"), in_palm("right_finger3_tip_link")
    print(f"knuckle spread index-little {1000 * np.linalg.norm(s2 - s5):.1f} mm (URDF 65.9), "
          f"middle finger knuckle -> tip link {1000 * np.linalg.norm(t3 - m3):.1f} mm (URDF 104.0)")

    # ------------------------------------------------------------------ 3. hand meshes and prim scales (USD)
    robot_prim = env_root.GetChild("Robot")
    print("\n=== 3. hand meshes (visual, own link frame, sorted extents) and prim scales")
    print(f"robot prim world scale: {np.round(world_scale(robot_prim), 4).tolist()}")
    for name, ref in URDF_MESH.items():
        link = find_prim(robot_prim, name)
        if link is None:
            print(f"  {name}: prim not found")
            continue
        size = np.array(vis_cache.ComputeUntransformedBound(link).ComputeAlignedRange().GetSize())
        size = np.sort(size * np.array(world_scale(link)))[::-1]
        print(f"  {name:24s} sim {mm(size)}   Hand 1 STL {mm(np.array(ref) / 1000)} mm   "
              f"ratio {size[0] / (ref[0] / 1000):.3f}   link world scale {np.round(world_scale(link), 4).tolist()}"
              f"   ({link.GetPath()})")
    print("  (a link whose bounds include its child links would show larger numbers: then compare only the ratio's"
          " order of magnitude)")

    # ------------------------------------------------------------------ 4. physics geometry by raycasts
    sq = get_physx_scene_query_interface()

    def ray(start, direction, dist=0.5):
        h = sq.raycast_closest(carb.Float3(*[float(v) for v in start]), carb.Float3(*[float(v) for v in direction]),
                               float(dist))
        if not h["hit"]:
            return None, "no hit"
        return np.array([h["position"][0], h["position"][1], h["position"][2]], dtype=float), h["collision"]

    c = cube.data.root_pos_w[0].cpu().numpy().astype(float)
    o = origin.cpu().numpy().astype(float)
    print("\n=== 4. physics geometry by raycasts (collision surfaces as PhysX sees them) [mm, above the env origin]")
    p_table, who_t = ray(c + [0.0, -0.10, 0.10 - c[2]], (0, 0, -1))  # 10 cm beside the cube, from 10 cm high
    p_top, who_c = ray(c + [0.0, 0.0, 0.10 - c[2]], (0, 0, -1))      # straight down onto the cube (below the hand)
    if p_table is None or p_top is None:
        print(f"  ray down missed: table {who_t}, cube {who_c}")
    else:
        print(f"  table top {1000 * (p_table[2] - o[2]):6.1f}   ({who_t})")
        print(f"  cube top  {1000 * (p_top[2] - o[2]):6.1f}   ({who_c})")
        print(f"  cube centre {1000 * (c[2] - o[2]):6.1f}  ->  edge from top - table: {1000 * (p_top[2] - p_table[2]):.1f} mm")
    for axis, name in ((0, "x"), (1, "y")):
        d = np.zeros(3)
        d[axis] = 1.0
        p_lo, who_lo = ray(c - 0.15 * d, d)   # from the -side toward the centre
        p_hi, who_hi = ray(c + 0.15 * d, -d)  # from the +side toward the centre
        if p_lo is None or p_hi is None:
            print(f"  edge along {name}: ray missed ({who_lo}, {who_hi})")
        else:
            print(f"  edge along {name}: {1000 * (p_hi[axis] - p_lo[axis]):.1f} mm   ({who_lo}; {who_hi})")
    print("  (the hits must name the Object's collision prim; a hit on the robot or the table means the ray was blocked)")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()