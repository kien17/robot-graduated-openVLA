"""eval_gait_sim.py - Danh gia dang di ban tinh cua RX238 tren MuJoCo.

Chay 10 giay (500 buoc @ 50 Hz) voi ``Rx238GaitGenerator`` dieu khien
``Rx238Sim``, do va in cac chi so:

    - quang duong X (m), do lech Y (m)
    - goc nghieng max |roll| / |pitch| (deg)
    - so buoc nhac chan that (sole_left/sole_right roi khoi floor roi ha xuong)
    - ti le truot chan
    - co bi nga hay khong

Cach chay:
    python features/simulation/eval_gait_sim.py
    python features/simulation/eval_gait_sim.py --steps 500 --vx 0.10
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

_SIM_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SIM_DIR.parents[1]
for _p in (str(REPO_ROOT), str(_SIM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from features.simulation.gait_generator import Rx238GaitGenerator  # noqa: E402
from features.simulation.rx238_sim import (  # noqa: E402
    Rx238Sim,
    quat_multiply,
    quat_normalize,
    quat_to_euler,
)

try:
    import mujoco  # noqa: E402
except ImportError:  # pragma: no cover
    mujoco = None

# Ban kinh/thong so hinh hoc cua ban chan (models/rx238_geometry.json)
_FOOT_HALF_HEIGHT = 0.0075
_SOLE_BOTTOM_OFFSET = _FOOT_HALF_HEIGHT  # geom center -> mat duoi


def _quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _geom_id(sim: Rx238Sim, name: str) -> int:
    """Lay id geom theo ten, tuong thich nhieu ban MuJoCo."""
    if mujoco is not None:
        gid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0:
            return int(gid)
    # du phong: mjModel.geom(name) tra ve id hoac object co .id
    g = sim.model.geom(name)
    return int(getattr(g, "id", g))


def _imu_body(sim: Rx238Sim, imu):
    """Chuyen IMU (site) ve he than (torso): euler roi/pitch/yaw + gyro.

    MJCF dat ``imu_site`` quat="0 1 0 0" (lat 180 do quanh X) nen euler/gyro
    tho bi lech truc. Ham nay bu mount offset de generator nhan duoc goc
    nghieng that cua than (0 = dung thang).
    """
    if not imu:
        return np.zeros(3), np.zeros(3)

    site_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, "imu_site")
    if site_id < 0:  # pragma: no cover
        return np.asarray(imu.get("euler", np.zeros(3))), np.asarray(imu["gyro"])
    q_mount = np.asarray(sim.model.site_quat[site_id], dtype=np.float64)
    # q_world_torso = q_world_site * conj(q_mount)
    q_torso = quat_normalize(quat_multiply(np.asarray(imu["quat"], dtype=np.float64),
                                           _quat_conj(q_mount)))
    euler = quat_to_euler(q_torso)

    # gyro: he site -> he torso = R_mount @ gyro_site
    if mujoco is not None:
        rot = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, q_mount)
        gyro = rot.reshape(3, 3) @ np.asarray(imu["gyro"], dtype=np.float64)
    else:  # pragma: no cover
        gyro = np.asarray(imu["gyro"], dtype=np.float64)
    return euler, gyro


def _sole_contact(sim: Rx238Sim, sole_geom_id: int, floor_geom_id: int) -> bool:
    """True neu geom ban chan dang tiep xuc voi san."""
    data = sim.data
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 == sole_geom_id and g2 == floor_geom_id) or (
            g2 == sole_geom_id and g1 == floor_geom_id
        ):
            return True
    return False


def _foot_bottom_z(sim: Rx238Sim, sole_geom_id: int) -> float:
    return float(sim.data.geom_xpos[sole_geom_id][2] - _SOLE_BOTTOM_OFFSET)


def evaluate(
    steps: int = 500,
    vx: float = 0.10,
    vy: float = 0.0,
    wz: float = 0.0,
    imu_mode: str = "realistic",
    params_path=None,
    param_overrides=None,
    settle_steps: int = 120,
    min_clearance_m: float = 0.008,
    slip_speed_mps: float = 0.03,
    seed: int = 0,
):
    """Chay 1 episode va tra ve dict chi so.

    ``param_overrides`` (dict) duoc ghi de len tham so doc tu JSON, tien cho
    viec tinh chinh nhanh ma khong sua file.
    """
    sim = Rx238Sim(imu_mode=imu_mode, seed=seed)
    gen = Rx238GaitGenerator(params_path=params_path)
    if param_overrides:
        for k, v in param_overrides.items():
            gen.params[k] = float(v)
    dt = sim.control_dt

    floor_id = _geom_id(sim, "floor")
    sole_l = _geom_id(sim, "sole_left_geom")
    sole_r = _geom_id(sim, "sole_right_geom")

    try:
        sim.reset()
        # Dat than o do cao danh nghia (chan duoi cham san) roi moi on dinh.
        sim.data.qpos[0:3] = [0.0, 0.0, 0.227]
        sim.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        sim.data.qvel[:] = 0.0
        if mujoco is not None:
            mujoco.mj_forward(sim.model, sim.data)
        sim.go_home(settle_steps=settle_steps)
        gen.reset()

        start = sim.data.qpos[:3].copy()
        start_yaw = float(quat_to_euler(sim.data.qpos[3:7])[2])

        # --- trinh theo doi tung chan
        feet = {
            "left": {
                "id": sole_l,
                "prev_contact": _sole_contact(sim, sole_l, floor_id),
                "air_started": False,
                "air_frames": 0,
                "air_max_h": 0.0,
                "steps": 0,
                "contact_frames": 0,
                "slip_frames": 0,
                "prev_xy": sim.data.geom_xpos[sole_l][:2].copy(),
                "max_h": 0.0,
            },
            "right": {
                "id": sole_r,
                "prev_contact": _sole_contact(sim, sole_r, floor_id),
                "air_started": False,
                "air_frames": 0,
                "air_max_h": 0.0,
                "steps": 0,
                "contact_frames": 0,
                "slip_frames": 0,
                "prev_xy": sim.data.geom_xpos[sole_r][:2].copy(),
                "max_h": 0.0,
            },
        }

        max_roll = max_pitch = 0.0
        max_roll_ss = max_pitch_ss = 0.0
        min_z = float(sim.data.qpos[2])
        max_abs_y = 0.0
        # bo qua 0.5 s dau (ramp-in) khi bao cao goc nghieng "on dinh"
        ss_from = int(round(0.5 / dt))

        for k in range(steps):
            imu = sim.get_imu()
            euler, gyro = _imu_body(sim, imu)

            target = gen.step(dt, vx=vx, vy=vy, wz=wz,
                              imu_euler=euler, imu_gyro=gyro)
            sim.set_target(target, radians=True)
            state = sim.step()

            e = quat_to_euler(state["root_quat"])
            roll_d = abs(math.degrees(float(e[0])))
            pitch_d = abs(math.degrees(float(e[1])))
            max_roll = max(max_roll, roll_d)
            max_pitch = max(max_pitch, pitch_d)
            if k >= ss_from:
                max_roll_ss = max(max_roll_ss, roll_d)
                max_pitch_ss = max(max_pitch_ss, pitch_d)

            root = state["root_pos"]
            min_z = min(min_z, float(root[2]))
            max_abs_y = max(max_abs_y, abs(float(root[1] - start[1])))

            # ---- contact / lift / slip cho tung chan
            for foot in feet.values():
                gid = foot["id"]
                contact = _sole_contact(sim, gid, floor_id)
                xy = sim.data.geom_xpos[gid][:2].copy()
                h = _foot_bottom_z(sim, gid)
                foot["max_h"] = max(foot["max_h"], h)

                # truot: dang tiep xuc va di chuyen ngang qua threshold
                if contact:
                    foot["contact_frames"] += 1
                    dxy = float(np.linalg.norm(xy - foot["prev_xy"]))
                    if dxy / max(dt, 1e-6) > slip_speed_mps:
                        foot["slip_frames"] += 1

                # nhac chan: contact True -> False
                if foot["prev_contact"] and not contact:
                    foot["air_started"] = True
                    foot["air_frames"] = 0
                    foot["air_max_h"] = h
                elif foot["air_started"] and not contact:
                    foot["air_frames"] += 1
                    foot["air_max_h"] = max(foot["air_max_h"], h)
                elif foot["air_started"] and contact:
                    # vua ha xuong: chi dem neu that su nhac cao
                    if foot["air_max_h"] >= min_clearance_m and foot["air_frames"] >= 2:
                        foot["steps"] += 1
                    foot["air_started"] = False
                    foot["air_frames"] = 0
                    foot["air_max_h"] = 0.0

                foot["prev_contact"] = contact
                foot["prev_xy"] = xy

        # ---- tong hop
        end = sim.data.qpos[:3].copy()
        end_yaw = float(quat_to_euler(sim.data.qpos[3:7])[2])

        n_contact = sum(f["contact_frames"] for f in feet.values())
        n_slip = sum(f["slip_frames"] for f in feet.values())

        fell = bool(
            min_z < 0.11
            or max_roll > 55.0
            or max_pitch > 55.0
            or not np.isfinite(sim.data.qpos).all()
        )

        result = {
            "steps": steps,
            "duration_s": steps * dt,
            "control_hz": sim.control_hz,
            "dx_m": float(end[0] - start[0]),
            "dy_m": float(end[1] - start[1]),
            "max_abs_dy_m": float(max_abs_y),
            "yaw_drift_deg": float(math.degrees(end_yaw - start_yaw)),
            "max_roll_deg": float(max_roll),
            "max_pitch_deg": float(max_pitch),
            "max_roll_steady_deg": float(max_roll_ss),
            "max_pitch_steady_deg": float(max_pitch_ss),
            "min_root_z_m": float(min_z),
            "steps_left": int(feet["left"]["steps"]),
            "steps_right": int(feet["right"]["steps"]),
            "steps_total": int(feet["left"]["steps"] + feet["right"]["steps"]),
            "max_clearance_left_m": float(feet["left"]["max_h"]),
            "max_clearance_right_m": float(feet["right"]["max_h"]),
            "contact_frames": int(n_contact),
            "slip_frames": int(n_slip),
            "slip_ratio": float(n_slip / n_contact) if n_contact else 0.0,
            "fell": fell,
            "period_s": float(gen.period),
            "avg_speed_mps": float((end[0] - start[0]) / (steps * dt)),
        }
    finally:
        sim.close()

    return result


def _print_report(r):
    print()
    print("=" * 66)
    print("  RX238 - DANH GIA DANG DI BAN TINH (QUASI-STATIC) TREN MUJOCO")
    print("=" * 66)
    rows = [
        ("Thoi gian chay", f"{r['duration_s']:.2f} s ({r['steps']} buoc @ {r['control_hz']:.0f} Hz)"),
        ("Quang duong X", f"{r['dx_m']:+.3f} m"),
        ("Do lech Y cuoi", f"{r['dy_m']:+.3f} m"),
        ("Do lech Y max", f"{r['max_abs_dy_m']:.3f} m"),
        ("Toc do trung binh", f"{r['avg_speed_mps']:+.3f} m/s"),
        ("Xoay yaw drift", f"{r['yaw_drift_deg']:+.1f} deg"),
        ("Max |roll|", f"{r['max_roll_deg']:.1f} deg"),
        ("Max |pitch|", f"{r['max_pitch_deg']:.1f} deg"),
        ("Max |roll| (sau ramp)", f"{r['max_roll_steady_deg']:.1f} deg"),
        ("Max |pitch| (sau ramp)", f"{r['max_pitch_steady_deg']:.1f} deg"),
        ("Root Z thap nhat", f"{r['min_root_z_m']:.3f} m"),
        ("So buoc nhac chan trai", f"{r['steps_left']}"),
        ("So buoc nhac chan phai", f"{r['steps_right']}"),
        ("Tong so buoc that", f"{r['steps_total']}"),
        ("Nhac chan max (L/R)", f"{r['max_clearance_left_m']*1000:.1f} / {r['max_clearance_right_m']*1000:.1f} mm"),
        ("Ti le truot chan", f"{r['slip_ratio']*100:.2f} %  ({r['slip_frames']}/{r['contact_frames']} mau)"),
        ("Bi nga?", "CO" if r["fell"] else "KHONG"),
    ]
    width = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"  {k:<{width}} : {v}")

    print("-" * 66)
    checks = [
        ("Di tien > 0.5 m", r["dx_m"] > 0.5),
        ("Khong nga", not r["fell"]),
        ("Nhua chan that (trai+phai >= 4)", r["steps_total"] >= 4),
        ("|roll| < 20 deg", r["max_roll_deg"] < 20.0),
        ("|pitch| < 18 deg", r["max_pitch_deg"] < 18.0),
    ]
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print("=" * 66)
    return all(ok for _, ok in checks)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Danh gia dang di RX238 tren MuJoCo")
    ap.add_argument("--steps", type=int, default=500, help="so buoc dieu khien (500 = 10s @50Hz)")
    ap.add_argument("--vx", type=float, default=0.10, help="toc do tien lenh (m/s)")
    ap.add_argument("--vy", type=float, default=0.0, help="toc do ngang lenh (m/s)")
    ap.add_argument("--wz", type=float, default=0.0, help="toc do xoay yaw lenh (rad/s)")
    ap.add_argument("--imu-mode", default="realistic", choices=["perfect", "realistic", "firmware"])
    ap.add_argument("--params", default=None, help="duong dan gait_params.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    r = evaluate(
        steps=args.steps,
        vx=args.vx,
        vy=args.vy,
        wz=args.wz,
        imu_mode=args.imu_mode,
        params_path=args.params,
        seed=args.seed,
    )
    ok = _print_report(r)
    return 0 if ok else 1


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    raise SystemExit(main())
