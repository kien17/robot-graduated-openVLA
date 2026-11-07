"""
rx238_view.py — cua so 3D + dieu khien tay cho RX238 17 DOF.

Dung tuong tac:
    python features/simulation/rx238_view.py

Xuat offline (KHONG mo cua so):
    python features/simulation/rx238_view.py --png out/head.png
    python features/simulation/rx238_view.py --mp4 out/run.mp4 --frames 250

Phim (cua so MuJoCo):
    <- / ->      chon khop truoc / sau
    Up / Down    +-0.015 rad (nhanh gap 3 lan)
    PageUp/Dn    +-0.150 rad
    H            ve tu the home
    R            reset
    Space        dung / chay
    [ / ]        giam / tang toc do mo phong
    F            bat / tat hien thi muc tieu
    Tab          in trang thai
    ESC          thoat

Tuy chon:
    --xml PATH       MJCF khac (mac dinh models/rx238_humanoid.xml)
    --geometry PATH  geometry.json khac
    --calib PATH     calib_17dof.json khac
    --imu MODE       perfect | realistic | firmware
    --png PATH       xuat anh camera dau roi thoat (offline)
    --mp4 PATH       ghi video camera dau roi thoat (offline)
    --frames N       so frame cho --mp4 (mac dinh 250)
    --speed F        nhan F voi thoi gian mo phong (1.0 = that)
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import mujoco
import mujoco.viewer  # bat buoc: `import mujoco` khong nap san viewer
import glfw

_SIM_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SIM_DIR.parents[1]
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))

from rx238_sim import Rx238Sim  # noqa: E402

STEP_SMALL = 0.015   # moi lan bam target += 0.015 rad (nhanh gap 3 lan)
STEP_LARGE = 0.150
SPEED_MIN = 0.05
SPEED_MAX = 4.0
RANGE_SCALE = 0.08   # do dai duong muc tieu (m) khi het goc


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Xem va dieu khien RX238 17 DOF trong MuJoCo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--xml", default=None, help="duong dan MJCF")
    p.add_argument("--geometry", default=None, help="duong dan geometry.json")
    p.add_argument("--calib", default=None, help="duong dan calib_17dof.json")
    p.add_argument("--imu", choices=("perfect", "realistic", "firmware"), default=None)
    p.add_argument("--png", default=None, help="xuat anh camera dau roi thoat")
    p.add_argument("--mp4", default=None, help="ghi video camera dau roi thoat")
    p.add_argument("--frames", type=int, default=250, help="so frame cho --mp4")
    p.add_argument("--speed", type=float, default=1.0, help="nhan toc do mo phong")
    return p.parse_args(argv)


# ------------------------------------------------------------------ offline
def render_offline(sim, png=None, mp4=None, frames=250):
    """Xuat anh/video tu camera dau, khong mo cua so. Dung kiem chung CI."""
    writer = None
    if mp4:
        try:
            import cv2
        except ImportError:
            print("[Loi] --mp4 can opencv-python: pip install opencv-python")
            return 1
        cam = sim.geometry["camera"]
        h, w = int(cam["height"]), int(cam["width"])
        Path(mp4).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), sim.control_hz, (w, h)
        )
        if not writer.isOpened():
            print(f"[Loi] khong mo duoc VideoWriter cho {mp4}")
            return 1
        print(f"[mp4] {w}x{h} @ {sim.control_hz:.0f} fps, {frames} frame -> {mp4}")

    t0 = time.perf_counter()
    for n in range(max(1, frames)):
        sim.step()
        if writer is not None:
            writer.write(sim.get_image()[:, :, ::-1])
    if writer is not None:
        writer.release()
        print(f"[mp4] xong trong {time.perf_counter() - t0:.1f}s")

    if png:
        import cv2
        Path(png).parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", sim.get_image()[:, :, ::-1])
        if not ok:
            print("[png] that bai")
            return 1
        Path(png).write_bytes(buf.tobytes())
        print(f"[png] da luu {png}  shape={sim.get_image().shape}")
    return 0


# ------------------------------------------------------------------ viewer
class Viewer:
    def __init__(self, sim, speed=1.0):
        self.sim = sim
        self.speed = float(np.clip(speed, SPEED_MIN, SPEED_MAX))
        self.paused = False
        self.selected = 0
        self.show_target = True
        self.running = True
        self._pending = None

        self.viewer = mujoco.viewer.launch_passive(
            sim.model,
            sim.data,
            key_callback=self._on_key,
            show_left_ui=False,
            show_right_ui=False,
        )
        # Dat camera mac dinh MOT LAN roi de nguoi dung tu dieu khien chuot.
        with self.viewer.lock():
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.viewer.cam.lookat[:] = np.array([0.0, 0.0, sim.data.qpos[2] + 0.05])
            self.viewer.cam.distance = 1.2
            self.viewer.cam.azimuth = 135.0
            self.viewer.cam.elevation = -10.0
            self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
            self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_LIGHT] = False
        self._print_selected()

    # ------------------------------------------------------------ hien thi
    def _draw_targets(self):
        """Ve duong noi vi tri hien tai -> vi tri muc tieu cho 17 khop."""
        if not self.show_target:
            self.viewer.user_scn.ngeom = 0
            return
        scn = self.viewer.user_scn
        d = self.sim.data
        m = self.sim.model
        n = 0
        for i in range(17):
            jid = int(self.sim.jnt_ids[i])
            axis_world = d.xmat[int(m.jnt_bodyid[jid])].reshape(3, 3) @ m.jnt_axis[jid]
            origin = d.xanchor[jid]
            delta = self.sim.target[i] - d.qpos[self.sim.qpos_adr[i]]
            length = float(np.clip(delta, -1.0, 1.0)) * RANGE_SCALE
            if abs(length) < 1e-4:
                continue
            mujoco.mjv_initGeom(
                scn.geoms[n],
                type=mujoco.mjtGeom.mjGEOM_LINE,
                size=np.zeros(3),
                pos=np.zeros(3),
                mat=np.zeros(9),
                rgba=np.array([0.10, 0.85, 0.25, 0.9], dtype=np.float32),
            )
            mujoco.mjv_connector(
                scn.geoms[n],
                type=mujoco.mjtGeom.mjGEOM_LINE,
                width=3.0,
                from_=np.asarray(origin, dtype=np.float64).copy(),
                to=np.asarray(origin, dtype=np.float64) + axis_world * length,
            )
            n += 1
        scn.ngeom = n

    # ------------------------------------------------------------ phim
    def _nudge(self, delta):
        i = self.selected
        lo, hi = self.sim.joint_range[i]
        self.sim.target[i] = float(np.clip(self.sim.target[i] + delta, lo, hi))
        self._print_selected()

    def _on_key(self, keycode):
        """Callback do MuJoCo goi tu thread UI.

        KHONG duoc goi sim.step()/reset() o day: chay tren thread khac voi
        vong lap chinh se race tren MjData. Chi gan co, main loop xu ly.
        """
        if keycode == glfw.KEY_ESCAPE:
            self.running = False
        elif keycode in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            self.selected = (self.selected + (-1 if keycode == glfw.KEY_LEFT else 1)) % 17
            self._print_selected()
        elif keycode in (glfw.KEY_UP, glfw.KEY_DOWN):
            self._nudge(STEP_SMALL if keycode == glfw.KEY_UP else -STEP_SMALL)
        elif keycode in (glfw.KEY_PAGE_UP, glfw.KEY_PAGE_DOWN):
            self._nudge(STEP_LARGE if keycode == glfw.KEY_PAGE_UP else -STEP_LARGE)
        elif keycode == glfw.KEY_H:
            self._pending = "home"
            print("[H] -> home")
        elif keycode == glfw.KEY_R:
            self._pending = "reset"
            self.selected = 0
            print("[R] -> reset")
        elif keycode == glfw.KEY_SPACE:
            self.paused = not self.paused
            print(f"[Space] {'paused' if self.paused else 'running'}")
        elif keycode in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
            k = 1.15 if keycode == glfw.KEY_RIGHT_BRACKET else 1.0 / 1.15
            self.speed = float(np.clip(self.speed * k, SPEED_MIN, SPEED_MAX))
            print(f"[speed] x{self.speed:.2f}")
        elif keycode == glfw.KEY_F:
            self.show_target = not self.show_target
            print(f"[F] hien thi muc tieu: {self.show_target}")
        elif keycode == glfw.KEY_TAB:
            self._print_status()

    def _print_selected(self):
        i = self.selected
        lo, hi = self.sim.joint_range[i]
        print(
            f"  -> [{i:>2}] {self.sim.joint_names[i]:<22} "
            f"target={self.sim.target[i]:+.3f} rad "
            f"({np.degrees(lo):+.0f}..{np.degrees(hi):+.0f} deg) "
            f"tick={self.sim.rad_to_tick(self.sim.target[i], i)[i]:.0f}"
        )

    def _print_status(self):
        imu = self.sim.get_imu()
        print("-" * 62)
        print(f"  t={self.sim.data.time:6.2f}s  {self.sim.control_hz:.0f}Hz x{self.speed:.2f}"
              f"  {'PAUSE' if self.paused else 'RUN'}  ncon={self.sim.data.ncon}"
              f"  root_z={self.sim.data.qpos[2]:.4f}m")
        if imu:
            print(f"  imu[{imu['mode']:<9}] quat={np.round(imu['quat'], 3)}"
                  f"  accel={np.round(imu['accel'], 2)}"
                  f"  gyro={np.round(imu['gyro'], 3)}")
        self._print_selected()
        print("-" * 62)

    def _apply_pending(self):
        if self._pending == "home":
            self.sim.go_home(settle_steps=100)
        elif self._pending == "reset":
            self.sim.reset()
        self._pending = None

    # ------------------------------------------------------------ vong lap
    def run(self):
        step_time = 1.0 / self.sim.control_hz / self.speed
        next_t = time.perf_counter()
        while self.running and self.viewer.is_running():
            self._apply_pending()
            if not self.paused:
                self.sim.step()
            with self.viewer.lock():
                self._draw_targets()
                self.viewer.sync()
            next_t += step_time
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()
        return 0

    def close(self):
        try:
            self.viewer.close()
        except Exception:
            pass


def main(argv=None):
    args = parse_args(argv)

    sim = Rx238Sim(
        model_path=args.xml,
        geometry_path=args.geometry,
        calib_path=args.calib,
        imu_mode=args.imu,
    )
    sim.go_home(settle_steps=150)

    print("=" * 64)
    print("  RX238 17 DOF - MuJoCo")
    print("=" * 64)
    print(f"  control {sim.control_hz:.0f} Hz | mass {float(sim.model.body_mass.sum()):.3f} kg"
          f" | imu={sim.imu_mode}")
    print("  Phim: <- ->  chon khop | Up/Dn +-0.005 | PgUp/PgDn +-0.05 rad")
    print("        H home | R reset | Space pause | [ ] toc do | F muc tieu | Tab thong tin")

    if args.png or args.mp4:
        frames = args.frames if args.mp4 else 1
        try:
            rc = render_offline(sim, png=args.png, mp4=args.mp4, frames=frames)
        finally:
            sim.close()
        return rc

    viewer = Viewer(sim, speed=args.speed)
    try:
        rc = viewer.run()
    except KeyboardInterrupt:
        print()
        rc = 0
    finally:
        viewer.close()
        sim.close()
    return rc


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    raise SystemExit(main())
