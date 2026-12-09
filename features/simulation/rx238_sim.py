"""
rx238_sim.py — lõi mô phỏng RX238 17 DOF + Gymnasium env.

Cung cấp:
    Rx238Sim     lõi điều khiển 50 Hz, đọc joint, camera đầu, IMU 3 chế độ
    Rx238GymEnv  gymnasium env cho VLA, action = 17 góc tuyệt đối (radians)

Ví dụ:
    from rx238_sim import Rx238Sim
    sim = Rx238Sim()
    sim.go_home()
    for _ in range(250):
        sim.step()
    img = sim.get_image()          # (224, 224, 3) uint8

Ghi chu quan trong:
    - MuJoCo tra accel theo khung site. voi imu.z_axis = "down" (mac dinh) thi
      IMU dung nghia khi robot vung dung: accel = [0, 0, -9.81] ( tuc -1g ).
      Do la thuoc tinh cua 'fram cua site', dung de doi truc khi can.
    - imu_mode="firmware" mo phong DUNG thuat toan trong
      features/hardware/esp32/sensors.py. Ban do chi tich phan gyro, bo qua
      accel nen orientation tro ve khong gi. Do la loi that cua firmware.
"""

import json
import sys
from pathlib import Path

import numpy as np

import mujoco

_SIM_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SIM_DIR.parents[1]

from features.simulation.actuator_model import MG995ActuatorModel

DEFAULT_MODEL = REPO_ROOT / "models" / "rx238_humanoid.xml"
DEFAULT_GEOM = REPO_ROOT / "models" / "rx238_geometry.json"
DEFAULT_CALIB = REPO_ROOT / "features" / "configs" / "calib_17dof.json"

IMU_MODES = ("perfect", "realistic", "firmware")


# ------------------------------------------------------------------ tiện ích
def quat_multiply(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_to_euler(q):
    w, x, y, z = q
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


def quat_normalize(q):
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


# ------------------------------------------------------------------ lõi sim
class Rx238Sim:
    """Lõi mô phỏng RX238. Dung trực tiếp, khong can gymnasium."""

    def __init__(
        self,
        model_path=None,
        geometry_path=None,
        calib_path=None,
        imu_mode=None,
        seed=0,
        realistic_servo=False,
        servo_cfg=None,
    ):
        self.model_path = Path(model_path or DEFAULT_MODEL)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Khong thay MJCF: {self.model_path}\n"
                f"Chay truoc:  python features/firmware/tools/gen_mjcf.py"
            )

        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)

        self._load_config(geometry_path, calib_path)

        self.frame_skip = int(self.geometry["control"]["frame_skip"])
        self.control_dt = float(self.geometry["control"]["timestep"]) * self.frame_skip
        self.control_hz = 1.0 / self.control_dt

        self._imu_mode = imu_mode
        self._rng = np.random.default_rng(seed)
        self._renderer = None
        self._camera_id = None

        self._build_joint_index()
        self._build_imu_index()

        self.target = np.zeros(17)
        self.target_enabled = np.ones(17, dtype=bool)
        self._fw_quat = np.array([1.0, 0.0, 0.0, 0.0])

        # Realistic MG995 actuator model (optional, off by default for compatibility).
        self.realistic_servo = bool(realistic_servo)
        self.servo_cfg = dict(servo_cfg or {})
        self._actuator_model = None

        # Store nominal physics for randomization/restore.
        self._nominal_body_mass = self.model.body_mass.copy()
        self._nominal_dof_damping = self.model.dof_damping.copy()
        self._nominal_geom_friction = self.model.geom_friction.copy()
        self._nominal_actuator_gainprm = self.model.actuator_gainprm.copy()
        self._nominal_actuator_biasprm = self.model.actuator_biasprm.copy()
        self._nominal_body_ipos = self.model.body_ipos.copy()

        self.reset()

        # Create actuator model after reset so initial state is deterministic.
        if self.realistic_servo:
            cfg = {
                "num_joints": 17,
                "dt": self.control_dt,
            }
            cfg.update(self.servo_cfg)
            self._actuator_model = MG995ActuatorModel(**cfg)
            self._actuator_model.reset(initial=np.zeros(17))

    # ---------------------------------------------------------- cấu hình
    def _load_config(self, geometry_path, calib_path):
        self.geometry = json.loads(
            Path(geometry_path or DEFAULT_GEOM).read_text(encoding="utf-8")
        )
        self.calib = json.loads(
            Path(calib_path or DEFAULT_CALIB).read_text(encoding="utf-8")
        )
        self.joint_names = [j["name"] for j in self.calib["joints"]]

    def _build_joint_index(self):
        if self.model.nu != 17:
            raise ValueError(f"MJCF co nu={self.model.nu}, mong doi 17. Chay lai gen_mjcf.py")
        if len(self.joint_names) != 17:
            raise ValueError(f"calib co {len(self.joint_names)} khop, mong doi 17")

        self.actuator_ids = []
        self.qpos_adr = []
        self.qvel_adr = []
        self.jnt_ids = []

        for name in self.joint_names:
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if aid < 0 or jid < 0:
                raise ValueError(f"MJCF thieu actuator/joint '{name}'. Chay lai gen_mjcf.py")
            self.actuator_ids.append(aid)
            self.jnt_ids.append(jid)
            self.qpos_adr.append(int(self.model.jnt_qposadr[jid]))
            self.qvel_adr.append(int(self.model.jnt_dofadr[jid]))

        self.actuator_ids = np.array(self.actuator_ids)
        self.qpos_adr = np.array(self.qpos_adr)
        self.qvel_adr = np.array(self.qvel_adr)

        self.joint_range = np.array(
            [self.model.jnt_range[j] for j in self.jnt_ids], dtype=np.float64
        )
        self.joint_range = self.joint_range.reshape(17, 2)

    def _build_imu_index(self):
        imu = self.geometry["imu"]
        self.imu_enabled = bool(imu.get("enabled", False))
        if not self.imu_enabled:
            self._imu_addr = None
            return
        adr = []
        for sname in ("imu_quat", "imu_gyro", "imu_accel", "imu_linvel"):
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
            if sid < 0:
                raise ValueError(f"MJCF thieu sensor '{sname}'. Bat imu.enabled trong geometry?")
            adr.append(int(self.model.sensor_adr[sid]))
        self._imu_addr = {
            "quat": adr[0],
            "gyro": adr[1],
            "accel": adr[2],
            "linvel": adr[3],
        }
        # dt cua firmware sensors.py: hardcode 0.01, khong lay tu vong lap.
        self._fw_dt = 0.01

    # ---------------------------------------------------------- IMU
    @property
    def imu_mode(self):
        return self._imu_mode or self.geometry["imu"].get("mode", "realistic")

    @imu_mode.setter
    def imu_mode(self, mode):
        if mode not in IMU_MODES:
            raise ValueError(f"imu_mode phai la {IMU_MODES}, nhan '{mode}'")
        self._imu_mode = mode

    def _imu_raw(self):
        a = self._imu_addr
        d = self.data.sensordata
        return (
            d[a["quat"]: a["quat"] + 4].copy(),
            d[a["gyro"]: a["gyro"] + 3].copy(),
            d[a["accel"]: a["accel"] + 3].copy(),
            d[a["linvel"]: a["linvel"] + 3].copy(),
        )

    def _imu_firmware(self, gyro, accel):
        """Mo phong dung sensors.py IMU.read().

        Ghi chu: sensors.py DUNG don vi cho accel (raw/8192*9.81) va gyro
        (raw/65.5*pi/180) cho ±4g / ±500°/s. Hai thu nay la dung.
        Loi that nam o cho khac: _update_orientation() chi tich phan gyro,
        khong co - (1-alpha)*<accel>, nen orientation tro.

        Firmware doc accel o 100 Hz (dt=0.01), sim lap o 50 Hz -> lech toc do.
        """
        _ = accel  # chuong trinh that su khong dung accel
        omega = np.array([0.0, gyro[0], gyro[1], gyro[2]])
        q_dot = 0.5 * quat_multiply(self._fw_quat, omega)
        self._fw_quat = quat_normalize(self._fw_quat + q_dot * self._fw_dt)
        return self._fw_quat.copy()

    def get_imu(self):
        """Doc IMU theo che do hien tai."""
        if not self.imu_enabled:
            return None
        quat, gyro, accel, linvel = self._imu_raw()
        mode = self.imu_mode

        if mode in ("realistic", "firmware"):
            imu_cfg = self.geometry["imu"]
            g_bias = np.deg2rad(imu_cfg["gyro_bias_dps"]) * self._rng.choice([-1.0, 1.0], 3)
            g_noise = np.deg2rad(imu_cfg["gyro_noise_dps"]) * self._rng.standard_normal(3)
            a_noise = imu_cfg["accel_noise_g"] * 9.81 * self._rng.standard_normal(3)
            gyro = gyro + g_bias + g_noise
            accel = accel + a_noise

        if mode == "firmware":
            quat = self._imu_firmware(gyro, accel)

        return {
            "quat": quat.astype(np.float64),
            "euler": quat_to_euler(quat),
            "gyro": gyro.astype(np.float64),      # rad/s
            "accel": accel.astype(np.float64),    # m/s^2, truc theo site
            "linvel": linvel.astype(np.float64),
            "mode": mode,
        }

    # ---------------------------------------------------------- điều khiển
    def _apply_ctrl(self):
        cmd = self.target
        if self._actuator_model is not None:
            cmd = self._actuator_model.step(self.target)
        self.data.ctrl[:] = 0.0
        self.data.ctrl[self.actuator_ids] = np.where(
            self.target_enabled, cmd, 0.0
        )

    def set_actuator_dynamics_scale(self, scale: float) -> None:
        if self._actuator_model is not None:
            self._actuator_model.set_dynamics_scale(scale)

    def step(self):
        """Tien 1 buoc dieu khien (mac dinh 50 Hz)."""
        self._apply_ctrl()
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        return self.get_state()

    def reset(self):
        """Dua robot ve tu the home (moi khop = 0 rad)."""
        mujoco.mj_resetData(self.model, self.data)
        self.target[:] = 0.0
        self.target_enabled[:] = True
        self._fw_quat = np.array([1.0, 0.0, 0.0, 0.0])
        if self._actuator_model is not None:
            self._actuator_model.reset(initial=np.zeros(17))
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def set_target(self, joints, radians=True):
        """Dat goc muc tieu.

        Args:
            joints: dict {ten_khop: goc}, list/array 17 phan tu theo
                    thu tu calib_17dof.json, hoac scalar de ap cho tat ca.
            radians: False neu truyen don vi do.
        """
        if isinstance(joints, (int, float, np.floating, np.integer)):
            self.target[:] = float(joints)
            return self.get_state()

        if isinstance(joints, dict):
            for name, value in joints.items():
                if name not in self.joint_names:
                    raise KeyError(
                        f"Khong ro khop '{name}'. Vi du: {self.joint_names[:3]} ..."
                    )
                idx = self.joint_names.index(name)
                v = np.deg2rad(value) if not radians else float(value)
                self.target[idx] = np.clip(v, *self.joint_range[idx])
            return self.get_state()

        arr = np.asarray(joints, dtype=np.float64).reshape(-1)
        if arr.size != 17:
            raise ValueError(f"Can 17 goc, nhan {arr.size}")
        if not radians:
            arr = np.deg2rad(arr)
        self.target = np.clip(arr, self.joint_range[:, 0], self.joint_range[:, 1])
        return self.get_state()

    def go_home(self, settle_steps=100):
        """Ve tu the home va cho dung lai."""
        self.target[:] = 0.0
        self.target_enabled[:] = True
        for _ in range(settle_steps):
            self.step()
        return self.get_state()

    def stop(self):
        """Hen cac khong doi hien tai, servo giu nguyen goc."""
        self.target_enabled[:] = False
        return self.get_state()

    def enable_target(self, mask=None):
        if mask is None:
            self.target_enabled[:] = True
        else:
            self.target_enabled[:] = np.asarray(mask, dtype=bool).reshape(-1)
        return self.get_state()

    # ---------------------------------------------------------- sim-to-real
    def randomize_physics(
        self,
        rng=None,
        mass_scale_range=(0.85, 1.15),
        friction_range=(0.5, 1.2),
        com_shift_m=0.012,
        kp_scale_range=(0.75, 1.25),
    ):
        """Randomize physical parameters for sim-to-real robustness.

        This mutates the MuJoCo model in place. Call restore_nominal_physics()
        to return to the original model parameters.
        """
        rng = self._rng if rng is None else rng
        if not hasattr(rng, "uniform"):
            rng = np.random.default_rng(rng)

        mass_scale = float(rng.uniform(*mass_scale_range))
        friction_scale = float(rng.uniform(*friction_range))
        kp_scale = float(rng.uniform(*kp_scale_range))

        self.restore_nominal_physics()

        # Scale body masses (skip world body 0).
        self.model.body_mass[:] = self._nominal_body_mass * mass_scale
        self.model.body_mass[0] = self._nominal_body_mass[0]

        # Randomize COM slightly on torso body only (avoid shifting tiny limb/foot links).
        body_ipos = self._nominal_body_ipos.copy()
        if body_ipos.shape[0] > 1 and com_shift_m > 0:
            torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
            if torso_id < 1:
                torso_id = 1
            body_ipos[torso_id] = body_ipos[torso_id] + rng.uniform(-com_shift_m, com_shift_m, size=3)
        self.model.body_ipos[:] = body_ipos

        # Scale geom friction (slide, spin, roll).
        friction = self._nominal_geom_friction.copy()
        friction[:] = np.clip(friction * friction_scale, 0.0, 5.0)
        self.model.geom_friction[:] = friction

        # Scale actuator PD gains (position actuators): gainprm[0]=kp, biasprm[1]=-kp, biasprm[2]=-kd
        gainprm = self._nominal_actuator_gainprm.copy()
        biasprm = self._nominal_actuator_biasprm.copy()
        gainprm[:, 0] = gainprm[:, 0] * kp_scale
        biasprm[:, 1] = biasprm[:, 1] * kp_scale
        biasprm[:, 2] = biasprm[:, 2] * kp_scale
        self.model.actuator_gainprm[:] = gainprm
        self.model.actuator_biasprm[:] = biasprm

        mujoco.mj_forward(self.model, self.data)
        return {
            "mass_scale": mass_scale,
            "friction_scale": friction_scale,
            "kp_scale": kp_scale,
            "com_shift_m": float(com_shift_m),
        }

    def restore_nominal_physics(self):
        """Restore physics parameters captured at simulator construction."""
        self.model.body_mass[:] = self._nominal_body_mass
        self.model.dof_damping[:] = self._nominal_dof_damping
        self.model.geom_friction[:] = self._nominal_geom_friction
        self.model.actuator_gainprm[:] = self._nominal_actuator_gainprm
        self.model.actuator_biasprm[:] = self._nominal_actuator_biasprm
        self.model.body_ipos[:] = self._nominal_body_ipos
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    # ---------------------------------------------------------- trạng thái
    def get_joint_pos(self):
        return self.data.qpos[self.qpos_adr].copy()

    def get_joint_vel(self):
        return self.data.qvel[self.qvel_adr].copy()

    def get_state(self):
        pos = self.get_joint_pos()
        vel = self.get_joint_vel()
        imu = self.get_imu()
        state = {
            "joints": {n: float(pos[i]) for i, n in enumerate(self.joint_names)},
            "joint_pos": pos,
            "joint_target": self.target.copy(),
            "joint_vel": vel,
            "root_pos": self.data.qpos[:3].copy(),
            "root_quat": self.data.qpos[3:7].copy(),
            "root_linvel": self.data.qvel[:3].copy(),
            "root_angvel": self.data.qvel[3:6].copy(),
            "time": float(self.data.time),
            "control_hz": self.control_hz,
            "imu": imu,
        }
        return state

    # ---------------------------------------------------------- camera
    def _ensure_renderer(self):
        if self._renderer is None:
            cam = self.geometry["camera"]
            self._renderer = mujoco.Renderer(
                self.model, height=int(cam["height"]), width=int(cam["width"])
            )
            self._camera_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam"
            )
            if self._camera_id < 0:
                raise ValueError("MJCF thieu camera 'head_cam'")
        return self._renderer

    def get_image(self):
        """Anh RGB tu camera tren dau, shape (H, W, 3) uint8."""
        r = self._ensure_renderer()
        r.update_scene(self.data, camera="head_cam")
        return r.render().copy()

    def get_jpeg(self, quality=85):
        """JPEG bytes, dung duoc luon feed vao server VLA hien tai."""
        import cv2

        img = self.get_image()
        ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("cv2.imencode that bai")
        return buf.tobytes()

    def render(self):
        """Anh tu camera mac dinh cua MuJoCo (dung khi xuat video)."""
        r = self._ensure_renderer()
        r.update_scene(self.data)
        return r.render().copy()

    # ---------------------------------------------------------- tick
    def _tick_span(self, i):
        """So tick dung duoc MOI MO CHIEU quanh home.

        Home khong nam giua [pulse_min, pulse_max] (vi du ankle_roll_left:
        home=375 nhung trung tam la 390). nen phai map TUONG DOI QUANH HOME,
        va khoang cach bi gioi han boi ben nao hep hon.
        """
        j = self.calib["joints"][i]
        down = max(0.0, j["pulse_home"] - j["pulse_min"])
        up = max(0.0, j["pulse_max"] - j["pulse_home"])
        return min(down, up)

    def rad_to_tick(self, rad, index=None):
        """Goc (rad) -> tick PCA9680. rad = 0 LUON -> pulse_home."""
        rad = np.asarray(rad, dtype=np.float64).ravel()
        if rad.size == 1:
            rad = np.repeat(rad, 17)
        ticks = np.zeros(17)
        for i in (range(17) if index is None else [index]):
            j = self.calib["joints"][i]
            lo, hi = self.joint_range[i]
            half = 0.5 * (hi - lo)
            span = self._tick_span(i)
            frac = 0.0 if half < 1e-9 else (rad[i] / half)
            ticks[i] = j["pulse_home"] + j["direction"] * frac * span
        return ticks

    def tick_to_rad(self, tick, index=None):
        """Tick PCA9680 -> goc (rad), nghich dao cua rad_to_tick."""
        tick = np.asarray(tick, dtype=np.float64).ravel()
        if tick.size == 1:
            tick = np.repeat(tick, 17)
        out = np.zeros(17)
        for i in (range(17) if index is None else [index]):
            j = self.calib["joints"][i]
            lo, hi = self.joint_range[i]
            half = 0.5 * (hi - lo)
            span = self._tick_span(i)
            if span < 1.0:
                out[i] = 0.0
                continue
            frac = (tick[i] - j["pulse_home"]) / (j["direction"] * span)
            out[i] = float(np.clip(frac, -1.0, 1.0)) * half
        return out

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# ------------------------------------------------------------- gymnasium
try:
    import gymnasium as gym
    from gymnasium import spaces

    _GYM_OK = True
except ImportError:  # pragma: no cover - gymnasium la phu thuoc chinh
    gym = None
    spaces = None
    _GYM_OK = False


class Rx238GymEnv(gym.Env if _GYM_OK else object):
    """Gymnasium env cho VLA.

    Action:  17 goc TUYET DOI, radians, thu tu calib_17dof.json.
             Do la cung format voi features/ai/inference/server.py,
             nen policy huan luyen day chay duoc ngay tren robot that.
    Obs:     dict gom joint_pos, joint_vel, imu_quat, imu_gyro, imu_accel.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, imu_mode=None, frame_skip=None, image_key=None,
                 model_path=None, geometry_path=None, calib_path=None, seed=0):
        if not _GYM_OK:  # pragma: no cover
            raise ImportError("Can gymnasium de dung Rx238GymEnv: pip install gymnasium")
        super().__init__()

        self.sim = Rx238Sim(
            model_path=model_path,
            geometry_path=geometry_path,
            calib_path=calib_path,
            imu_mode=imu_mode,
            seed=seed,
        )
        if frame_skip is not None:
            self.sim.frame_skip = int(frame_skip)
            self.sim.control_dt = float(self.sim.geometry["control"]["timestep"]) * self.sim.frame_skip
            self.sim.control_hz = 1.0 / self.sim.control_dt

        self.rng = np.random.default_rng(seed)
        lo = self.sim.joint_range[:, 0].astype(np.float32)
        hi = self.sim.joint_range[:, 1].astype(np.float32)
        self.action_space = spaces.Box(low=lo, high=hi, shape=(17,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "joint_pos": spaces.Box(low=-np.pi, high=np.pi, shape=(17,), dtype=np.float32),
            "joint_vel": spaces.Box(low=-50.0, high=50.0, shape=(17,), dtype=np.float32),
            "imu_quat": spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32),
            "imu_gyro": spaces.Box(low=-10.0, high=10.0, shape=(3,), dtype=np.float32),
            "imu_accel": spaces.Box(low=-30.0, high=30.0, shape=(3,), dtype=np.float32),
        })
        self.frame_skip = self.sim.frame_skip

    # ---- gym API ----
    def reset(self, *, seed=None, options=None):
        super().__init__()
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        state = self.sim.reset()
        return self._obs(state), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.size != 17:
            raise ValueError(f"action phai co 17 phan tu, nhan {action.size}")
        self.sim.set_target(action, radians=True)
        state = self.sim.step()
        obs = self._obs(state)
        # Vi du don gian. Robot 17 DOF khong co nhiem vu -> reward 0.
        # Bai PPO se thay bang ham thuong.
        reward = 0.0
        terminated = False
        truncated = False
        return obs, reward, terminated, truncated, {}

    def _obs(self, state):
        imu = state["imu"] or {
            "quat": np.array([1.0, 0, 0, 0]),
            "gyro": np.zeros(3),
            "accel": np.zeros(3),
        }
        return {
            "joint_pos": state["joint_pos"].astype(np.float32),
            "joint_vel": state["joint_vel"].astype(np.float32),
            "imu_quat": imu["quat"].astype(np.float32),
            "imu_gyro": imu["gyro"].astype(np.float32),
            "imu_accel": imu["accel"].astype(np.float32),
        }

    def render(self):
        return self.sim.get_image()

    def close(self):
        self.sim.close()


# ------------------------------------------------------------- self-test
def _self_test():
    sim = Rx238Sim()
    print("=" * 64)
    print("  RX238 SIM self-test")
    print("=" * 64)
    print(f"  control       : {sim.control_hz:.1f} Hz (frame_skip={sim.frame_skip})")
    print(f"  model         : nq={sim.model.nq} nv={sim.model.nv} nu={sim.model.nu}")
    print(f"  total mass    : {float(sim.model.body_mass.sum()):.3f} kg")

    sim.go_home(settle_steps=250)
    imu = sim.get_imu()
    print(f"  sau 5 s dung  : root z = {sim.data.qpos[2]:.5f} m, ncon = {sim.data.ncon}")
    print(f"  finite        : {bool(np.isfinite(sim.data.qpos).all())}")
    print(f"  imu mode      : {sim.imu_mode}")
    print(f"  imu quat      : {np.round(imu['quat'], 4)}")
    print(f"  imu accel     : {np.round(imu['accel'], 3)} m/s^2")
    print(f"  imu gyro      : {np.round(imu['gyro'], 4)} rad/s")

    img = sim.get_image()
    print(f"  camera        : shape={img.shape} dtype={img.dtype} "
          f"mean={img.mean():.1f}")
    print(f"  jpeg          : {len(sim.get_jpeg())} bytes")

    pos = sim.get_joint_pos()
    print()
    print("  MAP rad <-> tick PCA9680")
    print(f"    {'#':>2} {'joint':<21} {'pulse_home':>10} {'span':>5} "
          f"{'min rad':>8} {'max rad':>8} {'tick@min':>9} {'tick@max':>9}")
    zero = np.zeros(17)
    ticks_home = sim.rad_to_tick(zero)
    tmin = sim.rad_to_tick(sim.joint_range[:, 0])
    tmax = sim.rad_to_tick(sim.joint_range[:, 1])
    for i, name in enumerate(sim.joint_names):
        j = sim.calib["joints"][i]
        print(f"    {i:>2} {name:<21} {j['pulse_home']:>10} {sim._tick_span(i):>5.0f} "
              f"{np.degrees(sim.joint_range[i, 0]):>8.1f} "
              f"{np.degrees(sim.joint_range[i, 1]):>8.1f} "
              f"{tmin[i]:>9.0f} {tmax[i]:>9.0f}")

    back = sim.tick_to_rad(ticks_home)
    err = float(np.abs(back).max())
    print(f"  round-trip home (tick->rad): max |sai| = {err:.2e} rad")

    us_per_tick = 20000.0 / 4096.0
    out_of_spec = [
        (sim.joint_names[i], max(tmin[i], tmax[i]) * us_per_tick)
        for i in range(17)
        if max(tmin[i], tmax[i]) * us_per_tick > 2000.0
    ]
    if out_of_spec:
        print(f"  [!] {len(out_of_spec)}/17 khop can tick > 2000 us (vuot spec MG995):")
        for n, us in out_of_spec:
            print(f"      {n:<22} den {us:.0f} us")

    dead = [sim.joint_names[i] for i in range(17) if sim._tick_span(i) < 1.0]
    if dead:
        print(f"  [!] {len(dead)} khop co tick span = 0, KHONG CUA DONG DUOC:")
        for n in dead:
            j = next(x for x in sim.calib["joints"] if x["name"] == n)
            print(f"      {n}: home={j['pulse_home']} "
                  f"min={j['pulse_min']} max={j['pulse_max']}")

    sim.close()
    print("=" * 64)
    return 0


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    raise SystemExit(_self_test())
