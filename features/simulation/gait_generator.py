"""gait_generator.py - Bo sinh dang di ban tinh (quasi-static CPG) cho RX238 17 DOF.

Sinh 17 goc khop muc tieu (radian) theo dung thu tu calib_17dof.json:

    0  ankle_roll_left      1  ankle_roll_right
    2  ankle_pitch_left     3  ankle_pitch_right
    4  knee_pitch_left      5  knee_pitch_right
    6  hip_pitch_left       7  hip_pitch_right
    8  shoulder_pitch_left  9  shoulder_pitch_right
    10 elbow_yaw_left       11 elbow_yaw_right
    12 forearm_yaw_left     13 forearm_yaw_right
    14 hip_yaw_left (truc X = hip roll)   15 hip_yaw_right (truc X = hip roll)
    16 neck_yaw

Nguyen ly dang di (quasi-static, hai chan thay nhau lam tru):
    - Ramp tu the home -> hoi khuyu goi (crouch) trong ``ramp_in_s``.
    - Trong 1 chu ky, moi chan co 1 pha tru (dai) va 1 pha lang (ngan):
        * pha tru: ban chan bam san, hong quet tu +stride/2 ve -stride/2 nen
          than bi day ve truoc; co chan bu giu ban chan song song san.
        * pha lang: goi + hong gap de nhac ban chan len, dua ve truoc, roi ha
          xuong mem (goi duoi ra truoc khi tiep dat).
    - Truoc khi nhac 1 chan, than duoc nghieng (roll) sang chan tru con lai.
      Goc nghieng duoc DIEU KHIEN VONG KIN bang IMU: ankle_roll + hip_yaw duoc
      dieu chinh theo sai lech (roll_mong_muon - roll_thuc), nho vay than khong
      bi "truot" nghieng mai ve 1 ben va ban chan lang luon ha xuong duoc.
    - Cong bu PD tu IMU vao ankle_pitch / hip_pitch (co clamp) de giu than
      thang theo phuong truoc-sau.
    - Danh tay nhe nguoc pha chan de triet tieu mo-men xoay yaw.

Quy uoc truc trong models/rx238_humanoid.xml (x truoc, y trai, z len):
    hip_pitch_left  axis (0,-1,0)   hip_pitch_right  axis (0, 1,0)  -> trai/phai NGUOC dau
    knee_pitch_left axis (0, 1,0)   knee_pitch_right axis (0,-1,0)  -> trai/phai NGUOC dau
    ankle_pitch hai ben axis (0,-1,0)                                -> CUNG dau
    ankle_roll  hai ben axis (-1,0,0)                                -> CUNG dau
    hip_yaw_left axis (1,0,0)       hip_yaw_right axis (-1,0,0)      -> trai/phai NGUOC dau

Da kiem chung bang thuc nghiem tren Rx238Sim:
    - ankle_roll (+): than nghieng sang PHAI (-y); roll (he than) tang (+).
    - hip_yaw_left +, hip_yaw_right - : keo than sang PHAI (-y).
    - euler pitch (+): than nga ve truoc (+x).
    - euler roll  (+): than nga sang phai (-y).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# Thu tu khop bat buoc theo features/configs/calib_17dof.json
JOINT_NAMES = (
    "ankle_roll_left", "ankle_roll_right",
    "ankle_pitch_left", "ankle_pitch_right",
    "knee_pitch_left", "knee_pitch_right",
    "hip_pitch_left", "hip_pitch_right",
    "shoulder_pitch_left", "shoulder_pitch_right",
    "elbow_yaw_left", "elbow_yaw_right",
    "forearm_yaw_left", "forearm_yaw_right",
    "hip_yaw_left", "hip_yaw_right",
    "neck_yaw",
)

_IDX = {name: i for i, name in enumerate(JOINT_NAMES)}

DEFAULT_PARAMS_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "gait_params.json"
)

# Gia tri mac dinh du phong neu file JSON thieu khoa.
_DEFAULTS = {
    "crouch_knee_rad": 0.30,
    "crouch_hip_rad": 0.15,
    "crouch_ankle_rad": 0.15,
    "step_period_s": 1.10,
    "sway_roll_rad": 0.10,
    "lift_knee_rad": 0.75,
    "stride_hip_rad": 0.30,
    "arm_swing_rad": 0.25,
    "imu_kp_pitch": 0.60,
    "imu_kd_pitch": 0.04,
    "imu_kp_roll": 3.0,
    "imu_kd_roll": 0.05,
    "ramp_in_s": 1.00,
    # tinh chinh noi bo
    "stance_fraction": 0.62,
    "hip_roll_gain": 0.50,
    "hip_lift_rad": 0.35,
    "hip_pitch_assist": 0.20,
    "ankle_roll_clamp": 0.30,
    "hip_roll_clamp": 0.22,
    "imu_clamp_rad": 0.15,
    "nominal_vx": 0.10,
    "push_gain": 0.55,
}


def _smoothstep(u: float) -> float:
    u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
    return u * u * (3.0 - 2.0 * u)


def _wrap01(x: float) -> float:
    return x - math.floor(x)


def _smooth_bump(u: float) -> float:
    """Bump 0 -> 1 -> 0 tren u in [0,1] (nua sin^2), dao ham 0 o hai dau."""
    u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
    return math.sin(math.pi * u) ** 2


class Rx238GaitGenerator:
    """Bo sinh dang di ban tinh 17 DOF cho RX238.

    Args:
        params_path: duong dan ``gait_params.json``. Mac dinh lay file trong
            ``features/configs``.
    """

    def __init__(self, params_path=None):
        self.params_path = Path(params_path) if params_path else DEFAULT_PARAMS_PATH
        self.params = dict(_DEFAULTS)
        if self.params_path.is_file():
            raw = json.loads(self.params_path.read_text(encoding="utf-8"))
            for key in _DEFAULTS:
                if key in raw:
                    self.params[key] = float(raw[key])
        self.joint_names = JOINT_NAMES
        self.reset()

    # ------------------------------------------------------------- tien ich
    @property
    def period(self) -> float:
        return max(0.1, float(self.params["step_period_s"]))

    @property
    def phase(self) -> float:
        return float(self._phase)

    def reset(self) -> None:
        """Dua bo sinh ve trang thai ban dau (truoc khi ramp-in)."""
        self.t = 0.0
        self._phase = 0.0
        self._lean = 0.0
        self._k = 0

    def _base_pose(self):
        """Tu the khuyu goi doi xung (chua co buoc), theo goc logic tung chan."""
        hp = float(self.params["crouch_hip_rad"])
        kn = float(self.params["crouch_knee_rad"])
        ap = float(self.params["crouch_ankle_rad"])
        return hp, kn, ap

    def _leg_profile(self, q: float, stride: float):
        """Tra (hip_off, lift) cho 1 chan theo pha rieng q trong [0,1).

        Pha tru: hip_off di tu +stride/2 -> -stride/2 (than tien qua ban chan).
        Pha lang: nang chan (lift) va dua hip_off tu -stride/2 -> +stride/2.
        """
        stance = float(self.params["stance_fraction"])
        stance = min(0.95, max(0.5, stance))
        q = _wrap01(q)
        if q < stance:
            u = q / stance
            hip_off = stride * (0.5 - u)
            lift = 0.0
            swing = 0.0
        else:
            u = (q - stance) / (1.0 - stance)
            hip_off = stride * (-0.5 + _smoothstep(u))
            lift = _smooth_bump(u)
            swing = 1.0
        return hip_off, lift, swing

    def _desired_roll(self, p: float) -> float:
        """Goc roll than mong muon (rad), + = nghieng sang phai (-y).

        Chan trai lang trong p in [0.62, 1.0] => tru la chan phai => nghieng phai (+).
        Chan phai lang trong p in [0.12, 0.5]  => tru la chan trai => nghieng trai (-).
        Hai pha dung hai chan (double support) o [0, 0.12] va [0.5, 0.62] => ve 0.
        """
        amp = float(self.params["sway_roll_rad"])
        # -sin(2*pi*p): +1 tai p=0.75 (trai lang, tru phai), -1 tai p=0.25.
        s = -math.sin(2.0 * math.pi * p)
        # Bop nhe de giu nghieng trong suot pha tru va ve 0 khi double support.
        shaped = math.tanh(2.2 * s) / math.tanh(2.2)
        return amp * shaped

    # --------------------------------------------------------------- step
    def step(self, dt, vx=0.0, vy=0.0, wz=0.0,
             imu_euler=None, imu_gyro=None) -> np.ndarray:
        """Tien 1 buoc dieu khien va tra ve 17 goc khop muc tieu (rad).

        Args:
            dt: thoi gian 1 buoc (s), thuong 0.02 (50 Hz).
            vx, vy: toc do tien / ngang mong muon (m/s). ``vx`` scale do dai
                buoc quanh ``nominal_vx``; ``vy`` them nghieng ngang nho.
            wz: toc do xoay yaw mong muon (rad/s); tao buoc lech trai/phai.
            imu_euler: [roll, pitch, yaw] (rad) trong he than.
            imu_gyro: [gx, gy, gz] (rad/s) trong he than.
        """
        dt = max(0.0, float(dt))
        self.t += dt
        self._k += 1

        P = self.params
        ramp_in = max(1e-3, float(P["ramp_in_s"]))
        ramp = _smoothstep(self.t / ramp_in)
        # Bien do dao dong gait tang dan sau ramp-in.
        gait_amp = _smoothstep((self.t - ramp_in) / max(1e-3, 0.6 * ramp_in))

        # ---- scale do dai buoc theo lenh van toc tien
        nominal_vx = max(1e-3, float(P["nominal_vx"]))
        vx = float(vx) if vx is not None else 0.0
        if vx <= 1e-6:
            vx_scale = 0.0
        else:
            vx_scale = min(1.8, max(0.4, vx / nominal_vx))
        stride = float(P["stride_hip_rad"]) * vx_scale

        # ---- xoay yaw: buoc lech trai/phai
        wz = float(wz) if wz is not None else 0.0
        turn = max(-0.6, min(0.6, 0.8 * wz))
        stride_l = stride * (1.0 - turn)
        stride_r = stride * (1.0 + turn)

        # ---- pha gait
        self._phase = _wrap01(self.t / self.period)
        p = self._phase
        q_l = p
        q_r = _wrap01(p + 0.5)

        hip_off_l, lift_l, swing_l = self._leg_profile(q_l, stride_l)
        hip_off_r, lift_r, swing_r = self._leg_profile(q_r, stride_r)

        hp0, kn0, ap0 = self._base_pose()
        lift_knee = float(P["lift_knee_rad"])
        hip_lift = float(P["hip_lift_rad"])

        # goc logic tung chan (hip: hong quet + nang chan khi lang)
        hp_l = ramp * hp0 + gait_amp * (hip_off_l + hip_lift * lift_l)
        hp_r = ramp * hp0 + gait_amp * (hip_off_r + hip_lift * lift_r)
        kn_l = ramp * kn0 + gait_amp * lift_knee * lift_l
        kn_r = ramp * kn0 + gait_amp * lift_knee * lift_r
        # bu co chan giu ban chan song song san: ap = kn - hp (quanh base)
        ap_l = ramp * ap0 + gait_amp * ((lift_knee - hip_lift) * lift_l - hip_off_l)
        ap_r = ramp * ap0 + gait_amp * ((lift_knee - hip_lift) * lift_r - hip_off_r)

        # ================================================== doc IMU
        if imu_euler is not None:
            e = np.asarray(imu_euler, dtype=np.float64).reshape(-1)
            roll = float(e[0]) if e.size > 0 else 0.0
            pitch = float(e[1]) if e.size > 1 else 0.0
        else:
            roll = 0.0
            pitch = 0.0
        if imu_gyro is not None:
            g = np.asarray(imu_gyro, dtype=np.float64).reshape(-1)
            gx = float(g[0]) if g.size > 0 else 0.0
            gy = float(g[1]) if g.size > 1 else 0.0
        else:
            gx = 0.0
            gy = 0.0

        # ================================================== nghieng ngang (vong kin)
        # Goc roll mong muon theo pha (nghieng sang chan tru con lai).
        roll_des = self._desired_roll(p) * gait_amp
        vy = float(vy) if vy is not None else 0.0
        roll_des = max(-0.9, min(0.9, roll_des + 0.9 * vy))
        self._lean = roll_des

        roll_err = roll_des - roll            # + => can nghieng them sang phai
        kp_r = float(P["imu_kp_roll"])
        kd_r = float(P["imu_kd_roll"])
        ankle_roll_cmd = kp_r * roll_err - kd_r * gx
        ar_clamp = float(P["ankle_roll_clamp"])
        ankle_roll_cmd = max(-ar_clamp, min(ar_clamp, ankle_roll_cmd))

        hip_gain = float(P["hip_roll_gain"])
        hip_roll_cmd = hip_gain * roll_err
        hr_clamp = float(P["hip_roll_clamp"])
        hip_roll_cmd = max(-hr_clamp, min(hr_clamp, hip_roll_cmd))

        # ================================================== goc khop sim
        out = np.zeros(17, dtype=np.float64)

        # --- ankle_roll: hai ben cung truc (-1 0 0) => cung dau vat ly
        out[0] = ankle_roll_cmd
        out[1] = ankle_roll_cmd

        # --- hip_yaw (truc X = hip roll), trai/phai NGUOC dau.
        #     (+,-) keo than sang phai (-y) theo thuc nghiem.
        out[14] = hip_roll_cmd
        out[15] = -hip_roll_cmd

        # --- ankle_pitch / knee / hip_pitch (sagittal)
        out[2] = ap_l
        out[3] = ap_r
        out[4] = kn_l
        out[5] = -kn_r           # knee_pitch_right axis (0,-1,0)
        out[6] = hp_l
        out[7] = -hp_r           # hip_pitch_right axis (0, 1,0)

        # --- tay danh nguoc pha chan (triet tieu mo-men yaw)
        arm = float(P["arm_swing_rad"]) * gait_amp
        inv_s = 1.0 / max(1e-6, stride if abs(stride) > 1e-6 else 1.0)
        sh_l = arm * (hip_off_l * inv_s)      # chan trai tien -> tay trai ra sau
        sh_r = -arm * (hip_off_r * inv_s)     # chan phai tien -> tay phai ra sau
        out[8] = sh_l
        out[9] = sh_r
        out[10] = 0.05 * gait_amp
        out[11] = -0.05 * gait_amp
        out[12] = 0.03 * gait_amp
        out[13] = -0.03 * gait_amp

        # --- co (quay nhe theo yaw)
        out[16] = -0.15 * max(-1.0, min(1.0, turn))

        # ================================================== bu PD tu IMU (pitch)
        kp_p = float(P["imu_kp_pitch"])
        kd_p = float(P["imu_kd_pitch"])
        clamp = float(P["imu_clamp_rad"])

        pitch_err = pitch
        pitch_term = float(np.clip(kp_p * pitch_err + kd_p * gy, -clamp, clamp))

        # pitch>0 (nga truoc) -> gap ban chan (ankle_pitch am) keo than ve sau.
        ap_pitch = -pitch_term
        out[2] += ap_pitch
        out[3] += ap_pitch

        # hong ho tro (hip_pitch), trai/phai NGUOC dau.
        hip_assist = float(P["hip_pitch_assist"])
        out[6] += -hip_assist * pitch_term
        out[7] += hip_assist * pitch_term

        return out
