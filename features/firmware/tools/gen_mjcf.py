"""
gen_mjcf.py — sinh MJCF 17 DOF cho RX238.

Nguon suat (su sua tay):
    features/configs/calib_17dof.json   ten khop, thu tu, pulse   (may sinh)
    models/rx238_geometry.json          kich thuoc, khoi luong, gioi han  (SUA TAY)

Output:
    models/rx238_humanoid.xml

Tinh nang:
    - Tu tinh diaginertia tu (do dai, ban kinh, khoi luong) -> sua kich thuoc la
      quan tinh tu dung.
    - In chieu cao thuc te cua tung khop, tong khoi luong, va canh bao.

Chay:  python features/firmware/tools/gen_mjcf.py
"""

import json
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[2]

CALIB_PATH = REPO_ROOT / "features" / "configs" / "calib_17dof.json"
GEOM_PATH = REPO_ROOT / "models" / "rx238_geometry.json"
OUT_PATH = REPO_ROOT / "models" / "rx238_humanoid.xml"

D2R = 3.141592653589793 / 180.0

# Trục xoay chuẩn MuJoCo (+X forward, +Y left, +Z up):
# Pitch = xoay quanh Y (gập trước/sau)
# Roll  = xoay quanh X (nghiêng lật trái/phải)
# Yaw   = xoay quanh Z (xoay ngang)
JOINT_AXIS = {
    "ankle_roll": (1, 0, 0),       # roll: nghiêng lật bàn chân trái/phải
    "ankle_pitch": (0, 1, 0),      # pitch: gập bàn chân lên/xuống quanh trục Y
    "knee_pitch": (0, 1, 0),       # pitch: gập đầu gối trước/sau quanh trục Y
    "hip_pitch": (0, -1, 0),   # đảo chiều: góc dương = bước tới trước        # pitch: gập đùi trước/sau quanh trục Y
    "hip_yaw": (1, 0, 0),          # hông thật chỉ dạng chân sang ngang (dọc trục Y): xoay quanh X, nhân dấu theo bên
    "shoulder_pitch": (0, 1, 0),   # vai: vung tay truoc/sau quanh truc Y
    "elbow_yaw": (1, 0, 0),        # bap tay: dang/gap sang ben quanh truc X
    "forearm_yaw": (1, 0, 0),      # canh tay: dang/gap sang ben quanh truc X (dong huong bap tay)
    "neck_yaw": (0, 0, 1),         # yaw: xoay đầu quanh trục Z
}

# Đảo trục xoay theo từng khớp để dir thực tế (tăng tick -> tăng góc) = +1 cho
# cả 17 khớp. Khớp bị đảo cũng được đảo giới hạn góc (joint_ranges_rad).
JOINT_AXIS_SIGN = {
    "ankle_roll_left": -1, "ankle_roll_right": -1,
    "ankle_pitch_left": -1, "ankle_pitch_right": -1,
    "knee_pitch_right": -1,
    "hip_pitch_right": -1,
}

# Nhóm khớp -> hằng số kp và phần trăm torque tối đa.
GROUP_OF = {
    "ankle_roll": "leg", "ankle_pitch": "leg", "knee_pitch": "leg",
    "hip_pitch": "leg", "hip_yaw": "leg",
    "shoulder_pitch": "arm", "elbow_yaw": "arm", "forearm_yaw": "arm",
    "neck_yaw": "neck",
}
GROUP_FORCE = {"leg": 0.8, "arm": 0.4, "neck": 0.10}

# Khối lượng 'shank' và 'forearm' trong geometry.json được TÁCH cho các body
# con (mắt chân, bàn tay) để tổng khối lượng robot khớp đúng khai báo.
SHANK_SPLIT = 0.80    # phần trăm nằm ở bắp chân, phần còn lại ở mắt chân
FOREARM_SPLIT = 0.80  # phần trăm nằm ở cẳng tay, phần còn lại ở bàn tay


# ---------------------------------------------------------------- quán tính
def inertia_capsule(mass, radius, length):
    """Quán tính của hình trục/cầu (capsule): length là chiều dài phần trục."""
    lat = mass * (3.0 * radius ** 2 + length ** 2) / 12.0
    return (lat, lat, mass * radius ** 2 / 2.0)


def inertia_box(mass, lx, ly, lz):
    """Quán tính hộp chữ nhật, kích thước là kích thước đầy đủ."""
    return (
        mass * (ly * ly + lz * lz) / 12.0,
        mass * (lx * lx + lz * lz) / 12.0,
        mass * (lx * lx + ly * ly) / 12.0,
    )


def inertia_sphere(mass, radius):
    v = 0.4 * mass * radius ** 2
    return (v, v, v)


def fmt(x):
    return f"{x:.6g}"


def rel(path):
    """Hien duong dan cho the, khong crash khi file nam ngoai repo."""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(p)


def vec3(v):
    return " ".join(fmt(c) for c in v)


# ---------------------------------------------------------------- dữ liệu
def load_inputs():
    with open(CALIB_PATH, "r", encoding="utf-8") as f:
        calib = json.load(f)
    with open(GEOM_PATH, "r", encoding="utf-8") as f:
        geom = json.load(f)
    return calib, geom


def joint_ranges_rad(geom, calib):
    """Tra về {ten_khop: (min_rad, max_rad)} theo giới hạn cơ khí trong geometry.

    Chỉ số của danh sách khớp trong calib là thứ tự chuẩn. Nếu `direction` = -1
    thì đảo min/max, vì tăng tick tương ứng giảm góc.
    """
    ranges = {}
    for entry in geom["joint_ranges_deg"].items():
        if entry[0].startswith("_"):
            continue
        lo, hi = entry[1]
        ranges[entry[0]] = (lo * D2R, hi * D2R)

    out = {}
    for j in calib["joints"]:
        name = j["name"]
        family = _family_of(name)
        if family not in ranges:
            raise KeyError(f"joint_ranges_deg thieu '{family}' cho khop '{name}'")
        lo, hi = ranges[family]
        if j.get("direction", 1) < 0:
            lo, hi = -hi, -lo
        if JOINT_AXIS_SIGN.get(name, 1) < 0:
            lo, hi = -hi, -lo
        out[name] = (lo, hi)
    return out


def _family_of(name):
    for suffix in ("_left", "_right"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def joint_map(calib):
    return {j["name"]: j for j in calib["joints"]}


# ---------------------------------------------------------------- sinh XML
class MjcfBuilder:
    def __init__(self, calib, geom):
        self.calib = calib
        self.geom = geom
        self.jm = joint_map(calib)
        self.ranges = joint_ranges_rad(geom, calib)
        self.lines = []
        self.base = 0
        self.z = self._z_chain()

    # ---- chuỗi chiều cao ----
    def _z_chain(self):
        s = self.geom["segments"]
        g = self.geom["geoms"]
        z = {}
        z["ankle_roll"] = s["foot_height"]
        z["ankle_pitch"] = z["ankle_roll"] + s["sole"]
        z["knee_pitch"] = z["ankle_pitch"] + s["shank"]
        z["hip_pitch"] = z["knee_pitch"] + s["thigh"]
        z["hip"] = z["hip_pitch"] + s.get("hip_bracket", 0.0)
        z["shoulder"] = z["hip"] + s["torso"]
        z["neck_yaw"] = z["shoulder"] + s["neck"]
        z["head_center"] = z["neck_yaw"] + s["head_offset"]
        head_box = g.get("head_box")
        if head_box:
            z["head_top"] = z["head_center"] + head_box[2] / 2.0
        else:
            z["head_top"] = z["head_center"] + g["head_radius"]
        return z

    def add(self, line="", indent=0):
        self.lines.append("  " * (indent + self.base) + line if line else "")

    # ---- khop ----
    def joint_xml(self, name, indent=1, axis=None):
        lo, hi = self.ranges[name]
        ax = axis if axis is not None else JOINT_AXIS[_family_of(name)]
        sign = JOINT_AXIS_SIGN.get(name, 1)
        ax = tuple(sign * c for c in ax)
        self.add(
            f'<joint name="{name}" type="hinge" axis="{vec3(ax)}" '
            f'range="{fmt(lo)} {fmt(hi)}"/>',
            indent,
        )

    def inertial_capsule(self, mass, radius, fromto, indent=1):
        i = inertia_capsule(mass, radius, abs(fromto[5] - fromto[2]))
        self.add(
            f'<inertial pos="{vec3((fromto[0], fromto[1], (fromto[2] + fromto[5]) / 2))}" '
            f'mass="{fmt(mass)}" diaginertia="{fmt(i[0])} {fmt(i[1])} {fmt(i[2])}"/>',
            indent,
        )

    def inertial_sphere(self, mass, radius, pos, indent=1):
        i = inertia_sphere(mass, radius)
        self.add(
            f'<inertial pos="{vec3(pos)}" mass="{fmt(mass)}" '
            f'diaginertia="{fmt(i[0])} {fmt(i[1])} {fmt(i[2])}"/>',
            indent,
        )

    def inertial_box(self, mass, dims, pos, indent=1):
        i = inertia_box(mass, *dims)
        self.add(
            f'<inertial pos="{vec3(pos)}" mass="{fmt(mass)}" '
            f'diaginertia="{fmt(i[0])} {fmt(i[1])} {fmt(i[2])}"/>',
            indent,
        )

    # ---- các phần thân ----
    def build_header(self):
        ctrl = self.geom["control"]
        self.add('<?xml version="1.0" encoding="utf-8"?>')
        self.add()
        self.add('<!--')
        self.add(f'  RX238 17 DOF - FILE SINH TU DONG. KHONG SUA TAY.')
        self.add(f'  Nguon: {rel(CALIB_PATH)} + {rel(GEOM_PATH)}')
        self.add(f'  Sua geometry roi chay lai: python {rel(Path(__file__))}')
        self.add('-->')
        self.add('<mujoco model="rx238_humanoid">')
        self.add(f'  <compiler angle="radian" autolimits="true"/>')
        self.add()
        self.add('  <option timestep="{:.4f}" gravity="0 0 -9.81" integrator="implicitfast"'.format(ctrl["timestep"]))
        self.add('          cone="elliptic" impratio="10" iterations="50" ls_iterations="20">')
        self.add('    <flag multiccd="enable"/>')
        self.add('  </option>')
        self.add()
        self.add(f'  <size njmax="600" nconmax="200"/>')
        self.add()
        self.add('  <default>')
        self.add('    <joint armature="0.01" damping="0.6" frictionloss="0.05"/>')
        self.add('    <geom condim="3" friction="1 0.005 0.0001" solimp="0.9 0.95 0.001" solref="0.02 1"/>')
        self.add('    <position ctrllimited="true" forcelimited="true"/>')
        self.add('  </default>')
        self.add()
        self.add('  <asset>')
        self.add('    <texture type="skybox" builtin="gradient" rgb1="0.35 0.45 0.60" rgb2="0.10 0.10 0.15" width="512" height="512"/>')
        self.add('    <texture name="texplane" type="2d" builtin="checker" rgb1="0.30 0.32 0.35" rgb2="0.22 0.24 0.27" width="512" height="512"/>')
        self.add('    <material name="matplane" texture="texplane" texrepeat="8 8" reflectance="0.05"/>')
        self.add('    <material name="mat_shell" rgba="0.85 0.87 0.90 1"/>')
        self.add('    <material name="mat_torso" rgba="0.20 0.42 0.80 1"/>')
        self.add('    <material name="mat_limb" rgba="0.75 0.78 0.84 1"/>')
        self.add('    <material name="mat_foot" rgba="0.25 0.25 0.28 1"/>')
        self.add('    <material name="mat_bracket" rgba="0.45 0.48 0.52 1"/>')
        self.add('  </asset>')
        self.add()
        self.add('  <worldbody>')
        self.add('    <geom name="floor" type="plane" size="4 4 0.1" material="matplane"/>')
        self.add('    <light name="key" directional="true" diffuse="0.75 0.75 0.75" specular="0.25 0.25 0.25" pos="0.5 -0.6 1.5" dir="-0.3 0.4 -1"/>')
        self.add('    <light name="fill" directional="true" diffuse="0.35 0.35 0.35" pos="-0.6 0.5 1.0" dir="0.4 -0.3 -1"/>')
        self.add()

    # ---- dựng toàn bộ ----
    def build(self):
        self.build_header()
        self._build_robot()
        self.add('  </worldbody>')
        self.add()
        self._build_actuators()
        self._build_sensors()
        self.add('</mujoco>')
        return "\n".join(self.lines) + "\n"

    def _build_robot(self):
        s = self.geom["segments"]
        g = self.geom["geoms"]
        m = self.geom["masses"]
        ms = self.geom["robot"]["mass_scale"]
        st = self.geom["robot"]["stance"]
        r = g["radius"]
        z = self.z

        hip_z = z["hip"]

        # Toàn bộ cây robot nằm trong <worldbody> -> thụt lề thêm 1 mức.
        self.base = 1
        self.add('  <!-- ===== THAN ===== -->')
        self.add(f'  <body name="torso" pos="0 0 {fmt(hip_z)}">')
        self.add('    <freejoint name="root"/>')
        tw = g.get("torso", {}).get("width", 0.090)
        td = g.get("torso", {}).get("depth", 0.052)
        th = s["torso"]
        it = inertia_box(m["torso"] * ms, td, tw, th)
        self.add(f'    <inertial pos="0 0 {fmt(th / 2.0)}" mass="{fmt(m["torso"] * ms)}" '
                 f'diaginertia="{fmt(it[0])} {fmt(it[1])} {fmt(it[2])}"/>', 2)
        self.add(f'    <geom name="torso_geom" type="box" pos="0 0 {fmt(th / 2.0)}" '
                 f'size="{fmt(td / 2.0)} {fmt(tw / 2.0)} {fmt(th / 2.0)}" material="mat_torso"/>', 2)

        # ---- dau ----
        imu = self.geom["imu"]
        if imu["enabled"]:
            site_quat = "0 1 0 0" if imu["z_axis"] == "down" else "1 0 0 0"
            self.add(f'    <site name="imu_site" pos="{vec3(imu["pos"])}" quat="{site_quat}" '
                     f'type="sphere" size="0.006" rgba="0 0 1 0.35"/>', 2)

        cam = self.geom["camera"]
        head_dz = s["torso"] + s["neck"]
        head_box = g.get("head_box")
        self.add(f'    <body name="head" pos="0 0 {fmt(head_dz)}">', 2)
        if head_box:
            hd, hw, hh = head_box
            self.inertial_box(m["head"] * ms, (hd, hw, hh), (0, 0, s["head_offset"]), 3)
        else:
            self.inertial_sphere(m["head"] * ms, g["head_radius"], (0, 0, s["head_offset"]), 3)
        self.joint_xml("neck_yaw", 3)
        if head_box:
            hd, hw, hh = head_box
            self.add(f'      <geom name="head_geom" type="box" pos="0 0 {fmt(s["head_offset"])}" '
                     f'size="{fmt(hd / 2.0)} {fmt(hw / 2.0)} {fmt(hh / 2.0)}" material="mat_shell"/>', 3)
        else:
            self.add(f'      <geom name="head_geom" type="sphere" pos="0 0 {fmt(s["head_offset"])}" '
                     f'size="{fmt(g["head_radius"])}" material="mat_shell"/>', 3)
        if cam["enabled"]:
            xy = "" if cam["look"] == "down" else ' xyaxes="0 -1 0 0 0 1"'
            self.add(f'      <camera name="head_cam" pos="{vec3(cam["pos"])}"{xy} '
                     f'fovy="{fmt(cam["fovy_deg"])}"/>', 3)
        self.add('    </body>', 2)

        # ---- tay ----
        for side in (1, -1):
            self._build_arm(side, hip_z)

        # ---- chan ----
        for side in (1, -1):
            self._build_leg(side, hip_z)

        self.add('  </body>', 1)
        self.base = 0
        self.add()

    def _build_arm(self, side, hip_z):
        s = self.geom["segments"]
        g = self.geom["geoms"]
        m = self.geom["masses"]
        ms = self.geom["robot"]["mass_scale"]
        st = self.geom["robot"]["stance"]
        r = g["radius"]
        nm = side_name(side)

        self.add(f'    <!-- ===== TAY {nm.upper()} ===== -->')
        # 1. Khớp vai 1 (shoulder_pitch): vung tay truoc/sau quanh truc Y.
        # Gan tai VACH BEN THAN (y=+-68mm), khong phai tam bap tay.
        mount_y = st.get("shoulder_mount_y", st["shoulder"] / 2.0)
        self.add(f'    <body name="shoulder_{nm}" pos="0 {fmt(side * mount_y)} {fmt(s["torso"])}">', 2)
        sm_sh = m["upper_arm"] * ms * 0.35
        self.inertial_sphere(sm_sh, r["connector"], (0, 0, 0), 3)
        self.add(f'      <geom name="shoulder_{nm}_geom" type="sphere" size="{fmt(r["connector"])}" '
                 f'material="mat_bracket"/>', 3)
        # 2 ben vai lap doi nghich nhau quanh truc Y: left=(0, 1, 0), right=(0, -1, 0)
        self.joint_xml(f"shoulder_pitch_{nm}", 3, axis=(0, side, 0))

        # 2. Ga chu U xanh: day bap tay ra ngoai 22mm + xuong 12mm -> tam bap tay
        # van o y=+-90mm, thap hon truc vai 12mm. Khớp elbow_yaw (khớp 10/11) dat
        # tai dau tren bap tay, KHONG con trung voi shoulder_pitch.
        ua_y = side * 0.022
        ua_z = -0.012
        self.add(f'      <body name="upper_arm_{nm}" pos="0 {fmt(ua_y)} {fmt(ua_z)}">', 3)
        sm_ua = m["upper_arm"] * ms * 0.65
        self.inertial_capsule(sm_ua, r["upper_arm"], (0, 0, 0, 0, 0, -s["upper_arm"]), 4)
        self.add(f'        <geom name="upper_arm_{nm}_geom" type="capsule" '
                 f'fromto="0 0 0 0 0 {fmt(-s["upper_arm"])}" size="{fmt(r["upper_arm"])}" '
                 f'material="mat_limb"/>', 4)
        self.joint_xml(f"elbow_yaw_{nm}", 4)

        # 3. Khớp khuỷu tay (forearm_yaw: khớp số 12/13): gập cẳng tay quanh X
        self.add(f'        <body name="forearm_{nm}" pos="0 0 {fmt(-s["upper_arm"])}">', 4)
        fm = m["forearm"] * ms
        hand_len = s.get("hand", 0.040)
        self.inertial_capsule(fm, r["forearm"], (0, 0, 0, 0, 0, -s["forearm"]), 5)
        self.add(f'          <geom name="forearm_{nm}_geom" type="capsule" '
                 f'fromto="0 0 0 0 0 {fmt(-s["forearm"])}" size="{fmt(r["forearm"])}" '
                 f'material="mat_limb"/>', 5)
        self.joint_xml(f"forearm_yaw_{nm}", 5)

        # 4. Bàn tay CỐ ĐỊNH LIỀN CẲNG TAY (cổ tay không có khớp xoay)
        self.add(f'          <geom name="hand_{nm}_geom" type="box" pos="0 0 {fmt(-s["forearm"] - hand_len / 2.0)}" '
                 f'quat="0.707107 0 0 {fmt(-side * 0.707107)}" '
                 f'size="0.006 0.018 {fmt(hand_len / 2.0)}" material="mat_shell"/>', 5)
        self.add(f'          <site name="palm_{nm}_site" type="box" '
                 f'pos="0 {fmt(-side * 0.0061)} {fmt(-s["forearm"] - hand_len / 2.0)}" '
                 f'size="0.014 0.0002 {fmt(hand_len * 0.4)}" rgba="0.45 0.48 0.52 1"/>', 5)
        self.add('        </body>', 4)
        self.add('      </body>', 3)
        self.add('    </body>', 2)

    def _build_leg(self, side, hip_z):
        s = self.geom["segments"]
        g = self.geom["geoms"]
        m = self.geom["masses"]
        ms = self.geom["robot"]["mass_scale"]
        st = self.geom["robot"]["stance"]
        r = g["radius"]
        f = g["foot"]
        nm = side_name(side)
        hip_b = s.get("hip_bracket", 0.040)
        hm = m.get("hip", 0.05) * ms

        self.add(f'    <!-- ===== CHAN {nm.upper()} ===== -->')
        # Hip yaw at torso bottom
        self.add(f'    <body name="hip_{nm}" pos="0 {fmt(side * st["hip"] / 2.0)} 0">', 2)
        ihp = inertia_capsule(hm, r["connector"], hip_b)
        self.add(f'      <inertial pos="0 0 {fmt(-hip_b / 2.0)}" mass="{fmt(hm)}" '
                 f'diaginertia="{fmt(ihp[0])} {fmt(ihp[1])} {fmt(ihp[2])}"/>', 3)
        # Góc dương = dạng chân ra ngoài (trái: +Y, phải: -Y)
        self.joint_xml(f"hip_yaw_{nm}", 3, axis=(side, 0, 0))
        self.add(f'      <geom name="hip_{nm}_geom" type="capsule" '
                 f'fromto="0 0 0 0 0 {fmt(-hip_b)}" size="{fmt(r["connector"])}" '
                 f'material="mat_bracket"/>', 3)

        # Thigh (hip pitch) — cum goi chu ">" co dinh 90 do tai tam op xanh (nho ve truoc +X)
        kv_x = float(s.get("knee_v_offset_x", 0.0))
        th_len = s["thigh"]
        self.add(f'      <body name="thigh_{nm}" pos="0 0 {fmt(-hip_b)}">', 3)
        if kv_x > 1e-6:
            mid_z = -th_len / 2.0
            # CoM of the 90-deg V-bracket + 2 servos + blue shield sits forward (+X)
            ith = inertia_capsule(m["thigh"] * ms, r["thigh"], th_len)
            self.add(f'        <inertial pos="{fmt(kv_x * 0.55)} 0 {fmt(mid_z)}" mass="{fmt(m["thigh"] * ms)}" '
                     f'diaginertia="{fmt(ith[0])} {fmt(ith[1])} {fmt(ith[2])}"/>', 4)
            self.add(f'        <geom name="thigh_{nm}_upper_geom" type="capsule" '
                     f'fromto="0 0 0 {fmt(kv_x)} 0 {fmt(mid_z)}" size="{fmt(r["thigh"] * 0.85)}" '
                     f'material="mat_bracket"/>', 4)
            self.add(f'        <geom name="thigh_{nm}_lower_geom" type="capsule" '
                     f'fromto="{fmt(kv_x)} 0 {fmt(mid_z)} 0 0 {fmt(-th_len)}" size="{fmt(r["thigh"] * 0.85)}" '
                     f'material="mat_bracket"/>', 4)
            self.add(f'        <geom name="knee_shield_{nm}_geom" type="box" '
                     f'pos="{fmt(kv_x + 0.004)} 0 {fmt(mid_z)}" size="0.004 0.022 0.022" '
                     f'material="mat_torso"/>', 4)
        else:
            self.inertial_capsule(m["thigh"] * ms, r["thigh"], (0, 0, 0, 0, 0, -th_len), 4)
            self.add(f'        <geom name="thigh_{nm}_geom" type="capsule" '
                     f'fromto="0 0 0 0 0 {fmt(-th_len)}" size="{fmt(r["thigh"])}" '
                     f'material="mat_torso"/>', 4)
        self.joint_xml(f"hip_pitch_{nm}", 4)

        # Shank (knee pitch)
        self.add(f'        <body name="shank_{nm}" pos="0 0 {fmt(-s["thigh"])}">', 4)
        sm = m["shank"] * ms
        self.inertial_capsule(sm * SHANK_SPLIT, r["shank"], (0, 0, 0, 0, 0, -s["shank"]), 5)
        self.add(f'          <geom name="shank_{nm}_geom" type="capsule" '
                 f'fromto="0 0 0 0 0 {fmt(-s["shank"])}" size="{fmt(r["shank"])}" '
                 f'material="mat_limb"/>', 5)
        self.joint_xml(f"knee_pitch_{nm}", 5)

        # Ankle (ankle pitch)
        self.add(f'          <body name="ankle_{nm}" pos="0 0 {fmt(-s["shank"])}">', 5)
        self.inertial_sphere(sm * (1.0 - SHANK_SPLIT), r["connector"], (0, 0, 0), 6)
        self.add(f'            <geom name="ankle_{nm}_geom" type="sphere" size="{fmt(r["connector"])}" '
                 f'material="mat_foot"/>', 6)
        self.joint_xml(f"ankle_pitch_{nm}", 6)

        # Sole / foot plate (ankle roll). offset_y_outward: 2 mep trong sat nhau,
        # duoi servo MG995 nho ra mep ngoai -> chinh tam de chan ra ngoai 6mm.
        fx = f.get("offset_x", 0.0)
        fy = side * f.get("offset_y_outward", 0.0)
        self.add(f'            <body name="sole_{nm}" pos="0 0 {fmt(-s["sole"])}">', 6)
        self.inertial_box(m["foot"] * ms, (f["length"], f["width"], f["height"]),
                          (fx, fy, -f["height"] / 2.0), 7)
        self.add(f'              <geom name="sole_{nm}_geom" type="box" pos="{fmt(fx)} {fmt(fy)} {fmt(-f["height"] / 2.0)}" '
                 f'size="{fmt(f["length"] / 2.0)} {fmt(f["width"] / 2.0)} {fmt(f["height"] / 2.0)}" '
                 f'material="mat_foot" friction="2.2 0.02 0.002"/>', 7)
        self.joint_xml(f"ankle_roll_{nm}", 7)
        self.add('            </body>', 6)
        self.add('          </body>', 5)
        self.add('        </body>', 4)
        self.add('      </body>', 3)
        self.add('    </body>', 2)

    def _build_actuators(self):
        kp = self.geom["servo_kp"]
        self.add('  <!-- ===== ACTUATOR: thu tu khop 0..16 theo calib_17dof.json ===== -->')
        self.add('  <actuator>')
        for j in self.calib["joints"]:
            name = j["name"]
            fam = _family_of(name)
            grp = GROUP_OF[fam]
            lo, hi = self.ranges[name]
            kpv = kp[grp]
            fmax = GROUP_FORCE[grp]
            self.add(
                f'    <position name="{name}" joint="{name}" kp="{fmt(kpv)}" '
                f'ctrlrange="{fmt(lo)} {fmt(hi)}" forcerange="{fmt(-fmax)} {fmt(fmax)}"/>'
            )
        self.add('  </actuator>')
        self.add()

    def _build_sensors(self):
        imu = self.geom["imu"]
        self.add('  <sensor>')
        if imu["enabled"]:
            self.add('    <framequat name="imu_quat" objtype="site" objname="imu_site"/>')
            self.add('    <gyro name="imu_gyro" site="imu_site"/>')
            self.add('    <accelerometer name="imu_accel" site="imu_site"/>')
            self.add('    <framelinvel name="imu_linvel" objtype="site" objname="imu_site"/>')
        for j in self.calib["joints"]:
            self.add(f'    <jointpos name="{j["name"]}_pos" joint="{j["name"]}"/>')
            self.add(f'    <jointvel name="{j["name"]}_vel" joint="{j["name"]}"/>')
        self.add('  </sensor>')
        self.add()


def side_name(side):
    return "left" if side > 0 else "right"


# ---------------------------------------------------------------- báo cáo
def report(calib, geom, builder):
    out = []
    z = builder.z
    out.append("")
    out.append("=" * 68)
    out.append("  RX238 17 DOF - bao cao sinh MJCF")
    out.append("=" * 68)

    out.append("")
    out.append("  CHIEU CAO THAT (ground -> dinh dau)")
    for key in ("ankle_roll", "ankle_pitch", "knee_pitch", "hip_pitch", "hip", "shoulder",
                "neck_yaw", "head_center", "head_top"):
        if key in z:
            out.append(f"    {key:<12} z = {z[key]:.3f} m")
    declared = geom["robot"]["height"]
    total = z["head_top"]
    flag = "OK" if abs(total - declared) < 1e-6 else "KHONG KHOP"
    out.append(f"    -> tong {total:.3f} m | khai bao {declared:.3f} m  [{flag}]")

    ms = geom["robot"]["mass_scale"]
    m = geom["masses"]
    parts = [
        ("torso", 1, m["torso"]),
        ("head", 1, m["head"]),
        ("hip", 2, m.get("hip", 0.05)),
        ("thigh", 2, m["thigh"]),
        ("shank", 2, m["shank"] * SHANK_SPLIT),
        ("ankle", 2, m["shank"] * (1.0 - SHANK_SPLIT)),
        ("upper_arm", 2, m["upper_arm"]),
        ("forearm", 2, m["forearm"] * FOREARM_SPLIT),
        ("hand", 2, m["forearm"] * (1.0 - FOREARM_SPLIT)),
        ("sole/foot", 2, m["foot"]),
    ]
    total_m = sum(n * v for _, n, v in parts) * ms
    out.append("")
    out.append("  KHOI LUONG (kg, truong hop doc = tong 1 ben x so ban)")
    for name, n, v in parts:
        out.append(f"    {name:<12} x{n}  {v * ms:6.3f}      = {n * v * ms:6.3f}")
    servo_m = 16 * geom["servo"]["MG995"]["mass"] + geom["servo"]["MG90"]["mass"]
    out.append(f"    {'':<12}   {'':6}  {'':8}      ---------")
    out.append(f"    TONG ROBOT                          {total_m:6.3f}")
    out.append(f"    (trong do servo 17 cai: {servo_m:.3f} kg)")
    declared_m = sum([m["torso"], m["head"], 2 * m.get("hip", 0.05), 2 * m["thigh"], 2 * m["shank"],
                      2 * m["upper_arm"], 2 * m["forearm"], 2 * m["foot"]]) * ms
    if abs(total_m - declared_m) > 1e-9:
        out.append(f"    [!] tong {total_m:.3f} != khai bao {declared_m:.3f} kg")

    out.append("")
    out.append("  KHOI HAN CO KHOI (gioi han thuc te, khong lay tu pulse)")
    for fam in ("ankle_roll", "ankle_pitch", "knee_pitch", "hip_pitch", "hip_yaw",
                "shoulder_pitch", "elbow_yaw", "forearm_yaw", "neck_yaw"):
        lo, hi = geom["joint_ranges_deg"][fam]
        out.append(f"    {fam:<16} [{lo:>6.1f}, {hi:>6.1f}] do")

    # --- cảnh báo ---
    warnings = []
    freq = calib["pwm_frequency"]
    us_per_tick = 20000.0 / 4096.0
    over = []
    for j in calib["joints"]:
        us = j["pulse_max"] * us_per_tick
        if us > 2000.0:
            over.append((j["name"], j["pulse_max"], us))
    if over:
        warnings.append(
            f"{len(over)}/17 khop co pulse_max > 2000 us (vuot spec MG995). "
            f"Vi du: {over[0][0]} = {over[0][1]} tick = {over[0][2]:.0f} us."
        )
        warnings.append(
            "  -> pulse_min/max la CLAM PHAN MEM, khong phai gioi han co khoi. "
            "Dung joint_ranges_deg trong geometry.json."
        )
    bad = [j["name"] for j in calib["joints"]
           if not (j["pulse_min"] <= j["pulse_home"] <= j["pulse_max"])]
    for name in bad:
        warnings.append(f"{name}: pulse_home={375} nam ngoai [pulse_min, pulse_max] - mapping 1 chieu khong hop le.")
    home_us = calib["joints"][0]["pulse_home"] * us_per_tick
    warnings.append(
        f"pulse_home = {calib['joints'][0]['pulse_home']} tick = {home_us:.0f} us "
        f"(khong phai 1500 us). Co the servo thuc su co lech co khoi."
    )
    warnings.append(
        "Chua xac nhan dau accel MPU6050. Test 30 giay: dat IMU nằm phang Z len, doc raw, "
        "raw/8192 = +1.0g hay -1.0g? Sua imu.z_axis trong geometry.json neu can."
    )
    warnings.append(
        "pulse_dir deu = +1 chua kiem chung. Khi sim mo, kéo slider va doi chieu "
        "bang muc hien thi trong rx238_view.py."
    )

    out.append("")
    out.append("  CANH BAO")
    for w in warnings:
        out.append(f"    [!] {w}")

    out.append("")
    out.append("  DIEM KHUONG CHIEU (tick -> us o 50 Hz)")
    out.append(f"    1 tick = {us_per_tick:.4f} us")
    out.append(f"    pulse_home 375 = {375 * us_per_tick:.0f} us")
    out.append("")
    out.append("=" * 68)
    return "\n".join(out)


# ---------------------------------------------------------------- main
def main():
    # Console Windows mac dinh la cp1252 -> khong in duoc tieng Viet co dau.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    try:
        calib, geom = load_inputs()
    except FileNotFoundError as e:
        print(f"Loi: khong tim thay {e.filename}", file=sys.stderr)
        return 1

    if calib["dof"] != 17:
        print(f"Loi: calib dof = {calib['dof']}, mong doi 17", file=sys.stderr)
        return 1
    if len(calib["joints"]) != 17:
        print(f"Loi: calib co {len(calib['joints'])} khop, mong doi 17", file=sys.stderr)
        return 1

    builder = MjcfBuilder(calib, geom)
    xml = builder.build()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(xml)

    print(report(calib, geom, builder))
    print(f"  Da ghi: {rel(OUT_PATH)}  ({len(xml.splitlines())} dong)")
    print(f"  Xem:    python features/simulation/rx238_view.py")
    print("=" * 68)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
