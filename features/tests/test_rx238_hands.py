import unittest

import mujoco
import numpy as np

from features.firmware.tools.gen_mjcf import MjcfBuilder, load_inputs
from features.simulation.rx238_sim import DEFAULT_MODEL, Rx238Sim


class HandOrientationTest(unittest.TestCase):
    def test_palms_face_inward_in_home_pose(self):
        sim = Rx238Sim(imu_mode="perfect")
        try:
            torso = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
            for name, inward_y in (("left", -1.0), ("right", 1.0)):
                with self.subTest(hand=name):
                    geom = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, f"hand_{name}_geom")
                    site = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_SITE, f"palm_{name}_site")
                    self.assertGreaterEqual(geom, 0)
                    self.assertGreaterEqual(site, 0)
                    torso_rotation = sim.data.xmat[torso].reshape(3, 3)
                    hand_rotation = sim.data.geom_xmat[geom].reshape(3, 3)
                    palm_normal = torso_rotation.T @ hand_rotation[:, 0]
                    marker_offset = torso_rotation.T @ (sim.data.site_xpos[site] - sim.data.geom_xpos[geom])
                    np.testing.assert_allclose(palm_normal, [0, inward_y, 0], atol=1e-6)
                    self.assertGreater(marker_offset[1] * inward_y, 0)
        finally:
            sim.close()

    def test_generator_produces_matching_hand_geometry(self):
        calib, geometry = load_inputs()
        generated = MjcfBuilder(calib, geometry).build()
        model = DEFAULT_MODEL.read_text(encoding="utf-8")
        for line in generated.splitlines():
            if 'name="hand_' in line or 'name="palm_' in line:
                self.assertIn(line, model)


if __name__ == "__main__":
    unittest.main()
