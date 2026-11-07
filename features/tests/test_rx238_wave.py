import unittest

import mujoco
import numpy as np

from features.simulation.rx238_interactive_benchmark import RX238MotionGenerator
from features.simulation.rx238_sim import Rx238Sim


class WaveTrajectoryTest(unittest.TestCase):
    def test_right_hand_moves_outward_throughout_wave(self):
        sim = Rx238Sim(imu_mode="perfect")
        try:
            trajectory = RX238MotionGenerator(sim).generate_wave()
            shoulder_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "shoulder_right")
            torso_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
            hand_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "hand_right_geom")
            offsets = []
            for target, root_delta in trajectory:
                self.assertIsNone(root_delta)
                sim.data.qpos[sim.qpos_adr] = target
                mujoco.mj_forward(sim.model, sim.data)
                rotation = sim.data.xmat[torso_id].reshape(3, 3)
                offset = rotation.T @ (sim.data.geom_xpos[hand_id] - sim.data.xpos[shoulder_id])
                offsets.append(offset[1])

            self.assertLess(max(offsets), 1e-10)
            self.assertLess(min(offsets), -0.1)
            self.assertGreater(np.ptp(offsets[len(offsets) // 4:3 * len(offsets) // 4]), 0.01)
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
