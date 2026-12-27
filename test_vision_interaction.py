import unittest

import numpy as np

from scripts.vision_interaction import by_pair, contrasts, land


class TestInteraction(unittest.TestCase):
    def test_sign_and_scale(self):
        x = np.tile([.20, .24, .50, .53], (3, 1))
        c = contrasts(x)
        np.testing.assert_allclose(c["interaction"], [-1]*3)
        np.testing.assert_allclose(contrasts(x[:, [2, 3, 0, 1]])["interaction"], [1]*3)

    def test_common_draws(self):
        x = np.asarray([[.5, .5, .5, .5], [.2, .8, .1, .7], [.8, .2, .7, .1]])
        np.testing.assert_allclose(contrasts(x)["interaction"], 0, atol=1e-10)
        with self.assertRaises(ValueError):
            contrasts(x[:, :3])

    def test_ratio_of_sums(self):
        data = np.asarray([[[1, 0, 0, 1, 10]]*4, [[v, 0, 9-v, 9, 10] for v in (2, 5, 3, 4)]])
        c = by_pair(data, 99)
        np.testing.assert_allclose(c["interaction"][0], -20)
        np.testing.assert_allclose(c["low"][0], 30)
        data[1, 3, 3] += 1
        with self.assertRaises(ValueError):
            by_pair(data, 99)

    def test_land_and_edge(self):
        jobs = list("abcd")
        data = {k:{g:{"x":[t, 0, 10-t, t, 10, t, 10]} for g in (1, 2)}
                for k, t in zip(jobs, [6, 5, 7, 8])}
        c = land(data, jobs, ["x"], 100)
        for field in ("macro", "edge"):
            np.testing.assert_allclose(c[field]["interaction"], [20]*3)
        data["b"][2]["x"][2] = 0
        with self.assertRaises(ValueError):
            land(data, jobs, ["x"], 100)

    def test_missing_group(self):
        with self.assertRaises(ValueError):
            land({"a":{1:{}, 2:{}}, "b":{}}, list("abcd"), ["x"], 50)


if __name__ == "__main__":
    unittest.main()
