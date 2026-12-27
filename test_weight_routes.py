import unittest
from unittest.mock import patch
from scripts.weight_routes import pairs, routes


class TestWeightRoutes(unittest.TestCase):
    def test_decoders(self):
        self.assertEqual(pairs("light"), {"p_light":"p_both", "q_light":"q_both"})
        self.assertEqual(pairs("edge_kd"), {"p_edge_kd":"p_all", "q_edge_kd":"q_all"})

    def test_reject_changed_settings(self):
        for invalid in (("adapt_query","both",.1,"1.5e-6"), ("adapt","both",.2,"1.5e-6"),
                        ("adapt","all",.1,"1.5e-6"), ("adapt","both",.1,"5e-6")):
            with patch.dict(routes.trial.map_joint.JOBS, {"p_light":invalid}):
                with self.assertRaises(ValueError):
                    pairs("light")

    def test_unsupported(self):
        with self.assertRaises(KeyError):
            pairs("visual_kd")
