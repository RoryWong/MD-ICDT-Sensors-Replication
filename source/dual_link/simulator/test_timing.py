"""Timing regressions for outage boundaries, loss thresholds and handovers."""

import unittest

import numpy as np

from engine import Accounting, EventEnvironment, Timeline, evaluate_segments
from physics import HERE, NETWORK_LABELS, Physics, environment_panel, load, simulator_config
from reward_function import RewardCalculator, ServiceType
from scoring_rule_v5 import score_v5_from_breakdown


class TimingCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = {**load(HERE / "protocol.json"), "duration_s": 4}
        panel = environment_panel(cls.protocol)
        cls.item = {**next(x for x in panel if x["service_type"] == "voice_call" and x["business_schedule"] == "fixed"),
                    "initial_network": "LTE"}
        cls.names = {tuple(cls.item["intent"]): "voice_call"}

    def timeline(self, pulses):
        raw = np.tile([10., 5., 0., 20., -70., 1.], (3, 5, 1))
        p = Physics(4, 2, raw, [{}, {}, {}], [], [], pulses, 0., 0.)
        return Timeline(p, self.item, self.names, self.protocol, .125)

    def test_substep_and_cross_boundary_outages(self):
        for start, stop in ((.6, 1.4), (1.8, 2.6)):
            timeline = self.timeline([(start, stop, 0)])
            ledger = Accounting(timeline)
            for left, right in ((0, 2), (2, 4)):
                for part in timeline.parts("LTE", False, left, right):
                    ledger.log(*part, "LTE")
            row = ledger.summary()["voice_call"]
            self.assertAlmostEqual(row["outage_s"], .8)
            self.assertAlmostEqual(row["excess_s"], .3)
            self.assertEqual(row["exceed_events"], 1)
            self.assertAlmostEqual(row["exposure_s"], 4.)
            self.assertEqual(row["physical_events"], 1)

    def test_exact_plr_crossing(self):
        calc = RewardCalculator(ServiceType.VOICE_CALL)
        left = np.asarray([[10., 5., .9, 20., -70., 1.]])
        right = np.asarray([[10., 5., 1.2, 20., -70., 1.]])
        actual = evaluate_segments(np.asarray([0., 1.]), left, right, calc, "LTE")
        self.assertAlmostEqual(sum((b-a)*s for a,b,s,*_ in actual), 2/3)

    def test_reward_density_matches_original(self):
        for service in ServiceType:
            calc = RewardCalculator(service)
            samples = [[10,50,.02,20,-85,1], [1,100,.01,20,-85,1],
                       [.05,1000,.9,10,-95,1], [.0,5000,1.,-40,-170,0]]
            for sample in samples:
                q = np.asarray([sample], dtype=float)
                calculated = evaluate_segments(np.asarray([0., 2.]), q, q, calc, "LTE")[0]
                response = calc.calculate_reward_breakdown(dict(zip(("throughput_mbps", "latency_ms", "packet_loss_rate", "snr_db", "rssi_dbm", "availability"), sample)), "LTE")
                self.assertAlmostEqual(calculated[5], response["total"])
                self.assertAlmostEqual(calculated[6], score_v5_from_breakdown(response, calc.weights["cost"]))

    def handover_env(self, pulses):
        _, cfg = simulator_config(self.item, 4)
        cfg.min_dwell_steps = 0
        cfg.handover_delay_steps["LTE"]["SAT_LEO"] = 1
        cfg.handover_failure_prob = 0.
        env = EventEnvironment(cfg, self.timeline(pulses))
        env.reset()
        return env

    def test_source_serves_until_target_is_ready(self):
        env = self.handover_env([])
        env.step(NETWORK_LABELS.index("SAT_LEO"))
        self.assertEqual(env.last_service, [("LTE", False, 0, 2)])
        self.assertEqual(env.completions, 1)
        self.assertEqual(env.connected_since, 2.)
        env.step(NETWORK_LABELS.index("SAT_LEO"))
        self.assertEqual(env.last_service, [("SAT_LEO", False, 2, 4)])

    def test_target_unavailable_at_completion_keeps_source(self):
        env = self.handover_env([(1.9, 2.1, NETWORK_LABELS.index("SAT_LEO"))])
        env.step(NETWORK_LABELS.index("SAT_LEO"))
        self.assertEqual(env.failed, 1)
        self.assertEqual(env.establishment_failures, 1)
        self.assertEqual(env.completions, 0)
        self.assertEqual(env.connected_since, 0.)
        self.assertIsNone(env.handover_end)
        env.step(NETWORK_LABELS.index("LTE"))
        self.assertEqual(env.last_service, [("LTE", False, 2, 4)])
        self.assertEqual(env.account.summary()["all"]["outage_s"], 0.)

    def test_source_outage_during_preparation_is_counted(self):
        env = self.handover_env([(1.25, 2.75, NETWORK_LABELS.index("LTE"))])
        env.step(NETWORK_LABELS.index("SAT_LEO"))
        env.step(NETWORK_LABELS.index("SAT_LEO"))
        self.assertEqual(env.completions, 1)
        self.assertAlmostEqual(env.account.summary()["all"]["outage_s"], .75)

    def test_measurement_is_causal(self):
        _, cfg = simulator_config(self.item, 4)
        env = EventEnvironment(cfg, self.timeline([(1.9, 2.1, 0)]))
        env.reset()
        before = env.observed_qos["LTE"]["availability"]
        env.step(0)
        self.assertEqual(env.observed_qos["LTE"]["availability"], before)
        self.assertEqual(env.true_qos["LTE"]["availability"], 0.)
        delivery, sampled, measurement = env._measurement_queues["LTE"][-1]
        self.assertEqual((delivery, sampled), (1+cfg.measurement_delay_steps, 1))
        self.assertEqual(measurement["availability"], 0.)
        self.assertAlmostEqual(env._service_gap_s, .1)


if __name__ == "__main__":
    unittest.main()
