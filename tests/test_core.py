import math
import random
import unittest

from statetier_lab.core import (
    flip_prob, fro, make_stream, memory_length, output_rel_err, quantize,
    rel_err, resting_error, run_regime, running_error_var, slots_gain,
)


def stream(seed=0, steps=400, dk=16, dv=16, **kw):
    return make_stream(random.Random(seed), steps, dk, dv, **kw)


class TestQuantize(unittest.TestCase):
    def test_exact_when_huge_bits(self):
        ks, vs, qs = stream()
        S, _, _ = run_regime(0.9, ks, vs, qs, "exact")
        Q = quantize(S, 24, "value")
        self.assertLess(rel_err(Q, S), 1e-5)

    def test_one_bit_still_bounded(self):
        ks, vs, qs = stream()
        S, _, _ = run_regime(0.9, ks, vs, qs, "exact")
        Q = quantize(S, 2, "value")
        self.assertLess(rel_err(Q, S), 0.6)

    def test_value_axis_protects_small_channels(self):
        # One huge value channel: global scale crushes the rest, value-axis
        # per-channel scale does not.
        ks, vs, qs = stream(outlier_val=50.0)
        S, _, _ = run_regime(0.9, ks, vs, qs, "exact")
        ev = rel_err(quantize(S, 8, "value"), S)
        eg = rel_err(quantize(S, 8, "global"), S)
        self.assertLess(ev, eg)

    def test_key_axis_protects_small_rows(self):
        ks, vs, qs = stream(outlier_key=50.0)
        S, _, _ = run_regime(0.9, ks, vs, qs, "exact")
        ek = rel_err(quantize(S, 8, "key"), S)
        eg = rel_err(quantize(S, 8, "global"), S)
        self.assertLess(ek, eg)


class TestRegimes(unittest.TestCase):
    def test_resting_beats_running_long_memory(self):
        ks, vs, qs = stream(steps=800)
        _, ref, ref_states = run_regime(0.99, ks, vs, qs, "exact")
        _, run_out, _ = run_regime(0.99, ks, vs, qs, "running", bits=8)
        _, rest_out, _ = run_regime(0.99, ks, vs, qs, "resting", bits=8,
                                    snapshot_at=400)
        self.assertLess(output_rel_err(rest_out[400:], ref[400:]),
                        output_rel_err(run_out[400:], ref[400:]))

    def test_running_error_grows_with_rho(self):
        errs = []
        for rho in (0.5, 0.9, 0.99):
            ks, vs, qs = stream(steps=800)
            _, ref, _ = run_regime(rho, ks, vs, qs, "exact")
            _, out, _ = run_regime(rho, ks, vs, qs, "running", bits=8)
            errs.append(output_rel_err(out[400:], ref[400:]))
        self.assertLess(errs[0], errs[1])
        self.assertLess(errs[1], errs[2])

    def test_resting_error_decays(self):
        ks, vs, qs = stream(steps=800)
        _, _, ref_states = run_regime(0.9, ks, vs, qs, "exact")
        _, _, states = run_regime(0.9, ks, vs, qs, "resting", bits=4,
                                  snapshot_at=400)
        e_early = rel_err(states[401], ref_states[401])
        e_late = rel_err(states[700], ref_states[700])
        self.assertLess(e_late, e_early * 0.5)

    def test_resting_decay_matches_rho_power(self):
        # State error norm should shrink by ~rho per exact step.
        ks, vs, qs = stream(steps=600)
        _, _, ref_states = run_regime(0.95, ks, vs, qs, "exact")
        _, _, states = run_regime(0.95, ks, vs, qs, "resting", bits=4,
                                  snapshot_at=300)
        def err(t):
            return math.sqrt(sum((states[t][i][j] - ref_states[t][i][j]) ** 2
                                 for i in range(16) for j in range(16)))
        ratio = err(340) / err(300)
        self.assertAlmostEqual(ratio, 0.95 ** 40, delta=0.02)

    def test_more_bits_less_running_error(self):
        ks, vs, qs = stream(steps=800)
        _, ref, _ = run_regime(0.99, ks, vs, qs, "exact")
        errs = []
        for bits in (4, 6, 8):
            _, out, _ = run_regime(0.99, ks, vs, qs, "running", bits=bits)
            errs.append(output_rel_err(out[400:], ref[400:]))
        self.assertLess(errs[2], errs[1])
        self.assertLess(errs[1], errs[0])

    def test_repeated_rest_cycles_bounded(self):
        # Snapshot+restore every 50 tokens, exact between: error stays near
        # one-shot level, far below running quantization at same bits.
        ks, vs, qs = stream(steps=1600)
        _, ref, _ = run_regime(0.99, ks, vs, qs, "exact")
        _, cyc, _ = run_regime(0.99, ks, vs, qs, "resting", bits=8,
                               rest_every=50)
        _, run, _ = run_regime(0.99, ks, vs, qs, "running", bits=8)
        self.assertLess(output_rel_err(cyc[800:], ref[800:]),
                        output_rel_err(run[800:], ref[800:]) * 0.5)


class TestAnalytic(unittest.TestCase):
    def test_memory_length(self):
        self.assertAlmostEqual(memory_length(0.99), 100.0)
        self.assertAlmostEqual(memory_length(0.5), 2.0)

    def test_running_var_formula(self):
        self.assertAlmostEqual(running_error_var(0.0, 3.0), 3.0)
        self.assertAlmostEqual(running_error_var(0.99, 1.0),
                               1.0 / (1 - 0.99 ** 2))

    def test_resting_error_formula(self):
        self.assertAlmostEqual(resting_error(0.9, 2.0, 10), 2.0 * 0.9 ** 10)

    def test_slots_gain(self):
        # 4 reserved fp32 slots vs 1 fp32 + 4 int8 checkpoints: 16/8 = 2x.
        self.assertAlmostEqual(slots_gain(4, 4), 2.0)
        self.assertGreater(slots_gain(8, 4), slots_gain(4, 4))

    def test_flip_prob_monotone(self):
        self.assertGreater(flip_prob(1.0), flip_prob(3.0))
        self.assertLess(flip_prob(10.0), 1e-6)


if __name__ == "__main__":
    unittest.main()
