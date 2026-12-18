"""Benchmarks for the StateTier simulation (arXiv:2612.07603).

Run: python3 benchmarks/bench_statetier.py
"""
import math
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from statetier_lab.core import (
    flip_prob, fro, make_stream, memory_length, output_rel_err, quantize,
    rel_err, run_regime, slots_gain,
)

SEEDS = range(4)
DK = DV = 16


def avg(fn):
    vals = [fn(s) for s in SEEDS]
    return sum(vals) / len(vals)


def err_after(rho, mode, bits=8, axis="value", steps=1200, tail=600, **kw):
    def one(seed):
        ks, vs, qs = make_stream(random.Random(seed), steps, DK, DV,
                                 **{k: v for k, v in kw.items()
                                    if k in ("outlier_val", "outlier_key")})
        _, ref, _ = run_regime(rho, ks, vs, qs, "exact")
        _, out, _ = run_regime(rho, ks, vs, qs, mode, bits=bits, axis=axis,
                               **{k: v for k, v in kw.items()
                                  if k in ("snapshot_at", "rest_every", "clip")})
        return output_rel_err(out[-tail:], ref[-tail:])
    return avg(one)


print("== 1. Running vs resting output error vs memory length (int8, value axis) ==")
print(f"{'rho':>6} {'memlen':>7} {'running':>9} {'resting*':>9} {'ratio':>7}")
for rho in (0.5, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999):
    run = err_after(rho, "running")
    rest = err_after(rho, "resting", snapshot_at=600)
    print(f"{rho:>6} {memory_length(rho):>7.0f} {run:>9.4f} {rest:>9.4f} "
          f"{run / rest if rest > 0 else float('inf'):>7.1f}")
print("   *resting: one int8 snapshot at t=600, exact afterwards; error over last 600 tokens")

print("\n== 2. Error trajectory: running saturates, resting decays (rho=0.99, int8) ==")
for t_mark in (650, 700, 800, 1000, 1199):
    def one(seed, t_mark=t_mark):
        ks, vs, qs = make_stream(random.Random(seed), 1200, DK, DV)
        _, _, ref = run_regime(0.99, ks, vs, qs, "exact")
        _, _, run = run_regime(0.99, ks, vs, qs, "running", bits=8)
        _, _, rest = run_regime(0.99, ks, vs, qs, "resting", bits=8,
                                snapshot_at=600)
        return (rel_err(run[t_mark], ref[t_mark]),
                rel_err(rest[t_mark], ref[t_mark]))
    pairs = [one(s) for s in SEEDS]
    r = sum(p[0] for p in pairs) / len(pairs)
    e = sum(p[1] for p in pairs) / len(pairs)
    print(f"  t={t_mark:>5} ({t_mark - 600:>3} tok after snapshot): "
          f"running state err {r:.4f}   resting {e:.5f}")

print("\n== 3. Bits sweep (rho=0.99) ==")
print(f"{'bits':>5} {'running':>9} {'resting':>9}")
for bits in (2, 3, 4, 5, 6, 7, 8):
    print(f"{bits:>5} {err_after(0.99, 'running', bits=bits):>9.4f} "
          f"{err_after(0.99, 'resting', bits=bits, snapshot_at=600):>9.4f}")

print("\n== 4. Quantization axis under outliers (rho=0.99, int8, running) ==")
for name, kw in (("no outlier", {}), ("value ch0 x30", {"outlier_val": 30.0}),
                 ("key row0 x30", {"outlier_key": 30.0}),
                 ("both x30", {"outlier_val": 30.0, "outlier_key": 30.0})):
    row = "  ".join(f"{axis}={err_after(0.99, 'running', axis=axis, **kw):.4f}"
                    for axis in ("value", "key", "global"))
    print(f"  {name:<14} {row}")

print("\n== 5. Repeated rest cycles vs running (rho=0.99, int8) ==")
print(f"  running every token      : {err_after(0.99, 'running'):.4f}")
for K in (1, 2, 5, 10, 25, 50, 100, 250):
    print(f"  snapshot+restore /{K:<4} tok: "
          f"{err_after(0.99, 'resting', rest_every=K):.4f}")

print("\n== 6. Head mix: rho log-uniform in [0.5, 0.999], who owns the error? ==")
rhos = [1.0 - 10 ** (-0.3 - 2.7 * i / 15) for i in range(16)]
run_errs = [err_after(r, "running") for r in rhos]
rest_errs = [err_after(r, "resting", snapshot_at=600) for r in rhos]
tot_run = math.sqrt(sum(e * e for e in run_errs))
tot_rest = math.sqrt(sum(e * e for e in rest_errs))
top4 = math.sqrt(sum(e * e for e in sorted(run_errs)[-4:]))
print(f"  aggregate running err {tot_run:.4f}, resting {tot_rest:.4f}")
print(f"  4 longest-memory heads carry {100 * top4 / tot_run:.0f}% of running error energy")
print(f"  per-head running err: min {min(run_errs):.4f} (rho={rhos[0]:.2f}) "
      f"max {max(run_errs):.4f} (rho={rhos[-1]:.3f})")

print("\n== 7. Bit allocation across heads at fixed average 6 bits (running) ==")
# err ~ C(rho) * 2^-bits measured at 8 bits; search allocations greedily.
base = {r: err_after(r, "running", bits=8) for r in rhos}
def alloc_err(bits_list):
    return math.sqrt(sum((base[r] * 2 ** (8 - b)) ** 2
                         for r, b in zip(rhos, bits_list)))
uniform = [6] * 16
greedy = [2] * 16
budget = 6 * 16 - sum(greedy)
while budget > 0:
    gains = []
    for i in range(16):
        trial = greedy[:]
        trial[i] += 1
        gains.append(alloc_err(greedy) - alloc_err(trial))
    greedy[gains.index(max(gains))] += 1
    budget -= 1
print(f"  uniform 6b/head : {alloc_err(uniform):.4f}")
print(f"  greedy by memlen: {alloc_err(greedy):.4f}  bits={greedy}")
rest_base = {r: err_after(r, "resting", bits=8, snapshot_at=600) for r in rhos}
def alloc_err_rest(bits_list):
    return math.sqrt(sum((rest_base[r] * 2 ** (8 - b)) ** 2
                         for r, b in zip(rhos, bits_list)))
print(f"  resting uniform 6b: {alloc_err_rest(uniform):.4f} "
      f"(already below running-greedy)")

print("\n== 8. Input-dependent gate rho_t (error feedback through the gate) ==")
def gated(seed, mode):
    rng = random.Random(seed)
    ks, vs, qs = make_stream(rng, 1200, DK, DV)
    # gate depends on input norm, mean rho ~0.99
    rho_stream = [min(0.999, 0.97 + 0.04 * abs(v[1])) for v in vs]
    _, ref, _ = run_regime(0.99, ks, vs, qs, "exact", rho_stream=rho_stream)
    _, out, _ = run_regime(0.99, ks, vs, qs, mode, bits=8,
                           snapshot_at=600, rho_stream=rho_stream)
    return output_rel_err(out[-600:], ref[-600:])
print(f"  gated running {avg(lambda s: gated(s, 'running')):.4f}   "
      f"gated resting {avg(lambda s: gated(s, 'resting')):.4f}   "
      f"(fixed rho=0.99: {err_after(0.99, 'running'):.4f} / "
      f"{err_after(0.99, 'resting', snapshot_at=600):.4f})")

print("\n== 9. Scale clipping (dynamic max vs clipped scale, rho=0.99 int8) ==")
for clip in (1.0, 0.9, 0.8, 0.7, 0.5):
    print(f"  clip={clip}: running {err_after(0.99, 'running', clip=clip):.4f}   "
          f"resting {err_after(0.99, 'resting', clip=clip, snapshot_at=600):.4f}")

print("\n== 10. Inverting the paper's numbers ==")
print("  slots gain = reserved_fp32_slots*4 / (4 + checkpoints*1):")
for reserved in (2, 3, 4, 6, 8):
    row = "  ".join(f"ckpt={c}:{slots_gain(reserved, c):.2f}x"
                    for c in (0, 2, 4, 8, 16))
    print(f"    reserved={reserved}: {row}")
print("  -> 2.2x needs e.g. ~4 reserved slots with <=3 checkpoints, or 8 with <=10")
run99 = err_after(0.99, "running")
print(f"  running int8 output rel err at rho=0.99: {run99:.4f} "
      f"-> SNR {1 / run99:.1f}")
for margin in (0.25, 0.5, 1.0):
    print(f"    decision-flip prob at margin {margin}: "
          f"{100 * flip_prob(1 / run99, margin):.2f}%  "
          f"(11 reasoning points ~ flip rate of that order on hard tokens)")
rest99 = err_after(0.99, "resting", snapshot_at=600)
print(f"  resting int8 output rel err: {rest99:.4f} -> flip prob "
      f"{100 * flip_prob(1 / rest99, 0.5):.4f}% at margin 0.5")
