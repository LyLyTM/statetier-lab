"""StateTier simulation: run exact, rest compressed.

Linear-attention recurrent state  S_t = rho * S_{t-1} + k_t v_t^T
(S is d_key x d_val), output o_t = S_t^T q_t.

Three precision regimes for the same recurrence:
  exact    -- fp64 throughout (oracle).
  running  -- S is re-quantized to `bits` after every token write.
  resting  -- S is quantized once at a snapshot, restored, then run exact.

Quantization axes:
  "value"  -- one scale per value channel (column), over the key axis.
  "key"    -- one scale per key row, over the value axis.
  "global" -- one scale for the whole state.

Pure Python, seeded RNG, no dependencies.
"""
import math
import random


def randn(rng):
    return rng.gauss(0.0, 1.0)


def make_stream(rng, steps, d_key, d_val, outlier_val=1.0, outlier_key=1.0,
                key_corr=0.0):
    """Random k, v, q streams. Channel 0 of v / row 0 of k may be outliers."""
    ks, vs, qs = [], [], []
    base = [randn(rng) for _ in range(d_key)]
    for _ in range(steps):
        k = []
        for i in range(d_key):
            x = math.sqrt(1.0 - key_corr) * randn(rng) + math.sqrt(key_corr) * base[i]
            k.append(x / math.sqrt(d_key))
        k[0] *= outlier_key
        v = [randn(rng) for _ in range(d_val)]
        v[0] *= outlier_val
        q = [randn(rng) / math.sqrt(d_key) for _ in range(d_key)]
        ks.append(k)
        vs.append(v)
        qs.append(q)
    return ks, vs, qs


def quantize(S, bits, axis="value", clip=1.0):
    """Symmetric uniform quantization with per-axis dynamic max scale.

    clip < 1 shrinks the scale (clipping outliers) by that factor.
    Returns a new matrix.
    """
    d_key = len(S)
    d_val = len(S[0])
    qmax = (1 << (bits - 1)) - 1
    if qmax < 1:
        qmax = 1

    def q1(x, scale):
        if scale == 0.0:
            return 0.0
        c = round(x / scale)
        if c > qmax:
            c = qmax
        elif c < -qmax:
            c = -qmax
        return c * scale

    out = [[0.0] * d_val for _ in range(d_key)]
    if axis == "value":
        for j in range(d_val):
            m = max(abs(S[i][j]) for i in range(d_key)) * clip
            scale = m / qmax if m > 0 else 0.0
            for i in range(d_key):
                out[i][j] = q1(S[i][j], scale)
    elif axis == "key":
        for i in range(d_key):
            m = max(abs(x) for x in S[i]) * clip
            scale = m / qmax if m > 0 else 0.0
            for j in range(d_val):
                out[i][j] = q1(S[i][j], scale)
    elif axis == "global":
        m = max(abs(x) for row in S for x in row) * clip
        scale = m / qmax if m > 0 else 0.0
        for i in range(d_key):
            for j in range(d_val):
                out[i][j] = q1(S[i][j], scale)
    else:
        raise ValueError(axis)
    return out


def step(S, rho, k, v):
    return [[rho * S[i][j] + k[i] * v[j] for j in range(len(v))]
            for i in range(len(k))]


def output(S, q):
    d_val = len(S[0])
    return [sum(S[i][j] * q[i] for i in range(len(q))) for j in range(d_val)]


def fro(S):
    return math.sqrt(sum(x * x for row in S for x in row))


def rel_err(A, B):
    num = math.sqrt(sum((A[i][j] - B[i][j]) ** 2
                        for i in range(len(A)) for j in range(len(A[0]))))
    den = fro(B)
    return num / den if den > 0 else num


def run_regime(rho, ks, vs, qs, mode, bits=8, axis="value",
               snapshot_at=None, rest_every=None, clip=1.0,
               rho_stream=None):
    """Run one regime; return (states_rel_err_series filled later by caller).

    mode: "exact" | "running" | "resting"
      resting: quantize once at snapshot_at (default: halfway), exact else.
      rest_every: if set (with mode "resting"), snapshot+restore every K
        tokens instead of once -- repeated checkpoint cycles.
    Returns (final_state, outputs, states) with states per step.
    """
    d_key = len(ks[0])
    d_val = len(vs[0])
    S = [[0.0] * d_val for _ in range(d_key)]
    outputs, states = [], []
    if snapshot_at is None:
        snapshot_at = len(ks) // 2
    for t in range(len(ks)):
        r = rho_stream[t] if rho_stream is not None else rho
        S = step(S, r, ks[t], vs[t])
        if mode == "running":
            S = quantize(S, bits, axis, clip)
        elif mode == "resting":
            if rest_every is not None:
                if (t + 1) % rest_every == 0:
                    S = quantize(S, bits, axis, clip)
            elif t == snapshot_at:
                S = quantize(S, bits, axis, clip)
        elif mode != "exact":
            raise ValueError(mode)
        outputs.append(output(S, qs[t]))
        states.append(S)
    return S, outputs, states


def output_rel_err(outs, ref):
    num = math.sqrt(sum((a - b) ** 2 for o, r in zip(outs, ref)
                        for a, b in zip(o, r)))
    den = math.sqrt(sum(b * b for r in ref for b in r))
    return num / den if den > 0 else num


# ---- analytic helpers -------------------------------------------------------

def memory_length(rho):
    """Effective memory length 1/(1-rho) tokens."""
    return 1.0 / (1.0 - rho) if rho < 1.0 else float("inf")


def running_error_var(rho, delta_var):
    """Steady-state error variance when fresh rounding noise delta_var is
    injected every step: var = delta_var / (1 - rho^2)."""
    return delta_var / (1.0 - rho * rho)


def resting_error(rho, e0, t):
    """One-shot snapshot error after t exact steps: rho^t * e0."""
    return (rho ** t) * e0


def quant_noise_var(step_size):
    """Variance of uniform rounding error for a given quantization step."""
    return step_size * step_size / 12.0


def slots_gain(reserved_slots, checkpoints, bytes_exact=4, bytes_rest=1):
    """Concurrency gain of 1 exact running slot + int8 checkpoints vs
    reserving `reserved_slots` full-precision slots per request, at fixed
    memory: gain = reserved*bytes_exact / (bytes_exact + ckpt*bytes_rest)."""
    return reserved_slots * bytes_exact / (bytes_exact + checkpoints * bytes_rest)


def flip_prob(snr, margin=1.0):
    """P(noise flips a decision) for Gaussian noise, signal margin `margin`
    in units of signal std, snr = signal_std / noise_std."""
    z = margin * snr / math.sqrt(2.0)
    return 0.5 * math.erfc(z)
