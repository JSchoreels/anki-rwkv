"""Operating characteristics of the fixed live screen on invented loss pairs."""
from math import comb, fsum, isclose, sqrt

import numpy as np

from check_session_contrasts import limits, paired_losses
from check_session_evidence import reject, require

DRAWS = 2000
TRIALS = 4096
SEED = 20261220
# Noise in basis points of a common fixed reference loss. Both have mean zero.
NOISE = {"symmetric": (-50, 50, .5), "rare_harm": (-5, 245, .02)}


def mass(n, i, p):
    return comb(n, i) * p**i * (1-p)**(n-i)


def exact(n, low, high, p):
    """Sum over original counts, bootstrap counts, then finite interval draws."""
    delta = [low*(n-i) + high*i for i in range(n+1)]
    terms = []
    for k in range(n+1):
        if delta[k] > -5*n:
            continue
        below = fsum(mass(n, j, k/n) for j in range(n+1) if delta[j] < 0)
        require(0 <= below <= 1+1e-12)
        # Upper endpoint is order statistic 1975. At most 25 nonnegative draws.
        chance = fsum(mass(DRAWS, j, 1-min(1., below)) for j in range(26))
        terms.append(mass(n, k, p)*chance)
    return fsum(terms)


def simulate(rng, n, low, high, p):
    # For two-valued histories an exact paired bootstrap reduces to sampling
    # the number of high-loss pairs, with replacement, from each observed set.
    successes = 0
    for _ in range(TRIALS//64):
        counts = rng.binomial(n, p, size=64)
        points = low*n + counts*(high-low)
        resampled = rng.binomial(n, counts[:, None]/n, size=(64, DRAWS))
        changes = low*n + resampled*(high-low)
        changes.partition((24, 1974), axis=1)
        require(np.all(changes[:, 24] <= changes[:, 1974]))
        successes += int(np.count_nonzero((points <= -5*n) & (changes[:, 1974] < 0)))
    rate = successes/TRIALS
    # Wilson 95% limits quantify Monte Carlo error only.
    z = 1.959963984540054
    center = rate + z*z/(2*TRIALS)
    radius = z*sqrt((rate*(1-rate)+z*z/(4*TRIALS))/TRIALS)
    return rate, [(center+s*radius)/(1+z*z/TRIALS) for s in (-1, 1)]


def controls():
    require(limits(range(1, DRAWS+1), .975) == (25, 1975))
    require(limits([-1]*1974 + [0]*26, .975)[1] == 0)
    names = ("none", "history")
    rows = [(u, i, "live", 3, 1.) for u in range(3) for i in range(u+1)]
    arms = dict(none=rows, history=rows[:])
    paired = paired_losses(arms, names)
    require(paired["none"] == paired["history"] == [1.]*3)
    for wrong in (rows[:-1], rows[::-1], rows[1:] + rows[:1]):
        reject(paired_losses, dict(none=rows, history=wrong), names)
    # With no harm observed the rare-harm null passes on the point boundary.
    # At n=32 even a single harmful history disqualifies the point estimate.
    require(isclose(exact(32, -5, 245, .02), .98**32, abs_tol=1e-12))
    require(exact(32, 0, 0, .5) == 0 and isclose(exact(32, -5, -5, .5), 1.))


def check():
    controls()
    rng = np.random.default_rng(SEED)
    require(simulate(rng, 32, 0, 0, .5)[0] == 0)
    require(simulate(rng, 32, -5, -5, .5)[0] == 1)
    results = []
    for label, (a, b, p) in NOISE.items():
        require(isclose(a*(1-p)+b*p, 0, abs_tol=1e-12))
        for n in (32, 100, 250):
            for gain in (0, 5, 10):
                truth = exact(n, a-gain, b-gain, p)
                rate, interval = simulate(rng, n, a-gain, b-gain, p)
                require(0 <= truth <= 1+1e-12)
                se = sqrt(max(0., truth*(1-truth))/TRIALS)
                require(abs(rate-truth) <= 6*se + 3/TRIALS)
                results.append(dict(noise=label, histories=n, gain_bp=gain,
                                    exact=truth, estimate=rate, mc95=interval))
    return dict(cases=len(results), trials=TRIALS, draws=DRAWS, seed=SEED,
                rejected=3, results=results, verdict=None)
