"""
UEFDS Operator Library (spec §5.2, §5.6)

Defines the simplified operator set and the operator-learning
(meta-evolution) success-rate tracker used to bias future mutations
toward historically successful operators.
"""

import numpy as np

EPS = 1e-6  # guards against divide-by-zero / log(0), per spec §5.1
MAX_MAGNITUDE = 1e6  # bounds compounding across many chained/nested operator applications --
                      # without this, values stay individually finite (so nan/inf scrubbing
                      # never triggers) but can still compound to ~1e300+ magnitudes over enough
                      # generations, which overflows XGBoost's internal computation downstream
                      # even though the array itself contains no nan/inf.


def _safe(x):
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(x, -MAX_MAGNITUDE, MAX_MAGNITUDE)


# ---------------------------------------------------------------------
# Operator implementations. Each takes 1 or 2 numpy arrays and returns
# a numpy array. All are guarded against invalid values per §5.1.
# ---------------------------------------------------------------------

def op_add(a, b): return _safe(a + b)
def op_sub(a, b): return _safe(a - b)
def op_mul(a, b): return _safe(a * b)
def op_div(a, b): return _safe(a / (b + np.where(b >= 0, EPS, -EPS)))
def op_power(a, b):
    base = np.abs(a) + EPS  # avoid 0**negative -> inf/nan
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.sign(a) * (base ** np.clip(b, -3, 3))
    return _safe(result)

def op_log(a): return _safe(np.log(np.abs(a) + EPS))
def op_log1p(a): return _safe(np.log1p(np.abs(a)))
def op_sqrt(a): return _safe(np.sqrt(np.abs(a)))
def op_square(a): return _safe(np.square(a))
def op_exp(a): return _safe(np.clip(np.exp(np.clip(a, -20, 20)), -1e10, 1e10))
def op_abs(a): return _safe(np.abs(a))

def op_rank(a):
    return _safe(np.argsort(np.argsort(a)).astype(float) / max(len(a) - 1, 1))

def op_zscore(a):
    std = np.std(a)
    return _safe((a - np.mean(a)) / (std + EPS))

def op_normalize(a):
    lo, hi = np.min(a), np.max(a)
    return _safe((a - lo) / (hi - lo + EPS))

def op_max(a, b): return _safe(np.maximum(a, b))
def op_min(a, b): return _safe(np.minimum(a, b))
def op_ifelse(a, b): return _safe(np.where(a > 0, a, b))  # a>0 acts as the condition branch


# name -> (function, arity)
OPERATORS = {
    "add":       (op_add, 2),
    "sub":       (op_sub, 2),
    "mul":       (op_mul, 2),
    "div":       (op_div, 2),
    "power":     (op_power, 2),
    "log":       (op_log, 1),
    "log1p":     (op_log1p, 1),
    "sqrt":      (op_sqrt, 1),
    "square":    (op_square, 1),
    "exp":       (op_exp, 1),
    "abs":       (op_abs, 1),
    "rank":      (op_rank, 1),
    "zscore":    (op_zscore, 1),
    "normalize": (op_normalize, 1),
    "max":       (op_max, 2),
    "min":       (op_min, 2),
    "ifelse":    (op_ifelse, 2),
}

OPERATOR_NAMES = list(OPERATORS.keys())


class OperatorLearner:
    """
    Tracks per-operator success rate (spec §5.6) and exposes sampling
    weights biased toward historically successful operators.

        SuccessRate(o) = (# top-quartile features using o) / (# features using o)
        P(o) = (SuccessRate(o) + eps) / sum_o' (SuccessRate(o') + eps)
    """

    def __init__(self, epsilon: float = 0.05):
        self.epsilon = epsilon
        self.uses = {name: 0 for name in OPERATOR_NAMES}
        self.successes = {name: 0 for name in OPERATOR_NAMES}

    def update(self, population):
        """population: list of (tree, fitness) tuples for the current generation."""
        if not population:
            return
        fitnesses = sorted((f for _, f in population), reverse=True)
        cutoff = fitnesses[max(len(fitnesses) // 4 - 1, 0)]  # top-quartile threshold

        for name in OPERATOR_NAMES:
            self.uses[name] = 0
            self.successes[name] = 0

        for tree, fitness in population:
            ops_in_tree = set(tree.operators_used())
            is_top_quartile = fitness >= cutoff
            for name in ops_in_tree:
                self.uses[name] += 1
                if is_top_quartile:
                    self.successes[name] += 1

    def success_rate(self, name: str) -> float:
        u = self.uses[name]
        return self.successes[name] / u if u > 0 else 0.0

    def sampling_weights(self) -> dict:
        raw = {name: self.success_rate(name) + self.epsilon for name in OPERATOR_NAMES}
        total = sum(raw.values())
        return {name: v / total for name, v in raw.items()}

    def sample_operator(self, rng: np.random.Generator, arity: int = None) -> str:
        weights = self.sampling_weights()
        names = OPERATOR_NAMES
        if arity is not None:
            names = [n for n in names if OPERATORS[n][1] == arity]
            w = np.array([weights[n] for n in names])
            w = w / w.sum()
        else:
            w = np.array([weights[n] for n in names])
        return rng.choice(names, p=w)
