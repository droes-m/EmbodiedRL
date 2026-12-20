"""B3.4-2B-R, step 3: offline motor decoders on the read-out pilot (docs/GATE_B3_4_2R_DECODERS_ONTWERP.md).

Array code only: the folds, ridge for several penalties, the decoders, the choice of hyperparameters and of the primary
decoder, and the decision rule. Reading the shards and scoring the official questions is in scripts/b3_4_decoders.py.

Assumptions about the inputs:
- `up` is True for the motion "up" and False for "down"; every question has at least one winning push;
- features arrive as float32 arrays in question order; a fold's statistics (mean, deviation, PCA) come from its
  training part alone.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Any

import numpy as np

# The decoders that compete to be primary, simplest first: the tie-break order of the design.
SIMPLICITY = ("D1", "D3", "D2", "D4", "D5", "D6")
BANDS = ("visual_tokens", "conditional", "integration", "abc")


# --- Folds, grids and the push grid -------------------------------------------------------------------------------


def scene_folds(scene_ids: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """The fold of every question: whole scenes (both motions, every question) go to one fold."""
    scenes = np.array(sorted(set(scene_ids.tolist())))
    np.random.default_rng(seed).shuffle(scenes)
    fold_of = {scene: number % n_folds for number, scene in enumerate(scenes.tolist())}
    return np.array([fold_of[scene] for scene in scene_ids.tolist()])


def lambda_grid(spec: dict[str, Any]) -> tuple[list[float], list[float]]:
    """(core, full): the registered penalties and the same grid with `extension_steps` more on both sides."""
    core = [float(10.0**x) for x in spec["log10_lambdas"]]
    step = spec["log10_lambdas"][1] - spec["log10_lambdas"][0]
    low, high = spec["log10_lambdas"][0], spec["log10_lambdas"][-1]
    extra = spec["extension_steps"]
    full = [float(10.0 ** (low - step * k)) for k in range(extra, 0, -1)] + core
    full += [float(10.0 ** (high + step * k)) for k in range(1, extra + 1)]
    return core, full


def snap_to_grid(push_mm: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The class of every push: the nearest grid point; ties go to the smaller |push|, then the smaller push.

    The same rule as `snap_offset_mm_to_grid` of B2, for many pushes at once.
    """
    distance = np.abs(np.asarray(push_mm, dtype=np.float64)[:, None] - grid[None, :])
    tied = distance <= distance.min(axis=1, keepdims=True) + 1e-12
    preference = sorted(range(len(grid)), key=lambda i: (abs(grid[i]), grid[i]))
    return np.array(preference)[tied[:, preference].argmax(axis=1)]


def success_of(wins: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return wins[np.arange(len(classes)), classes]


# --- Standardizing, PCA and ridge -----------------------------------------------------------------------------------


def standardize(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Zero mean and unit deviation from `train`; a constant column stays zero."""
    mean, deviation = train.mean(axis=0), train.std(axis=0)
    deviation[deviation < 1e-6] = 1.0
    return [((x - mean) / deviation).astype(np.float32) for x in (train, *others)]


def pca(train: np.ndarray, others: list[np.ndarray], components: int, seed: int) -> list[np.ndarray]:
    """Projections on the first `components` principal axes of `train` (randomized SVD, fixed seed).

    At most n - 1 axes: centered, `train` has no variance along any further one, and standardizing such an axis would
    blow up the projections of other rows.
    """
    import torch

    mean = train.mean(axis=0)
    centered = torch.from_numpy(np.ascontiguousarray(train - mean, dtype=np.float32))
    kept = min(components, len(train) - 1, train.shape[1])
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    _, _, axes = torch.svd_lowrank(centered, q=min(kept + 16, *centered.shape), niter=4)
    torch.random.set_rng_state(generator_state)
    axes = axes[:, :kept].numpy()
    return [((x - mean) @ axes).astype(np.float32) for x in (train, *others)]


class Ridge:
    """Ridge regression for several penalties of one design, solved with Cholesky in float64.

    The penalty is `lam * trace(X'X) / n`. `X` must be standardized; the targets are centered here, so there is no
    intercept to penalize. With fewer rows than columns the dual (n x n) system is solved instead; both give the same
    weights. The Gram matrix is freed when the constructor returns.
    """

    def __init__(self, X: np.ndarray, Y: np.ndarray, lambdas: list[float]) -> None:
        import torch

        n, d = X.shape
        self.y_mean = Y.mean(axis=0)
        x = torch.from_numpy(np.ascontiguousarray(X)).double()
        y = torch.from_numpy(np.ascontiguousarray(Y - self.y_mean)).double()
        scale = float((x * x).sum()) / n
        gram, right = (x.T @ x, x.T @ y) if d <= n else (x @ x.T, y)
        self.weights: dict[float, Any] = {}
        for lam in lambdas:
            system = gram.clone()
            system.diagonal().add_(lam * scale)
            solution = torch.cholesky_solve(right, torch.linalg.cholesky(system))
            self.weights[lam] = solution if d <= n else x.T @ solution

    def predict(self, X: np.ndarray, lam: float) -> np.ndarray:
        import torch

        return (torch.from_numpy(np.ascontiguousarray(X)).double() @ self.weights[lam]).numpy() + self.y_mean


# --- The decoders ----------------------------------------------------------------------------------------------------


@dataclass
class Labels:
    """What a decoder may learn from, per question: never given to it at prediction time."""

    wins: np.ndarray  # (n, 49) bool
    target_mm: np.ndarray  # (n,)
    up: np.ndarray  # (n,) bool
    answer: np.ndarray  # (n,) the named zone: 0 bottom, 1 middle, 2 top

    def take(self, rows: np.ndarray) -> Labels:
        return Labels(self.wins[rows], self.target_mm[rows], self.up[rows], self.answer[rows])


def class_ridge(train: np.ndarray, labels: Labels, test: np.ndarray, lambdas: list[float]) -> dict[float, np.ndarray]:
    """D1: ridge on the 49 winning pushes, each question weighted equally (its wins sum to 1); the class is the argmax."""
    a, b = standardize(train, test)
    soft = labels.wins / labels.wins.sum(axis=1, keepdims=True)
    model = Ridge(a, soft, lambdas)
    return {lam: model.predict(b, lam).argmax(axis=1) for lam in lambdas}


@dataclass
class ConditionalOutputs:
    """Per penalty: the predicted motion, and the push the regression of each motion predicts."""

    up: dict[float, np.ndarray]
    push_up: dict[float, np.ndarray]
    push_down: dict[float, np.ndarray]

    def pushes(self, lam_motion: float, lam_push: float, up: np.ndarray | None = None) -> np.ndarray:
        """The pushes with the predicted motion, or with `up` when it is given (the reference with the true motion)."""
        motion = self.up[lam_motion] if up is None else up
        return np.where(motion, self.push_up[lam_push], self.push_down[lam_push])


def conditional_ridge(
    train: np.ndarray, labels: Labels, test: np.ndarray, motion_lambdas: list[float], push_lambdas: list[float]
) -> ConditionalOutputs:
    """D3-D5 and R1: a ridge classifier of the motion, and per motion a ridge regression to the push in mm."""
    a, b = standardize(train, test)
    sign = Ridge(a, np.where(labels.up, 1.0, -1.0)[:, None], motion_lambdas)
    push = {}
    for is_up in (True, False):
        rows = labels.up == is_up
        model = Ridge(a[rows], labels.target_mm[rows][:, None], push_lambdas)
        push[is_up] = {lam: model.predict(b, lam)[:, 0] for lam in push_lambdas}
    return ConditionalOutputs(
        up={lam: sign.predict(b, lam)[:, 0] > 0 for lam in motion_lambdas}, push_up=push[True], push_down=push[False]
    )


def fixed_pushes(labels: Labels) -> np.ndarray:
    """O0: per (named zone, motion) the class that wins most often in training. Indexed [answer, up]."""
    table = np.zeros((3, 2), dtype=int)
    for answer in range(3):
        for is_up in (False, True):
            rows = (labels.answer == answer) & (labels.up == is_up)
            table[answer, int(is_up)] = labels.wins[rows].mean(axis=0).argmax()
    return table


def _batches(n: int, size: int, rng: np.random.Generator) -> list[np.ndarray]:
    order = rng.permutation(n)
    return [order[start : start + size] for start in range(0, n, size)]


def train_pilot_head(train: np.ndarray, labels: Labels, test: np.ndarray, grid: np.ndarray, spec: dict[str, Any], seed: int) -> np.ndarray:
    """D2: a new motor encoder and intercept decoder with the pilot's motor loss. Returns the argmax class per test row."""
    import torch

    from embodied_rl.b2.interfaces import build_action_decoder, build_motor_latent_encoder
    from embodied_rl.b2.train import compute_b2_decision_losses

    a, b = standardize(train, test)
    torch.manual_seed(seed)
    encoder = build_motor_latent_encoder(hidden_size=a.shape[1], latent_dim=spec["latent_dim"])
    decoder = build_action_decoder("intercept_1d", latent_dim=spec["latent_dim"], n_actions=len(grid), offset_scale_mm=spec["offset_scale_mm"])
    parameters = [*encoder.parameters(), *decoder.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=spec["lr"], weight_decay=spec["weight_decay"])
    x, wins = torch.from_numpy(a), torch.from_numpy(labels.wins.astype(np.float32))
    rng = np.random.default_rng(seed)
    for _ in range(spec["epochs"]):
        for rows in _batches(len(a), spec["batch"], rng):
            logits, offset = decoder.decode(encoder(x[rows]), context=None)
            losses = compute_b2_decision_losses(
                logits, offset, wins[rows], grid.tolist(), offset_scale_mm=spec["offset_scale_mm"],
                offset_weight=spec["offset_weight"], smooth_l1_beta=spec["smooth_l1_beta"],
                offset_targets_mm=labels.target_mm[rows].tolist(),
            )  # fmt: skip
            optimizer.zero_grad()
            losses["loss_total_per_item"].mean().backward()
            torch.nn.utils.clip_grad_norm_(parameters, spec["grad_clip"])
            optimizer.step()
    with torch.no_grad():
        logits, _ = decoder.decode(encoder(torch.from_numpy(b)), context=None)
    return logits.argmax(dim=1).numpy()


def train_mlp(train: np.ndarray, labels: Labels, test: np.ndarray, spec: dict[str, Any], weight_decay: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """D6: one hidden layer on the PCA of the D4 features; the motion, and the push of each motion (in mm).

    Returns (predicted up, push of the predicted motion). The push loss only sees the regression of the true motion.
    """
    import torch
    import torch.nn.functional as F

    scaled_train, scaled_test = standardize(train, test)
    a, b = standardize(*pca(scaled_train, [scaled_test], spec["pca_components"], seed))
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(a.shape[1], spec["hidden"]), torch.nn.GELU(), torch.nn.Dropout(spec["dropout"]), torch.nn.Linear(spec["hidden"], 4)
    )  # Outputs: logit down, logit up, push down, push up (push in units of `offset_scale_mm`).
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=weight_decay)
    x = torch.from_numpy(a)
    up = torch.from_numpy(labels.up.astype(np.int64))
    target = torch.from_numpy((labels.target_mm / spec["offset_scale_mm"]).astype(np.float32))
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(spec["epochs"]):
        for rows in _batches(len(a), spec["batch"], rng):
            out = model(x[rows])
            own_push = out[:, 2:].gather(1, up[rows, None])[:, 0]
            loss = F.cross_entropy(out[:, :2], up[rows]) + F.smooth_l1_loss(own_push, target[rows], beta=spec["smooth_l1_beta"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(b)).numpy()
    predicted_up = out[:, 1] > out[:, 0]
    return predicted_up, np.where(predicted_up, out[:, 3], out[:, 2]) * spec["offset_scale_mm"]


# --- Choosing -----------------------------------------------------------------------------------------------------------


def choose_lambda(scores: dict[float, float], core: list[float], full: list[float], extension_steps: int) -> dict[str, Any]:
    """The best penalty of the core grid; on its edge, the grid grows once by `extension_steps` on that side.

    Ties go to the larger penalty. `still_at_edge` says the choice lies on the edge of the extended grid as well.
    """

    def best(candidates: list[float]) -> float:
        return max(candidates, key=lambda lam: (scores[lam], lam))

    first, last = full.index(core[0]), full.index(core[-1])
    candidates = core
    if best(core) == core[0]:
        candidates = full[first - extension_steps : last + 1]
    elif best(core) == core[-1]:
        candidates = full[first : last + extension_steps + 1]
    chosen, extended = best(candidates), len(candidates) > len(core)
    return {"lambda": chosen, "extended": extended, "still_at_edge": extended and chosen in (candidates[0], candidates[-1])}


def choose_primary(cv_success: dict[str, float], margin: float) -> str:
    """The decoder with the best CV success; one less than `margin` below it wins when it is simpler."""
    best = max(cv_success[name] for name in SIMPLICITY)
    return next(name for name in SIMPLICITY if best - cv_success[name] < margin)


def mean_and_error(values: list[float]) -> dict[str, Any]:
    """Mean over the folds and its standard error."""
    array = np.array(values, dtype=float)
    return {"mean": float(array.mean()), "standard_error": float(array.std(ddof=1) / np.sqrt(len(array))), "per_fold": array.tolist()}


# --- The decision -----------------------------------------------------------------------------------------------------


def decide(success: dict[str, Any], quartets_passed: bool, uses_motion: bool, thresholds: list[float]) -> dict[str, Any]:
    """The decision rule of the design on the primary decoder's official success.

    The point estimate gives a band; when a threshold lies inside the 95% interval the lower band holds, so in effect
    the band of the interval's lower end. A band of 60% or more without both quartet criteria counts as the band below;
    a GO band without the motion control (the interval of the loss with the other motion above zero) falls back to
    "conditional".
    """
    band_point = bisect_right(thresholds, success["mean"])
    band = bisect_right(thresholds, success["interval_95"][0])
    borderline = band < band_point
    reasons = ["borderline: a threshold lies inside the 95% interval"] if borderline else []
    if band == BANDS.index("abc") and not quartets_passed:
        band = BANDS.index("integration")
        reasons.append("60% or more without both quartet criteria")
    if band >= BANDS.index("integration") and not uses_motion:
        band = BANDS.index("conditional")
        reasons.append("does not use the motion: the loss with the other motion is not above zero")
    return {
        "band_of_point_estimate": BANDS[band_point],
        "band": BANDS[band],
        "borderline": borderline,
        "reasons": reasons,
    }
