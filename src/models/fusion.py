"""Late fusion of supervised image scores, frozen visual features and optional context."""

import csv

import numpy as np
import torch
from torch import nn
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression

SITES = (
    "abdomen",
    "acral",
    "back",
    "chest",
    "ear",
    "face",
    "foot",
    "genital",
    "hand",
    "lower extremity",
    "neck",
    "scalp",
    "trunk",
    "upper extremity",
    "unknown",
)


def context(age, sex, localization):
    """Encode only information available before a diagnosis."""
    if sex not in ("female", "male", "unknown") or localization not in SITES:
        raise ValueError(
            "Invalid sex or localization. Use 'unknown' for missing values."
        )
    missing = age in ("", None)
    years = 50 if missing else float(age)
    if not 0 <= years <= 120:
        raise ValueError("Age must be in [0, 120].")
    a = (years - 50) / 20
    return [
        a,
        a * a,
        missing,
        sex == "female",
        sex == "male",
        *[localization == s for s in SITES],
    ]


def read_context(path, ids):
    wanted = set(ids)
    rows = {}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            key = row["image_id"]
            if key in wanted:
                if key in rows:
                    raise ValueError(f"Duplicate metadata for {key}")
                rows[key] = context(row["age"], row["sex"], row["localization"])
    if len(rows) != len(ids):
        raise ValueError("Each photo must have exactly one metadata record.")
    return np.asarray([rows[key] for key in ids])


def normalize_blocks(x):
    """Normalize class token and patch mean separately."""
    scale = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    return (x / scale).reshape(len(x), -1)


def _probe(width):
    return nn.Sequential(
        nn.BatchNorm1d(width),
        nn.Dropout(0.3),
        nn.Linear(width, 256),
        nn.BatchNorm1d(256),
        nn.GELU(),
        nn.Dropout(0.4),
        nn.Linear(256, 7),
    )


def fit_probes(x, y):
    """Fit four independent heads on the same frozen training vectors."""
    features = torch.as_tensor(x, dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.long)
    if not torch.equal(labels.unique(), torch.arange(7)):
        raise ValueError("Need all seven training classes.")
    # Avoid a singleton batch for batch normalization.
    batch = 128
    while len(y) % batch == 1:
        batch -= 1
    states = []
    with torch.random.fork_rng(devices=[]):
        for seed in range(4):
            torch.manual_seed(seed)
            model = _probe(features.shape[1])
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            schedule = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                0.002,
                epochs=20,
                steps_per_epoch=(len(y) + batch - 1) // batch,
            )
            for _ in range(20):
                for idx in torch.randperm(len(y)).split(batch):
                    loss = nn.functional.cross_entropy(
                        model(features[idx]), labels[idx]
                    )
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    schedule.step()
            states.append(model.state_dict())
    return states


@torch.inference_mode()
def probe_logits(x, states):
    features = torch.as_tensor(x, dtype=torch.float32)
    model = _probe(features.shape[1]).eval()
    scores = []
    for state in states:
        model.load_state_dict(state)
        scores.append(model(features))
    return torch.stack(scores).mean(0).numpy()


def fit_context(x, y):
    clf = LogisticRegression(C=1, max_iter=3000, tol=1e-5).fit(x, y)
    if (
        not np.array_equal(clf.classes_, np.arange(7))
        or clf.n_iter_.max() >= clf.max_iter
    ):
        raise ValueError("Need all seven training classes and a converged classifier.")
    # Evidence relative to the training distribution, avoiding double-counting prevalence.
    bias = clf.intercept_ - np.log(np.bincount(y) / len(y))
    return {"weight": clf.coef_.tolist(), "bias": bias.tolist()}


def apply_head(x, head):
    return x @ np.asarray(head["weight"]).T + head["bias"]


def combine(scores, recipe):
    return np.einsum("nmc,m->nc", scores, recipe["scales"]) + recipe["offsets"]


def fit_blend(scores, y, *, penalty=0.01):
    """Learn nonnegative logit scales and shrink class intercepts on validation only."""
    scores = np.asarray(scores, dtype=float)
    n, members, classes = scores.shape
    if n != len(y) or not np.isfinite(scores).all():
        raise ValueError("Invalid validation scores.")
    target = np.eye(classes)[y]

    def objective(params):
        offsets = params[members:]
        logits = np.einsum("nmc,m->nc", scores, params[:members]) + offsets
        logp = log_softmax(logits, axis=1)
        loss = -(target * logp).sum() / n + penalty * (offsets @ offsets)
        delta = (np.exp(logp) - target) / n
        grad = np.r_[
            np.einsum("nc,nmc->m", delta, scores), delta.sum(0) + 2 * penalty * offsets
        ]
        return loss, grad

    result = minimize(
        objective,
        np.zeros(members + classes),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None)] * members + [(None, None)] * classes,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return {
        "scales": result.x[:members].tolist(),
        "offsets": result.x[members:].tolist(),
    }


def select_blend(scores, y, baseline):
    """Choose a validation operating point without trading away macro F1 or melanoma recall."""
    from sklearn.metrics import f1_score

    def metrics(logits):
        predicted = logits.argmax(1)
        return (
            float((predicted == y).mean()),
            float(f1_score(y, predicted, average="macro")),
            float((predicted[y == 0] == 0).mean()),
        )

    minimum = metrics(baseline)
    best = None
    for penalty in (100, 0.01):
        recipe = fit_blend(scores, y, penalty=penalty)
        for extra in (0, 0.1, 0.2, 0.3, 0.4):
            offsets = recipe["offsets"].copy()
            offsets[0] += extra
            candidate = dict(recipe, offsets=offsets)
            values = metrics(combine(scores, candidate))
            if all(a >= b for a, b in zip(values, minimum)) and (
                best is None or values > best[0]
            ):
                best = values, candidate
    if best is None:
        return None
    return best[1]
