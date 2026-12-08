"""Verificação por diferenças finitas dos gradientes da GRU experimental."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kinera.gru import GRUModel  # noqa: E402


def main():
    model = GRUModel(n_char=5, n_syl=4, d=2, hidden=3, seed=7)
    mask = np.array([[True, True, True], [True, True, False]])
    batch = {
        "x_in": np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int64),
        "x_syl": np.array([[0, 1, 2], [2, 3, 0]], dtype=np.int64),
        "y_char": np.array([[1, 2, 3], [3, 4, 0]], dtype=np.int64),
        "y_syl": np.array([[1, 2, 3], [3, 1, 0]], dtype=np.int64),
        "y_bound": np.array([[0., 1., 0.], [1., 0., 0.]]),
    }
    weights = (1.0, 0.7, 0.3)

    def objective():
        model._cache["mask"] = mask
        logits = model.forward(batch["x_in"], batch["x_syl"])
        loss, _, _ = model.loss_and_grad(logits, batch, mask, weights)
        return loss

    model.zero_grad()
    model._cache["mask"] = mask
    logits = model.forward(batch["x_in"], batch["x_syl"])
    _, _, dlogits = model.loss_and_grad(logits, batch, mask, weights)
    model.backward(dlogits, mask)

    epsilon = 1e-5
    errors = []
    per_parameter = {}
    for (param, grad), (name, _) in zip(model.params(), model.P.items()):
        group_errors = []
        for index in np.ndindex(param.shape):
            original = float(param[index])
            param[index] = original + epsilon
            plus = objective()
            param[index] = original - epsilon
            minus = objective()
            param[index] = original
            numeric = (plus - minus) / (2.0 * epsilon)
            analytic = float(grad[index])
            absolute = abs(numeric - analytic)
            relative = absolute / max(1e-8, abs(numeric) + abs(analytic))
            errors.append((absolute, relative))
            group_errors.append((absolute, relative))
        per_parameter[name] = {
            "elements": len(group_errors),
            "max_absolute_error": max(x[0] for x in group_errors),
            "max_relative_error": max(x[1] for x in group_errors),
        }

    report = {
        "fixture": {"n_char": 5, "n_syl": 4, "d": 2, "hidden": 3,
                    "batch_size": 2, "steps": 3, "valid_positions": 5},
        "epsilon": epsilon,
        "checked_elements": len(errors),
        "max_absolute_error": max(x[0] for x in errors),
        "max_relative_error": max(x[1] for x in errors),
        "fraction_relative_error_below_1e-4": float(
            np.mean([x[1] < 1e-4 for x in errors])),
        "per_parameter": per_parameter,
    }
    output = Path("research/results/gru_gradient_check.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["max_relative_error"] < 2e-4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
