"""Receding-horizon XY command selection using the current normalized NLMS weights."""
import clarabel
import numpy as np
from scipy import sparse

from .model import MAX_XY_SPEED, ModelMismatch


def first_command(model, measured_features, position, last_command, dt, speed_limit=MAX_XY_SPEED):
    horizon = model.prediction_steps
    # Each row is an affine function of all planned XY commands: [offset, coefficients].
    width = 1 + 2 * horizon
    predicted_position = np.zeros((2, width))
    predicted_position[:, 0] = position
    features = np.zeros((17, width))
    features[:, 0] = measured_features * model.xscale
    predictor = model.yscale[:, None] * model.weights / model.xscale
    costs, constraints, offsets = [], [], []
    intervals = np.full(horizon, model.period)
    intervals[0] = dt
    for j, interval in enumerate(intervals):
        command = np.zeros((2, width))
        command[:, 1 + 2*j:3 + 2*j] = np.eye(2)
        change = command - features[12:14]
        features[10:12] = command
        output = predictor @ features
        predicted_position += output[:2]
        costs.extend((predicted_position.copy(), output[2:],
                      np.sqrt(model.command_regularization) * change))
        # Each 3D Lorentz cone enforces a Euclidean norm bound in physical units.
        for affine, bound in ((command, speed_limit), (change, 0.5 * interval)):
            constraints.append(np.vstack((np.zeros(width-1), -affine[:, 1:])))
            offsets.extend((bound, *affine[:, 0]))
        features = np.vstack((output[2:], features[:4], output[:2], features[6:8],
                              command, command, features[12:14], features[16:17]))

    costs.append(predicted_position)
    cost = np.vstack(costs)
    coefficients = cost[:, 1:]
    hessian = 2 * coefficients.T @ coefficients
    linear = 2 * coefficients.T @ cost[:, 0]
    if not np.isfinite(hessian).all() or not np.isfinite(linear).all():
        raise ModelMismatch("Nonfinite multi-step objective")
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    try:
        solver = clarabel.DefaultSolver(sparse.csc_matrix(np.triu(hessian)), linear,
                                        sparse.csc_matrix(np.vstack(constraints)), np.array(offsets),
                                        [clarabel.SecondOrderConeT(3) for _ in constraints], settings)
        result = solver.solve()
    except Exception as exc:
        raise ModelMismatch(f"Multi-step command solve failed: {exc}") from exc
    if result.status != clarabel.SolverStatus.Solved:
        raise ModelMismatch(f"Multi-step command solve returned {result.status}")
    plan = np.asarray(result.x).reshape(horizon, 2)
    changes = np.diff(plan, axis=0, prepend=last_command[None, :])
    if (not np.isfinite(plan).all() or np.any(np.linalg.norm(plan, axis=1) > speed_limit + 1e-6)
            or np.any(np.linalg.norm(changes, axis=1) > .5 * intervals + 1e-6)):
        raise ModelMismatch("Infeasible multi-step command plan")
    return plan[0].copy()
