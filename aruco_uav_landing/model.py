"""Normalized one-step XY response model for a stationary pad at the NED origin."""
from collections import deque

import numpy as np


def bounded(vector, limit):
    length = np.linalg.norm(vector)
    return vector * (limit / length) if length > limit else vector


DESCENT_RATE = 0.06
DESCENT_RADIUS = 0.40
MAX_XY_SPEED = 0.50


class ModelMismatch(ValueError):
    pass


class LandingModel:
    def __init__(self, initial, period, mu, *, mu_max=None, prediction_steps=0,
                 command_regularization=0.05, approach_time_s=1.5):
        if type(prediction_steps) is not int or prediction_steps < 0:
            raise ValueError("prediction_steps must be a nonnegative integer")
        self.prediction_steps = prediction_steps
        if prediction_steps:
            try:
                from .predictor import first_command
            except ImportError as exc:
                raise ImportError("Positive prediction_steps requires Clarabel and SciPy") from exc
            self.predict_command = first_command
        self.initial = np.array(initial, dtype=float, copy=True)
        if self.initial.shape != (4, 17) or not np.isfinite(self.initial).all():
            raise ValueError("Expected a finite normalized 4-by-17 initial weight matrix")
        if np.linalg.matrix_rank(self.initial[:, 10:12]) < 2:
            raise ValueError("Initial model needs independent X and Y command responses")
        mu_max = mu if mu_max is None else mu_max
        if not np.isfinite(period) or period <= 0 or not 0 <= mu <= mu_max < 2:
            raise ValueError("Expected a positive sample period and 0 <= nlms_mu <= nlms_mu_max < 2")
        if not np.isfinite([command_regularization, approach_time_s]).all() or min(
                command_regularization, approach_time_s) <= 0:
            raise ValueError("XY command regularization and approach time must be finite and positive")
        self.prior_response_inverse = np.linalg.pinv(self.initial[:, 10:12])
        self.period, self.mu = period, mu
        self.mu_max = mu_max
        self.command_regularization = command_regularization
        self.approach_time_s = approach_time_s
        self.xscale = np.repeat([0.5, 0.5 * period, 0.5, 1.0], [6, 4, 6, 1])
        self.yscale = np.repeat([0.5 * period, 0.5], 2)
        self.reset()

    def reset(self):
        self.weights = self.initial.copy()
        self.states = deque(maxlen=2)
        self.commands = deque(maxlen=2)
        self.pending = None
        self.previous_error = self.last_mu = None

    def record_hold(self):
        """A zero setpoint interrupted the pending one-step prediction."""
        self.pending = None
        self.previous_error = self.last_mu = None
        self.commands.appendleft(np.zeros(2))

    def revise_command(self, command):
        """The range reading tightened the cap between two camera observations."""
        self.commands[0] = np.array(command, dtype=float)
        # Two setpoints acted during this sample interval; skip its adaptation.
        self.pending = None
        self.previous_error = self.last_mu = None

    def step(self, stamp, position, velocity, publish, *, skipped_frame=False, speed_limit=MAX_XY_SPEED):
        """Process one new camera observation. Commit history after local publication."""
        if not np.isfinite(np.r_[stamp, position, velocity]).all():
            raise ModelMismatch("Nonfinite observation")
        if not 0 < speed_limit <= MAX_XY_SPEED:
            raise ValueError("Invalid horizontal speed limit")
        dt = self.period
        if self.states:
            dt = stamp - self.states[0][0]
            if not 0.5 * self.period <= dt <= 2.5 * self.period:
                self.reset()
                dt = self.period
            elif skipped_frame or dt > 1.5 * self.period:
                # Keep learned weights and real observations, but a two-frame
                # displacement is not feedback for a one-frame prediction.
                if self.pending is not None:
                    # No hold was published; the last setpoint stayed in effect.
                    self.commands.appendleft(self.commands[0])
                self.pending = None

        self.last_mu = None
        if self.pending is not None:
            features, prediction = self.pending
            displacement = (position - self.states[0][1]) * (self.period / dt)
            measured = np.r_[displacement, velocity]
            error = measured / self.yscale - prediction
            if not np.isfinite(error).all() or np.linalg.norm(error) > 2.0:
                raise ModelMismatch("Normalized prediction residual exceeds model limit")
            # Only consecutive, aligned normalized prediction errors increase the step.
            mu = self.mu
            if self.previous_error is not None and self.mu_max > self.mu:
                alignment = max(0., float(error @ self.previous_error))
                mu = min(self.mu_max, self.mu * (1. + alignment))
            self.weights += mu * np.outer(error, features) / (0.001 + features @ features)
            self.previous_error, self.last_mu = error, mu
        else:
            self.previous_error = None

        ready = len(self.states) == 2
        command = np.zeros(2)
        pending = None
        down = 0.0
        if ready:
            (t1, p1, v1), (t2, p2, v2) = self.states
            last, previous = self.commands
            previous_displacement = (p1 - p2) * (self.period / (t1 - t2))
            features = np.r_[velocity, v1, v2, (position - p1) * (self.period / dt), previous_displacement,
                             command, last, previous, 1.0] / self.xscale
            # Compare each direction to the configured prior before regularization
            # can hide a collapsed or reversed response. Identity at startup.
            relative = self.prior_response_inverse @ self.weights[:, 10:12]
            if np.linalg.eigvalsh((relative + relative.T) / 2)[0] < 0.1:
                raise ModelMismatch("Horizontal command response below 10% of prior")
            distance = np.linalg.norm(position)
            last_speed = np.linalg.norm(last)
            if last_speed > speed_limit and (last_speed - speed_limit >= 0.5 * dt or not self.prediction_steps):
                # A sudden height drop can put the previous command outside the new
                # speed disk. Its nearest admissible point is pure braking.
                command = bounded(last, speed_limit)
            elif self.prediction_steps:
                command = self.predict_command(self, features, position, last, dt, speed_limit)
            else:
                gain = self.weights[:, 10:12] / self.xscale[10:12]
                speed = min(0.5, np.sqrt(0.6 * distance), distance / self.approach_time_s)
                reference = -position * (speed / distance) if distance else np.zeros(2)
                desired = np.r_[self.period * reference, reference] / self.yscale
                system = gain.T @ gain + self.command_regularization * np.eye(2)
                if not np.isfinite(system).all() or np.linalg.cond(system) > 1e8:
                    raise ModelMismatch("Ill-conditioned command solve")
                rhs = gain.T @ (desired - self.weights @ features) + self.command_regularization * last
                raw = np.linalg.solve(system, rhs)
                command = last + bounded(bounded(raw, speed_limit) - last, 0.5 * dt)
            if not np.isfinite(command).all():
                raise ModelMismatch("Nonfinite command")
            features[10:12] = command / self.xscale[10:12]
            pending = features, self.weights @ features

            if distance <= DESCENT_RADIUS:
                down = DESCENT_RATE

        publish(command, down)
        self.pending = pending
        self.commands.appendleft(command)
        self.states.appendleft((stamp, position.copy(), velocity.copy()))
