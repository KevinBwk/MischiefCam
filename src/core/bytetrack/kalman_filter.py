"""Constant-velocity Kalman filter for bounding-box tracking.

Independent implementation written from the mathematical description of a
constant-velocity motion model, using the noise-weight parameters published in
Wojke et al., 2017, "Simple Online and Realtime Tracking with a Deep
Association Metric" (paper, not code). Released under this project's license.

State x = [cx, cy, a, h, vx, vy, va, vh]: box centre, aspect ratio (w/h),
height, and the per-frame velocity of each. Measurement z = [cx, cy, a, h].
"""
import numpy as np
import scipy.linalg

_W_POS = 1.0 / 20
_W_VEL = 1.0 / 160

_DIM = 4


def _noise_scales(h):
    """Per-component scale factors for height(s) h, shape (..., 8) for the motion noise."""
    h = np.asarray(h, dtype=float)
    ones = np.ones_like(h)
    return np.stack(
        [_W_POS * h, _W_POS * h, 1e-2 * ones, _W_POS * h,
         _W_VEL * h, _W_VEL * h, 1e-5 * ones, _W_VEL * h],
        axis=-1,
    )


class KalmanFilter:
    def __init__(self):
        self._F = np.eye(2 * _DIM)
        self._F[:_DIM, _DIM:] = np.eye(_DIM)  # dt = 1 frame
        self._H = np.eye(_DIM, 2 * _DIM)

    def initiate(self, measurement):
        z = np.asarray(measurement, dtype=float)
        h = z[3]
        mean = np.concatenate([z, np.zeros(_DIM)])
        std = np.array([
            2 * _W_POS * h, 2 * _W_POS * h, 1e-2, 2 * _W_POS * h,
            10 * _W_VEL * h, 10 * _W_VEL * h, 1e-5, 10 * _W_VEL * h,
        ])
        return mean, np.diag(std ** 2)

    def predict(self, mean, covariance):
        mean, covariance = self.multi_predict(
            np.asarray(mean, dtype=float)[None], np.asarray(covariance, dtype=float)[None]
        )
        return mean[0], covariance[0]

    def multi_predict(self, mean, covariance):
        mean = np.asarray(mean, dtype=float)
        covariance = np.asarray(covariance, dtype=float)
        q = _noise_scales(mean[:, 3]) ** 2  # (N, 8), uses h before the motion step
        Q = q[:, :, None] * np.eye(2 * _DIM)  # (N, 8, 8) diagonal
        new_mean = mean @ self._F.T
        new_cov = self._F @ covariance @ self._F.T + Q
        return new_mean, new_cov

    def project(self, mean, covariance):
        mean = np.asarray(mean, dtype=float)
        h = mean[3]
        r = np.array([_W_POS * h, _W_POS * h, 1e-1, _W_POS * h]) ** 2
        return self._H @ mean, self._H @ covariance @ self._H.T + np.diag(r)

    def update(self, mean, covariance, measurement):
        mean = np.asarray(mean, dtype=float)
        covariance = np.asarray(covariance, dtype=float)
        z = np.asarray(measurement, dtype=float)
        proj_mean, S = self.project(mean, covariance)
        chol = scipy.linalg.cho_factor(S, lower=True, check_finite=False)
        PHt = covariance @ self._H.T  # (8, 4)
        K = scipy.linalg.cho_solve(chol, PHt.T, check_finite=False).T  # P H^T S^-1
        new_mean = mean + K @ (z - proj_mean)
        new_cov = covariance - K @ S @ K.T
        return new_mean, new_cov
