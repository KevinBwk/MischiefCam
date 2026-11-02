import numpy as np

from core.bytetrack.kalman_filter import KalmanFilter


def test_multi_predict_matches_single():
    kf = KalmanFilter()
    rng = np.random.default_rng(0)
    means, covs = [], []
    for h in (40.0, 100.0, 250.0):
        m, c = kf.initiate([100 + h, 50, 0.5, h])
        m = m + rng.normal(size=8)
        means.append(m)
        covs.append(c)
    mm, cc = kf.multi_predict(np.array(means), np.array(covs))
    for i in range(3):
        m1, c1 = kf.predict(means[i], covs[i])
        np.testing.assert_allclose(mm[i], m1, atol=1e-12)
        np.testing.assert_allclose(cc[i], c1, atol=1e-12)


def test_static_object_converges():
    kf = KalmanFilter()
    z = np.array([300.0, 200.0, 0.6, 120.0])
    mean, cov = kf.initiate(z + [5, -5, 0.05, 3])
    for _ in range(30):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, z)
    np.testing.assert_allclose(mean[:4], z, atol=0.5)
    assert np.all(np.abs(mean[4:]) < 0.5)


def test_constant_velocity_estimated():
    kf = KalmanFilter()
    v = np.array([3.0, -2.0, 0.0, 0.5])
    z = np.array([100.0, 100.0, 0.5, 80.0])
    mean, cov = kf.initiate(z)
    for _ in range(60):
        z = z + v
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, z)
    np.testing.assert_allclose(mean[4:], v, atol=0.1)
    np.testing.assert_allclose(mean[:4], z, atol=0.5)


def test_covariance_symmetric_positive_definite():
    kf = KalmanFilter()
    mean, cov = kf.initiate([200.0, 150.0, 0.4, 90.0])
    for i in range(50):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, [200.0 + i, 150.0, 0.4, 90.0])
        np.testing.assert_allclose(cov, cov.T, atol=1e-8 * np.abs(cov).max())
        assert np.linalg.eigvalsh((cov + cov.T) / 2).min() > 0
