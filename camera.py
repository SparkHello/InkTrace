"""Local camera compensation. Down-weight moving background points and projective drift."""

import cv2 as cv
import numpy as np

from barrel import units


def make_bg(im, h, theta, r):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    d = units(theta)
    n = d[::-1] * [-1.0, 1.0]
    mask = cv.compare(g, 150, cv.CMP_LT)
    strip = (
        h + np.array([[-0.8, -1.48], [35, -1.48], [35, 2.54], [-0.8, 2.54]]) @ np.stack([d, n]) * r
    )
    cv.fillConvexPoly(mask, np.rint(strip).astype("i"), 0)
    loc = cv.goodFeaturesToTrack(g, 160, 0.001, 19, blockSize=8, mask=mask)
    if loc is None:
        loc = np.zeros((0, 1, 2), "f")
    return g, loc


def fit(X, Y, scale=1.0, center=None):
    """Fit two frame transforms using robust weights around static inliers."""
    P, Y = np.asarray(X, float), np.asarray(Y, float)
    if len(P) < 3:
        return np.eye(3), np.eye(3), 0
    v = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    T, _ = cv.estimateAffinePartial2D(
        P, Y, ransacReprojThreshold=2.2 * scale, confidence=0.995, maxIters=140
    )
    if T is None:
        T = v
    mask = np.linalg.norm(P @ T[:, :2].T + T[:, 2] - Y, axis=1) < 4.2 * scale
    if mask.sum() < 4:
        return np.eye(3), np.eye(3), 0

    # regularized similarity, affine, projective
    c = np.median(P[mask], axis=0) if center is None else np.asarray(center, float)
    f = 1020 * scale
    norm = np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, f]])
    P = (P - c) / f
    Y = (Y - c) / f
    x, y = P.T
    u, v = Y.T
    e = np.ones(len(x))
    z = e * 0
    A = np.stack(
        [
            np.stack([e, z, x, -y, x, y, -x * u, -y * u], 1),
            np.stack([z, e, y, x, -y, x, -x * v, -y * v], 1),
        ],
        1,
    )
    target = Y - P

    def calc(model):
        weights = mask.astype(float)
        for eps in [2.0, 1.0, 0.65, 0.55]:
            # can choose affine / projective
            a = A.reshape(-1, 8)
            b = target.ravel()
            J = a.T * np.repeat(weights, 2)
            params = np.linalg.solve(J @ a + np.diag(model), J @ b)
            resid = np.linalg.norm((A @ params) - target, axis=1) * f
            weights = mask * (1 + (resid / (eps * scale)) ** 2) ** (-1.27)
        t, s, m, k, b, a, j, proj_y = params
        H = np.array([[1 + m + b, -k + a, t], [k + a, 1 + m - b, s], [j, proj_y, 1.0]])
        return np.linalg.inv(norm) @ H @ norm, weights.sum()

    aff, _ = calc([1e-7] * 4 + [1e9] * 4)
    proj, q = calc([1e-7] * 4 + [0.11, 0.11, 0.032, 0.032])
    return aff, proj, q


def pair(a, b, p, scale=1.0):
    if len(p) < 4:
        return np.eye(3), np.eye(3), 0
    q, st, err = cv.calcOpticalFlowPyrLK(
        a, b, p, None, winSize=(35, 35), maxLevel=3, criteria=(3, 20, 0.003)
    )
    pick = (st[:, 0] > 0) & (err[:, 0] < 25)
    x, y = p[pick, 0], q[pick, 0]
    return fit(x, y, scale=scale, center=np.array(a.shape[1::-1]) * 0.5)


def cumul(T):
    C = [np.eye(3)]
    for t in T:
        C.append(t @ C[-1])
    return np.stack(C)


def apply(T, h):
    y = (T[:, :2, :2] @ h[:, :, None])[:, :, 0] + T[:, :2, 2]
    z = (T[:, 2, :2] * h).sum(1) + T[:, 2, 2]
    z = np.where(abs(z) > 0.05, z, 1.0)
    return y / z[:, None]


def stabilize(h, conf, ref):
    """Return coordinates in the chosen reference frame."""
    return apply(conf[ref] @ np.linalg.inv(conf), h)
