import numpy as np
from scipy.ndimage import gaussian_filter


def _pair(reference, estimate):
    a, b = (np.asarray(x, dtype=np.float64) for x in (reference, estimate))
    if (
        a.shape != b.shape
        or not a.size
        or not (a.ndim == 2 or (a.ndim == 3 and a.shape[2] in (1, 3)))
    ):
        raise ValueError("Use equally sized HW or HWC images with one or three channels")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Image values must be finite")
    if min(a.min(), b.min()) < 0 or max(a.max(), b.max()) > 1:
        raise ValueError("Expected values in [0, 1]")
    return a, b


def psnr(reference, estimate):
    a, b = _pair(reference, estimate)
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else float(-10 * np.log10(mse))


def ssim(reference, estimate):
    a, b = _pair(reference, estimate)
    if min(a.shape[:2]) < 11:
        raise ValueError("SSIM needs images of at least 11 by 11 pixels")

    def window(x):
        return gaussian_filter(x, sigma=1.5, radius=5, axes=(0, 1))[5:-5, 5:-5]

    mu_a, mu_b = window(a), window(b)
    var_a = window(a * a) - mu_a**2
    var_b = window(b * b) - mu_b**2
    covariance = window(a * b) - mu_a * mu_b
    luminance = (2 * mu_a * mu_b + 0.01**2) / (mu_a**2 + mu_b**2 + 0.01**2)
    contrast = (2 * covariance + 0.03**2) / (var_a + var_b + 0.03**2)
    return float(np.mean(luminance * contrast))
