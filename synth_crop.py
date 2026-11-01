"""Synthetic 64x64 schematic of a sagittal T2 crop at a lumbar disc level.
Drawn procedurally for illustration only; it contains no patient data."""
import numpy as np
from scipy.ndimage import gaussian_filter

def synth_crop(n=64, seed=7):
    y, x = np.mgrid[0:n, 0:n].astype(float)
    img = np.full((n, n), 0.12)
    # vertebral bodies (anterior = left), upper and lower, posterior edge slightly curved
    post = 26 + 1.5 * np.sin(y / n * np.pi)
    img[(x < post) & (y < 21)] = 0.42
    img[(x < post) & (y > 43)] = 0.42
    # endplates
    img[(x < post) & ((np.abs(y - 21) < 1) | (np.abs(y - 43) < 1))] = 0.22
    # disc with bright nucleus and posterior bulge
    disc = (y >= 22) & (y <= 42) & (x < post + 5 * np.exp(-((y - 32) / 6) ** 2))
    img[disc] = 0.55
    nuc = ((x - 10) / 12) ** 2 + ((y - 32) / 6) ** 2 < 1
    img[nuc] = 0.82
    # spinal canal: bright CSF band, narrowed at disc level from both sides
    lf = 47 - 3.5 * np.exp(-((y - 33) / 5) ** 2)          # ligamentum flavum bulge
    ant = post + 1 + 4.5 * np.exp(-((y - 32) / 6) ** 2)   # disc bulge
    canal = (x > ant) & (x < lf)
    img[canal] = 0.95
    # cauda equina rootlets
    for cx in (34.5, 38.0, 41.5):
        img[canal & (np.abs(x - cx - 0.8 * np.sin(y / 9)) < 0.6)] = 0.55
    # ligamentum flavum (dark) and posterior elements with fat
    img[(x >= lf) & (x < lf + 3)] = 0.18
    img[x >= 50] = 0.33
    fat = ((x - 57) / 4) ** 2 + ((y - 16) / 7) ** 2 < 1
    img[fat] = 0.75
    fat2 = ((x - 58) / 4) ** 2 + ((y - 50) / 6) ** 2 < 1
    img[fat2] = 0.7
    img = gaussian_filter(img, 0.9)
    img += np.random.default_rng(seed).normal(0, 0.035, img.shape)
    return np.clip(img, 0, 1)
