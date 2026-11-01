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


def synth_spine(seed=3):
    """Synthetic sagittal T2-like lumbar spine, 900 x 460 pixels, L1 to S1 (no patient data).

    Returns (img, discs, canal_x): img in [0, 1]; discs maps 'L4/L5' etc. to the disc row;
    canal_x(row) gives the column of the spinal canal at that row.
    """
    H, W = 900, 460
    img = np.full((H, W), 0.08)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)

    def curve_x(y):  # lordosis: anterior bulge around L3-L4
        return 205 + 38 * np.sin((y - 60) / 760 * np.pi)

    def rot_rect(cy, h, w, ang, val, cx=None):
        cx = curve_x(cy) if cx is None else cx
        c, s = np.cos(ang), np.sin(ang)
        u = (xx - cx) * c + (yy - cy) * s
        v = -(xx - cx) * s + (yy - cy) * c
        m = (np.abs(u) < w / 2) & (np.abs(v) < h / 2)
        # rounded corners
        m &= ((np.abs(u) - (w / 2 - 10)).clip(0) ** 2 + (np.abs(v) - (h / 2 - 10)).clip(0) ** 2) < 100
        img[m] = val
        return m

    def tilt(y):
        return 0.08 * np.cos((y - 60) / 760 * np.pi)

    names = ["L1", "L2", "L3", "L4", "L5"]
    vh, dh = 90, 28
    y = 70
    centers, discs = {}, {}
    # T12 partial on top
    rot_rect(y - (vh + dh) / 2 - 30, vh, 150, tilt(y), 0.40)
    for i, n in enumerate(names):
        cy = y + vh / 2
        m = rot_rect(cy, vh, 150 + 4 * i, tilt(cy), 0.42)
        img[m & (np.random.default_rng(i).random((H, W)) < 0.02)] = 0.55
        centers[n] = cy
        dy = cy + vh / 2 + dh / 2
        nxt = names[i + 1] if i < 4 else "S1"
        lbl = f"{n}/{nxt}"
        bright = 0.85 if i < 3 else (0.55 if i == 3 else 0.62)  # degenerated lower discs darker
        rot_rect(dy, dh - 4, 140 + 4 * i, tilt(dy), bright)
        rot_rect(dy, dh * 0.45, 70, tilt(dy), min(1.0, bright + 0.12), cx=curve_x(dy) - 15)
        discs[lbl] = dy
        y = cy + vh / 2 + dh
    # sacrum
    rot_rect(y + 70, 150, 165, 0.65, 0.40, cx=curve_x(y + 70) - 25)

    # spinal canal (bright CSF) posterior to bodies
    off = 108
    for yv in range(0, H):
        cx = curve_x(yv) + off
        narrow = 0
        for lbl, dy in discs.items():
            if lbl in ("L4/L5",): narrow = max(narrow, 14 * np.exp(-((yv - dy) / 16) ** 2))
            elif lbl in ("L3/L4", "L5/S1"): narrow = max(narrow, 7 * np.exp(-((yv - dy) / 16) ** 2))
        half = 22 - narrow
        if yv < H - 120:
            img[yv, int(cx - half):int(cx + half)] = 0.95
            # cord / conus and roots
            if yv < 120:
                img[yv, int(cx - 9):int(cx + 9)] = 0.45
            else:
                for k in (-8, 0, 8):
                    if abs(k) < half - 3:
                        img[yv, int(cx + k)] = 0.6
        # ligamentum and posterior elements
        img[yv, int(cx + half):int(cx + half + 8)] = 0.15
        img[yv, int(cx + half + 8):int(cx + half + 70)] = 0.30
        if (yv // 60) % 2 == 0:
            img[yv, int(cx + half + 25):int(cx + half + 60)] = 0.62  # spinous fat/processes
    # anterior fat & soft tissue
    img[:, :60] = 0.18
    img = gaussian_filter(img, 1.6) + np.random.default_rng(seed).normal(0, 0.03, img.shape)
    img = np.clip(img, 0, 1)
    return img, discs, (lambda r: curve_x(r) + 82)
