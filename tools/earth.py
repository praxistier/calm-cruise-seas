"""Makes earth/: the sharp satellite pictures the app shows when the globe is close. Run once, by hand.

  python tools/earth.py <folder for downloads> <land picture, 16384 x 8192> earth

The world is cut into overlapping pieces of 45 by 30 degrees, one every 22.5 by 15 degrees, so a
route nearly always fits in one. <col>-<row>.jpg is the picture, <col>-<row>-land.png says where land
is. Column 0 starts at 180W, row 0 at 60S. Pieces with only open sea are left out; index.json lists the rest.

Picture: NASA Blue Marble Next Generation with sea floor, free to use. The tiles come from a public copy.
"""
import concurrent.futures as cf
import io
import json
import pathlib
import sys
import urllib.request

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

Image.MAX_IMAGE_PIXELS = None
TILES = "https://s3.amazonaws.com/com.modestmaps.bluemarble"
Z = 7
N = 2**Z
WIDE, HIGH = 45, 30
COLS = [n * 22.5 - 180 for n in range(16)]
ROWS = [n * 15 - 60 for n in range(8)]
W, H = 3072, 2048


def tile(folder, x, y):
    path = folder / f"{y}-{x}.jpg"
    if not path.exists():
        for left in range(4, -1, -1):
            try:
                data = urllib.request.urlopen(f"{TILES}/{Z}-r{y}-c{x}.jpg", timeout=20).read()
                break
            except OSError:
                if not left:  # a few tiles are missing there: use a quarter of the coarser one
                    data = urllib.request.urlopen(f"{TILES}/{Z - 1}-r{y // 2}-c{x // 2}.jpg", timeout=20).read()
                    left, top = x % 2 * 128, y % 2 * 128
                    big = Image.open(io.BytesIO(data)).crop((left, top, left + 128, top + 128)).resize((256, 256), Image.BICUBIC)
                    big.save(path, quality=92)
                    return np.asarray(big.convert("RGB"))
        path.write_bytes(data)
    return np.asarray(Image.open(path).convert("RGB"))


def tone(picture, land):
    """Deep water is almost black in NASA's picture. Lifted, one wave color looks the same everywhere."""
    picture = np.clip(picture, 0, 1)
    light = (picture @ np.array([0.3, 0.59, 0.11], np.float32))[..., None]
    sea = picture**0.72 * 0.62 + np.array([0.030, 0.125, 0.235], np.float32) * (1 - 0.35 * light)
    return sea * (1 - land) + (picture**0.80 * 1.06 + 0.012) * land


def row_of(lat):
    lat = np.radians(np.clip(lat, -85, 85))
    return (1 - np.log(np.tan(np.pi / 4 + lat / 2)) / np.pi) / 2 * N * 256


def piece(job):
    folder, world, out, col, row = job
    west, south = COLS[col], ROWS[row]
    world = Image.open(world).convert("L")
    pw, ph = world.size
    turned = np.roll(np.asarray(world), -round((west + 180) / 360 * pw), axis=1)
    part = turned[round((90 - south - HIGH) / 180 * ph):round((90 - south) / 180 * ph), :round(WIDE / 360 * pw)]
    if part.max() < 128 or part.min() > 127:
        return None
    y = row_of(south + HIGH - (np.arange(H) + 0.5) / H * HIGH) - 0.5
    x = (west + 180 + (np.arange(W) + 0.5) / W * WIDE) / 360 * N * 256 - 0.5
    x0, x1, y0, y1 = int(x[0] // 256), int(x[-1] // 256) + 1, max(0, int(y[0] // 256)), min(N - 1, int(y[-1] // 256) + 1)
    big = np.concatenate(
        [np.concatenate([tile(folder, c % N, r) for c in range(x0, x1 + 1)], 1) for r in range(y0, y1 + 1)], 0)
    grid = np.meshgrid(y - y0 * 256, x - x0 * 256, indexing="ij")
    picture = np.stack([map_coordinates(big[..., k].astype(np.float32) / 255, grid, order=1, mode="nearest") for k in range(3)], -1)
    shape = Image.fromarray(part)
    land = np.asarray(shape.resize((W, H), Image.BICUBIC), np.float32)[..., None] / 255
    name = f"{col}-{row}"
    Image.fromarray((np.clip(tone(picture, land), 0, 1) * 255 + 0.5).astype(np.uint8)).save(out / f"{name}.jpg", quality=82, optimize=True, progressive=False)
    shape.resize((W // 2, H // 2), Image.BICUBIC).quantize(16).save(out / f"{name}-land.png", optimize=True)
    return name


def main():
    folder, world, out = map(pathlib.Path, sys.argv[1:4])
    out.mkdir(exist_ok=True)
    jobs = [(folder, world, out, c, r) for c in range(len(COLS)) for r in range(len(ROWS))]
    jobs = [j for j in jobs if not (out / f"{j[3]}-{j[4]}-land.png").exists()]
    with cf.ProcessPoolExecutor(3) as pool:
        list(pool.map(piece, jobs))
    names = sorted(p.name[:-9] for p in out.glob("*-land.png"))
    (out / "index.json").write_text(json.dumps({"wide": WIDE, "high": HIGH, "pieces": names}))
    print(len(names), "pieces")


if __name__ == "__main__":
    main()
