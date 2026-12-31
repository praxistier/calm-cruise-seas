"""Turn NOAA's global wave forecast into small files a phone can download.

Reads significant wave height from the newest complete GFS-Wave run on NOAA's
public storage and writes, into the folder given as the first argument:

  latest.json            which run is current, and how to read the tiles
  <run>/<row>-<col>.bin  one 5 by 5 degree square, 20 x 20 points
  <run>/sea-<n>.png      the whole world every 12 hours, for coloring the app's globe
  <run>/high-<n>.bin     the wave height every 2 degrees, for the numbers on the globe
  <run>/globe-<n>.png    an older kind of sea-<n>.png, kept for older versions of the app

Each .bin holds one byte per reading, in this order: time step, then latitude
from south to north, then longitude from west to east. The byte is the wave
height in tenths of a metre. 255 means there is no reading (land or ice).

The globe pictures are 720 x 360 grey pixels, north at the top and 180W on the left.
Grey / 30 is the height in metres, up to 8.5. They are smoothed and spread over the
coasts, so they are for looking at, never for giving someone a number.

The sea pictures have the same size. Red is the height, as above but hardly smoothed. Green and
blue say which way the waves go: (value - 128) / 120 is how far east and how far north.

Each high file is 90 rows from 90S up and 180 columns from 180W, one byte each like the .bin files.
"""
import concurrent.futures as cf
import datetime as dt
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

import eccodes
import numpy as np
from PIL import Image

BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
STEPS = list(range(0, 385, 3))
GRID = 0.25
TILE = 5
POINTS = int(TILE / GRID)
MISSING = 255
GLOBE_STEP = 4  # every fourth step, which is 12 hours


def fetch(url, byte_range=None, tries=4):
    request = urllib.request.Request(url, headers={"Range": f"bytes={byte_range}"} if byte_range else {})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                raise
            if attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == tries - 1:
                raise
        time.sleep(2**attempt)


def file_url(run, step):
    return f"{BUCKET}/gfs.{run:%Y%m%d}/{run:%H}/wave/gridded/gfswave.t{run:%H}z.global.0p25.f{step:03d}.grib2"


def newest_run(now):
    """The last step is uploaded last, so if it is there the run is complete."""
    run = now.replace(hour=now.hour // 6 * 6, minute=0, second=0, microsecond=0)
    for _ in range(8):
        try:
            fetch(file_url(run, STEPS[-1]) + ".idx")
            return run
        except urllib.error.HTTPError:
            run -= dt.timedelta(hours=6)
    raise SystemExit("No complete NOAA run found in the last two days")


def read_map(run, step, name):
    """One global map as NOAA has it, turned to 720 rows from 90S up and 1440 columns from 180W."""
    url = file_url(run, step)
    lines = fetch(url + ".idx").decode().splitlines()
    at = next(i for i, line in enumerate(lines) if line.split(":")[3] == name)
    start = int(lines[at].split(":")[1])
    end = int(lines[at + 1].split(":")[1]) - 1 if at + 1 < len(lines) else ""
    message = eccodes.codes_new_from_message(fetch(url, f"{start}-{end}"))
    try:
        rows, cols = eccodes.codes_get(message, "Nj"), eccodes.codes_get(message, "Ni")
        first = (
            eccodes.codes_get(message, "latitudeOfFirstGridPointInDegrees"),
            eccodes.codes_get(message, "longitudeOfFirstGridPointInDegrees"),
        )
        if (rows, cols) != (721, 1440) or first != (90, 0):
            raise SystemExit(f"NOAA changed the grid: {rows} x {cols} from {first}")
        eccodes.codes_set(message, "missingValue", 9999)
        values = eccodes.codes_get_values(message).reshape(rows, cols)
    finally:
        eccodes.codes_release(message)
    # South to north without the north pole row, and 180W to 180E.
    return np.roll(values[::-1][:720], 720, axis=1)


def wave_height(run, step):
    """Tenths of a metre."""
    metres = read_map(run, step, "HTSGW")
    return np.where(metres > 100, MISSING, np.minimum(np.rint(metres * 10), 254)).astype(np.uint8)


def wave_way(run, step):
    """Which way the waves go, as two maps: how far east and how far north."""
    degrees = read_map(run, step, "DIRPW")  # where they come from
    turn = np.radians(np.where(degrees > 400, np.nan, degrees) + 180)
    return np.sin(turn), np.cos(turn)


def smooth_world(sea, blur, empty):
    """The world at half the detail, with land filled in from the nearest sea. blur is in quarter degrees."""
    for _ in range(14):
        gaps = np.isnan(sea)
        if not gaps.any():
            break
        near = np.stack([np.roll(sea, by, axis) for axis in (0, 1) for by in (1, -1)])
        known = ~np.isnan(near)
        count = known.sum(axis=0)
        fill = gaps & (count > 0)
        sea[fill] = np.where(known, near, 0).sum(axis=0)[fill] / count[fill]
    sea = np.nan_to_num(sea, nan=empty)
    for _ in range(2):  # a wide average, so the globe shows soft areas instead of many small spots
        for axis, edge in ((0, "edge"), (1, "wrap")):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (blur + 1, blur)
            sums = np.cumsum(np.pad(sea, pad, mode=edge), axis=axis)
            wide = 2 * blur + 1
            sea = (np.take(sums, range(wide, sums.shape[axis]), axis) - np.take(sums, range(sums.shape[axis] - wide), axis)) / wide
    return sea[::2, ::2][::-1]


def heights(tenths):
    return np.where(tenths == MISSING, np.nan, tenths.astype(float))


def grey(sea):
    return np.rint(np.minimum(sea, 85) * 3).astype(np.uint8)


def globe_picture(tenths):
    return Image.fromarray(grey(smooth_world(heights(tenths), 8, 5.0)))


def sea_picture(tenths, way):
    east, north = (smooth_world(part, 4, 0.0) for part in way)
    # Steps of 8 keep the file small. Nobody can see the difference in a direction.
    sides = [np.clip(np.rint((128 + part * 120) / 8) * 8, 0, 255).astype(np.uint8) for part in (east, north)]
    return Image.fromarray(np.dstack([grey(smooth_world(heights(tenths), 1, 5.0)), *sides]))


def draw(job):
    folder, n, tenths, way = job
    globe_picture(tenths).save(folder / f"globe-{n}.png", optimize=True)
    sea_picture(tenths, way).save(folder / f"sea-{n}.png", optimize=True)
    (folder / f"high-{n}.bin").write_bytes(tenths[::8, ::8].tobytes())


def main():
    out = pathlib.Path(sys.argv[1])
    run = newest_run(dt.datetime.now(dt.timezone.utc))
    name = f"{run:%Y%m%d%H}"
    print("NOAA run", name, flush=True)
    with cf.ThreadPoolExecutor(8) as pool:
        sea = np.stack(list(pool.map(lambda step: wave_height(run, step), STEPS)))

        ways = list(pool.map(lambda step: wave_way(run, step), STEPS[::GLOBE_STEP]))

    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for row in range(180 // TILE):
        for col in range(360 // TILE):
            tile = sea[:, row * POINTS:(row + 1) * POINTS, col * POINTS:(col + 1) * POINTS]
            if (tile != MISSING).any():  # squares with no sea get no file
                (folder / f"{row}-{col}.bin").write_bytes(tile.tobytes())
                count += 1
    if count < 1000:
        raise SystemExit(f"Only {count} squares have sea in them, so something is wrong")
    frames = range(0, len(STEPS), GLOBE_STEP)
    with cf.ProcessPoolExecutor() as pool:  # drawing is slow, so every core helps
        list(pool.map(draw, [(folder, n, sea[step], ways[n]) for n, step in enumerate(frames)]))
    (out / "latest.json").write_text(json.dumps({
        "run": run.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "folder": name,
        "stepHours": 3,
        "steps": len(STEPS),
        "globeStepHours": 3 * GLOBE_STEP,
        "globeFrames": len(frames),
        "seaPictures": True,
        "source": "NOAA GFS-Wave",
    }))
    np.save(out.parent / "mask.npy", (sea != MISSING).any(axis=0)) if "--mask" in sys.argv else None
    print(count, "squares written")


if __name__ == "__main__":
    main()
