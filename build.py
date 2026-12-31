"""Turn NOAA's global wave forecast into small files a phone can download.

Reads significant wave height from the newest complete GFS-Wave run on NOAA's
public storage and writes, into the folder given as the first argument:

  latest.json            which run is current, and how to read the tiles
  <run>/<row>-<col>.bin  one 5 by 5 degree square, 20 x 20 points
  <run>/globe-<n>.png    the whole world every 12 hours, for coloring the app's globe

Each .bin holds one byte per reading, in this order: time step, then latitude
from south to north, then longitude from west to east. The byte is the wave
height in tenths of a metre. 255 means there is no reading (land or ice).

The globe pictures are 720 x 360 grey pixels, north at the top and 180W on the left.
Grey / 30 is the height in metres, up to 8.5. They are smoothed and spread over the
coasts, so they are for looking at, never for giving someone a number.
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


def wave_height(run, step):
    """One global map: 720 rows from 90S up, 1440 columns from 180W, tenths of a metre."""
    url = file_url(run, step)
    lines = fetch(url + ".idx").decode().splitlines()
    at = next(i for i, line in enumerate(lines) if line.split(":")[3] == "HTSGW")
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
        metres = eccodes.codes_get_values(message).reshape(rows, cols)
    finally:
        eccodes.codes_release(message)
    tenths = np.where(metres > 100, MISSING, np.minimum(np.rint(metres * 10), 254)).astype(np.uint8)
    # South to north without the north pole row, and 180W to 180E.
    return np.roll(tenths[::-1][:720], 720, axis=1)


BLUR = 8  # squares of a quarter degree on each side


def globe_picture(tenths):
    """The world at half the detail, with land filled in from the nearest sea."""
    sea = tenths.astype(float)
    sea[tenths == MISSING] = np.nan
    for _ in range(14):
        gaps = np.isnan(sea)
        if not gaps.any():
            break
        near = np.stack([np.roll(sea, by, axis) for axis in (0, 1) for by in (1, -1)])
        known = ~np.isnan(near)
        count = known.sum(axis=0)
        fill = gaps & (count > 0)
        sea[fill] = np.where(known, near, 0).sum(axis=0)[fill] / count[fill]
    sea = np.nan_to_num(sea, nan=5.0)
    for _ in range(2):  # a wide average, so the globe shows soft areas instead of many small spots
        for axis, edge in ((0, "edge"), (1, "wrap")):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (BLUR + 1, BLUR)
            sums = np.cumsum(np.pad(sea, pad, mode=edge), axis=axis)
            wide = 2 * BLUR + 1
            sea = (np.take(sums, range(wide, sums.shape[axis]), axis) - np.take(sums, range(sums.shape[axis] - wide), axis)) / wide
    grey = np.rint(np.minimum(sea, 85) * 3).astype(np.uint8)
    return Image.fromarray(grey[::2, ::2][::-1])


def main():
    out = pathlib.Path(sys.argv[1])
    run = newest_run(dt.datetime.now(dt.timezone.utc))
    name = f"{run:%Y%m%d%H}"
    print("NOAA run", name, flush=True)
    with cf.ThreadPoolExecutor(8) as pool:
        sea = np.stack(list(pool.map(lambda step: wave_height(run, step), STEPS)))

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
    for n, step in enumerate(frames):
        globe_picture(sea[step]).save(folder / f"globe-{n}.png", optimize=True)
    (out / "latest.json").write_text(json.dumps({
        "run": run.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "folder": name,
        "stepHours": 3,
        "steps": len(STEPS),
        "globeStepHours": 3 * GLOBE_STEP,
        "globeFrames": len(frames),
        "source": "NOAA GFS-Wave",
    }))
    np.save(out.parent / "mask.npy", (sea != MISSING).any(axis=0)) if "--mask" in sys.argv else None
    print(count, "squares written")


if __name__ == "__main__":
    main()
