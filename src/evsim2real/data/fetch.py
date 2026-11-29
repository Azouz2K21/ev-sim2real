"""Download the public vehicle logs used by this project. Raw data is never committed.

eVED  three 2013 Nissan Leafs, one year of driving: speed, HV battery current and voltage,
      state of charge, outside temperature, heater and A/C power, road elevation.
      https://bitbucket.org/datarepo/eved-dataset  (built on https://github.com/gsoh/VED)
TUM   CUPRA Born / VW ID.3 telemetry: pack, stator, rotor and coolant temperatures.
      https://zenodo.org/records/17532823  (record says CC BY 4.0, the archive's README
      says CC BY-NC 4.0: treat it as non-commercial)
"""
from __future__ import annotations

import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

EVED_URL = "https://bitbucket.org/datarepo/eved-dataset/raw/HEAD/data/eVED.zip"
TUM_URL = "https://zenodo.org/records/17532823/files/electric-vehicle-uds-dataset-public.zip?download=1"
LEAF_IDS = (10, 455, 541)  # the battery-electric vehicles in VED's static vehicle table
TUM_VEHICLES = ("CUP1", "CUP2", "CUP3", "CUP4", "CUP5")
AGENT = {"User-Agent": "evsim2real-data-fetch/1.0"}

EVED_COLUMNS = [
    "DayNum", "VehId", "Trip", "Timestamp(ms)", "Vehicle Speed[km/h]", "OAT[DegC]",
    "Air Conditioning Power[Watts]", "Air Conditioning Power[kW]", "Heater Power[Watts]",
    "HV Battery Current[A]", "HV Battery SOC[%]", "HV Battery Voltage[V]",
    "Elevation Smoothed[m]", "Gradient",
]


class _RangeFile(io.RawIOBase):
    """Read a remote file with HTTP range requests so that single zip members can be fetched."""

    def __init__(self, url):
        request = urllib.request.Request(url, headers={**AGENT, "Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            self.size = int(response.headers["Content-Range"].split("/")[-1])
            self.url = response.geturl()
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        request = urllib.request.Request(self.url, headers={**AGENT, "Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(request, timeout=600) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _download(url, target):
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers=AGENT)
    with urllib.request.urlopen(request, timeout=600) as response, open(partial, "wb") as sink:
        shutil.copyfileobj(response, sink, 1 << 20)
    partial.replace(target)
    return target


def fetch_eved(data_dir="data", vehicle_ids=LEAF_IDS, log=print):
    """Download eVED (about 660 MB) and keep only the electric vehicles."""
    data_dir = Path(data_dir)
    out = data_dir / "leaf_raw.parquet"
    if out.exists():
        log(f"{out} already present")
        return out
    log("downloading eVED (about 660 MB)")
    archive = _download(EVED_URL, data_dir / "raw" / "eVED.zip")
    frames = []
    with zipfile.ZipFile(archive) as bundle:
        weeks = sorted(n for n in bundle.namelist() if n.endswith(".csv"))
        for index, name in enumerate(weeks, 1):
            with bundle.open(name) as handle:
                for chunk in pd.read_csv(handle, usecols=EVED_COLUMNS, chunksize=200_000):
                    keep = chunk[chunk["VehId"].isin(vehicle_ids)]
                    if len(keep):
                        frames.append(keep)
            log(f"  week {index}/{len(weeks)}: {sum(map(len, frames))} electric-vehicle rows so far")
    table = pd.concat(frames, ignore_index=True)
    table.to_parquet(out, index=False)
    log(f"wrote {out} ({len(table)} rows)")
    return out


def fetch_tum(data_dir="data", vehicles=TUM_VEHICLES, log=print):
    """Fetch single vehicle logs out of the 620 MB archive (about 150 MB for the five CUPRAs)."""
    out_dir = Path(data_dir) / "tum"
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [v for v in vehicles if not (out_dir / f"{v}.parquet").exists()]
    if not missing:
        log(f"{out_dir} already complete")
        return out_dir
    with zipfile.ZipFile(io.BufferedReader(_RangeFile(TUM_URL), buffer_size=4 << 20)) as bundle:
        wanted = {f"{v}.parquet" for v in missing} | {"value_overview.csv"}
        for info in bundle.infolist():
            name = info.filename.rsplit("/", 1)[-1]
            if name in wanted:
                log(f"downloading {name} ({info.compress_size / 1e6:.0f} MB)")
                partial = out_dir / (name + ".part")
                with bundle.open(info) as source, open(partial, "wb") as sink:
                    shutil.copyfileobj(source, sink, 1 << 20)
                partial.replace(out_dir / name)
    return out_dir
