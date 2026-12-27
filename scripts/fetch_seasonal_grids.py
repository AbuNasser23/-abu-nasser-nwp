#!/usr/bin/env python3
"""Fetch and convert NOAA CPC CFSv2 seasonal raw NetCDF-4 files into compact JSON grids
for Marsad Abu Nasser's dark canvas renderer.

Files fetched daily from NOAA CPC:
  - glbPrecSea.nc (seasonal precipitation anomaly)
  - glbT2mSea.nc  (seasonal 2m temperature anomaly)
  - glbSSTSea.nc  (seasonal sea surface temperature anomaly)

Outputs under public/data/seasonal_grids/:
  - cfsv2_rain.json
  - cfsv2_temp.json
  - cfsv2_sst.json
  - meta.json

Requirements:
  pip install netCDF4 numpy
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.request
from datetime import datetime, timezone
from typing import Any

import numpy as np
from netCDF4 import Dataset

OUTPUT_DIR = os.path.join("public", "data", "seasonal_grids")
BASE_URL = "https://www.cpc.ncep.noaa.gov/products/CFSv2/dataInd3"

PRODUCTS = [
    {"id": "cfsv2_rain", "file": "glbPrecSea.nc", "unit": "mm/day", "var_hints": ["anom", "prec", "PRATE", "prate"]},
    {"id": "cfsv2_temp", "file": "glbT2mSea.nc", "unit": "C", "var_hints": ["anom", "t2m", "TMP", "tmp"]},
    {"id": "cfsv2_sst", "file": "glbSSTSea.nc", "unit": "C", "var_hints": ["anom", "sst", "TMP", "tmp"]},
]

# Stride keeps each JSON file compact (~100-250 KB) while preserving regional smoothness
LAT_STRIDE = 2
LON_STRIDE = 2
SEASON_INDICES = {
    "jfm_2027": 0,  # Winter (Jan-Mar)
    "fma_2027": 1,
    "mam_2027": 2,  # Spring (Mar-May)
}


def download_file(url: str, dest: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "MarsadAbuNasser/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        with open(dest, "wb") as fh:
            fh.write(resp.read())
        return resp.headers.get("Last-Modified") or ""


def find_data_var(ds: Dataset, hints: list[str]) -> str:
    skip = {"lat", "latitude", "lon", "longitude", "time", "lead", "season", "step", "ens"}
    candidates = [name for name in ds.variables if name.lower() not in skip and ds.variables[name].ndim >= 2]
    for hint in hints:
        for name in candidates:
            if hint.lower() in name.lower():
                return name
    if not candidates:
        raise ValueError(f"No gridded data variable found in dataset: {list(ds.variables.keys())}")
    return candidates[0]


def find_coord(ds: Dataset, names: list[str]) -> np.ndarray:
    for n in names:
        if n in ds.variables:
            return np.asarray(ds.variables[n][:], dtype=float)
    raise ValueError(f"Missing coordinate among {names}; available: {list(ds.variables.keys())}")


def convert_nc_to_json(nc_path: str, product: dict[str, Any], last_modified: str) -> dict[str, Any]:
    with Dataset(nc_path, "r") as ds:
        lats = find_coord(ds, ["lat", "latitude", "Y"])
        lons = find_coord(ds, ["lon", "longitude", "X"])
        var_name = find_data_var(ds, product["var_hints"])
        var = ds.variables[var_name]
        raw = np.ma.filled(var[:], np.nan).astype(float)

        # Normalize to 3D shape: (season_lead, ny, nx)
        if raw.ndim == 2:
            raw = raw[np.newaxis, :, :]
        elif raw.ndim > 3:
            raw = raw.reshape((-1, raw.shape[-2], raw.shape[-1]))

        # Ensure latitude runs south -> north
        if lats[0] > lats[-1]:
            lats = lats[::-1]
            raw = raw[:, ::-1, :]

        # Normalize longitudes from 0..360 to -180..180 for seamless regional mapping
        lons_norm = np.where(lons > 180.0, lons - 360.0, lons)
        order = np.argsort(lons_norm)
        lons_sorted = lons_norm[order]
        raw = raw[:, :, order]

        # Subsample to keep payload light for browser canvas rendering
        lats_sub = lats[::LAT_STRIDE]
        lons_sub = lons_sorted[::LON_STRIDE]

        seasons_out: dict[str, list[float | None]] = {}
        for label, idx in SEASON_INDICES.items():
            if idx >= raw.shape[0]:
                continue
            grid = raw[idx, ::LAT_STRIDE, ::LON_STRIDE]
            # Convert kg/m2/s precipitation rate to mm/day when magnitude looks like SI rate
            if product["id"] == "cfsv2_rain" and np.nanmax(np.abs(grid)) < 0.05:
                grid = grid * 86400.0
            flat: list[float | None] = []
            for v in grid.ravel():
                if not np.isfinite(v) or abs(v) > 999.0:
                    flat.append(None)
                else:
                    flat.append(round(float(v), 2))
            seasons_out[label] = flat

        return {
            "id": product["id"],
            "variable": var_name,
            "unit": product["unit"],
            "source": "NOAA / NCEP CPC CFSv2",
            "lastModified": last_modified,
            "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "west": round(float(lons_sub[0]), 3),
            "east": round(float(lons_sub[-1]), 3),
            "south": round(float(lats_sub[0]), 3),
            "north": round(float(lats_sub[-1]), 3),
            "nx": int(len(lons_sub)),
            "ny": int(len(lats_sub)),
            "seasons": seasons_out,
        }


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    meta: dict[str, Any] = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "NOAA / NCEP CPC CFSv2 (dataInd3)",
        "products": {},
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        for product in PRODUCTS:
            url = f"{BASE_URL}/{product['file']}"
            nc_path = os.path.join(tmpdir, product["file"])
            print(f"Downloading {url} ...")
            last_mod = download_file(url, nc_path)
            payload = convert_nc_to_json(nc_path, product, last_mod)
            out_path = os.path.join(OUTPUT_DIR, f"{product['id']}.json")
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, separators=(",", ":"), ensure_ascii=False)
            meta["products"][product["id"]] = {
                "file": f"{product['id']}.json",
                "nx": payload["nx"],
                "ny": payload["ny"],
                "seasons": list(payload["seasons"].keys()),
                "lastModified": last_mod,
                "sizeBytes": os.path.getsize(out_path),
            }
            print(f"Saved {out_path} ({os.path.getsize(out_path)} bytes)")

    meta_path = os.path.join(OUTPUT_DIR, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(f"Done. Metadata written to {meta_path}")


if __name__ == "__main__":
    main()
