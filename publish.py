#!/usr/bin/env python3
"""Publish one complete ECMWF, GFS, or ICON cycle as static float32 packs.

The observatory is not modified. This writer keeps two finished cycles and
replaces current.json only after the new cycle has been checked on disk.
A failed model does not delete the other model's pointer.
"""
from __future__ import annotations

import argparse
import gzip
import http.client
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from eccodes import codes_get, codes_get_values, codes_new_from_message, codes_release

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:  # pragma: no cover - optional fallback for minimal test envs
    requests = None
    HTTPAdapter = None

ECCODES_LOCK = threading.Lock()
_SESSION_LOCAL = threading.local()

SOUTH, NORTH, WEST, EAST = -2.0, 32.0, 32.0, 75.0
GRID_SPECS = {
    "ecmwf": {"spacing": 0.1, "nx": 431, "ny": 341},
    "gfs": {"spacing": 0.25, "nx": 173, "ny": 137},
    "icon": {"spacing": 0.125, "nx": 345, "ny": 273},
}
ICON_BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon/p"
ICON_SURFACE = {
    "T_2M": "t2m",
    "TD_2M": "td2m",
    "RELHUM_2M": "rh2m",
    "PMSL": "mslp",
    "U_10M": "u10",
    "V_10M": "v10",
    "VMAX_10M": "gusts",
    "TOT_PREC": "precip",
    "CAPE_ML": "cape",
}
ICON_PL = {"T": "t", "RELHUM": "rh", "U": "u", "V": "v", "FI": "z"}
ICON_LEVEL_PA = {850: 85000, 700: 70000, 500: 50000, 300: 30000}


def grid_spec(model: str) -> dict:
    try:
        return GRID_SPECS[model]
    except KeyError as exc:
        raise RuntimeError(f"unknown model {model}") from exc
UA = "abusnasir-obs/1.0"
HORIZON = 240
KEEP_DEFAULT = 2
CORE = (
    "t2m", "td2m", "rh2m", "mslp", "u10", "v10", "gusts", "precip", "cape",
    "t850", "rh850", "td850", "z850", "u850", "v850",
    "t700", "rh700", "td700", "z700", "u700", "v700",
    "t500", "rh500", "z500", "u500", "v500",
    "t300", "rh300", "z300", "u300", "v300",
)
LEVELS = (850, 700, 500, 300)
ECMWF_SURFACE = {
    "2t": "t2m",
    "2d": "td2m",
    "msl": "mslp",
    "10u": "u10",
    "10v": "v10",
    "10fg": "gusts",
    "tp": "precip",
    "mucape": "cape",
    "skt": "skt",
    "tcwv": "tcwv",
    "100u": "u100",
    "100v": "v100",
    "mx2t3": "mx2t3",
    "mn2t3": "mn2t3",
    "ptype": "ptype",
}
ECMWF_PL = {"t": "t", "r": "rh", "z": "z", "gh": "z", "u": "u", "v": "v"}
ECMWF_DISPLAY = ("skt", "tcwv", "u100", "v100", "mx2t3", "mn2t3", "ptype")


def published_names(model: str) -> list[str]:
    names = list(CORE)
    if model == "ecmwf":
        names.extend(ECMWF_DISPLAY)
    return names


def horizon_hours(model: str, run: datetime | None = None) -> int:
    """Return the provider-native horizon for this model cycle."""
    if model == "ecmwf" and run is not None and run.hour in (6, 18):
        return 144
    if model == "icon" and run is not None and run.hour in (6, 18):
        return 120
    if model == "icon":
        return 180
    if model in ("ecmwf", "gfs"):
        return HORIZON
    raise RuntimeError(f"unknown model {model}")


def hours(model: str, run: datetime | None = None) -> list[int]:
    """Use the native forecast cadence and the selected cycle's native horizon."""
    horizon = horizon_hours(model, run)
    if model == "ecmwf":
        early = list(range(0, min(144, horizon) + 1, 3))
        return early + (list(range(150, horizon + 1, 6)) if horizon > 144 else [])
    if model == "gfs":
        return list(range(0, 121, 3)) + list(range(126, horizon + 1, 6))
    if model == "icon":
        return list(range(0, horizon + 1, 3))
    raise RuntimeError(f"unknown model {model}")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def stamp_of(run: datetime) -> str:
    return run.strftime("%Y%m%dT%HZ")


def iso_of(run: datetime) -> str:
    return run.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(text: str) -> datetime:
    raw = text.replace(".000Z", "Z")
    return datetime.strptime(raw, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def candidates(model: str, now: datetime, lookback: int = 8) -> list[datetime]:
    if model not in ("ecmwf", "gfs", "icon"):
        raise RuntimeError(f"unknown model {model}")
        step = 12 if model == "ecmwf" else 6
    hour = (now.hour // step) * step
    cur = now.replace(hour=hour, minute=0, second=0, microsecond=0)
    return [cur - timedelta(hours=step * i) for i in range(lookback)]


def expected_times(run: datetime, model: str) -> list[str]:
    return [iso_of(run + timedelta(hours=hour)) for hour in hours(model, run)]


def head_ok(url: str, timeout: int = 20) -> bool:
    """Probe an index URL; fall back to a one-byte GET if the host rejects HEAD."""
    for attempt in range(3):
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        fallback_get = False
        try:
            with urllib.request.urlopen(req, timeout=timeout) as res:
                return 200 <= res.status < 300
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 405, 501):
                fallback_get = True
            elif exc.code not in (429, 500, 502, 503, 504):
                return exc.code in (200, 206)
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError):
            pass

        if fallback_get:
            probe = urllib.request.Request(
                url,
                headers={"User-Agent": UA, "Range": "bytes=0-0"},
            )
            try:
                with urllib.request.urlopen(probe, timeout=timeout) as res:
                    if res.status not in (200, 206):
                        return False
                    res.read(1)
                    return True
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504):
                    return False
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError):
                pass

        if attempt == 0:
            time.sleep(0.4)
    return False


class _FatalHttpError(RuntimeError):
    pass


def _http_session():
    if requests is None:
        return None
    pid = os.getpid()
    sess = getattr(_SESSION_LOCAL, "session", None)
    sess_pid = getattr(_SESSION_LOCAL, "pid", None)
    if sess is None or sess_pid != pid:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"User-Agent": UA})
        _SESSION_LOCAL.session = sess
        _SESSION_LOCAL.pid = pid
    return sess


def fetch(url: str, timeout: int = 20) -> bytes:
    delay = 1.0
    last = "fetch failed"
    sess = _http_session()
    for _ in range(3):
        if sess is not None:
            try:
                res = sess.get(url, timeout=timeout)
                if res.status_code in (429, 500, 502, 503, 504):
                    last = f"{res.status_code} {url}"
                elif not (200 <= res.status_code < 300):
                    raise _FatalHttpError(f"{res.status_code} {url}")
                else:
                    return res.content
            except _FatalHttpError as exc:
                raise RuntimeError(str(exc)) from exc
            except Exception as exc:
                last = str(exc)
        else:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as res:
                    return res.read()
            except urllib.error.HTTPError as exc:
                last = f"{exc.code} {url}"
                if exc.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(last) from exc
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError) as exc:
                last = str(exc)
        time.sleep(delay)
        delay = min(delay * 2, 5.0)
    raise RuntimeError(last)


def fetch_range(url: str, start: int, end: int, timeout: int = 30) -> bytes:
    delay = 1.0
    expected_len = end - start
    last = "range failed"
    sess = _http_session()
    for _ in range(3):
        if sess is not None:
            try:
                res = sess.get(
                    url,
                    headers={"Range": f"bytes={start}-{end - 1}"},
                    timeout=timeout,
                )
                if res.status_code in (429, 500, 502, 503, 504):
                    last = f"{res.status_code} {url}"
                elif res.status_code not in (200, 206):
                    raise _FatalHttpError(f"{res.status_code} {url}")
                else:
                    data = res.content
                    if res.status_code == 206 and len(data) != expected_len:
                        raise RuntimeError(f"incomplete range {len(data)}/{expected_len} {url}")
                    return data
            except _FatalHttpError as exc:
                raise RuntimeError(str(exc)) from exc
            except Exception as exc:
                last = str(exc)
        else:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": UA, "Range": f"bytes={start}-{end - 1}"},
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as res:
                    if res.status not in (200, 206):
                        raise RuntimeError(f"{res.status} {url}")
                    data = res.read()
                    if res.status == 206 and len(data) != expected_len:
                        raise RuntimeError(f"incomplete range {len(data)}/{expected_len} {url}")
                    return data
            except urllib.error.HTTPError as exc:
                last = f"{exc.code} {url}"
                if exc.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(last) from exc
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError, RuntimeError) as exc:
                last = str(exc)
        time.sleep(delay)
        delay = min(delay * 2, 5.0)
    raise RuntimeError(last)


def _coalesce_ranges(
    spans: list[tuple[int, int]],
    *,
    max_gap: int = 262_144,
    max_span: int = 16 * 1024 * 1024,
) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        cur_start, cur_end = merged[-1]
        if start <= cur_end + max_gap and end - cur_start <= max_span:
            merged[-1] = (cur_start, max(cur_end, end))
        else:
            merged.append((start, end))
    return merged


def ecmwf_index_url(run: datetime, hour: int, level_type: str) -> str:
    if level_type not in ("sfc", "pl"):
        raise RuntimeError(f"invalid ECMWF level type {level_type}")
    ymd = run.strftime("%Y%m%d")
    hh = run.strftime("%H")
    stamp = run.strftime("%Y%m%d%H") + "0000"
    return f"https://data.ecmwf.int/forecasts/{ymd}/{hh}z/ifs/0p1/oper/{stamp}-{hour}h-oper-fc-{level_type}.index"


def gfs_idx_url(run: datetime, hour: int) -> str:
    ymd = run.strftime("%Y%m%d")
    hh = run.strftime("%H")
    fff = f"{hour:03d}"
    return f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{fff}.idx"


def step_markers(model: str, run: datetime, hour: int) -> list[str]:
    if model == "ecmwf":
        return [ecmwf_index_url(run, hour, level_type) for level_type in ("sfc", "pl")]
    if model == "gfs":
        return [gfs_idx_url(run, hour)]
    if model == "icon":
        return [url for _param, url, _name in icon_requests(run, hour)]
    raise RuntimeError(f"unknown model {model}")


def cycle_steps_ready(model: str, run: datetime) -> bool:
    step_hours = hours(model, run)
    if model == "icon":
        anchor_hours = {step_hours[0], step_hours[-1]}
        if len(step_hours) > 1:
            anchor_hours.add(step_hours[1])
        urls: list[str] = []
        for hour in step_hours:
            if hour in anchor_hours:
                urls.extend(step_markers(model, run, hour))
            else:
                urls.append(icon_url("T_2M", run, hour))
                urls.append(icon_url("FI", run, hour, ICON_LEVEL_PA[500]))
    elif model == "ecmwf":
        # ECMWF's index host is slow to answer HEAD requests and times out
        # intermittently; probing every step turns those timeouts into false
        # "incomplete cycle" failures. Probe anchor steps only (as for ICON);
        # the real download still fails loudly if a step is truly missing.
        anchor_hours = {step_hours[0], step_hours[1], step_hours[-2], step_hours[-1]}
        urls = [url for hour in step_hours if hour in anchor_hours for url in step_markers(model, run, hour)]
    else:
        urls = [url for hour in step_hours for url in step_markers(model, run, hour)]
    probe_workers = 6 if model == "ecmwf" else 24
    with ThreadPoolExecutor(max_workers=probe_workers) as pool:
        ready = list(pool.map(head_ok, urls))
    missing = [url for url, exists in zip(urls, ready) if not exists]
    if missing:
        print(
            f"{model} candidate {iso_of(run)} is not complete: "
            f"{len(missing)}/{len(urls)} index files unavailable; "
            f"first missing: {'; '.join(missing[:4])}",
            file=sys.stderr,
        )
    return not missing


def discover(
    model: str,
    now: datetime | None = None,
    *,
    required_horizon: int | None = None,
) -> datetime:
    """Newest cycle whose full provider-native forecast horizon is available."""
    now = now or utcnow()
    if model not in ("ecmwf", "gfs", "icon"):
        raise RuntimeError(f"unknown model {model}")
    for run in candidates(model, now):
        horizon = horizon_hours(model, run)
        if required_horizon is not None and horizon < required_horizon:
            continue
        final_hour = hours(model, run)[-1]
        final_markers = step_markers(model, run, final_hour)
        final_workers = 6 if model == "ecmwf" else 16
        with ThreadPoolExecutor(max_workers=final_workers) as pool:
            final_ready = list(pool.map(head_ok, final_markers))
        if not all(final_ready):
            missing = [url for url, ready in zip(final_markers, final_ready) if not ready]
            print(
                f"{model} candidate {iso_of(run)} is not ready through "
                f"+{final_hour}h; final-step index unavailable: "
                f"{'; '.join(missing[:2])}",
                file=sys.stderr,
            )
            continue
        if cycle_steps_ready(model, run):
            return run
    target = f"at least +{required_horizon}h" if required_horizon is not None else "its native horizon"
    raise RuntimeError(f"no complete {model} cycle through {target}")


def ecmwf_want(row: dict) -> str | None:
    param = row.get("param")
    lev = row.get("levtype")
    if lev == "sfc" and param in ECMWF_SURFACE:
        return ECMWF_SURFACE[param]
    if lev == "pl" and param in ECMWF_PL:
        level = int(row.get("levelist") or 0)
        if level in LEVELS:
            return f"{ECMWF_PL[param]}{level}"
    return None


def crop_meta(gid) -> tuple:
    return (
        float(codes_get(gid, "latitudeOfFirstGridPointInDegrees")),
        float(codes_get(gid, "longitudeOfFirstGridPointInDegrees")),
        float(codes_get(gid, "iDirectionIncrementInDegrees")),
        float(codes_get(gid, "jDirectionIncrementInDegrees")),
        int(codes_get(gid, "jScansPositively")),
        int(codes_get(gid, "Ni")),
        int(codes_get(gid, "Nj")),
    )


def indexes(lat1: float, lon1: float, di: float, dj: float, jpos: int, ni: int, nj: int):
    if jpos:
        j0 = int(round((SOUTH - lat1) / dj))
        j1 = int(round((NORTH - lat1) / dj))
    else:
        j0 = int(round((lat1 - NORTH) / dj))
        j1 = int(round((lat1 - SOUTH) / dj))

    def lon_i(lon: float) -> int:
        shift = lon - lon1
        if shift < -1:
            shift += 360
        return int(round(shift / di))

    i0 = lon_i(WEST)
    i1 = lon_i(EAST)
    if not (0 <= j0 <= j1 < nj and 0 <= i0 <= i1 < ni):
        raise RuntimeError(f"crop outside grid j {j0}-{j1} i {i0}-{i1} ni {ni} nj {nj}")
    lats = [round((lat1 + (dj if jpos else -dj) * j) * 1000) / 1000 for j in range(j0, j1 + 1)]
    lons = [round(((lon1 + di * i + 180) % 360 - 180) * 1000) / 1000 for i in range(i0, i1 + 1)]
    return j0, j1, i0, i1, lats, lons


def decode(buf: bytes, j0: int, j1: int, i0: int, i1: int, ni: int) -> np.ndarray:
    with ECCODES_LOCK:
        gid = codes_new_from_message(buf)
        try:
            vals = codes_get_values(gid)
        finally:
            codes_release(gid)
    return np.array(vals.reshape((-1, ni))[j0 : j1 + 1, i0 : i1 + 1], dtype=np.float32, copy=True)


def rh_from_dew(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    def es(c):
        return 6.112 * np.exp((17.67 * c) / (c + 243.5))

    rh = 100.0 * es(td_c) / np.maximum(es(t_c), 1e-6)
    return np.clip(np.rint(rh), 0, 100).astype(np.float32)


def dewpoint_c(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    rhc = np.clip(rh, 0.5, 100.0)
    a, b = 17.67, 243.5
    gamma = np.log(rhc / 100.0) + (a * t_c) / (b + t_c)
    return np.round(((b * gamma) / np.maximum(a - gamma, 1e-6)) * 10) / 10


def convert_ecmwf(name: str, field: np.ndarray) -> np.ndarray:
    if name in ("skt", "mx2t3", "mn2t3"):
        return np.round((field - 273.15) * 10) / 10
    if name == "tcwv":
        return np.round(field.astype(np.float64) * 10) / 10
    if name == "ptype":
        return np.rint(field).astype(np.float32)
    if name.startswith("t") or name == "td2m":
        return np.round((field - 273.15) * 10) / 10
    if name.startswith("u") or name.startswith("v") or name == "gusts":
        return np.round(field * 36) / 10
    if name == "mslp":
        return np.round(field / 10) / 10
    if name == "precip":
        return field
    if name.startswith("rh"):
        return np.clip(np.rint(field), 0, 100)
    if name.startswith("z") or name == "cape":
        out = field.astype(np.float32, copy=True)
        if name.startswith("z") and np.nanmedian(out) > 20000:
            out = out / 9.80665
        return np.rint(out)
    return field


def convert_gfs(name: str, field: np.ndarray) -> np.ndarray:
    if name.startswith("t") or name == "td2m":
        return np.round((field - 273.15) * 10) / 10
    if name.startswith("u") or name.startswith("v") or name == "gusts":
        return np.round(field * 36) / 10
    if name == "mslp":
        return np.round(field / 10) / 10
    if name.startswith("rh"):
        return np.clip(np.rint(field), 0, 100)
    if name.startswith("z") or name == "cape":
        out = field.astype(np.float32, copy=True)
        if name.startswith("z") and np.nanmedian(out) > 20000:
            out = out / 9.80665
        return np.rint(out)
    if name == "precip":
        return np.round(field * 100) / 100
    return field


def mark_missing_ecmwf_display(fields: dict[str, np.ndarray]) -> list[str]:
    """Keep optional IFS surface slots without copying another hour or inventing values."""
    reference = fields.get("t2m")
    if reference is None:
        raise RuntimeError("cannot shape missing ECMWF display field without t2m")
    missing = []
    for name in ECMWF_DISPLAY:
        if name in fields:
            continue
        fields[name] = np.full(reference.shape, np.nan, dtype=np.float32)
        missing.append(name)
    return missing


def mark_missing_ecmwf_gusts(fields: dict[str, np.ndarray]) -> bool:
    """Keep the required pack slot without fabricating provider gust values."""
    if "gusts" in fields:
        return False
    reference = fields.get("t2m")
    if reference is None:
        raise RuntimeError("cannot shape missing ECMWF gust field without t2m")
    fields["gusts"] = np.full(reference.shape, np.nan, dtype=np.float32)
    return True


def finish_derived(fields: dict[str, np.ndarray]) -> None:
    if "t2m" in fields and "td2m" in fields and "rh2m" not in fields:
        fields["rh2m"] = rh_from_dew(fields["t2m"], fields["td2m"])
    if "t850" in fields and "rh850" in fields:
        fields["td850"] = dewpoint_c(fields["t850"], fields["rh850"])
    if "t700" in fields and "rh700" in fields:
        fields["td700"] = dewpoint_c(fields["t700"], fields["rh700"])


def fill_missing_analysis_precip(model: str, hour: int, fields: dict, geo: dict) -> bool:
    """GFS f000 has no APCP message. Store zeros only for that hour."""
    if model != "gfs" or hour != 0 or "precip" in fields:
        return False
    sample = next((value for value in fields.values() if isinstance(value, np.ndarray) and value.ndim == 2), None)
    if sample is None:
        return False
    fields["precip"] = np.zeros(sample.shape, dtype=np.float32)
    geo["window"] = (0, 0)
    return True


def orient(lats: list[float], lons: list[float], fields: dict[str, np.ndarray]):
    if lats[0] > lats[-1]:
        lats = list(reversed(lats))
        fields = {name: np.flipud(field) for name, field in fields.items()}
    if lons[0] > lons[-1]:
        lons = list(reversed(lons))
        fields = {name: np.fliplr(field) for name, field in fields.items()}
    return lats, lons, fields


def gfs_name(gid) -> str | None:
    try:
        short = str(codes_get(gid, "shortName"))
    except Exception:
        return None
    try:
        level_type = str(codes_get(gid, "typeOfLevel"))
    except Exception:
        level_type = ""
    try:
        level = int(codes_get(gid, "level"))
    except Exception:
        level = 0
    surface = {
        "2t": "t2m",
        "2d": "td2m",
        "2r": "rh2m",
        "10u": "u10",
        "10v": "v10",
        "10fg": "gusts",
        "gust": "gusts",
        "msl": "mslp",
        "prmsl": "mslp",
        "cape": "cape",
        "mucape": "cape",
    }
    if short in surface and level_type != "isobaricInhPa":
        return surface[short]
    if short == "tp":
        return "precip"
    if level_type == "isobaricInhPa" and level in LEVELS and short in {"t", "r", "gh", "u", "v"}:
        prefix = {"t": "t", "r": "rh", "gh": "z", "u": "u", "v": "v"}[short]
        return f"{prefix}{level}"
    return None


def gfs_window(gid) -> tuple[int, int] | None:
    try:
        end_step = int(codes_get(gid, "endStep"))
        start_step = int(codes_get(gid, "startStep"))
    except Exception:
        try:
            span = str(codes_get(gid, "stepRange"))
            start_s, end_s = span.split("-")
            start_step, end_step = int(start_s), int(end_s)
        except Exception:
            return None
    hours_span = end_step - start_step
    if hours_span <= 0 or hours_span > HORIZON:
        return None
    return hours_span, end_step


def gfs_index_spans(text: str) -> list[tuple[str, int, int]]:
    lines = [line for line in text.splitlines() if line.strip()]
    spans = []
    for i, line in enumerate(lines):
        if ":APCP:" not in line and not any(
            key in line
            for key in (
                ":TMP:2 m above ground:",
                ":DPT:2 m above ground:",
                ":RH:2 m above ground:",
                ":UGRD:10 m above ground:",
                ":VGRD:10 m above ground:",
                ":GUST:",
                ":PRMSL:",
                ":CAPE:",
                ":TMP:850 mb:",
                ":RH:850 mb:",
                ":HGT:850 mb:",
                ":UGRD:850 mb:",
                ":VGRD:850 mb:",
                ":TMP:700 mb:",
                ":RH:700 mb:",
                ":HGT:700 mb:",
                ":UGRD:700 mb:",
                ":VGRD:700 mb:",
                ":TMP:500 mb:",
                ":RH:500 mb:",
                ":HGT:500 mb:",
                ":UGRD:500 mb:",
                ":VGRD:500 mb:",
                ":TMP:300 mb:",
                ":RH:300 mb:",
                ":HGT:300 mb:",
                ":UGRD:300 mb:",
                ":VGRD:300 mb:",
            )
        ):
            continue
        start = int(line.split(":")[1])
        end = int(lines[i + 1].split(":")[1]) if i + 1 < len(lines) else None
        if end is None or end <= start:
            continue
        kind = "precip" if ":APCP:" in line else "field"
        spans.append((kind, start, end))
    return spans


def pull_gfs_blob(run: datetime, hour: int) -> bytes:
    idx_url = gfs_idx_url(run, hour)
    text = fetch(idx_url).decode("utf-8", "replace")
    base = idx_url[: -len(".idx")]
    spans = gfs_index_spans(text)
    if not spans:
        raise RuntimeError(f"gfs index has no fields at +{hour}h")
    merged = _coalesce_ranges([(start, end) for _kind, start, end in spans])
    chunks: dict[tuple[int, int], bytes] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(fetch_range, base, s, e): (s, e) for s, e in merged}
        for fut in as_completed(futs):
            chunks[futs[fut]] = fut.result()
    parts = []
    for _kind, start, end in sorted(spans, key=lambda item: item[1]):
        for ms, me in merged:
            if ms <= start and end <= me:
                parts.append(chunks[(ms, me)][start - ms : end - ms])
                break
    return b"".join(parts)


def decode_gfs_step(blob: bytes) -> tuple[dict[str, np.ndarray], dict]:
    fields: dict[str, np.ndarray] = {}
    rains: list[tuple[int, int, np.ndarray]] = []
    geo = None
    offset = 0
    raw = blob
    while offset + 16 <= len(raw):
        if raw[offset : offset + 4] != b"GRIB":
            nxt = raw.find(b"GRIB", offset + 1)
            if nxt < 0:
                break
            offset = nxt
            continue
        length = int.from_bytes(raw[offset + 8 : offset + 16], "big")
        chunk = raw[offset : offset + length]
        offset += length
        with ECCODES_LOCK:
            gid = codes_new_from_message(chunk)
            try:
                name = gfs_name(gid)
                if not name:
                    continue
                meta = crop_meta(gid)
                j0, j1, i0, i1, lats, lons = indexes(*meta)
                vals = codes_get_values(gid)
                window = gfs_window(gid) if name == "precip" else None
            finally:
                codes_release(gid)
        grid = np.array(vals.reshape((-1, meta[5]))[j0 : j1 + 1, i0 : i1 + 1], dtype=np.float32, copy=True)
        if geo is None:
            geo = {"lats": lats, "lons": lons}
        if name == "precip":
            if window:
                rains.append((window[0], window[1], grid))
        elif name not in fields:
            fields[name] = grid
    if geo is None:
        raise RuntimeError("gfs step produced no grid")
    if rains:
        rains.sort(key=lambda item: item[0])
        hours_span, end_step, grid = rains[0]
        fields["precip"] = convert_gfs("precip", grid)
        fields["_precip_window"] = np.array([hours_span, end_step], dtype=np.float32)
    for name in list(fields):
        if name.startswith("_") or name == "precip":
            continue
        fields[name] = convert_gfs(name, fields[name])
    window = None
    if "_precip_window" in fields:
        window_arr = fields.pop("_precip_window")
        window = (int(window_arr[0]), int(window_arr[1]))
    lats, lons, fields = orient(geo["lats"], geo["lons"], fields)
    return fields, {"lats": lats, "lons": lons, "window": window}


def pull_ecmwf_step(run: datetime, hour: int) -> tuple[dict[str, np.ndarray], dict]:
    rows: list[tuple[str, str, int, int]] = []
    index_urls = [(lt, ecmwf_index_url(run, hour, lt)) for lt in ("sfc", "pl")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        index_texts = list(pool.map(lambda item: (item[1], fetch(item[1]).decode("utf-8", "replace")), index_urls))
    for index_url, text in index_texts:
        base = index_url[: -len(".index")]
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            name = ecmwf_want(row)
            if not name:
                continue
            length = int(row["_length"])
            if name in ECMWF_DISPLAY and length < 800:
                continue
            rows.append((name, base, int(row["_offset"]), length))
    if not any(name == "t2m" for name, _, _, _ in rows):
        raise RuntimeError(f"ecmwf 0.1 missing 2t surface field at +{hour}h")
    if not any(name == "t850" for name, _, _, _ in rows):
        raise RuntimeError(f"ecmwf 0.1 missing 850 hPa temperature at +{hour}h")
    by_base: dict[str, list[tuple[str, int, int]]] = {}
    for name, base, off, ln in rows:
        by_base.setdefault(base + ".grib2", []).append((name, off, off + ln))
    fetch_jobs: list[tuple[str, int, int]] = []
    merged_map: dict[str, list[tuple[int, int]]] = {}
    for grib_url, items in by_base.items():
        merged = _coalesce_ranges([(s, e) for _name, s, e in items])
        merged_map[grib_url] = merged
        for s, e in merged:
            fetch_jobs.append((grib_url, s, e))
    fetched: dict[tuple[str, int, int], bytes] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {
            pool.submit(fetch_range, grib_url, s, e): (grib_url, s, e)
            for grib_url, s, e in fetch_jobs
        }
        for fut in as_completed(futs):
            fetched[futs[fut]] = fut.result()
    blobs: dict[str, bytes] = {}
    for grib_url, items in by_base.items():
        merged = merged_map[grib_url]
        for name, s, e in items:
            for ms, me in merged:
                if ms <= s and e <= me:
                    blobs[name] = fetched[(grib_url, ms, me)][s - ms : e - ms]
                    break
    fetched.clear()
    with ECCODES_LOCK:
        gid = codes_new_from_message(blobs["t2m"])
        try:
            meta = crop_meta(gid)
        finally:
            codes_release(gid)
    j0, j1, i0, i1, lats, lons = indexes(*meta)
    fields = {}
    for name, buf in blobs.items():
        if name == "gusts":
            with ECCODES_LOCK:
                gust_gid = codes_new_from_message(buf)
                try:
                    param_id = int(codes_get(gust_gid, "paramId"))
                    short_name = str(codes_get(gust_gid, "shortName"))
                finally:
                    codes_release(gust_gid)
            if param_id != 49 or short_name != "10fg":
                raise RuntimeError(
                    f"ECMWF gust message is not native 10fg (paramId={param_id}, shortName={short_name})"
                )
        try:
            decoded = decode(buf, j0, j1, i0, i1, meta[5])
        except Exception:
            if name in ECMWF_DISPLAY:
                continue
            raise
        fields[name] = convert_ecmwf(name, decoded)
    lats, lons, fields = orient(lats, lons, fields)
    return fields, {"lats": lats, "lons": lons, "window": None}


def reduce_windows(steps: list[tuple[np.ndarray, int, int]], run: datetime) -> list[np.ndarray]:
    """Match reduceApcpWindow: subtract rain already stored inside a longer bucket."""
    out: list[np.ndarray] = []
    stored: list[tuple[int, np.ndarray]] = []
    run_ms = int(run.timestamp() * 1000)
    for raw, span, end_step in steps:
        end_ms = run_ms + end_step * 3_600_000
        start_ms = end_ms - span * 3_600_000
        covered = np.zeros(raw.shape, dtype=np.float64)
        for prev_end, prev in stored:
            if start_ms + 60_000 < prev_end < end_ms - 60_000:
                covered += prev
        piece = np.round(np.clip(raw.astype(np.float64) - covered, 0, None) * 100) / 100
        piece = piece.astype(np.float32)
        out.append(piece)
        stored.append((end_ms, piece))
    return out


def icon_step_name(hour: int) -> str:
    return f"PT{hour:03d}H00M.grib2"


def icon_url(param: str, run: datetime, hour: int, level_pa: int | None = None) -> str:
    token = run.strftime("%Y-%m-%dT%H:%M")
    step = icon_step_name(hour)
    if level_pa is None:
        return f"{ICON_BASE}/{param}/r/{token}/s/{step}"
    return f"{ICON_BASE}/{param}/lvt1/100/lv1/{level_pa}/r/{token}/s/{step}"


def icon_requests(run: datetime, hour: int) -> list[tuple[str, str, str]]:
    """Return (parameter, url, pack name) for one ICON lead time."""
    items = []
    for param, name in ICON_SURFACE.items():
        if param == "VMAX_10M" and hour == 0:
            continue
        items.append((param, icon_url(param, run, hour), name))
    for level, pascals in ICON_LEVEL_PA.items():
        for param, prefix in ICON_PL.items():
            items.append((param, icon_url(param, run, hour, pascals), f"{prefix}{level}"))
    return items


def icon_axes() -> tuple[list[float], list[float]]:
    spec = grid_spec("icon")
    lats = [round(SOUTH + spec["spacing"] * j, 3) for j in range(spec["ny"])]
    lons = [round(WEST + spec["spacing"] * i, 3) for i in range(spec["nx"])]
    return lats, lons


def icon_nearest_index(
    cell_lat,
    cell_lon,
    lats: list[float] | None = None,
    lons: list[float] | None = None,
    min_cells: int = 1000,
) -> np.ndarray:
    """Map each regional 0.125° point to the nearest native ICON cell."""
    if lats is None or lons is None:
        lats, lons = icon_axes()
    cell_lat = np.asarray(cell_lat, dtype=np.float64)
    cell_lon = np.asarray(cell_lon, dtype=np.float64)
    cell_lon = np.where(cell_lon > 180.0, cell_lon - 360.0, cell_lon)
    pad = 0.5
    mask = (
        (cell_lat >= SOUTH - pad)
        & (cell_lat <= NORTH + pad)
        & (cell_lon >= WEST - pad)
        & (cell_lon <= EAST + pad)
    )
    if int(mask.sum()) < min_cells:
        raise RuntimeError(f"ICON grid box kept only {int(mask.sum())} cells")
    sel = np.flatnonzero(mask)
    slat = cell_lat[sel]
    slon = cell_lon[sel]
    bin_deg = 0.5
    bi = np.floor((slat - (SOUTH - pad)) / bin_deg).astype(np.int32)
    bj = np.floor((slon - (WEST - pad)) / bin_deg).astype(np.int32)
    buckets: dict[tuple[int, int], list[int]] = {}
    for n, key in enumerate(zip(bi.tolist(), bj.tolist())):
        buckets.setdefault((int(key[0]), int(key[1])), []).append(n)
    packed = {key: np.asarray(vals, dtype=np.int32) for key, vals in buckets.items()}
    cand_cache: dict[tuple[int, int], np.ndarray] = {}
    out = np.empty((len(lats), len(lons)), dtype=np.int64)
    for j, la in enumerate(lats):
        ii = int(np.floor((la - (SOUTH - pad)) / bin_deg))
        row_cos = float(np.cos(np.deg2rad(la)))
        for i, lo in enumerate(lons):
            jj = int(np.floor((lo - (WEST - pad)) / bin_deg))
            bin_key = (ii, jj)
            cand = cand_cache.get(bin_key)
            if cand is None:
                parts = []
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        hit = packed.get((ii + di, jj + dj))
                        if hit is not None:
                            parts.append(hit)
                if not parts:
                    raise RuntimeError(f"no ICON cell near {la}, {lo}")
                cand = parts[0] if len(parts) == 1 else np.concatenate(parts)
                cand_cache[bin_key] = cand
            dlat = slat[cand] - la
            dlon = (slon[cand] - lo) * row_cos
            out[j, i] = sel[int(cand[int(np.argmin(dlat * dlat + dlon * dlon))])]
    return out


def grib_values(buf: bytes) -> np.ndarray | None:
    if len(buf) >= 3 and buf[:3] == b"BZh":
        import bz2
        buf = bz2.decompress(buf)
    if len(buf) < 16 or not buf.startswith(b"GRIB"):
        return None
    with ECCODES_LOCK:
        gid = codes_new_from_message(buf)
        try:
            values = np.asarray(codes_get_values(gid), dtype=np.float64)
        finally:
            codes_release(gid)
    values[np.abs(values) > 1.0e10] = np.nan
    return values


def icon_gather(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    if values.shape[0] <= int(index.max()):
        raise RuntimeError(f"ICON field length {values.shape[0]} does not cover the grid index")
    return values[index].astype(np.float32, copy=False)


def load_icon_index(run: datetime) -> np.ndarray:
    with ThreadPoolExecutor(max_workers=2) as pool:
        lat_raw, lon_raw = list(pool.map(fetch, (icon_url("CLAT", run, 0), icon_url("CLON", run, 0))))
    lat = grib_values(lat_raw)
    lon = grib_values(lon_raw)
    if lat is None or lon is None or lat.shape != lon.shape:
        raise RuntimeError("ICON cell coordinates are unreadable")
    return icon_nearest_index(lat, lon)


def convert_icon(name: str, field: np.ndarray) -> np.ndarray:
    if name.startswith("t") or name == "td2m":
        return np.round((field - 273.15) * 10) / 10
    if name.startswith("u") or name.startswith("v") or name == "gusts":
        return np.round(field * 36) / 10
    if name == "mslp":
        return np.round(field / 10) / 10
    if name.startswith("rh"):
        return np.clip(np.rint(field), 0, 100)
    if name.startswith("z"):
        return np.rint(field.astype(np.float32, copy=False) / 9.80665)
    if name == "cape":
        return np.rint(field.astype(np.float32, copy=True))
    if name == "precip":
        return field.astype(np.float32, copy=False)
    return field


def pull_icon_step(run: datetime, hour: int, index: np.ndarray | None = None, *, workers: int = 12) -> tuple[dict[str, np.ndarray], dict]:
    grid_index = index if index is not None else load_icon_index(run)
    shape = grid_index.shape
    fields: dict[str, np.ndarray] = {}

    def fetch_and_crop(url: str, name: str) -> tuple[str, np.ndarray]:
        raw = grib_values(fetch(url))
        if raw is None:
            if name == "precip" and hour == 0:
                return name, np.zeros(shape, dtype=np.float32)
            raise RuntimeError(f"ICON +{hour}h {name} is empty")
        return name, convert_icon(name, icon_gather(raw, grid_index))

    requests = icon_requests(run, hour)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fetch_and_crop, url, name) for _param, url, name in requests]
        for fut in as_completed(futs):
            name, arr = fut.result()
            fields[name] = arr
    if hour == 0 and "gusts" not in fields:
        fields["gusts"] = np.full(shape, np.nan, dtype=np.float32)
    lats, lons = icon_axes()
    return fields, {"lats": lats, "lons": lons}


def _ecmwf_step_worker(args: tuple[datetime, int]) -> tuple[int, dict[str, np.ndarray], dict]:
    run, hour = args
    fields, geo = pull_ecmwf_step(run, hour)
    return hour, fields, geo


def _gfs_step_worker(args: tuple[datetime, int]) -> tuple[int, dict[str, np.ndarray], dict]:
    run, hour = args
    fields, geo = decode_gfs_step(pull_gfs_blob(run, hour))
    return hour, fields, geo


def _icon_step_worker(args: tuple[datetime, int, np.ndarray]) -> tuple[int, dict[str, np.ndarray], dict]:
    run, hour, icon_index = args
    fields, geo = pull_icon_step(run, hour, icon_index, workers=8)
    return hour, fields, geo


def assemble(model: str, run: datetime) -> dict:
    frames = []
    lats = lons = None
    prev_tp = None
    windows = []
    notes = []
    icon_index = load_icon_index(run) if model == "icon" else None
    step_hours = hours(model, run)
    required = published_names(model)

    step_results: list[tuple[dict[str, np.ndarray], dict] | None] = [None] * len(step_hours)
    hour_to_idx = {hour: idx for idx, hour in enumerate(step_hours)}
    if model == "ecmwf":
        worker = _ecmwf_step_worker
        tasks = [(run, hour) for hour in step_hours]
    elif model == "gfs":
        worker = _gfs_step_worker
        tasks = [(run, hour) for hour in step_hours]
    else:
        worker = _icon_step_worker
        tasks = [(run, hour, icon_index) for hour in step_hours]

    proc_workers = 3 if model == "ecmwf" else 2
    with ProcessPoolExecutor(max_workers=proc_workers) as pool:
        futs = {pool.submit(worker, task): task[1] for task in tasks}
        for fut in as_completed(futs):
            hour, fields, geo = fut.result()
            step_results[hour_to_idx[hour]] = (fields, geo)
            print(f"{model} +{hour}h", file=sys.stderr, flush=True)

    for idx, hour in enumerate(step_hours):
        result = step_results[idx]
        if result is None:
            raise RuntimeError(f"{model} +{hour}h step missing")
        fields, geo = result
        if lats is None:
            lats, lons = geo["lats"], geo["lons"]
        elif geo["lats"] != lats or geo["lons"] != lons:
            raise RuntimeError("grid changed inside one cycle")
        if fill_missing_analysis_precip(model, hour, fields, geo):
            notes.append("gfs +0h APCP is absent at analysis; precip stored as zeros")
        if model in ("ecmwf", "icon"):
            if model == "ecmwf" and mark_missing_ecmwf_gusts(fields):
                notes.append(f"ECMWF native 10fg unavailable at +{hour}h; gusts left NaN (no estimate)")
            if model == "ecmwf":
                missing_display = mark_missing_ecmwf_display(fields)
                if missing_display:
                    notes.append(
                        f"ECMWF optional surface unavailable at +{hour}h ({', '.join(missing_display)}); left NaN, not copied from another hour"
                    )
            tp = fields.get("precip")
            if tp is not None:
                if prev_tp is None:
                    step_mm = tp * 1000.0 if model == "ecmwf" else tp
                else:
                    scale = 1000.0 if model == "ecmwf" else 1.0
                    step_mm = (tp - prev_tp) * scale
                fields["precip"] = np.round(np.clip(step_mm, 0, None) * 100) / 100
                prev_tp = tp
        else:
            windows.append(geo.get("window"))
        finish_derived(fields)
        missing = [name for name in required if name not in fields]
        if missing:
            raise RuntimeError(f"+{hour}h missing {', '.join(missing)}")
        frames.append(fields)
    if model == "gfs":
        if any(item is None for item in windows):
            raise RuntimeError("gfs precipitation window missing")
        reduced = reduce_windows(
            [(frames[i]["precip"], windows[i][0], windows[i][1]) for i in range(len(frames))],
            run,
        )
        for frame, rain in zip(frames, reduced):
            frame["precip"] = rain
    stack = {name: np.stack([frame[name] for frame in frames]).astype(np.float32) for name in required}
    pack = {"model": model, "run": run, "lats": lats, "lons": lons, "fields": stack}
    if notes:
        pack["notes"] = notes
    return pack


def sanity(pack: dict) -> None:
    lats, lons = pack["lats"], pack["lons"]
    spec = grid_spec(pack["model"])
    spacing, nx, ny = spec["spacing"], spec["nx"], spec["ny"]
    if len(lons) != nx or len(lats) != ny:
        raise RuntimeError(f"{pack['model']} grid {len(lons)}x{len(lats)} is not {nx}x{ny}")
    if abs(lats[0] - SOUTH) > 0.02 or abs(lats[-1] - NORTH) > 0.02:
        raise RuntimeError("latitude window mismatch")
    if abs(lons[0] - WEST) > 0.02 or abs(lons[-1] - EAST) > 0.02:
        raise RuntimeError("longitude window mismatch")
    if any(abs((lats[i + 1] - lats[i]) - spacing) > spacing * 0.15 for i in range(0, len(lats) - 1, 10)):
        raise RuntimeError(f"latitude spacing is not {spacing}")
    if any(abs((lons[i + 1] - lons[i]) - spacing) > spacing * 0.15 for i in range(0, len(lons) - 1, 10)):
        raise RuntimeError(f"longitude spacing is not {spacing}")
    t2m = pack["fields"]["t2m"][0]
    finite = np.isfinite(t2m)
    if finite.mean() < 0.9:
        raise RuntimeError("t2m is mostly missing")
    med = float(np.nanmedian(t2m))
    if not -50 <= med <= 55:
        raise RuntimeError(f"t2m median {med} is not Celsius")
    z500 = pack["fields"]["z500"][0]
    zmed = float(np.nanmedian(z500))
    if not 4000 <= zmed <= 6500:
        raise RuntimeError(f"z500 median {zmed} is not geopotential metres")
    mslp = float(np.nanmedian(pack["fields"]["mslp"][0]))
    if not 900 <= mslp <= 1100:
        raise RuntimeError(f"mslp median {mslp} is not hPa")
    wind = float(np.nanmedian(np.abs(pack["fields"]["u10"][0])))
    if wind > 250:
        raise RuntimeError(f"u10 median {wind} is not km/h")


def gzip_f32(values: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(values, dtype="<f4").tobytes()
    return gzip.compress(raw, compresslevel=6)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def bundle_files(pack: dict) -> tuple[dict[str, bytes], dict]:
    run = pack["run"]
    times = expected_times(run, pack["model"])
    files: dict[str, bytes] = {}
    digests = {}
    nx, ny = grid_spec(pack["model"])["nx"], grid_spec(pack["model"])["ny"]

    def pack_one(item: tuple[str, np.ndarray]) -> tuple[str, bytes, dict]:
        name, values = item
        if values.shape != (len(times), ny, nx):
            raise RuntimeError(f"{name} shape {values.shape}")
        payload = gzip_f32(values)
        return name, payload, {"sha256": sha256(payload), "bytes": len(payload)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, payload, digest in pool.map(pack_one, pack["fields"].items()):
            files[f"{name}.f32.bin"] = payload
            digests[name] = digest
    return files, digests


def meta_of(model: str, pack: dict, digests: dict) -> dict:
    run = pack["run"]
    times = expected_times(run, model)
    spec = grid_spec(model)
    source = {
        "ecmwf": "ECMWF Open Data · IFS 0.1° مباشرة",
        "gfs": "NOAA GFS 0.25° مباشرة",
        "icon": "DWD ICON 0.125° مباشرة",
    }[model]
    label = {
        "ecmwf": "ECMWF IFS 0.1°",
        "gfs": "GFS 0.25°",
        "icon": "ICON 0.125°",
    }[model]
    return {
        "model": model,
        "nx": spec["nx"],
        "ny": spec["ny"],
        "gridSpacing": spec["spacing"],
        "nT": len(times),
        "nP": spec["nx"] * spec["ny"],
        "lats": pack["lats"],
        "lons": pack["lons"],
        "times": times,
        "run": iso_of(run),
        "modelLabel": label,
        "source": source,
        "fields": list(pack["fields"]),
        "digests": digests,
        "qualityNotes": pack.get("notes", []),
        "horizonHours": horizon_hours(model, run),
    }


def validate_meta(meta: dict, model: str) -> None:
    if meta.get("model") != model:
        raise RuntimeError("model mismatch")
    spec = grid_spec(model)
    run = parse_iso(meta["run"])
    expected_horizon = horizon_hours(model, run)
    if meta.get("nx") != spec["nx"] or meta.get("ny") != spec["ny"] or meta.get("nT") != len(hours(model, run)):
        raise RuntimeError("grid or step count mismatch")
    if meta.get("gridSpacing") != spec["spacing"]:
        raise RuntimeError("grid spacing metadata mismatch")
    if meta.get("times") != expected_times(run, model):
        raise RuntimeError("valid times do not match the run")
    if meta.get("horizonHours") != expected_horizon:
        raise RuntimeError(f"horizon is not the native {expected_horizon}h for this cycle")
    for name in CORE:
        if name not in meta.get("fields", []):
            raise RuntimeError(f"meta missing {name}")


def cycle_dir(site: Path, model: str, run: datetime) -> Path:
    return site / model / "cycles" / stamp_of(run)


def pointer_matches(site: Path, model: str, run: datetime) -> bool:
    current = read_json(site / model / "current.json")
    if not current or current.get("complete") is not True:
        return False
    try:
        return parse_iso(current.get("run", "")) == run
    except ValueError:
        return False


def current_cycle_ok(site: Path, model: str, run: datetime) -> bool:
    """Skip only when the pointer and its on-disk payload satisfy today's schema."""
    return pointer_matches(site, model, run) and disk_cycle_ok(
        cycle_dir(site, model, run), model, run, verify_gzip=False
    )


def disk_cycle_ok(path: Path, model: str, run: datetime, *, verify_gzip: bool = True) -> bool:
    """Verify metadata, manifest digests, gzip integrity, and exact float32 payload sizes."""
    meta = read_json(path / "meta.json")
    manifest = read_json(path / "manifest.json")
    if not meta or not manifest:
        return False
    try:
        validate_meta(meta, model)
        if parse_iso(meta["run"]) != run:
            return False
        spec = grid_spec(model)
        expected_names = published_names(model)
        expected_bytes = len(hours(model, run)) * spec["ny"] * spec["nx"] * 4
        if manifest.get("model") != model or manifest.get("run") != iso_of(run):
            return False
        if manifest.get("complete") is not True:
            return False
        if manifest.get("horizonHours") != horizon_hours(model, run):
            return False
        if manifest.get("nx") != spec["nx"] or manifest.get("ny") != spec["ny"]:
            return False
        if manifest.get("nT") != len(hours(model, run)):
            return False
        meta_digests = meta.get("digests") or {}
        manifest_files = manifest.get("files") or {}
        if set(meta_digests) != set(expected_names) or set(manifest_files) != set(expected_names):
            return False
        for name in expected_names:
            file = path / f"{name}.f32.bin"
            info = manifest_files.get(name) or {}
            meta_info = meta_digests.get(name) or {}
            if not file.is_file() or file.stat().st_size < 32:
                return False
            if info.get("bytes") != file.stat().st_size or info != meta_info:
                return False
            digest = hashlib.sha256()
            with file.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != info.get("sha256"):
                return False
            if verify_gzip:
                unpacked = 0
                with gzip.open(file, "rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        unpacked += len(chunk)
                        if unpacked > expected_bytes:
                            return False
                if unpacked != expected_bytes:
                    return False
    except (KeyError, TypeError, ValueError, RuntimeError, OSError, EOFError, zlib.error):
        return False
    return True

def write_cycle(site: Path, model: str, pack: dict) -> Path:
    sanity(pack)
    run = pack["run"]
    files, digests = bundle_files(pack)
    meta = meta_of(model, pack, digests)
    validate_meta(meta, model)
    dest = cycle_dir(site, model, run)
    partial = dest.parent / f".{dest.name}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    atomic_write(partial / "meta.json", json.dumps(meta, separators=(",", ":")).encode())
    for name, payload in files.items():
        atomic_write(partial / name, payload)
    spec = grid_spec(model)
    manifest = {
        "model": model,
        "run": iso_of(run),
        "complete": True,
        "horizonHours": horizon_hours(model, run),
        "nx": spec["nx"],
        "ny": spec["ny"],
        "gridSpacing": spec["spacing"],
        "nT": len(hours(model, run)),
        "source": meta["source"],
        "fetchedAt": utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": digests,
    }
    if pack.get("notes"):
        manifest["notes"] = pack["notes"]
    atomic_write(partial / "manifest.json", json.dumps(manifest, indent=2).encode())
    if not disk_cycle_ok(partial, model, run):
        shutil.rmtree(partial, ignore_errors=True)
        raise RuntimeError("cycle failed re-read")
    if dest.exists():
        shutil.rmtree(dest)
    partial.rename(dest)
    if not disk_cycle_ok(dest, model, run):
        raise RuntimeError("cycle missing after rename")
    return dest


def flip_pointer(site: Path, model: str, run: datetime, source: str) -> None:
    dest = cycle_dir(site, model, run)
    if not disk_cycle_ok(dest, model, run):
        raise RuntimeError("refusing to point at an incomplete cycle")
    previous = read_json(site / model / "current.json")
    prev_run = previous.get("run") if previous and previous.get("run") != iso_of(run) else (previous or {}).get("previous")
    spec = grid_spec(model)
    body = {
        "model": model,
        "run": iso_of(run),
        "path": f"{model}/cycles/{stamp_of(run)}",
        "complete": True,
        "nT": len(hours(model, run)),
        "nx": spec["nx"],
        "ny": spec["ny"],
        "gridSpacing": spec["spacing"],
        "horizonHours": horizon_hours(model, run),
        "publishedAt": utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source,
        "previous": prev_run,
    }
    atomic_write(site / model / "current.json", json.dumps(body, indent=2).encode())
    written = read_json(site / model / "current.json")
    if not written or written.get("run") != iso_of(run) or written.get("complete") is not True:
        raise RuntimeError("pointer was not replaced")


def prune(site: Path, model: str, keep: int) -> None:
    current = read_json(site / model / "current.json") or {}
    keep_stamps = set()
    for key in ("run", "previous"):
        raw = current.get(key)
        if not raw:
            continue
        try:
            keep_stamps.add(stamp_of(parse_iso(raw)))
        except ValueError:
            continue
    root = site / model / "cycles"
    if not root.exists():
        return
    dirs = sorted([path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")])
    extras = [path for path in dirs if path.name not in keep_stamps]
    # If the pointer has no previous yet, retain the newest leftover so two cycles survive.
    while len(keep_stamps) + len(extras) > keep and extras:
        doomed = extras.pop(0)
        shutil.rmtree(doomed)
    for path in root.iterdir():
        if path.name.startswith(".") and path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def write_status(site: Path, model: str, *, ok: bool, run: str | None, error: str | None, fail_count: int) -> None:
    delay_min = 0 if ok else min(360, 30 * (2 ** max(0, fail_count - 1)))
    nxt = utcnow() + timedelta(minutes=delay_min)
    body = {
        "model": model,
        "ok": ok,
        "run": run,
        "error": error,
        "failCount": 0 if ok else fail_count,
        "nextAttempt": nxt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "at": utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    atomic_write(site / model / "status.json", json.dumps(body, indent=2).encode())


def backoff_active(site: Path, model: str, run: datetime) -> bool:
    status = read_json(site / model / "status.json")
    if not status or status.get("ok") is not False:
        return False
    if status.get("run") and status["run"] != iso_of(run):
        return False
    try:
        nxt = parse_iso(status.get("nextAttempt", ""))
    except ValueError:
        return False
    return utcnow() < nxt


def publish_model(site: Path, model: str, *, keep: int = KEEP_DEFAULT, now: datetime | None = None) -> str:
    site.mkdir(parents=True, exist_ok=True)
    (site / model).mkdir(parents=True, exist_ok=True)
    status = read_json(site / model / "status.json") or {}
    fail_count = int(status.get("failCount") or 0)
    run = None
    try:
        run = discover(model, now)
        if current_cycle_ok(site, model, run):
            prune(site, model, keep)
            if status.get("ok") is False:
                write_status(site, model, ok=True, run=iso_of(run), error=None, fail_count=0)
            print(f"{model} already published with valid {horizon_hours(model, run)}h payload {iso_of(run)}")
            return "skip"
        if backoff_active(site, model, run):
            print(f"{model} backoff until {(read_json(site / model / 'status.json') or {}).get('nextAttempt')}")
            return "backoff"
        dest = cycle_dir(site, model, run)
        if not disk_cycle_ok(dest, model, run):
            pack = assemble(model, run)
            if pack["run"] != run:
                raise RuntimeError("assembled run does not match the discovered run")
            dest = write_cycle(site, model, pack)
        source = {
            "ecmwf": "ECMWF Open Data IFS 0.1",
            "gfs": "NOAA GFS 0.25 AWS",
            "icon": "DWD ICON 0.125°",
        }[model]
        flip_pointer(site, model, run, source)
        prune(site, model, keep)
        write_status(site, model, ok=True, run=iso_of(run), error=None, fail_count=0)
        print(f"{model} published {iso_of(run)}")
        return "published"
    except Exception as exc:
        write_status(
            site,
            model,
            ok=False,
            run=iso_of(run) if run is not None else None,
            error=str(exc)[-500:],
            fail_count=fail_count + 1,
        )
        print(f"{model} failed: {exc}", file=sys.stderr)
        return "failed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=("ecmwf", "gfs", "icon"))
    parser.add_argument("--site", required=True)
    parser.add_argument("--keep", type=int, default=KEEP_DEFAULT)
    parser.add_argument("--discover-only", action="store_true")
    args = parser.parse_args()
    if args.discover_only:
        run = discover(args.model)
        print(iso_of(run))
        return
    result = publish_model(Path(args.site), args.model, keep=args.keep)
    if result == "failed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
