import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import publish


def sample_pack(run: datetime, model: str = "ecmwf") -> dict:
    spec = publish.grid_spec(model)
    shape = (len(publish.hours(model, run)), spec["ny"], spec["nx"])
    lats = [round(publish.SOUTH + spec["spacing"] * j, 3) for j in range(spec["ny"])]
    lons = [round(publish.WEST + spec["spacing"] * i, 3) for i in range(spec["nx"])]
    names = list(publish.published_names(model))
    fields = {name: np.zeros(shape, dtype=np.float32) for name in names}
    fields["t2m"][:] = 28
    fields["td2m"][:] = 14
    fields["rh2m"][:] = 40
    fields["mslp"][:] = 1010
    fields["z500"][:] = 5880
    fields["z850"][:] = 1500
    fields["z700"][:] = 3100
    fields["z300"][:] = 9600
    fields["u10"][:] = 12
    return {"model": model, "run": run, "lats": lats, "lons": lons, "fields": fields}


class PublishTests(unittest.TestCase):

    def test_model_grids_are_independent(self):
        ecmwf = publish.grid_spec("ecmwf")
        gfs = publish.grid_spec("gfs")
        self.assertEqual(ecmwf, {"spacing": 0.1, "nx": 431, "ny": 341})
        self.assertEqual(gfs, {"spacing": 0.25, "nx": 173, "ny": 137})

    def test_head_probe_falls_back_to_range_get_when_head_is_rejected(self):
        from unittest.mock import patch
        import urllib.error

        class Response:
            status = 206
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self, size=-1):
                return b"x"

        url = "https://example.invalid/test.index"
        rejected = urllib.error.HTTPError(url, 405, "Method Not Allowed", {}, None)
        with patch("publish.urllib.request.urlopen", side_effect=[rejected, Response()]) as mocked:
            self.assertTrue(publish.head_ok(url))
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(mocked.call_args_list[0].args[0].get_method(), "HEAD")
        self.assertEqual(mocked.call_args_list[1].args[0].get_method(), "GET")
        self.assertEqual(mocked.call_args_list[1].args[0].get_header("Range"), "bytes=0-0")

    def test_ecmwf_indexes_include_surface_and_pressure_levels(self):
        run = datetime(2026, 11, 7, 0, tzinfo=timezone.utc)
        urls = publish.step_markers("ecmwf", run, 0)
        self.assertEqual(len(urls), 2)
        self.assertTrue(any("-sfc.index" in url and "/0p1/" in url for url in urls))
        self.assertTrue(any("-pl.index" in url and "/0p1/" in url for url in urls))
        gfs_urls = publish.step_markers("gfs", run, 0)
        self.assertEqual(len(gfs_urls), 1)
        self.assertIn("0p25", gfs_urls[0])

    def test_ecmwf_native_horizon_is_240h(self):
        steps = publish.hours("ecmwf")
        self.assertEqual(steps[0], 0)
        self.assertEqual(steps[-1], 240)
        self.assertEqual(len(steps), 65)
        self.assertEqual(steps[:49], list(range(0, 145, 3)))
        self.assertEqual(steps[49:], list(range(150, 241, 6)))

    def test_gfs_native_horizon_is_240h(self):
        steps = publish.hours("gfs")
        self.assertEqual(steps[0], 0)
        self.assertEqual(steps[-1], 240)
        self.assertEqual(len(steps), 61)
        self.assertEqual(steps[:41], list(range(0, 121, 3)))
        self.assertEqual(steps[41:], list(range(126, 241, 6)))
        self.assertNotIn(123, steps)
        self.assertIn(144, steps)

    def test_ecmwf_all_four_cycles_use_provider_native_horizons(self):
        for hour in (0, 12):
            run = datetime(2026, 11, 7, hour, tzinfo=timezone.utc)
            steps = publish.hours("ecmwf", run)
            self.assertEqual(publish.horizon_hours("ecmwf", run), 240)
            self.assertEqual(steps[-1], 240)
            self.assertEqual(len(steps), 65)
        for hour in (6, 18):
            run = datetime(2026, 11, 7, hour, tzinfo=timezone.utc)
            steps = publish.hours("ecmwf", run)
            self.assertEqual(publish.horizon_hours("ecmwf", run), 144)
            self.assertEqual(steps[-1], 144)
            self.assertEqual(len(steps), 49)

    def test_ecmwf_discovery_candidates_include_four_daily_cycles(self):
        now = datetime(2026, 11, 8, 9, tzinfo=timezone.utc)
        found = publish.candidates("ecmwf", now, lookback=4)
        self.assertEqual([run.hour for run in found], [6, 0, 18, 12])
        self.assertEqual([run.day for run in found], [8, 8, 7, 7])

    def test_same_run_with_legacy_144h_payload_is_not_treated_as_published(self):
        run = datetime(2026, 10, 30, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            publish.write_cycle(site, "ecmwf", sample_pack(run))
            publish.flip_pointer(site, "ecmwf", run, "test")
            self.assertTrue(publish.current_cycle_ok(site, "ecmwf", run))

            meta_path = publish.cycle_dir(site, "ecmwf", run) / "meta.json"
            meta = publish.read_json(meta_path)
            meta["horizonHours"] = 144
            meta["nT"] = 49
            meta_path.write_text(__import__("json").dumps(meta))

            current_path = site / "ecmwf" / "current.json"
            current = publish.read_json(current_path)
            current["horizonHours"] = 144
            current["nT"] = 49
            current_path.write_text(__import__("json").dumps(current))
            self.assertTrue(publish.pointer_matches(site, "ecmwf", run))
            self.assertFalse(publish.current_cycle_ok(site, "ecmwf", run))

    def test_pointer_stays_until_cycle_is_readable(self):
        run = datetime(2026, 10, 30, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            publish.write_cycle(site, "ecmwf", sample_pack(run))
            self.assertIsNone(publish.read_json(site / "ecmwf" / "current.json"))
            broken = publish.cycle_dir(site, "ecmwf", run) / "t2m.f32.bin"
            broken.unlink()
            with self.assertRaises(RuntimeError):
                publish.flip_pointer(site, "ecmwf", run, "test")
            self.assertFalse((site / "ecmwf" / "current.json").exists())

    def test_disk_cycle_rejects_payload_corruption_even_when_gzip_header_exists(self):
        run = datetime(2026, 10, 30, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            publish.write_cycle(site, "ecmwf", sample_pack(run))
            cycle = publish.cycle_dir(site, "ecmwf", run)
            self.assertTrue(publish.disk_cycle_ok(cycle, "ecmwf", run))

            payload = cycle / "t2m.f32.bin"
            data = bytearray(payload.read_bytes())
            data[len(data) // 2] ^= 0x01
            payload.write_bytes(data)

            self.assertFalse(publish.disk_cycle_ok(cycle, "ecmwf", run))

    def test_second_cycle_keeps_the_previous_pointer(self):
        first = datetime(2026, 10, 29, 12, tzinfo=timezone.utc)
        second = datetime(2026, 10, 30, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp)
            publish.write_cycle(site, "gfs", sample_pack(first, "gfs"))
            publish.flip_pointer(site, "gfs", first, "test")
            publish.write_cycle(site, "gfs", sample_pack(second, "gfs"))
            publish.flip_pointer(site, "gfs", second, "test")
            publish.prune(site, "gfs", 2)
            current = publish.read_json(site / "gfs" / "current.json")
            self.assertEqual(current["run"], "2026-10-30T00:00:00Z")
            self.assertEqual(current["previous"], "2026-10-29T12:00:00Z")
            names = sorted(path.name for path in (site / "gfs" / "cycles").iterdir())
            self.assertEqual(names, ["20261029T12Z", "20261030T00Z"])

    def test_meta_accepts_240h_and_rejects_144h(self):
        run = datetime(2026, 10, 30, 0, tzinfo=timezone.utc)
        for model in ("ecmwf", "gfs"):
            meta = {
                "model": model,
                "nx": publish.grid_spec(model)["nx"],
                "ny": publish.grid_spec(model)["ny"],
                "gridSpacing": publish.grid_spec(model)["spacing"],
                "nT": len(publish.hours(model)),
                "run": publish.iso_of(run),
                "times": publish.expected_times(run, model),
                "horizonHours": 240,
                "fields": list(publish.CORE),
            }
            publish.validate_meta(meta, model)
            meta["horizonHours"] = 144
            with self.assertRaises(RuntimeError):
                publish.validate_meta(meta, model)

    def test_meta_accepts_native_144h_ecmwf_cycles(self):
        for hour in (6, 18):
            run = datetime(2026, 10, 30, hour, tzinfo=timezone.utc)
            pack = {
                "run": run,
                "lats": [0.0],
                "lons": [32.0],
                "fields": {name: None for name in publish.CORE},
            }
            meta = publish.meta_of("ecmwf", pack, {})
            self.assertEqual(meta["horizonHours"], 144)
            self.assertEqual(meta["nT"], 49)
            publish.validate_meta(meta, "ecmwf")

    def test_ecmwf_missing_gusts_are_nan_not_estimated_from_wind(self):
        fields = {
            "t2m": np.full((2, 3), 28.0, dtype=np.float32),
            "u10": np.full((2, 3), 12.0, dtype=np.float32),
            "v10": np.full((2, 3), 5.0, dtype=np.float32),
        }
        self.assertTrue(publish.mark_missing_ecmwf_gusts(fields))
        self.assertEqual(fields["gusts"].dtype, np.float32)
        self.assertTrue(np.isnan(fields["gusts"]).all())

    def test_ecmwf_native_gusts_are_preserved_unchanged(self):
        original = np.full((2, 3), 42.0, dtype=np.float32)
        fields = {"t2m": np.ones((2, 3), dtype=np.float32), "gusts": original.copy()}
        self.assertFalse(publish.mark_missing_ecmwf_gusts(fields))
        self.assertTrue(np.array_equal(fields["gusts"], original))

    def test_ecmwf_gust_mapping_accepts_only_native_10fg(self):
        self.assertEqual(publish.ecmwf_want({"param": "10fg", "levtype": "sfc"}), "gusts")
        self.assertIsNone(publish.ecmwf_want({"param": "gust", "levtype": "sfc"}))

    def test_gfs_analysis_precip_is_zeros_only(self):
        spec = publish.grid_spec("gfs")
        fields = {"t2m": np.ones((spec["ny"], spec["nx"]), dtype=np.float32)}
        geo = {"window": None}
        self.assertFalse(publish.fill_missing_analysis_precip("gfs", 3, fields, geo))
        self.assertNotIn("precip", fields)
        self.assertTrue(publish.fill_missing_analysis_precip("gfs", 0, fields, geo))
        self.assertEqual(float(fields["precip"].sum()), 0.0)
        self.assertEqual(geo["window"], (0, 0))
        self.assertFalse(publish.fill_missing_analysis_precip("ecmwf", 0, {"t2m": fields["t2m"]}, {"window": None}))

    def test_ecmwf_display_fields_keep_native_units(self):
        kelvin = np.array([[300.15]], dtype=np.float32)
        self.assertEqual(float(publish.convert_ecmwf("skt", kelvin)[0, 0]), 27.0)
        self.assertEqual(float(publish.convert_ecmwf("mx2t3", kelvin)[0, 0]), 27.0)
        self.assertEqual(float(publish.convert_ecmwf("mn2t3", kelvin)[0, 0]), 27.0)
        vapour = np.array([[42.0]], dtype=np.float32)
        self.assertEqual(float(publish.convert_ecmwf("tcwv", vapour)[0, 0]), 42.0)
        wind = np.array([[10.0]], dtype=np.float32)
        self.assertEqual(float(publish.convert_ecmwf("u100", wind)[0, 0]), 36.0)
        self.assertEqual(float(publish.convert_ecmwf("v100", wind)[0, 0]), 36.0)
        code = np.array([[1.2]], dtype=np.float32)
        self.assertEqual(float(publish.convert_ecmwf("ptype", code)[0, 0]), 1.0)

    def test_ecmwf_display_mapping_and_missing_hour_stay_nan(self):
        self.assertEqual(publish.ecmwf_want({"param": "skt", "levtype": "sfc"}), "skt")
        self.assertEqual(publish.ecmwf_want({"param": "tcwv", "levtype": "sfc"}), "tcwv")
        self.assertEqual(publish.ecmwf_want({"param": "100u", "levtype": "sfc"}), "u100")
        self.assertEqual(publish.ecmwf_want({"param": "100v", "levtype": "sfc"}), "v100")
        self.assertEqual(publish.ecmwf_want({"param": "mx2t3", "levtype": "sfc"}), "mx2t3")
        self.assertEqual(publish.ecmwf_want({"param": "mn2t3", "levtype": "sfc"}), "mn2t3")
        self.assertEqual(publish.ecmwf_want({"param": "ptype", "levtype": "sfc"}), "ptype")
        self.assertIsNone(publish.ecmwf_want({"param": "tcw", "levtype": "sfc"}))
        fields = {"t2m": np.full((2, 2), 28.0, dtype=np.float32), "skt": np.full((2, 2), 30.0, dtype=np.float32)}
        missing = publish.mark_missing_ecmwf_display(fields)
        self.assertEqual(missing, ["tcwv", "u100", "v100", "mx2t3", "mn2t3", "ptype"])
        self.assertTrue(np.isnan(fields["mx2t3"]).all())
        self.assertTrue(np.array_equal(fields["skt"], np.full((2, 2), 30.0, dtype=np.float32)))
        self.assertEqual(publish.published_names("gfs"), list(publish.CORE))
        self.assertEqual(publish.published_names("ecmwf")[-len(publish.ECMWF_DISPLAY):], list(publish.ECMWF_DISPLAY))

    def test_icon_native_horizons_follow_the_german_cycles(self):
        long_run = datetime(2026, 12, 5, 0, tzinfo=timezone.utc)
        short_run = datetime(2026, 12, 5, 6, tzinfo=timezone.utc)
        self.assertEqual(publish.grid_spec("icon"), {"spacing": 0.125, "nx": 345, "ny": 273})
        self.assertEqual(publish.horizon_hours("icon", long_run), 180)
        self.assertEqual(publish.hours("icon", long_run), list(range(0, 181, 3)))
        self.assertEqual(len(publish.hours("icon", long_run)), 61)
        self.assertEqual(publish.horizon_hours("icon", short_run), 120)
        self.assertEqual(publish.hours("icon", short_run)[-1], 120)
        self.assertEqual(len(publish.hours("icon", short_run)), 41)
        self.assertEqual(publish.published_names("icon"), publish.published_names("gfs"))

    def test_icon_urls_use_the_current_dwd_path_and_skip_analysis_gusts(self):
        run = datetime(2026, 12, 5, 6, tzinfo=timezone.utc)
        urls = publish.step_markers("icon", run, 0)
        self.assertTrue(all("/weather/nwp/v1/m/icon/p/" in url for url in urls))
        self.assertTrue(any("/T_2M/r/2026-12-05T06:00/s/PT000H00M.grib2" in url for url in urls))
        self.assertTrue(any("/T/lvt1/100/lv1/85000/" in url for url in urls))
        self.assertFalse(any("VMAX_10M" in url for url in urls))
        later = publish.step_markers("icon", run, 3)
        self.assertTrue(any("VMAX_10M" in url and "PT003H00M.grib2" in url for url in later))

    def test_icon_nearest_cell_picks_the_closer_native_point(self):
        index = publish.icon_nearest_index(
            np.array([15.00, 15.20]),
            np.array([44.00, 44.20]),
            lats=[15.0, 15.2],
            lons=[44.0, 44.2],
            min_cells=1,
        )
        self.assertEqual(int(index[0, 0]), 0)
        self.assertEqual(int(index[1, 1]), 1)

    def test_icon_metadata_accepts_its_own_horizon(self):
        run = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
        meta = {
            "model": "icon",
            "nx": 345,
            "ny": 273,
            "gridSpacing": 0.125,
            "nT": 61,
            "run": publish.iso_of(run),
            "times": publish.expected_times(run, "icon"),
            "horizonHours": 180,
            "fields": list(publish.CORE),
        }
        publish.validate_meta(meta, "icon")
        meta["horizonHours"] = 177
        with self.assertRaises(RuntimeError):
            publish.validate_meta(meta, "icon")

    def test_excluded_and_empty_fields_are_never_published_or_fetched(self):
        excluded = {"clouds", "lit", "lightning", "lifted", "vort500"}
        self.assertEqual(publish.KEEP_DEFAULT, 2)
        for model in ("ecmwf", "gfs", "icon"):
            names = set(publish.published_names(model))
            self.assertFalse(names & excluded, f"{model} unexpectedly includes {names & excluded}")
        self.assertNotIn("CLCT", publish.ICON_SURFACE)
        self.assertNotIn("tcc", publish.ECMWF_SURFACE)
        self.assertEqual(publish.gfs_index_spans("1:0:TCDC:entire atmosphere:\n2:100:TMP:2 m above ground:\n3:200:APCP:surface:\n"), [("field", 100, 200)])
        self.assertIsNone(publish.ecmwf_want({"param": "tcc", "levtype": "sfc"}))
        self.assertIsNone(publish.ecmwf_want({"param": "vo", "levtype": "pl", "levelist": "500"}))
        run = datetime(2026, 12, 5, 6, tzinfo=timezone.utc)
        self.assertFalse(any("CLCT" in url for _p, url, _n in publish.icon_requests(run, 3)))

    def test_head_ok_retries_transient_error(self):
        from unittest.mock import patch

        class Response:
            status = 200
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        url = "https://example.invalid/retry.index"
        with patch("publish.urllib.request.urlopen", side_effect=[TimeoutError("timed out"), Response()]) as mocked:
            self.assertTrue(publish.head_ok(url))
        self.assertEqual(mocked.call_count, 2)

    def test_coalesce_ranges_merges_nearby_spans_within_limit(self):
        spans = [(0, 100), (150, 300), (500_000, 600_000), (610_000, 700_000)]
        merged = publish._coalesce_ranges(spans, max_gap=20_000, max_span=500_000)
        self.assertEqual(merged, [(0, 300), (500_000, 700_000)])


if __name__ == "__main__":
    unittest.main()
