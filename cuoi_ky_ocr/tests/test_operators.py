from __future__ import annotations

import numpy as np
import pytest

from shadow_ocr.baselines import division_normalize, local_mean_std, otsu_threshold, sliding_percentile
from shadow_ocr.metrics import bootstrap_ci_by_group, corpus_cer, levenshtein
from shadow_ocr.proposed import critical_angle_deg, directional_half_window, estimate_background_p


def oblique_step(theta_deg: float, size: int = 121, dark: float = 100.0, lit: float = 230.0) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size] - size // 2
    t = np.radians(theta_deg)
    signed = xx * np.cos(t) + yy * np.sin(t)
    return np.where(signed > 0, dark, lit)


def test_levenshtein_and_cer() -> None:
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert corpus_cer(["abc", "xyz"], ["abc", "xy"]) == pytest.approx(1 / 5)


def test_otsu_splits_bimodal() -> None:
    img = np.concatenate([np.full(500, 40), np.full(500, 200)]).astype(np.uint8).reshape(20, 50)
    assert 40 <= otsu_threshold(img) < 200


def test_local_mean_std_matches_bruteforce() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (15, 17)).astype(np.float64)
    mean, std = local_mean_std(img, 2)
    pad = np.pad(img, 2, mode="edge")
    y, x = 7, 9
    win = pad[y : y + 5, x : x + 5]
    assert mean[y, x] == pytest.approx(win.mean())
    assert std[y, x] == pytest.approx(win.std())


def test_division_flattens_illumination() -> None:
    illum = np.linspace(80, 240, 64)[None, :].repeat(32, 0)
    out = division_normalize((0.9 * illum).astype(np.uint8), illum, l_ref=200)
    assert out.std() < 2.5


def test_symmetric_window_is_biased_but_half_window_is_not() -> None:
    img = oblique_step(0.0)
    c = img.shape[0] // 2
    x_dark = c + 2
    sym = sliding_percentile(img, 17, 90.0)[c, x_dark]
    half = directional_half_window(img, 17, 90.0)[c, x_dark]
    assert sym == pytest.approx(230.0, abs=1)
    assert half == pytest.approx(100.0, abs=1)


def test_critical_angle_formula() -> None:
    assert critical_angle_deg(90.0) == pytest.approx(21.80, abs=0.01)
    assert critical_angle_deg(80.0) == pytest.approx(38.66, abs=0.01)


@pytest.mark.parametrize("theta,expect_dark", [(5.0, True), (15.0, True), (30.0, False), (40.0, False)])
def test_half_window_breaks_beyond_critical_angle(theta: float, expect_dark: bool) -> None:
    img = oblique_step(theta)
    c = img.shape[0] // 2
    t = np.radians(theta)
    py, px = int(round(c + 1.5 * np.sin(t))), int(round(c + 1.5 * np.cos(t)))
    est = directional_half_window(img, 41, 90.0)[py, px]
    assert (est < 165.0) == expect_dark


def test_p_reduces_positive_bias_near_boundary() -> None:
    img = oblique_step(0.0, size=161)
    c = img.shape[0] // 2
    band = img[:, c + 1 : c + 15] == 100
    errs = {}
    for name, half, switch in [("P", True, True), ("P_CENTERED", False, True), ("P_NO_SWITCH", True, False)]:
        b, _ = estimate_background_p(img.astype(np.uint8), {"w_large": 39, "w_small": 17}, half, switch)
        errs[name] = float(np.mean(b[:, c + 1 : c + 15][band] - 100.0))
    assert errs["P"] < errs["P_CENTERED"] < errs["P_NO_SWITCH"]


def test_bootstrap_by_group_degenerate() -> None:
    v = np.array([1.0, 1.0, 1.0, 1.0])
    lo, hi = bootstrap_ci_by_group(v, np.ones(4), np.array(["a", "a", "b", "b"]), n_boot=200)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


@pytest.mark.parametrize("size,q", [(21, 90), ((13, 25), 98), ((9, 6), 72), (3, 100)])
def test_uint8_rank_matches_scipy_at_edges(size, q) -> None:
    from scipy.ndimage import percentile_filter

    img = np.random.default_rng(12).integers(0, 256, (23, 31), dtype=np.uint8)
    np.testing.assert_array_equal(sliding_percentile(img, size, q), percentile_filter(img, q, size=size))


def test_only_shadow_is_deepened() -> None:
    from experiments.common import degrade

    img = np.array([[60, 160, 180]], dtype=np.uint8)
    a = np.array([[0.5, 1.0, 1.2]])
    np.testing.assert_array_equal(degrade(img, a, {"gamma": 3}, (0, 0), 1), [[15, 160, 180]])


def test_e1_counts_matched_labels_and_images() -> None:
    import pandas as pd
    from experiments.e1_challenge import confound_table, same_line_pairs

    df = pd.DataFrame({"doc_id": ["01"] * 3, "image_id": ["a", "b", "b"],
                       "method": ["B0_RAW"] * 3, "category": ["lit", "boundary", "boundary"],
                       "dist": [0, 1, 2], "ref_text": ["abc", "abc", "abcd"],
                       "tier": ["lit", "T2_vua", "T2_vua"], "h": 20, "C": 0.4,
                       "gt_sharpness": 100, "ref_conf": 92, "penumbra_px": 12, "angle_deg": 10})
    tier = confound_table(df).set_index("tier").loc["T2_vua"]
    assert (tier["n_anh"], tier["n_dong"], tier["so_ky_tu"]) == (1, 2, 3.5)
    pair = same_line_pairs(df).iloc[0]
    assert pair["so_cap_dong"] == 1
    assert pair["CER_khi_bien_cat_%"] == pytest.approx(100 / 3)


def test_constrained_noise_fit_refits_slope_when_intercept_hits_zero() -> None:
    from experiments.calibrate_dev import fit_noise_model

    level = np.array([2., 4., 6.])
    variance = level - 1
    slope, intercept = fit_noise_model(level, variance)
    assert intercept == pytest.approx(0)
    assert slope == pytest.approx(level.dot(variance) / level.dot(level))


def test_noise_sigma_recovers_white_noise_scale() -> None:
    from shadow_ocr.physics import noise_sigma

    rng = np.random.default_rng(121036)
    image = rng.normal(128, 4, (400, 400))
    interior = np.zeros_like(image, dtype=bool)
    interior[4:-4, 4:-4] = True
    assert noise_sigma(image, interior) == pytest.approx(4.0, rel=0.02)


def test_undefined_metrics_are_not_scores() -> None:
    from shadow_ocr.physics import illumination_maps

    with pytest.raises(ValueError):
        corpus_cer(["ok"], ["ok", "missing"])
    with pytest.raises(ValueError):
        corpus_cer(["abc"], [""])
    black = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError, match="Mức sáng"):
        illumination_maps(black, black, black)


def test_paired_metrics_reject_missing_or_different_labels() -> None:
    import pandas as pd
    from experiments.e3_ablation import paired

    rows = pd.DataFrame({"line_id": ["a", "b"] * 2, "method": ["A", "A", "B", "B"],
                         "dist": [1, 2, 0, 1], "n_ref": [3, 4, 3, 4], "doc_id": ["1", "2"] * 2,
                         "ref_text": ["abc", "wxyz"] * 2, "exact": [0, 0, 1, 0]})
    assert paired(rows.iloc[::-1], "A", "B", n_boot=25)["dCER_%"] == pytest.approx(-200 / 7)
    with pytest.raises(ValueError, match="một-một"):
        paired(rows.iloc[:-1], "A", "B")
    rows.loc[3, "ref_text"] = "zzzz"
    with pytest.raises(ValueError, match="nhãn"):
        paired(rows, "A", "B")


def test_dev_selection_does_not_reward_missing_bias() -> None:
    import pandas as pd
    from experiments.e2_params import pick

    tab = pd.DataFrame({"CER_%": [1.0, 1.0], "lech_nen_toi_%": [np.nan, 0.1], "ms_trang": [1, 2]})
    assert pick(tab).name == 1
    assert pick(tab.assign(**{"lech_nen_toi_%": np.nan})).name == 0


def test_boundary_angle_and_width_on_linear_ramp() -> None:
    from shadow_ocr.physics import boundary_geometry
    from scipy.ndimage import gaussian_filter

    y, x = np.mgrid[0:80, 0:100]
    angle = np.deg2rad(28)
    slope = 0.007
    field = 0.1 + slope * (x * np.cos(angle) + y * np.sin(angle))
    width, theta, coherence = boundary_geometry(field, (10, 10, 70, 60), margin=0)
    patch = gaussian_filter(field[10:70, 10:80], 1.0)
    spread = np.percentile(patch, 95) - np.percentile(patch, 5)
    assert width == pytest.approx(spread / slope, rel=1e-6)
    assert theta == pytest.approx(28, abs=1)
    assert 0.9 < coherence <= 1


@pytest.mark.parametrize("contents", ["", "method,line_id\nP,L1\n", 'method,line_id\nP,"broken'])
def test_eval_rebuilds_unusable_cache(tmp_path, monkeypatch, contents) -> None:
    import pandas as pd
    from experiments import eval_main as ev

    path = tmp_path / "eval_records.csv"
    path.write_text(contents)
    lines = pd.DataFrame({"line_id": ["L1"], "doc_id": ["001"], "image_id": ["001_001"], "ref_text": ["abcd"]})
    fresh = lines.assign(method="P", pred="", n_ref=4, dist=4, exact=0, dark_bias=np.nan,
                         page_ms=1., C_run=0.5, penumbra_run=3.)
    monkeypatch.setattr(ev, "OUT", tmp_path)
    monkeypatch.setattr(ev, "EVAL_RECORDS", path)
    monkeypatch.setattr(ev, "BASELINES", ["P"])
    monkeypatch.setattr(ev, "ABLATION", [])
    monkeypatch.setattr(ev, "ALTERNATIVES", [])
    monkeypatch.setattr(ev, "load_manifest", lambda split: lines)
    monkeypatch.setattr(ev, "load_locked_config", lambda: {})
    monkeypatch.setattr(ev, "input_signature", lambda: "known")
    monkeypatch.setattr(ev, "dataset_signature", lambda _: "images")
    monkeypatch.setattr(ev, "run_methods", lambda *_: fresh.copy())
    assert ev.get_eval_records().iloc[0]["dist"] == 4
    monkeypatch.setattr(ev, "run_methods", lambda *_: pytest.fail("Cache hợp lệ phải dùng lại được"))
    assert ev.get_eval_records().iloc[0]["pred"] == ""


def test_invalid_shapes_and_parameters_raise_value_error() -> None:
    from shadow_ocr.dataset import rotate
    from shadow_ocr.methods import build_methods, load_config
    from experiments.common import DEFAULT_CONFIG

    cfg = load_config(DEFAULT_CONFIG)
    for fn in build_methods(cfg).values():
        with pytest.raises(ValueError):
            fn(np.zeros((0, 8), dtype=np.uint8))
        with pytest.raises(ValueError):
            fn(np.zeros((8, 8, 3), dtype=np.uint8))
    img = np.ones((8, 8), dtype=np.uint8)
    with pytest.raises(ValueError):
        local_mean_std(img, -1)
    with pytest.raises(ValueError):
        sliding_percentile(img, 5, 105.0)
    with pytest.raises(ValueError):
        sliding_percentile(img, 0, 50.0)
    with pytest.raises(ValueError):
        rotate(img, 45)


def test_decode_transparent_png_composites_onto_white_paper() -> None:
    import cv2
    from shadow_ocr.dataset import decode_image_bytes

    bgra = np.zeros((20, 30, 4), dtype=np.uint8)
    bgra[5:15, 10:20] = [0, 0, 0, 255]
    ok, encoded = cv2.imencode(".png", bgra)
    assert ok
    gray = decode_image_bytes(encoded.tobytes())
    assert gray is not None and gray.shape == (20, 30)
    assert gray[0, 0] == 255
    assert gray[10, 15] == 0
    assert decode_image_bytes(b"") is None
    assert decode_image_bytes(b"not-an-image") is None


def test_eval_signature_handles_empty_osr_dir_and_missing_lock(tmp_path, monkeypatch) -> None:
    from experiments import eval_main as ev

    empty_osr = tmp_path / "osr"
    empty_osr.mkdir()
    monkeypatch.setattr(ev, "OSR_ROOT", empty_osr)
    assert ev.dataset_signature({"001_001"}) is None

    missing_lock = tmp_path / "locked_config.yaml"
    monkeypatch.setattr(ev, "LOCKED_CONFIG", missing_lock)
    monkeypatch.setattr("experiments.common.LOCKED_CONFIG", missing_lock)
    with pytest.raises(FileNotFoundError, match="Chạy E2"):
        ev.input_signature()


@pytest.mark.parametrize("theta", [0.0, 90.0, 180.0, 270.0])
def test_directional_half_window_all_four_cardinal_orientations(theta: float) -> None:
    img = oblique_step(theta, size=81, dark=90.0, lit=230.0)
    c = img.shape[0] // 2
    rad = np.radians(theta)
    py = int(round(c + 2 * np.sin(rad)))
    px = int(round(c + 2 * np.cos(rad)))
    assert directional_half_window(img, 17, 90.0)[py, px] == pytest.approx(90.0, abs=1.0)


@pytest.mark.parametrize("size,q", [(1, 0), (4, 0), (4, 50), ((6, 9), 0), ((8, 12), 100)])
def test_sliding_percentile_even_and_boundary_quantiles_match_scipy(size: int | tuple[int, int], q: float) -> None:
    from scipy.ndimage import percentile_filter

    img = np.random.default_rng(7).integers(0, 256, (19, 27), dtype=np.uint8)
    np.testing.assert_array_equal(sliding_percentile(img, size, q), percentile_filter(img, q, size=size))
    img_f = img.astype(np.float64)
    np.testing.assert_allclose(sliding_percentile(img_f, size, q), percentile_filter(img_f, q, size=size))


def test_ensure_gray_uint8_and_constant_otsu_and_sauvola() -> None:
    from shadow_ocr.baselines import b2_sauvola, ensure_gray_uint8

    dirty = np.array([[np.nan, -10.0, 127.6, np.inf, -np.inf]], dtype=np.float64)
    np.testing.assert_array_equal(ensure_gray_uint8(dirty), [[0, 0, 128, 255, 0]])
    flat = np.full((16, 16), 120, dtype=np.uint8)
    assert otsu_threshold(flat) == 0
    out, b_hat, inter = b2_sauvola(flat, radius=3, k=0.2, r_dyn=128.0)
    assert b_hat is None and out.dtype == np.uint8
    np.testing.assert_array_equal(out, 255)
    np.testing.assert_array_equal(inter["sauvola_threshold"], int(np.clip(120 * 0.8, 0, 255)))


def test_physics_illumination_stats_bias_and_fourfold_boundary_geometry() -> None:
    from shadow_ocr.physics import (
        boundary_geometry,
        dark_side_bias,
        illumination_maps,
        line_shadow_stats,
        lit_offset,
    )

    gt = np.full((80, 120), 220, dtype=np.uint8)
    gt[30:50, 20:100] = 30
    gt[35:45, 25:95] = 220
    mask = np.zeros_like(gt, dtype=np.uint8)
    mask[:, 60:] = 1
    atten = np.where(mask == 1, 0.5, 1.0)
    shadow = np.round(gt.astype(np.float64) * atten).astype(np.uint8)
    maps = illumination_maps(shadow, gt, mask, sigma=1.5)
    assert maps.lit_level == pytest.approx(1.0, abs=0.05)
    stats = line_shadow_stats(maps, (20, 20, 80, 40))
    assert stats["C"] == pytest.approx(0.5, abs=0.05)
    assert 0.35 < stats["shadow_frac"] < 0.65
    b_over = maps.b_true.copy()
    b_over[:, 60:75] *= 1.2
    off = lit_offset(b_over, maps, mask)
    assert off == pytest.approx(0.0, abs=1e-6)
    bias = dark_side_bias(b_over, maps, (40, 20, 40, 40), off, band_px=15)
    assert bias == pytest.approx(0.2, abs=0.05)

    w0, th0, coh0 = boundary_geometry(np.ones((30, 30)), (2, 2, 20, 20))
    assert np.isnan(w0) and np.isnan(th0) and coh0 == 0.0
    y, x = np.mgrid[0:80, 0:80]
    for deg in (28.0, 62.0, 118.0, 152.0):
        rad = np.deg2rad(deg)
        ramp = 0.2 + 0.006 * (x * np.cos(rad) + y * np.sin(rad))
        _, theta, coh = boundary_geometry(ramp, (10, 10, 60, 60), margin=0)
        assert theta == pytest.approx(28.0, abs=1.0) and coh > 0.9


def test_alternatives_and_bootstrap_validation() -> None:
    from shadow_ocr.alternatives import clahe, morph_bilateral, retinex

    img = oblique_step(0.0, size=61, dark=90.0, lit=220.0).astype(np.uint8)
    for fn in (morph_bilateral, retinex, clahe):
        out, b_hat, _ = fn(img)
        assert out.shape == img.shape and out.dtype == np.uint8
        if fn is not clahe:
            assert b_hat is not None and b_hat.shape == img.shape

    v = np.array([1.0, 2.0])
    w = np.array([10.0, 20.0])
    g = np.array(["a", "b"])
    with pytest.raises(ValueError):
        bootstrap_ci_by_group(v, np.array([0.0, 10.0]), g)
    with pytest.raises(ValueError):
        bootstrap_ci_by_group(np.array([np.nan, 1.0]), w, g)
    with pytest.raises(ValueError):
        bootstrap_ci_by_group(v, w, g, n_boot=0)
    with pytest.raises(ValueError):
        bootstrap_ci_by_group(v.reshape(2, 1), w, g)


def test_ocr_helpers_and_dataset_edge_cases(monkeypatch, tmp_path) -> None:
    from io import BytesIO
    from PIL import Image
    from shadow_ocr import ocr
    from shadow_ocr.dataset import PairPaths, decode_image_bytes, load_pair, rotate

    assert ocr.normalize_text("  ‘ﬁle’   “ﬂow” — a|b\n\tc ") == "'file' \"flow\" - aIb c"
    crop = np.full((10, 20), 200, dtype=np.uint8)
    prep = ocr.prepare_line(crop)
    assert prep.shape == ((10 + 12) * 3, (20 + 12) * 3)

    monkeypatch.setattr(ocr.pytesseract, "image_to_string", lambda *a, **kw: "hello\fworld")
    assert ocr.read_lines([crop, crop]) == ["hello", "world"]
    monkeypatch.setattr(ocr.pytesseract, "image_to_string", lambda *a, **kw: "single_output")
    assert ocr.read_lines([crop, crop]) == ["single_output", "single_output"]

    rect = np.arange(6, dtype=np.uint8).reshape(2, 3)
    np.testing.assert_array_equal(rotate(rect, 0), rect)
    np.testing.assert_array_equal(rotate(rect, 360), rect)
    np.testing.assert_array_equal(rotate(rotate(rect, 90), -90), rect)
    np.testing.assert_array_equal(rotate(rotate(rect, 180), 180), rect)

    buf16 = BytesIO()
    Image.fromarray(np.array([[0, 256 * 80, 65535]], dtype=np.uint16)).save(buf16, format="PNG")
    np.testing.assert_array_equal(decode_image_bytes(buf16.getvalue()), [[0, 80, 255]])

    with pytest.raises(ValueError, match="64 megapixel"):
        monkeypatch.setattr(Image, "open", lambda *a, **kw: (_ for _ in ()).throw(Image.DecompressionBombError("bomb")))
        decode_image_bytes(b"fake")

    missing = PairPaths("001_001", "001", tmp_path / "s.jpg", tmp_path / "g.jpg", tmp_path / "m.png")
    with pytest.raises(FileNotFoundError):
        load_pair(missing, 0)
