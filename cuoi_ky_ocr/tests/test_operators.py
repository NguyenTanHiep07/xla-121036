from __future__ import annotations

from io import BytesIO
from typing import Any, cast

import cv2
import numpy as np
import pytest
from scipy.ndimage import percentile_filter

from shadow_ocr.alternatives import clahe, morph_bilateral, retinex
from shadow_ocr.baselines import (
    b0_raw,
    b1_otsu,
    b2_sauvola,
    b3_fixed_window,
    division_normalize,
    ensure_gray_uint8,
    integral_image,
    local_mean_std,
    otsu_threshold,
    sliding_percentile,
)
from shadow_ocr.methods import ABLATION, ALTERNATIVES, BASELINES, build_methods, load_config
from shadow_ocr.metrics import bootstrap_ci_by_group, corpus_cer, levenshtein
from shadow_ocr.proposed import critical_angle_deg, directional_half_window, estimate_background_p, p_method


def oblique_step(theta_deg: float, size: int = 121, dark: float = 100.0, lit: float = 230.0) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size] - size // 2
    t = np.radians(theta_deg)
    signed = xx * np.cos(t) + yy * np.sin(t)
    return np.where(signed > 0, dark, lit)


def brute_force_symmetric_percentile(img: np.ndarray, size: int | tuple[int, int], q: float) -> np.ndarray:
    kh, kw = (size, size) if isinstance(size, int) else size
    pad = ((kh // 2, (kh - 1) // 2), (kw // 2, (kw - 1) // 2))
    padded = np.pad(img.astype(np.float64), pad, mode="symmetric")
    out = np.empty(img.shape, dtype=np.float64)
    k = min(int(kh * kw * q / 100.0), kh * kw - 1)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            win = np.sort(padded[y : y + kh, x : x + kw].ravel())
            out[y, x] = win[k]
    return out


def test_levenshtein_and_cer() -> None:
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert corpus_cer(["abc", "xyz"], ["abc", "xy"]) == pytest.approx(1 / 5)


def test_ensure_gray_uint8_dtypes_and_dirty_values() -> None:
    dirty = np.array([[np.nan, -10.0, 127.6, np.inf, -np.inf]], dtype=np.float64)
    np.testing.assert_array_equal(ensure_gray_uint8(dirty), [[0, 0, 128, 255, 0]])
    f32 = np.array([[0.4, 254.6]], dtype=np.float32)
    np.testing.assert_array_equal(ensure_gray_uint8(f32), [[0, 255]])
    u8 = np.array([[10, 20]], dtype=np.uint8)
    assert ensure_gray_uint8(u8) is u8
    raw_out, raw_bg, raw_inter = b0_raw(u8)
    assert raw_bg is None and raw_inter == {} and raw_out is not u8
    np.testing.assert_array_equal(raw_out, u8)
    with pytest.raises(ValueError):
        ensure_gray_uint8(np.array([[1 + 2j]]))


def test_integral_image_and_local_mean_std_bruteforce_and_edge_shapes() -> None:
    rng = np.random.default_rng(0)
    for dtype in (np.uint8, np.float32, np.float64):
        img = rng.integers(0, 255, (15, 17)).astype(dtype)
        integ = integral_image(img)
        assert integ.shape == (16, 18) and integ.dtype == np.float64
        np.testing.assert_allclose(integ[1:, 1:], np.cumsum(np.cumsum(img.astype(np.float64), axis=0), axis=1))
        for r in (0, 1, 2, 5):
            mean, std = local_mean_std(img, r)
            pad = np.pad(img.astype(np.float64), r, mode="edge")
            k = 2 * r + 1
            exp_mean = np.empty_like(mean)
            exp_std = np.empty_like(std)
            for y in range(img.shape[0]):
                for x in range(img.shape[1]):
                    win = pad[y : y + k, x : x + k]
                    exp_mean[y, x] = win.mean()
                    exp_std[y, x] = win.std()
            np.testing.assert_allclose(mean, exp_mean, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(std, exp_std, rtol=1e-11, atol=1e-11)

    for shape in ((1, 1), (2, 3), (5, 20)):
        tiny = rng.integers(0, 256, shape, dtype=np.uint8)
        m, s = local_mean_std(tiny, 12)
        assert m.shape == shape and s.shape == shape
        assert np.isfinite(m).all() and np.isfinite(s).all()


def test_local_mean_std_suppresses_catastrophic_cancellation_and_noncontig() -> None:
    for c in (235.0, 1e8, 1e200):
        const = np.full((300, 300), c, dtype=np.float64)
        mean, std = local_mean_std(const, 15)
        np.testing.assert_array_equal(mean, const)
        np.testing.assert_array_equal(std, 0.0)

    rng = np.random.default_rng(17)
    base = 1e7 + rng.normal(0.0, 1.0, (80, 80))
    m, s = local_mean_std(base, 6)
    pad = np.pad(base, 6, mode="edge")
    win = pad[40:53, 40:53]
    assert m[40, 40] == pytest.approx(float(win.mean()), rel=1e-12)
    assert s[40, 40] == pytest.approx(float(win.std()), rel=1e-10)

    raw = rng.integers(0, 256, (30, 40), dtype=np.uint8)
    for view in (raw[:, ::2], raw.T, raw[::-1, ::-1]):
        m_v, s_v = local_mean_std(view, 4)
        m_c, s_c = local_mean_std(view.copy(), 4)
        np.testing.assert_array_equal(m_v, m_c)
        np.testing.assert_array_equal(s_v, s_c)


def test_otsu_constant_skewed_and_matches_cv2() -> None:
    bimodal = np.concatenate([np.full(500, 40), np.full(500, 200)]).astype(np.uint8).reshape(20, 50)
    t_bi = otsu_threshold(bimodal)
    assert 40 <= t_bi < 200
    np.testing.assert_array_equal(b1_otsu(bimodal)[0], np.where(bimodal <= 40, 0, 255))

    for val, exp_bin in ((0, 0), (128, 255), (255, 255)):
        flat = np.full((16, 16), val, dtype=np.uint8)
        assert otsu_threshold(flat) == 0
        np.testing.assert_array_equal(b1_otsu(flat)[0], exp_bin)

    skew_hi = np.full((100, 1000), 255, dtype=np.uint8)
    skew_hi[0, 0] = 0
    assert otsu_threshold(skew_hi) == 0
    skew_lo = np.zeros((100, 1000), dtype=np.uint8)
    skew_lo[0, 0] = 255
    assert 0 <= otsu_threshold(skew_lo) < 255

    rng = np.random.default_rng(11)
    for arr in (np.array([[42]], dtype=np.uint8), rng.integers(0, 256, (40, 50), dtype=np.uint8)[:, ::2], rng.integers(0, 256, (32, 32), dtype=np.uint8)):
        t_ours = otsu_threshold(arr)
        _, bin_cv = cv2.threshold(np.ascontiguousarray(arr), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        np.testing.assert_array_equal(b1_otsu(arr)[0], bin_cv)
        assert 0 <= t_ours <= 255


def test_sauvola_constant_zero_and_validation() -> None:
    black = np.zeros((16, 16), dtype=np.uint8)
    out0, b0, inter0 = b2_sauvola(black, radius=3, k=0.2, r_dyn=128.0)
    assert b0 is None and out0.dtype == np.uint8
    np.testing.assert_array_equal(out0, 255)
    np.testing.assert_array_equal(inter0["sauvola_threshold"], 0)

    flat = np.full((16, 16), 120, dtype=np.uint8)
    out, b_hat, inter = b2_sauvola(flat, radius=3, k=0.2, r_dyn=128.0)
    assert b_hat is None and out.dtype == np.uint8
    np.testing.assert_array_equal(out, 255)
    np.testing.assert_array_equal(inter["sauvola_threshold"], int(np.clip(120 * 0.8, 0, 255)))

    with pytest.raises(ValueError):
        b2_sauvola(flat, radius=3, k=0.2, r_dyn=0.0)
    with pytest.raises(ValueError):
        b2_sauvola(flat, radius=3, k=0.2, r_dyn=-10.0)
    with pytest.raises(ValueError):
        b2_sauvola(flat, radius=3, k=-0.1, r_dyn=128.0)


@pytest.mark.parametrize("size,q", [(1, 0), (1, 100), (3, 100), (4, 0), (4, 50), ((6, 9), 1), ((8, 12), 90), ((13, 25), 98)])
def test_sliding_percentile_matches_scipy_for_uint8_and_float(size: int | tuple[int, int], q: float) -> None:
    img = np.random.default_rng(12).integers(0, 256, (23, 31), dtype=np.uint8)
    np.testing.assert_array_equal(sliding_percentile(img, size, q), percentile_filter(img, q, size=size))
    img_f = img.astype(np.float64)
    np.testing.assert_allclose(sliding_percentile(img_f, size, q), percentile_filter(img_f, q, size=size))
    img_f32 = img.astype(np.float32)
    np.testing.assert_allclose(sliding_percentile(img_f32, size, q), percentile_filter(img_f32.astype(np.float64), q, size=size))


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (5, 200)])
@pytest.mark.parametrize("size", [1, 4, (17, 9), 25])
@pytest.mark.parametrize("q", [0.0, 1.0, 50.0, 90.0, 100.0])
def test_sliding_percentile_tiny_and_window_exceeding_image_matches_bruteforce(
    shape: tuple[int, int], size: int | tuple[int, int], q: float
) -> None:
    img = np.random.default_rng(77).integers(20, 240, shape, dtype=np.uint8)
    expected = brute_force_symmetric_percentile(img, size, q)
    np.testing.assert_array_equal(sliding_percentile(img, size, q), expected)
    np.testing.assert_array_equal(sliding_percentile(img.astype(np.float64), size, q), expected)


def test_sliding_percentile_noncontig_readonly_broadcast_and_numpy_size() -> None:
    rng = np.random.default_rng(9)
    base = rng.integers(0, 256, (20, 24), dtype=np.uint8)
    ro = base.copy()
    ro.setflags(write=False)
    bcast = np.broadcast_to(np.array([[10, 80, 200]], dtype=np.uint8), (8, 3))
    for arr in (base[:, ::2], base.T, base[::-1, ::-1], ro, bcast):
        for sz in (np.int64(1), np.int64(5)):
            got = sliding_percentile(arr, sz, 50.0)
            exp = sliding_percentile(arr.copy(), int(sz), 50.0)
            np.testing.assert_array_equal(got, exp)


def test_division_normalize_flattens_clips_and_guards() -> None:
    illum = np.linspace(80, 240, 64)[None, :].repeat(32, 0)
    out = division_normalize((0.9 * illum).astype(np.uint8), illum, l_ref=200)
    assert out.std() < 2.5

    g = np.array([[0, 10, 250]], dtype=np.uint8)
    bg = np.array([[0.0, 0.5, 100.0]], dtype=np.float64)
    np.testing.assert_array_equal(division_normalize(g, bg, l_ref=200.0), [[0, 255, 255]])

    with pytest.raises(ValueError):
        division_normalize(g, np.ones((2, 3)))
    with pytest.raises(ValueError):
        division_normalize(g, np.array([[1.0, np.nan, 1.0]]))
    with pytest.raises(ValueError):
        division_normalize(g, bg, l_ref=0.0)


def test_symmetric_window_is_biased_but_half_window_is_not() -> None:
    img = oblique_step(0.0)
    c = img.shape[0] // 2
    x_dark = c + 2
    sym = sliding_percentile(img, 17, 90.0)[c, x_dark]
    half = directional_half_window(img, 17, 90.0)[c, x_dark]
    assert sym == pytest.approx(230.0, abs=1)
    assert half == pytest.approx(100.0, abs=1)


def test_critical_angle_formula_and_analytic_transition() -> None:
    assert critical_angle_deg(90.0) == pytest.approx(21.80, abs=0.01)
    assert critical_angle_deg(80.0) == pytest.approx(38.66, abs=0.01)
    assert critical_angle_deg(0.0) == pytest.approx(float(np.degrees(np.arctan(4.0))))
    assert critical_angle_deg(100.0) == pytest.approx(0.0)
    for bad in (-0.1, 100.1, np.nan, np.inf, True):
        with pytest.raises(ValueError):
            critical_angle_deg(bad)

    for theta, expect_dark in ((18.0, True), (25.0, False)):
        img = oblique_step(theta, size=241).astype(np.uint8)
        c = img.shape[0] // 2
        rad = np.radians(theta)
        py, px = int(round(c + 0.5 * np.sin(rad))), int(round(c + 0.5 * np.cos(rad)))
        est = directional_half_window(img, 101, 90.0)[py, px]
        assert (est < 165.0) == expect_dark


@pytest.mark.parametrize("theta,expect_dark", [(5.0, True), (15.0, True), (30.0, False), (40.0, False)])
def test_half_window_breaks_beyond_critical_angle(theta: float, expect_dark: bool) -> None:
    img = oblique_step(theta)
    c = img.shape[0] // 2
    t = np.radians(theta)
    py, px = int(round(c + 1.5 * np.sin(t))), int(round(c + 1.5 * np.cos(t)))
    est = directional_half_window(img, 41, 90.0)[py, px]
    assert (est < 165.0) == expect_dark


@pytest.mark.parametrize("theta", [0.0, 90.0, 180.0, 270.0])
def test_directional_half_window_all_four_cardinal_orientations(theta: float) -> None:
    img = oblique_step(theta, size=81, dark=90.0, lit=230.0)
    c = img.shape[0] // 2
    rad = np.radians(theta)
    py = int(round(c + 2 * np.sin(rad)))
    px = int(round(c + 2 * np.cos(rad)))
    assert directional_half_window(img, 17, 90.0)[py, px] == pytest.approx(90.0, abs=1.0)


@pytest.mark.parametrize("w_small", [1, 3, 15, 16, 17])
def test_directional_half_window_exact_center_symmetry_and_tiny_images(w_small: int) -> None:
    rng = np.random.default_rng(123)
    img = rng.integers(10, 240, (40, 40), dtype=np.uint8)
    r = max(2, w_small // 2)
    y, x = 20, 20
    boxes = [
        img[y - r : y + r + 1, x - r : x + 1],
        img[y - r : y + r + 1, x : x + r + 1],
        img[y - r : y + 1, x - r : x + r + 1],
        img[y : y + r + 1, x - r : x + r + 1],
    ]
    exp = min(float(np.sort(b.ravel())[min(int(b.size * 0.9), b.size - 1)]) for b in boxes)
    assert directional_half_window(img, w_small, 90.0)[y, x] == exp

    for shape in ((1, 1), (2, 3), (5, 200)):
        tiny = rng.integers(0, 256, shape, dtype=np.uint8)
        out = directional_half_window(tiny, w_small, 90.0)
        assert out.shape == shape and np.isfinite(out).all()


def test_rotation_and_flip_equivariance_of_half_window_and_p_method() -> None:
    rng = np.random.default_rng(314)
    img = rng.integers(0, 256, (61, 83), dtype=np.uint8)
    dhw0 = directional_half_window(img, 17, 90.0)
    p0, b0, _ = p_method(img)
    for k in (1, 2, 3):
        np.testing.assert_array_equal(directional_half_window(np.rot90(img, k), 17, 90.0), np.rot90(dhw0, k))
        pk, bk, _ = p_method(np.rot90(img, k))
        np.testing.assert_allclose(bk, np.rot90(b0, k), rtol=0, atol=1e-11)
        np.testing.assert_array_equal(pk, np.rot90(p0, k))
    for flip in (np.flipud, np.fliplr):
        np.testing.assert_array_equal(directional_half_window(flip(img), 17, 90.0), flip(dhw0))
        pf, bf, _ = p_method(flip(img))
        np.testing.assert_allclose(bf, flip(b0), rtol=0, atol=1e-11)
        np.testing.assert_array_equal(pf, flip(p0))


def test_p_reduces_positive_bias_near_boundary_and_handles_edge_params() -> None:
    img = oblique_step(0.0, size=161)
    c = img.shape[0] // 2
    band = img[:, c + 1 : c + 15] == 100
    errs = {}
    for name, half, switch in [("P", True, True), ("P_CENTERED", False, True), ("P_NO_SWITCH", True, False)]:
        b, _ = estimate_background_p(img.astype(np.uint8), {"w_large": 39, "w_small": 17}, half, switch)
        errs[name] = float(np.mean(b[:, c + 1 : c + 15][band] - 100.0))
    assert errs["P"] < errs["P_CENTERED"] < errs["P_NO_SWITCH"]

    params = {"w_large": 39, "w_small": 17, "tau_low": 1.5, "tau_high": 1.5}
    snapshot = dict(params)
    out, b_hat, inter = p_method(img.astype(np.uint8), params)
    assert params == snapshot
    assert out.shape == img.shape and b_hat.shape == img.shape and "3_switch_weight" in inter


def test_alternatives_properties_edge_shapes_and_methods_isolation(tmp_path) -> None:
    yy, xx = np.mgrid[0:64, 0:80]
    illum = 100.0 + 120.0 * (xx / 79.0) * 0.7 + 30.0 * (yy / 63.0)
    shaded = np.round(0.85 * illum).astype(np.uint8)
    with_stroke = shaded.copy()
    with_stroke[28:32, 10:70] = 20

    m_out, m_bg, _ = morph_bilateral(with_stroke, kernel=11)
    assert m_bg[30, 40] > 100.0
    assert m_out[10, 40] > 200

    r_out, r_bg, _ = retinex(shaded)
    assert r_out.std() < shaded.std() and np.isfinite(r_bg).all()
    r_local, _, _ = retinex(shaded, sigmas=(2.0, 4.0))
    assert r_local.std() < 3.0

    for val, exp_out in ((0, 0), (128, 235), (255, 235)):
        flat = np.full((24, 24), val, dtype=np.uint8)
        ro, rb, _ = retinex(flat)
        np.testing.assert_array_equal(ro, exp_out)
        assert np.isfinite(rb).all()

    for shape in ((1, 1), (2, 2), (2, 3), (5, 200)):
        arr = np.arange(int(np.prod(shape)), dtype=np.uint8).reshape(shape)
        for fn in (morph_bilateral, retinex, clahe):
            out, _, _ = fn(arr)
            assert out.shape == shape and out.dtype == np.uint8

    base = np.random.default_rng(4).integers(0, 256, (30, 36), dtype=np.uint8)
    for view in (base[:, ::2], base.T, base[::-1, ::-1]):
        for fn in (morph_bilateral, retinex, clahe):
            out_v, _, _ = fn(view)
            out_c, _, _ = fn(view.copy())
            np.testing.assert_array_equal(out_v, out_c)

    from experiments.common import DEFAULT_CONFIG

    cfg = load_config(DEFAULT_CONFIG)
    methods = build_methods(cfg)
    assert set(methods) == set(BASELINES + ABLATION + ALTERNATIVES)
    out_before, _, _ = methods["B3_FIXED"](with_stroke)
    cfg["B3_FIXED"]["window"] = 5
    cfg["P"]["w_large"] = 5
    out_after, _, _ = methods["B3_FIXED"](with_stroke)
    np.testing.assert_array_equal(out_before, out_after)

    bad_yaml = tmp_path / "empty.yaml"
    bad_yaml.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_yaml)


def test_bootstrap_by_group_degenerate_and_validation() -> None:
    v = np.array([1.0, 1.0, 1.0, 1.0])
    lo, hi = bootstrap_ci_by_group(v, np.ones(4), np.array(["a", "a", "b", "b"]), n_boot=200)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)

    w = np.array([10.0, 20.0])
    g = np.array(["a", "b"])
    with pytest.raises(ValueError):
        bootstrap_ci_by_group(np.array([1.0, 2.0]), np.array([0.0, 10.0]), g)
    with pytest.raises(ValueError):
        bootstrap_ci_by_group(np.array([np.nan, 1.0]), w, g)
    with pytest.raises(ValueError):
        bootstrap_ci_by_group(np.array([1.0, 2.0]), w, g, n_boot=0)
    with pytest.raises(ValueError):
        bootstrap_ci_by_group(np.array([1.0, 2.0]).reshape(2, 1), w, g)


def test_invalid_shapes_and_parameters_raise_value_error() -> None:
    from shadow_ocr.dataset import rotate
    from experiments.common import DEFAULT_CONFIG

    cfg = load_config(DEFAULT_CONFIG)
    for fn in build_methods(cfg).values():
        with pytest.raises(ValueError):
            fn(np.zeros((0, 8), dtype=np.uint8))
        with pytest.raises(ValueError):
            fn(np.zeros((8, 8, 3), dtype=np.uint8))
    img = np.ones((8, 8), dtype=np.uint8)
    for fn_call in (
        lambda: local_mean_std(img, -1),
        lambda: local_mean_std(img, True),
        lambda: local_mean_std(np.array([[1.0, np.nan]]), 1),
        lambda: local_mean_std(np.array([[1.0, np.inf]]), 1),
        lambda: integral_image(np.zeros((0, 2))),
        lambda: integral_image(np.array([[np.nan]])),
        lambda: sliding_percentile(img, 5, 105.0),
        lambda: sliding_percentile(img, 5, np.nan),
        lambda: sliding_percentile(img, 0, 50.0),
        lambda: sliding_percentile(img, True, 50.0),
        lambda: sliding_percentile(img, cast(Any, (3, 4, 5)), 50.0),
        lambda: sliding_percentile(np.array([[np.nan]]), 3, 50.0),
        lambda: b3_fixed_window(img, window=0),
        lambda: b3_fixed_window(img, l_ref=0.0),
        lambda: directional_half_window(img, 0, 90.0),
        lambda: directional_half_window(np.array([[np.nan]]), 5, 90.0),
        lambda: estimate_background_p(img, {"w_large": 0}),
        lambda: estimate_background_p(img, {"w_small": 0}),
        lambda: estimate_background_p(img, {"probe_window": 0}),
        lambda: estimate_background_p(img, {"probe_sigma": -1.0}),
        lambda: estimate_background_p(img, {"peak_guard": -0.1}),
        lambda: estimate_background_p(img, {"tau_low": 3.0, "tau_high": 1.0}),
        lambda: p_method(img, {"l_ref": -1.0}),
        lambda: morph_bilateral(img, kernel=0),
        lambda: morph_bilateral(img, sigma_color=0.0),
        lambda: morph_bilateral(img, sigma_space=-1.0),
        lambda: retinex(img, sigmas=()),
        lambda: retinex(img, sigmas=(0.0, 8.0)),
        lambda: retinex(img, sigmas=cast(Any, 8.0)),
        lambda: clahe(img, tiles=0),
        lambda: clahe(img, clip=-0.5),
        lambda: rotate(img, 45),
    ):
        with pytest.raises(ValueError):
            fn_call()


def test_only_shadow_is_deepened() -> None:
    from experiments.common import degrade

    img = np.array([[60, 160, 180]], dtype=np.uint8)
    a = np.array([[0.5, 1.0, 1.2]])
    np.testing.assert_array_equal(degrade(img, a, {"gamma": 3}, (0, 0), 1), [[15, 160, 180]])


def test_e1_counts_matched_labels_and_images() -> None:
    import pandas as pd
    from experiments.e1_challenge import confound_table, same_line_pairs

    df = pd.DataFrame(
        {
            "doc_id": ["01"] * 3,
            "image_id": ["a", "b", "b"],
            "method": ["B0_RAW"] * 3,
            "category": ["lit", "boundary", "boundary"],
            "dist": [0, 1, 2],
            "ref_text": ["abc", "abc", "abcd"],
            "tier": ["lit", "T2_vua", "T2_vua"],
            "h": 20,
            "C": 0.4,
            "gt_sharpness": 100,
            "ref_conf": 92,
            "penumbra_px": 12,
            "angle_deg": 10,
        }
    )
    tier = confound_table(df).set_index("tier").loc["T2_vua"]
    assert (tier["n_anh"], tier["n_dong"], tier["so_ky_tu"]) == (1, 2, 3.5)
    pair = same_line_pairs(df).iloc[0]
    assert pair["so_cap_dong"] == 1
    assert pair["CER_khi_bien_cat_%"] == pytest.approx(100 / 3)


def test_constrained_noise_fit_refits_slope_when_intercept_hits_zero() -> None:
    from experiments.calibrate_dev import fit_noise_model

    level = np.array([2.0, 4.0, 6.0])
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

    rows = pd.DataFrame(
        {
            "line_id": ["a", "b"] * 2,
            "method": ["A", "A", "B", "B"],
            "dist": [1, 2, 0, 1],
            "n_ref": [3, 4, 3, 4],
            "doc_id": ["1", "2"] * 2,
            "ref_text": ["abc", "wxyz"] * 2,
            "exact": [0, 0, 1, 0],
        }
    )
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
    from scipy.ndimage import gaussian_filter
    from shadow_ocr.physics import boundary_geometry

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
    fresh = lines.assign(
        method="P",
        pred="",
        n_ref=4,
        dist=4,
        exact=0,
        dark_bias=np.nan,
        page_ms=1.0,
        C_run=0.5,
        penumbra_run=3.0,
    )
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


def test_decode_transparent_png_composites_onto_white_paper() -> None:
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


def test_ocr_helpers_and_dataset_edge_cases(monkeypatch, tmp_path) -> None:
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
