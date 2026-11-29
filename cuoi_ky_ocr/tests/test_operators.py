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
    bgra[5:15, 10:20] = [0, 0, 0, 255]  # black ink on transparent background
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
