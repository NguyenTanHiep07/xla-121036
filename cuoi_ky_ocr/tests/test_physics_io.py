from __future__ import annotations

import struct
import unicodedata
import warnings
import zlib
from io import BytesIO
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

from shadow_ocr import dataset, metrics, ocr, physics


def _make_png_chunk(ctype: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)


def _make_png_header(width: int, height: int, bit_depth: int = 8, color_type: int = 0) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _make_png_chunk(b"IHDR", ihdr) + _make_png_chunk(b"IEND", b"")


def _make_16bit_png(arr: np.ndarray, color_type: int = 0, trns: bytes | None = None) -> bytes:
    h, w = arr.shape[:2]
    ihdr = struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + arr[r].astype(">u2").tobytes() for r in range(h))
    parts = [b"\x89PNG\r\n\x1a\n", _make_png_chunk(b"IHDR", ihdr)]
    if trns is not None:
        parts.append(_make_png_chunk(b"tRNS", trns))
    parts.append(_make_png_chunk(b"IDAT", zlib.compress(raw_rows)))
    parts.append(_make_png_chunk(b"IEND", b""))
    return b"".join(parts)


def test_gt_paper_background_dtypes_shapes_and_ink_closing() -> None:
    gt = np.full((60, 80), 220, dtype=np.uint8)
    gt[28:32, 10:70] = 25
    bg = physics.gt_paper_background(gt)
    assert bg.shape == gt.shape and bg.dtype == np.float64
    assert float(bg.min()) == pytest.approx(220.0, abs=1.0)

    np.testing.assert_array_equal(physics.gt_paper_background(gt.astype(np.float64)), bg)
    np.testing.assert_array_equal(physics.gt_paper_background(gt.astype(np.float32)), bg)
    np.testing.assert_array_equal(physics.gt_paper_background(gt.astype(np.uint16)), bg)

    sub = gt[:, ::2]
    assert physics.gt_paper_background(sub).shape == sub.shape
    rev = gt[::-1, ::-1]
    assert physics.gt_paper_background(rev).shape == rev.shape
    assert physics.gt_paper_background(np.array([[180]], dtype=np.uint8))[0, 0] == 180.0

    for bad in (np.zeros((0, 0), dtype=np.uint8), np.zeros((0, 5), dtype=np.uint8), np.ones(10, dtype=np.uint8), np.ones((4, 4, 3), dtype=np.uint8)):
        with pytest.raises(ValueError):
            physics.gt_paper_background(bad)


def test_illumination_maps_paper_mask_large_ink_and_edge_errors() -> None:
    gt = np.full((120, 140), 220, dtype=np.uint8)
    gt[20:100, 20:100] = 20
    mask = np.zeros_like(gt, dtype=np.uint8)
    mask[:, 70:] = 1
    atten = np.where(mask == 1, 0.5, 1.0)
    shadow = np.round(gt.astype(np.float64) * atten).astype(np.uint8)
    maps = physics.illumination_maps(shadow, gt, mask, sigma=1.5)
    assert np.isfinite(maps.a_hat).all()
    assert float(maps.a_hat.min()) > 0.45
    assert maps.lit_level == pytest.approx(1.0, abs=0.05)

    maps_float = physics.illumination_maps(shadow.astype(np.float64), gt.astype(np.float64), mask.astype(bool), sigma=1.5)
    np.testing.assert_allclose(maps_float.a_norm, maps.a_norm)

    white = np.full((40, 40), 230, dtype=np.uint8)
    all_shadow = np.ones((40, 40), dtype=np.uint8)
    maps_all_sh = physics.illumination_maps(white // 2, white, all_shadow)
    assert maps_all_sh.lit_level == pytest.approx(0.5, abs=0.02)
    np.testing.assert_allclose(maps_all_sh.a_norm, 1.0, atol=1e-6)

    bright = np.full((32, 32), 180, dtype=np.uint8)
    black = np.zeros((32, 32), dtype=np.uint8)
    with pytest.raises(ValueError, match="Mức sáng"):
        physics.illumination_maps(bright, black, black)
    with pytest.raises(ValueError, match="Mức sáng"):
        physics.illumination_maps(black, black, black)
    with pytest.raises(ValueError, match="Mức sáng"):
        physics.illumination_maps(black, white[:32, :32], black)

    with pytest.raises(ValueError):
        physics.illumination_maps(white, white[:20, :20], all_shadow)
    with pytest.raises(ValueError):
        physics.illumination_maps(white, white, all_shadow, sigma=0.0)
    with pytest.raises(ValueError):
        physics.illumination_maps(white, white, all_shadow, sigma=-1.0)
    with pytest.raises(ValueError):
        physics.illumination_maps(white, white, all_shadow, sigma=float("nan"))
    bad_nan = white.astype(np.float64)
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        physics.illumination_maps(bad_nan, white, all_shadow)
    bad_neg = white.astype(np.float64)
    bad_neg[0, 0] = -1.0
    with pytest.raises(ValueError):
        physics.illumination_maps(bad_neg, white, all_shadow)


@pytest.mark.parametrize(
    "deg",
    [0.0, 1.0, 15.0, 21.8, 28.0, 44.0, 44.5, 45.0, 45.5, 46.0, 62.0, 89.0, 90.0, 91.0, 134.0, 135.0, 136.0, 179.0, 180.0, -44.0, -45.0, -46.0],
)
def test_boundary_geometry_fourfold_continuity_and_angles(deg: float) -> None:
    yy, xx = np.mgrid[:161, :161] - 80
    rad = np.deg2rad(deg)
    signed = xx * np.cos(rad) + yy * np.sin(rad)
    field = 0.7 - 0.3 * np.tanh(signed / 4.0)
    width, angle, coherence = physics.boundary_geometry(field, (40, 40, 81, 81), margin=0)
    expected = min(deg % 90.0, 90.0 - (deg % 90.0))
    assert angle == pytest.approx(expected, abs=0.75)
    assert coherence > 0.95
    assert 7.5 < width < 9.5


def test_boundary_geometry_branch_cut_mix_corner_and_penumbra_scaling() -> None:
    yy, xx = np.mgrid[:161, :161] - 80
    r44 = np.deg2rad(44.0)
    r46 = np.deg2rad(46.0)
    f44 = 0.7 - 0.3 * np.tanh((xx * np.cos(r44) + yy * np.sin(r44)) / 4.0)
    f46 = 0.7 - 0.3 * np.tanh((xx * np.cos(r46) + yy * np.sin(r46)) / 4.0)
    _, a44, _ = physics.boundary_geometry(f44, (40, 40, 81, 81), margin=0)
    _, a46, _ = physics.boundary_geometry(f46, (40, 40, 81, 81), margin=0)
    assert a44 == pytest.approx(a46, abs=1e-9)

    yy2, xx2 = np.mgrid[:161, :161] - 80
    r45 = np.deg2rad(45.0)
    u = xx2 * np.cos(r45) + yy2 * np.sin(r45)
    v = -xx2 * np.sin(r45) + yy2 * np.cos(r45)
    curved = 0.7 - 0.3 * np.tanh((u - 0.0005 * v * v) / 4.0)
    _, a_mix, coh_mix = physics.boundary_geometry(curved, (30, 30, 101, 101), margin=0)
    assert a_mix == pytest.approx(45.0, abs=1.0)
    assert coh_mix > 0.90

    corner = np.where((xx > 0) & (yy > 0), 0.4, 1.0)
    corner = gaussian_filter(corner, 2.0)
    _, a_corner, coh_corner = physics.boundary_geometry(corner, (40, 40, 81, 81), margin=0)
    assert a_corner == pytest.approx(0.0, abs=1.0)
    assert coh_corner > 0.9

    widths = []
    for blur in (1.0, 2.0, 4.0, 8.0):
        step = gaussian_filter(np.where(xx > 0, 0.4, 1.0), blur)
        w, ang, coh = physics.boundary_geometry(step, (30, 30, 101, 101), margin=0)
        assert ang == pytest.approx(0.0, abs=1e-6) and coh == pytest.approx(1.0, abs=1e-6)
        widths.append(w)
    assert widths[0] < widths[1] < widths[2] < widths[3]


def test_boundary_geometry_edge_cases_oob_nan_uint8_and_isotropic() -> None:
    yy, xx = np.mgrid[:60, :80]
    ramp = 0.2 + 0.01 * xx
    for box in ((100, 100, 10, 10), (-30, -30, 10, 10), (10, 10, 0, 10), (10, 10, 10, -5)):
        w, ang, coh = physics.boundary_geometry(ramp, box, margin=4)
        assert np.isnan(w) and np.isnan(ang) and coh == 0.0

    w_clip, ang_clip, coh_clip = physics.boundary_geometry(ramp, (-5, 10, 30, 20), margin=0)
    assert np.isfinite(w_clip) and ang_clip == pytest.approx(0.0, abs=1e-6) and coh_clip == pytest.approx(1.0, abs=1e-6)

    ramp_nan = ramp.copy()
    ramp_nan[20, 20] = np.nan
    wn, angn, cohn = physics.boundary_geometry(ramp_nan, (10, 10, 30, 30), margin=0)
    assert np.isnan(wn) and np.isnan(angn) and cohn == 0.0

    ramp_u8 = np.clip(np.round(ramp * 200), 0, 255).astype(np.uint8)
    wu8, au8, cu8 = physics.boundary_geometry(ramp_u8, (10, 10, 50, 40), margin=0)
    wf64, af64, cf64 = physics.boundary_geometry(ramp_u8.astype(np.float64), (10, 10, 50, 40), margin=0)
    assert wu8 == pytest.approx(wf64, rel=1e-12) and au8 == pytest.approx(af64, abs=1e-12) and cu8 == pytest.approx(cf64, abs=1e-12)

    w1, a1, c1 = physics.boundary_geometry(ramp, (10, 10, 1, 1), margin=0)
    assert np.isnan(w1) and np.isnan(a1) and c1 == 0.0

    sy, sx = np.mgrid[:41, :41] - 20
    sym = np.exp(-(sx * sx + sy * sy) / 50.0)
    wsym, asym, csym = physics.boundary_geometry(sym, (5, 5, 31, 31), margin=0)
    assert np.isfinite(wsym) and csym < 0.05
    if csym == 0.0:
        assert np.isnan(asym)

    with pytest.raises(ValueError):
        physics.boundary_geometry(np.zeros((0, 0)), (0, 0, 1, 1))
    with pytest.raises(ValueError):
        physics.boundary_geometry(np.ones((10, 10, 3)), (0, 0, 5, 5))
    with pytest.raises(ValueError):
        physics.boundary_geometry(ramp, (10, 10, 10, 10), margin=-1)


def test_line_shadow_stats_dark_side_bias_and_lit_offset_edges() -> None:
    gt = np.full((80, 120), 220, dtype=np.uint8)
    mask = np.zeros_like(gt, dtype=np.uint8)
    mask[:, 60:] = 1
    shadow = np.where(mask == 1, 110, 220).astype(np.uint8)
    maps = physics.illumination_maps(shadow, gt, mask, sigma=1.5)

    for bad_box in ((-20, 10, 15, 20), (150, 10, 20, 20), (10, 10, 0, 20), (10, 10, 20, -5), (10, 10, 3, 3)):
        st = physics.line_shadow_stats(maps, bad_box)
        assert all(np.isnan(v) for v in st.values())
        assert np.isnan(physics.dark_side_bias(maps.b_true, maps, bad_box, 0.0))

    st_partial = physics.line_shadow_stats(maps, (-5, 10, 30, 20))
    st_clipped = physics.line_shadow_stats(maps, (0, 10, 25, 20))
    assert st_partial == st_clipped

    b_u8 = np.clip(np.round(maps.b_true), 0, 255).astype(np.uint8)
    off_u8 = physics.lit_offset(b_u8, maps, mask)
    off_bool = physics.lit_offset(b_u8, maps, mask.astype(bool))
    assert off_u8 == pytest.approx(off_bool, abs=1e-12)
    assert abs(off_u8) < 0.01

    all_mask = np.ones_like(mask)
    off_fallback = physics.lit_offset(maps.b_true * 1.1, maps, all_mask)
    assert off_fallback == pytest.approx(0.1, abs=1e-6)

    no_paper_maps = physics.IlluminationMaps(maps.a_hat, maps.a_norm, maps.b_true, np.zeros_like(maps.paper), maps.lit_level)
    assert np.isnan(physics.lit_offset(maps.b_true, no_paper_maps, mask))

    b_over = maps.b_true.copy()
    b_over[:, 60:75] *= 1.15
    assert physics.dark_side_bias(b_over, maps, (40, 20, 40, 40), 0.0, band_px=15) == pytest.approx(0.15, abs=0.05)
    assert np.isnan(physics.dark_side_bias(b_over, maps, (40, 20, 40, 40), float("nan"), band_px=15))
    assert np.isnan(physics.dark_side_bias(b_over, maps, (0, 20, 30, 30), 0.0, band_px=15))

    with pytest.raises(ValueError):
        physics.dark_side_bias(b_over[:10, :10], maps, (40, 20, 40, 40), 0.0)
    with pytest.raises(ValueError):
        physics.dark_side_bias(b_over, maps, (40, 20, 40, 40), 0.0, band_px=-1)
    with pytest.raises(ValueError):
        physics.lit_offset(b_over[:10, :10], maps, mask)


def test_noise_sigma_masks_mad_scaling_and_no_warnings() -> None:
    rng = np.random.default_rng(42)
    img = rng.normal(150.0, 6.0, (200, 200))
    bool_mask = np.zeros((200, 200), dtype=bool)
    bool_mask[10:-10, 10:-10] = True
    u8_mask = bool_mask.astype(np.uint8)

    sig_bool = physics.noise_sigma(img, bool_mask)
    sig_u8 = physics.noise_sigma(img, u8_mask)
    assert sig_bool == pytest.approx(6.0, rel=0.05)
    assert sig_u8 == sig_bool

    assert physics.noise_sigma(np.full((80, 80), 120, dtype=np.uint8), np.ones((80, 80), dtype=bool)) == 0.0

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        assert np.isnan(physics.noise_sigma(img, np.zeros((200, 200), dtype=bool)))
        assert np.isnan(physics.noise_sigma(img, np.zeros((200, 200), dtype=np.uint8)))
        tiny = np.zeros((200, 200), dtype=bool)
        tiny[0, 0] = True
        assert np.isnan(physics.noise_sigma(img, tiny))
        tiny[0, :50] = True
        assert np.isnan(physics.noise_sigma(img, tiny))
        assert np.isnan(physics.noise_sigma(np.zeros((0, 0), dtype=np.uint8), np.zeros((0, 0), dtype=bool)))
    assert ws == []

    with pytest.raises(ValueError):
        physics.noise_sigma(img, bool_mask[:100, :100])
    with pytest.raises(ValueError):
        physics.noise_sigma(np.zeros((10, 10, 3)), np.ones((10, 10, 3), dtype=bool))


def test_levenshtein_axioms_long_strings_and_vietnamese_unicode() -> None:
    assert metrics.levenshtein("", "") == 0
    assert metrics.levenshtein("abc", "") == 3
    assert metrics.levenshtein("", "abc") == 3
    assert metrics.levenshtein("same", "same") == 0

    samples = ["", "a", "tiếng Việt", "tiềng Viêt", "Shadow OCR 2026!", "Shadow  OCR 2025"]
    for a in samples:
        assert metrics.levenshtein(a, a) == 0
        for b in samples:
            dab = metrics.levenshtein(a, b)
            assert dab == metrics.levenshtein(b, a)
            assert abs(len(a) - len(b)) <= dab <= max(len(a), len(b))
            for c in samples:
                assert dab <= metrics.levenshtein(a, c) + metrics.levenshtein(c, b)

    long_a = "abcdefghij" * 25
    long_b = long_a[:100] + "X" * 10 + long_a[110:]
    assert metrics.levenshtein(long_a, long_b) == 10

    nfc = unicodedata.normalize("NFC", "tiếng")
    nfd = unicodedata.normalize("NFD", "tiếng")
    assert len(nfc) == 5 and len(nfd) == 7
    assert metrics.levenshtein(nfc, nfc) == 0
    assert metrics.levenshtein(nfc, unicodedata.normalize("NFC", "tiềng")) == 1
    assert metrics.levenshtein(nfc, nfd) == 3


def test_cer_counts_and_corpus_cer_edges() -> None:
    dists, total = metrics.cer_counts(["abc", "xy"], ["abc", "xyz"])
    assert dists == [0, 1] and total == 6
    assert metrics.corpus_cer(["abc", "xy"], ["abc", "xyz"]) == pytest.approx(1 / 6)

    dists_mixed, total_mixed = metrics.cer_counts(["xy", "abce"], ["", "abcd"])
    assert dists_mixed == [2, 1] and total_mixed == 4
    assert metrics.corpus_cer(["xy", "abce"], ["", "abcd"]) == pytest.approx(3 / 4)

    gen_preds: Any = (s for s in ("abc", "xy"))
    gen_refs: Any = (s for s in ("abc", "xyz"))
    assert metrics.cer_counts(gen_preds, gen_refs) == ([0, 1], 6)

    for bad_preds, bad_refs in (([], []), (["abc"], [""]), (["a", "b"], ["", ""]), (["a"], ["a", "b"])):
        with pytest.raises(ValueError):
            metrics.cer_counts(bad_preds, bad_refs)
        with pytest.raises(ValueError):
            metrics.corpus_cer(bad_preds, bad_refs)


def test_bootstrap_ci_by_group_single_group_determinism_and_validation() -> None:
    lo1, hi1 = metrics.bootstrap_ci_by_group(
        np.array([1.0, 3.0, 2.0]),
        np.array([10.0, 10.0, 20.0]),
        np.array(["doc01", "doc01", "doc01"]),
        n_boot=200,
        seed=7,
    )
    assert lo1 == pytest.approx(6.0 / 40.0) and hi1 == pytest.approx(6.0 / 40.0)

    vals = np.array([0.0, 10.0])
    wts = np.array([10.0, 10.0])
    grps = np.array(["g1", "g2"])
    lo_a, hi_a = metrics.bootstrap_ci_by_group(vals, wts, grps, n_boot=2000, seed=121036)
    lo_b, hi_b = metrics.bootstrap_ci_by_group(vals, wts, grps, n_boot=2000, seed=121036)
    assert (lo_a, hi_a) == (lo_b, hi_b)
    assert lo_a == pytest.approx(0.0) and hi_a == pytest.approx(1.0)

    neg_vals = np.array([-3.0, -5.0, -2.0, -4.0])
    neg_wts = np.array([10.0, 10.0, 10.0, 10.0])
    neg_grps = np.array(["a", "a", "b", "b"])
    nlo, nhi = metrics.bootstrap_ci_by_group(neg_vals, neg_wts, neg_grps, n_boot=500, seed=1)
    assert nlo <= -0.3 and nhi <= -0.3

    for v, w, g, nb in (
        (np.array([]), np.array([]), np.array([]), 10),
        (np.array([1.0]), np.array([0.0]), np.array(["a"]), 10),
        (np.array([1.0]), np.array([-1.0]), np.array(["a"]), 10),
        (np.array([np.inf]), np.array([1.0]), np.array(["a"]), 10),
        (np.array([1.0]), np.array([np.nan]), np.array(["a"]), 10),
        (np.array([1.0, 2.0]), np.array([1.0, 1.0]), np.array([1.0, np.nan]), 10),
        (np.array([1.0, 2.0]), np.array([1.0, 1.0]), np.array(["a", None], dtype=object), 10),
        (np.array([1.0, 2.0]), np.array([1.0, 1.0]), np.array(["a", "b"]), 0),
        (np.array([1.0, 2.0]), np.array([1.0, 1.0]), np.array(["a", "b"]), True),
    ):
        with pytest.raises(ValueError):
            metrics.bootstrap_ci_by_group(v, w, g, n_boot=nb)


def test_ocr_setup_normalize_prepare_and_read_edges(tmp_path, monkeypatch) -> None:
    assert len(ocr.tesseract_version()) > 0
    nfd_vi = unicodedata.normalize("NFD", "  ‘tiếng\u00a0Việt’ — ﬁle\tﬂow | ok \n ")
    assert ocr.normalize_text(nfd_vi) == unicodedata.normalize("NFC", "'tiếng Việt' - file flow I ok")
    assert ocr.normalize_text("   \t\n  ") == ""

    fake_bin_dir = tmp_path / "bin"
    fake_bin_dir.mkdir()
    fake_tess = fake_bin_dir / "tesseract"
    fake_tess.write_bytes(b"bin")
    fake_td = tmp_path / "share" / "tessdata"
    fake_td.mkdir(parents=True)
    (fake_td / "eng.traineddata").write_bytes(b"data")

    monkeypatch.setenv("TESSERACT_CMD", str(fake_tess))
    monkeypatch.delenv("TESSDATA_PREFIX", raising=False)
    monkeypatch.setattr(ocr.pytesseract.pytesseract, "tesseract_cmd", "old")
    ocr._setup_tesseract()
    assert ocr.pytesseract.pytesseract.tesseract_cmd == str(fake_tess)
    assert ocr.os.environ["TESSDATA_PREFIX"] == str(fake_td)

    monkeypatch.setenv("TESSERACT_CMD", str(fake_bin_dir))
    monkeypatch.setattr(ocr.shutil, "which", lambda _: None)
    monkeypatch.setattr(ocr.sys, "executable", str(tmp_path / "missing_py"))
    with pytest.raises(RuntimeError):
        ocr._setup_tesseract()


def test_ocr_prepare_line_bounds_thin_float_and_real_batch(monkeypatch) -> None:
    for bad in (np.zeros((0, 0), dtype=np.uint8), np.zeros((0, 20), dtype=np.uint8), np.zeros((20, 0), dtype=np.uint8), np.zeros((10, 20, 3), dtype=np.uint8)):
        with pytest.raises(ValueError):
            ocr.prepare_line(bad)

    thin = np.full((1, 40), 200, dtype=np.uint8)
    prep_thin = ocr.prepare_line(thin)
    assert prep_thin.shape == (39, 156) and prep_thin.dtype == np.uint8

    one = np.full((1, 1), 180, dtype=np.uint8)
    assert ocr.prepare_line(one).shape == (39, 39)

    txt = np.full((34, 150), 255, dtype=np.uint8)
    cv2.putText(txt, "HELLO", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,), 2)
    flt = txt.astype(np.float64)
    prep_flt = ocr.prepare_line(flt)
    assert prep_flt.dtype == np.uint8 and prep_flt.shape == ((34 + 12) * 3, (150 + 12) * 3)
    assert ocr.read_line(flt) == "HELLO"

    wide = np.full((2, 12000), 255, dtype=np.uint8)
    prep_wide = ocr.prepare_line(wide)
    assert prep_wide.shape[1] <= ocr.OCR_MAX_SIDE and prep_wide.dtype == np.uint8
    assert isinstance(ocr.read_line(wide), str)

    large = np.full((3000, 3000), 255, dtype=np.uint8)
    prep_large = ocr.prepare_line(large)
    assert prep_large.shape[0] * prep_large.shape[1] <= ocr.OCR_MAX_PIXELS and prep_large.dtype == np.uint8

    assert ocr.read_lines([]) == []
    assert ocr.read_lines([txt]) == ["HELLO"]

    img2 = np.full((34, 150), 255, dtype=np.uint8)
    cv2.putText(img2, "WORLD", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,), 2)
    assert ocr.read_lines([txt, img2]) == ["HELLO", "WORLD"]

    monkeypatch.setattr(ocr.cv2, "imwrite", lambda *a, **kw: False)
    with pytest.raises(OSError):
        ocr.read_lines([txt, img2])


def test_dataset_list_pairs_orientation_rotate_and_load_pair(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        dataset.list_pairs(tmp_path)

    orig_dir = tmp_path / "Control_Original01"
    gt_dir = tmp_path / "Control_GT01"
    mask_dir = tmp_path / "Control_Mask01"
    for d in (orig_dir, gt_dir, mask_dir):
        d.mkdir()

    s_img = np.full((12, 18), 100, dtype=np.uint8)
    g_img = np.full((12, 18), 220, dtype=np.uint8)
    m_img = np.zeros((12, 18), dtype=np.uint8)
    m_img[:, 9:] = 200
    m_img[:, 8] = 127
    cv2.imwrite(str(orig_dir / "007_002.jpg"), s_img)
    cv2.imwrite(str(gt_dir / "007_002.jpg"), g_img)
    cv2.imwrite(str(mask_dir / "007_002.png"), m_img)

    pairs = dataset.list_pairs(tmp_path)
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.image_id == "007_002" and pair.doc_id == "007"

    s, g, m = dataset.load_pair(pair, 90)
    assert s.shape == (18, 12) and g.shape == (18, 12) and m.shape == (18, 12)
    assert set(np.unique(m).tolist()).issubset({0, 1})
    assert int(m.sum()) == 12 * 9

    bad_gt = dataset.PairPaths("007_002", "007", pair.shadow, tmp_path / "missing_gt.jpg", pair.mask)
    with pytest.raises(FileNotFoundError, match="missing_gt.jpg"):
        dataset.load_pair(bad_gt, 0)

    bad_mask = dataset.PairPaths("007_002", "007", pair.shadow, pair.gt, tmp_path / "missing_mask.png")
    with pytest.raises(FileNotFoundError, match="missing_mask.png"):
        dataset.load_pair(bad_mask, 0)

    cv2.imwrite(str(mask_dir / "007_002.png"), np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        dataset.load_pair(pair, 0)

    orient = dataset.load_orientation()
    assert len(orient) > 0 and all(v % 90 == 0 for v in orient.values())

    rect = np.arange(6, dtype=np.uint8).reshape(2, 3)
    np.testing.assert_array_equal(dataset.rotate(rect, 0), rect)
    np.testing.assert_array_equal(dataset.rotate(rect, 90), np.rot90(rect, -1))
    np.testing.assert_array_equal(dataset.rotate(rect, 180), np.rot90(rect, 2))
    np.testing.assert_array_equal(dataset.rotate(rect, 270), np.rot90(rect, 1))
    np.testing.assert_array_equal(dataset.rotate(rect, -90), np.rot90(rect, 1))
    np.testing.assert_array_equal(dataset.rotate(rect, -180), np.rot90(rect, 2))
    np.testing.assert_array_equal(dataset.rotate(rect, -270), np.rot90(rect, -1))

    bad_degs: list[Any] = [45, -45, 1, 135, 90.5, 90.0, True, False]
    for bad_deg in bad_degs:
        with pytest.raises(ValueError):
            dataset.rotate(rect, bad_deg)
    with pytest.raises(ValueError):
        dataset.rotate(np.zeros((0, 0), dtype=np.uint8), 90)


def test_decode_image_bytes_all_modes_exif_and_corruption(monkeypatch) -> None:
    exif6 = Image.Exif()
    exif6[274] = 6

    png16 = _make_16bit_png(np.array([[0, 1000, 256 * 120, 65535]], dtype=np.uint16), color_type=0, trns=struct.pack(">H", 1000))
    dec16 = dataset.decode_image_bytes(png16)
    assert dec16 is not None and dec16.dtype == np.uint8 and dec16.flags.writeable
    np.testing.assert_array_equal(dec16, [[0, 255, 120, 255]])

    rgb16 = np.array([[[0, 0, 0], [32768, 32768, 32768], [65535, 65535, 65535]]], dtype=">u2")
    np.testing.assert_array_equal(dataset.decode_image_bytes(_make_16bit_png(rgb16, color_type=2)), [[0, 128, 255]])
    rgba16 = np.array([[[0, 0, 0, 0], [0, 0, 0, 65535], [32768, 32768, 32768, 65535]]], dtype=">u2")
    np.testing.assert_array_equal(dataset.decode_image_bytes(_make_16bit_png(rgba16, color_type=6)), [[255, 0, 128]])
    ga16 = np.array([[[0, 0], [0, 65535], [32768, 65535]]], dtype=">u2")
    np.testing.assert_array_equal(dataset.decode_image_bytes(_make_16bit_png(ga16, color_type=4)), [[255, 0, 128]])

    p_im = Image.new("P", (3, 1))
    p_im.putpalette([0, 0, 0, 100, 100, 100, 200, 200, 200] + [0] * 759)
    p_im.putdata([0, 1, 2])
    buf_p_int = BytesIO()
    p_im.save(buf_p_int, format="PNG", transparency=0)
    np.testing.assert_array_equal(dataset.decode_image_bytes(buf_p_int.getvalue()), [[255, 100, 200]])

    buf_p_bytes = BytesIO()
    p_im.save(buf_p_bytes, format="PNG", transparency=bytes([0, 128, 255]))
    dec_p_bytes = dataset.decode_image_bytes(buf_p_bytes.getvalue())
    assert dec_p_bytes is not None and dec_p_bytes[0, 0] == 255 and dec_p_bytes[0, 2] == 200 and 150 < dec_p_bytes[0, 1] < 200

    buf_la = BytesIO()
    Image.fromarray(np.array([[[0, 0], [0, 255]]], dtype=np.uint8), mode="LA").save(buf_la, format="PNG")
    np.testing.assert_array_equal(dataset.decode_image_bytes(buf_la.getvalue()), [[255, 0]])

    buf_cmyk = BytesIO()
    Image.new("CMYK", (4, 2), (0, 0, 0, 255)).save(buf_cmyk, format="JPEG")
    dec_cmyk = dataset.decode_image_bytes(buf_cmyk.getvalue())
    assert dec_cmyk is not None and dec_cmyk.shape == (2, 4) and int(dec_cmyk.max()) < 10

    buf_ycbcr = BytesIO()
    Image.new("YCbCr", (4, 2), (120, 128, 128)).save(buf_ycbcr, format="JPEG", quality=100)
    dec_ycbcr = dataset.decode_image_bytes(buf_ycbcr.getvalue())
    assert dec_ycbcr is not None and dec_ycbcr.shape == (2, 4) and abs(int(dec_ycbcr[0, 0]) - 120) <= 2

    buf_tiff = BytesIO()
    Image.fromarray(np.array([[0.0, 128.0]], dtype=np.float32), mode="F").save(buf_tiff, format="TIFF")
    assert dataset.decode_image_bytes(buf_tiff.getvalue()) is None

    bad_trns = _make_16bit_png(np.array([[0, 65535]], dtype=np.uint16), color_type=0, trns=b"\x00")
    assert dataset.decode_image_bytes(bad_trns) is None

    buf_jpg = BytesIO()
    Image.new("RGB", (10, 6), (130, 130, 130)).save(buf_jpg, format="JPEG", exif=exif6)
    jpg_bytes = buf_jpg.getvalue()
    assert dataset.decode_image_bytes(jpg_bytes[: len(jpg_bytes) // 2]) is None

    corrupt_exif = b"Exif\x00\x00II*\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\xff\xff\xff\xff\x06\x00\x00\x00"
    app1 = b"\xff\xe1" + struct.pack(">H", len(corrupt_exif) + 2) + corrupt_exif
    buf_clean = BytesIO()
    Image.new("RGB", (10, 6), (130, 130, 130)).save(buf_clean, format="JPEG")
    clean_jpg = buf_clean.getvalue()
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        dec_corrupt_exif = dataset.decode_image_bytes(clean_jpg[:2] + app1 + clean_jpg[2:])
    assert ws == [] and dec_corrupt_exif is not None and dec_corrupt_exif.shape == (6, 10)

    for mode, im, expected in (
        ("I;16B", Image.frombytes("I;16B", (3, 1), np.array([[0, 256 * 80, 65535]], dtype=">u2").tobytes()), [[0, 80, 255]]),
        ("I;16L", Image.frombytes("I;16L", (3, 1), np.array([[0, 256 * 80, 65535]], dtype="<u2").tobytes()), [[0, 80, 255]]),
        ("I", Image.fromarray(np.array([[0, 256 * 80, 65535]], dtype=np.int32), mode="I"), [[0, 80, 255]]),
        ("F", Image.fromarray(np.array([[0.0, 128.0, 255.0]], dtype=np.float32), mode="F"), [[0, 128, 255]]),
    ):
        if mode == "I;16B":
            im.info["transparency"] = struct.pack(">H", 0)
            expected = [[255, 80, 255]]
        monkeypatch.setattr(Image, "open", lambda *a, _im=im, **kw: _im)
        dec = dataset.decode_image_bytes(b"mock")
        assert dec is not None and dec.dtype == np.uint8 and dec.flags.writeable
        np.testing.assert_array_equal(dec, expected)

    pa_im = Image.new("PA", (2, 1))
    pa_im.putpalette([0, 0, 0, 100, 100, 100] + [0] * 762)
    pa_im.putdata([(0, 0), (1, 255)])
    monkeypatch.setattr(Image, "open", lambda *a, **kw: pa_im)
    np.testing.assert_array_equal(dataset.decode_image_bytes(b"mock"), [[255, 100]])

    plain_im = Image.new("L", (4, 3), 90)
    monkeypatch.setattr(Image, "open", lambda *a, **kw: plain_im)
    monkeypatch.setattr(ImageOps, "exif_transpose", lambda *a, **kw: (_ for _ in ()).throw(ValueError("broken exif")))
    dec_fb = dataset.decode_image_bytes(b"mock")
    assert dec_fb is not None and dec_fb.shape == (3, 4) and int(dec_fb[0, 0]) == 90


@pytest.mark.parametrize("width,height", [(8000, 8001), (8001, 8001), (10000, 10000), (20000, 20000)])
def test_decode_image_bytes_blocks_over_64mp_before_decompression(monkeypatch, width: int, height: int) -> None:
    called = False

    def fail_transpose(*_args: object, **_kwargs: object) -> None:
        nonlocal called
        called = True
        raise AssertionError("exif_transpose must not run on images exceeding MAX_IMAGE_PIXELS")

    monkeypatch.setattr(ImageOps, "exif_transpose", fail_transpose)
    raw = _make_png_header(width, height)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="64 megapixel"):
            dataset.decode_image_bytes(raw)
    assert ws == []
    assert not called
