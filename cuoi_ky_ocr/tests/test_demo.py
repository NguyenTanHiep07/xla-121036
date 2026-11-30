from io import BytesIO
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from shadow_ocr.dataset import decode_image_bytes


@pytest.mark.parametrize("format", ["PNG", "WEBP"])
def test_upload_preserves_white_paper_and_orientation(format):
    image = Image.new("RGBA", (18, 8), (0, 0, 0, 0))
    image.paste((0, 0, 0, 255), (0, 0, 9, 8))
    exif = Image.Exif()
    exif[274] = 6
    buf = BytesIO()
    image.save(buf, format=format, lossless=True, exif=exif)
    gray = decode_image_bytes(buf.getvalue())
    assert gray is not None and gray.shape == (18, 8)
    assert gray[2, 4] == 0 and gray[-3, 4] == 255


def test_16bit_png_preserves_clamped_gray_range_and_transparency():
    buf16 = BytesIO()
    Image.fromarray(np.array([[0, 32768, 65535]], dtype=np.uint16)).save(buf16, format="PNG", transparency=0)
    np.testing.assert_array_equal(decode_image_bytes(buf16.getvalue()), [[255, 128, 255]])


def test_offline_or_incomplete_model_never_used(tmp_path, monkeypatch):
    import hashlib

    pytest.importorskip("streamlit")
    from demo import app

    monkeypatch.setattr(app, "LOCAL_TESSDATA", tmp_path)
    monkeypatch.setattr(app, "_system_tessdata_dir", lambda: tmp_path)
    model = b"x" * 2_000_001
    monkeypatch.setattr(app, "VIE_SHA256", hashlib.sha256(model).hexdigest())
    cached = tmp_path / "vie.traineddata"
    monkeypatch.setattr(app.urllib.request, "urlopen", lambda *a, **kw: BytesIO(b"incomplete"))
    with pytest.raises(OSError, match="không đầy đủ"):
        app.vietnamese_config(set())
    assert not list(tmp_path.iterdir())
    assert app.vietnamese_config({"vie"}) == ""
    cached.write_bytes(b"damaged")
    monkeypatch.setattr(app.urllib.request, "urlopen", lambda *a, **kw: BytesIO(model))
    assert "--tessdata-dir" in app.vietnamese_config(set())
    assert cached.read_bytes() == model
    monkeypatch.setattr(app.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    assert app.vietnamese_config({"vie"}) == ""


def test_upload_retry_and_clear_do_not_show_previous_result(monkeypatch):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from demo import app
    from demo.auto_ocr import PageResult

    def render():
        from demo.app import main

        main()

    def offline(languages):
        raise OSError("offline")

    def missing_sample():
        raise FileNotFoundError

    monkeypatch.setattr(app, "read_sample", missing_sample)
    monkeypatch.setattr(app.pytesseract, "get_languages", lambda: {"eng"})
    monkeypatch.setattr(app, "vietnamese_config", lambda langs: pytest.fail("attempted download without an image"))
    current = AppTest.from_function(render).run()
    assert list(current.radio[0].options) == ["Ảnh mẫu", "Tải ảnh lên"]
    current.radio[0].set_value("Tải ảnh lên").run()
    assert not current.exception and not current.expander and not current.code
    png = BytesIO()
    Image.new("L", (40, 30), 255).save(png, format="PNG")
    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: SimpleNamespace(getvalue=png.getvalue))
    monkeypatch.setattr(app, "vietnamese_config", offline)
    current.run()
    assert "tiếng Việt" in current.warning[0].value and current.button[0].label == "Thử lại"
    assert not current.code and not current.expander and len(current.radio) == 1

    response = "A Range of Different Whites\n\nMuôn sắc thái của màu trắng"
    modes = []

    def read_page(image, config, *, english_only):
        modes.append(english_only)
        return PageResult(response, not english_only)

    monkeypatch.setattr(app, "read_upload_page", read_page)
    current.button[1].click().run()
    assert modes == [True] and current.code[0].value == response
    monkeypatch.setattr(app, "vietnamese_config", lambda langs: "")
    current.button[0].click().run()
    assert not current.error and not current.exception and current.code[0].value == response
    assert "chưa chắc chắn" in current.warning[0].value and modes == [True, False]
    assert len(current.dataframe) == 0
    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: None)
    current.run()
    assert not current.code and not current.expander and not current.error


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Đường phố vừa tạnh mưa.\nChữ Quốc ngữ có đầy đủ dấu thanh.", False),
        ("A Range of Different Whites\nMuôn sắc thái của màu trắng.", False),
        ("Please bring the original document tomorrow.\nThank you for your attention.", True),
        ("0123\n45.67", False),
    ],
)
def test_pure_english_detection_keeps_mixed_vietnamese_in_vie(text, expected):
    pytest.importorskip("langid")
    from demo.auto_ocr import _is_pure_english

    assert _is_pure_english(text) is expected


def test_clean_line_words_keeps_valid_single_words_and_prices_while_stripping_noise():
    pytest.importorskip("langid")
    from demo.auto_ocr import _clean_line_words

    line, confs = _clean_line_words([(12.0, ">"), (35.0, "A"), (93.0, "Range"), (95.0, "of"), (32.0, "ở"), (15.0, "|")])
    assert line == "A Range of ở"
    assert len(confs) == 4
    price, _ = _clean_line_words([(68.0, "50.000₫")])
    assert price == "50.000₫"
    noise, _ = _clean_line_words([(10.0, "nN"), (8.0, "⁄"), (14.0, "?"), (18.0, "é")])
    assert noise == ""
    slash, _ = _clean_line_words([(92.0, "/")])
    assert slash == ""


def test_deskew_estimates_tilted_text_lines():
    pytest.importorskip("streamlit")
    from demo.app import estimate_skew_deg

    canvas = Image.new("L", (600, 700), 235)
    draw = ImageDraw.Draw(canvas)
    for r in range(10):
        y = 140 + r * 36
        for c in range(28):
            x = 90 + c * 14
            draw.rectangle((x, y, x + 8, y + 14), fill=25)
    arr = np.asarray(canvas)
    mat = cv2.getRotationMatrix2D((300.0, 350.0), -9.0, 1.0)
    tilted = cv2.warpAffine(arr, mat, (600, 700), borderValue=235)
    est = estimate_skew_deg(tilted)
    assert est == pytest.approx(9.0, abs=1.0)


def test_adaptive_psm_switches_to_psm6_on_fragmented_columns_and_falls_back_to_11(monkeypatch):
    pytest.importorskip("langid")
    from demo import auto_ocr

    calls = []

    def recognize_empty_then_sparse(path, lang, config, psm=3):
        calls.append((lang, psm))
        return auto_ocr.PageResult("Nhãn ngắn" if psm == 11 else "", False, 85.0, 0)

    monkeypatch.setattr(auto_ocr, "_recognize", recognize_empty_then_sparse)
    image = np.array([[0, 255]], dtype=np.uint8)
    assert auto_ocr.read_upload_page(image, "").text == "Nhãn ngắn"
    assert calls == [("vie", 3), ("vie", 6), ("vie", 11)]

    calls2 = []

    def recognize_fragmented(path, lang, config, psm=3):
        calls2.append((lang, psm))
        if psm == 3:
            return auto_ocr.PageResult("Nhiều nặ\n\nm qua,\n\ng thời", False, 80.0, 2)
        return auto_ocr.PageResult("Nhiều năm qua, đồng thời", False, 84.0, 0)

    monkeypatch.setattr(auto_ocr, "_recognize", recognize_fragmented)
    assert auto_ocr.read_upload_page(image, "").text == "Nhiều năm qua, đồng thời"
    assert calls2 == [("vie", 3), ("vie", 6)]


def test_clean_line_words_preserves_symbols_and_rejects_bar_as_letter():
    pytest.importorskip("langid")
    from demo.auto_ocr import _clean_line_words

    bar_only, _ = _clean_line_words([(50.0, "|")])
    assert bar_only == ""
    trimmed, _ = _clean_line_words([(50.0, "|"), (94.0, "Chữ"), (95.0, "Việt"), (50.0, "|")])
    assert trimmed == "Chữ Việt"
    email, _ = _clean_line_words([(68.0, "a@b.vn")])
    assert email == "a@b.vn"
    humidity, _ = _clean_line_words([(68.0, "độ"), (68.0, "ẩm"), (80.0, "≤"), (68.0, "60%")])
    assert humidity == "độ ẩm ≤ 60%"
    noise, _ = _clean_line_words([(60.0, "«#"), (61.0, "~")])
    assert noise == ""


def test_tsv_layout_distinguishes_two_columns_from_fragmented_single_column(tmp_path, monkeypatch):
    pytest.importorskip("langid")
    from demo import auto_ocr

    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    two_col_rows = (
        "5\t1\t1\t1\t1\t1\t50\t40\t120\t30\t95\tCột\n"
        "5\t1\t1\t1\t1\t2\t180\t40\t120\t30\t95\ttrái\n"
        "5\t1\t2\t1\t1\t1\t650\t42\t120\t30\t95\tCột\n"
        "5\t1\t2\t1\t1\t2\t780\t42\t120\t30\t95\tphải\n"
    )
    two_col_tsv = tmp_path / "two_col.tsv"
    two_col_tsv.write_text(header + two_col_rows, encoding="utf-8")
    txt, _, short_paras, multi_col, frag = auto_ocr._parse_tsv_details(two_col_tsv)
    assert txt == "Cột trái\n\nCột phải"
    assert short_paras == 2 and multi_col is True and frag is False

    frag_rows = (
        "5\t1\t1\t1\t1\t1\t50\t40\t300\t30\t95\tNhiều\n"
        "5\t1\t1\t1\t1\t2\t360\t40\t150\t30\t90\tnặ\n"
        "5\t1\t2\t1\t1\t1\t120\t50\t280\t30\t92\tm\n"
        "5\t1\t2\t1\t1\t2\t410\t50\t140\t30\t94\tqua,\n"
    )
    frag_tsv = tmp_path / "frag.tsv"
    frag_tsv.write_text(header + frag_rows, encoding="utf-8")
    _, _, _, multi_col2, frag2 = auto_ocr._parse_tsv_details(frag_tsv)
    assert multi_col2 is False and frag2 is True

    calls = []

    def fake_rec_two_col(path, lang, config, psm=3):
        calls.append(psm)
        return auto_ocr.PageResult("Cột trái\n\nCột phải", False, 95.0, 2, True, False)

    monkeypatch.setattr(auto_ocr, "_recognize", fake_rec_two_col)
    res_two_col, chosen = auto_ocr._recognize_adaptive_psm(tmp_path / "p.png", "vie", [], True)
    assert chosen == 3 and calls == [3] and res_two_col.multi_column is True

    calls_frag = []

    def fake_rec_frag(path, lang, config, psm=3):
        calls_frag.append(psm)
        if psm == 3:
            return auto_ocr.PageResult("Nhiều nặ\n\nm qua,", False, 92.0, 0, False, True)
        return auto_ocr.PageResult("Nhiều năm qua,", False, 94.0, 0, False, False)

    monkeypatch.setattr(auto_ocr, "_recognize", fake_rec_frag)
    res_frag, chosen_frag = auto_ocr._recognize_adaptive_psm(tmp_path / "p.png", "vie", [], True)
    assert chosen_frag == 6 and calls_frag == [3, 6] and res_frag.text == "Nhiều năm qua,"


def test_upload_edge_images_and_jpeg_corrupt_handling():
    pytest.importorskip("streamlit")
    from demo import app, auto_ocr

    buf = BytesIO()
    Image.new("RGB", (60, 40), (240, 240, 240)).save(buf, format="JPEG")
    jpg = decode_image_bytes(buf.getvalue())
    assert jpg is not None and jpg.shape == (40, 60)
    assert decode_image_bytes(b"not-an-image") is None

    params = {"w_large": 39, "w_small": 25, "q": 90.0, "q_probe": 72.0, "probe_window": 21, "probe_sigma": 2.5, "tau_low": 0.9, "tau_high": 4.8, "peak_guard": 0.75, "l_ref": 235.0}
    for arr in (
        np.full((10, 10), 255, dtype=np.uint8),
        np.zeros((10, 10), dtype=np.uint8),
        np.full((140, 140), 255, dtype=np.uint8),
    ):
        restored = app.restore_upload(arr, params)
        gray, restored = app.auto_upright(arr, restored, set())
        skew = app.estimate_skew_deg(restored)
        assert skew == 0.0
        straight = app.apply_deskew(restored, skew)
        ocr_img = app.prepare_upload_ocr(straight)
        assert ocr_img.ndim == 2 and ocr_img.dtype == np.uint8 and ocr_img.size > 0
        res = auto_ocr.read_upload_page(ocr_img, "")
        assert res.text == "" and res.uncertain is False


def test_sample_mode_renders_cer_katex_and_table(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    import pandas as pd
    from streamlit.testing.v1 import AppTest
    from demo import app
    from shadow_ocr import ocr

    shadow_path = tmp_path / "011_011.jpg"
    Image.new("L", (120, 80), 235).save(shadow_path, format="JPEG")
    pair = SimpleNamespace(image_id="011_011", doc_id="011", shadow=shadow_path)
    lines_df = pd.DataFrame(
        {
            "image_id": ["011_011", "011_011"],
            "category": ["boundary", "boundary"],
            "rotation": [0, 0],
            "line_id": ["011_011_L00", "011_011_L01"],
            "x": [10, 10],
            "y": [10, 40],
            "w": [100, 100],
            "h": [20, 20],
            "ref_text": ["hello", "world"],
        }
    )
    monkeypatch.setattr(app, "sample_lines", lambda: lines_df)
    monkeypatch.setattr(app, "list_pairs", lambda: [pair])
    monkeypatch.setattr(ocr, "read_lines", lambda crops: ["hello", "worId"])

    def render():
        from demo.app import main

        main()

    at = AppTest.from_function(render).run()
    assert not at.exception and not at.error
    assert list(at.radio[0].options) == ["Ảnh mẫu", "Tải ảnh lên"]
    assert at.selectbox[0].value == "011_011"
    assert any("10,00%" in c.value for c in at.caption)
    assert at.code[0].value == "hello\nworId"
    assert len(at.latex) == 3
    assert "CER" in at.latex[2].value
    assert list(at.dataframe[0].value["Số lỗi"]) == [0, 1]
