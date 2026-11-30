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


def test_16bit_png_preserves_gray_range():
    buf = BytesIO()
    Image.fromarray(np.array([[0, 32768, 65535]], dtype=np.uint16)).save(buf, format="PNG")
    gray = decode_image_bytes(buf.getvalue())
    np.testing.assert_array_equal(gray, [[0, 128, 255]])


def test_offline_or_incomplete_model_never_used(tmp_path, monkeypatch):
    import hashlib

    pytest.importorskip("streamlit")
    from demo import app

    monkeypatch.setattr(app, "LOCAL_TESSDATA", tmp_path)
    monkeypatch.setenv("TESSDATA_PREFIX", str(tmp_path))
    model = b"x" * 2_000_001
    monkeypatch.setattr(app, "VIE_SHA256", hashlib.sha256(model).hexdigest())
    cached = tmp_path / "vie.traineddata"
    monkeypatch.setattr(app.urllib.request, "urlopen", lambda *a, **kw: BytesIO(b"incomplete"))
    with pytest.raises(OSError, match="không đầy đủ"):
        app.vietnamese_config(set())
    assert not list(tmp_path.iterdir())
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


def test_clean_line_words_strips_margin_garbage():
    pytest.importorskip("langid")
    from demo.auto_ocr import _clean_line_words

    line, confs = _clean_line_words([(12.0, ">"), (93.0, "Từ"), (95.0, "trắng"), (94.0, "sáng"), (15.0, "|")])
    assert line == "Từ trắng sáng"
    assert len(confs) == 3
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


def test_empty_page_retries_sparse_text_and_keeps_vietnamese(monkeypatch):
    pytest.importorskip("langid")
    from demo import auto_ocr

    combined = "A Range of Different Whites\nMuôn sắc thái của màu trắng"
    calls = []

    def recognize(path, lang, config, psm=6):
        calls.append((lang, psm))
        return auto_ocr.PageResult(combined if psm == 11 else "", False)

    monkeypatch.setattr(auto_ocr, "_recognize", recognize)
    image = np.array([[0, 255]], dtype=np.uint8)
    assert auto_ocr.read_upload_page(image, "").text == combined
    assert calls == [("vie", 6), ("vie", 11)]
