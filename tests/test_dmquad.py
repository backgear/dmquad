"""dmquad on a code drawn here: no torch, no dataset.  pytest tests/test_dmquad.py"""
import cv2
import numpy as np
import pytest
import zxingcpp

import dmquad

TEXT = "9012"


def scene(px=8, size=(480, 640), turn=(0, 0)):
    """A label with one 10x10-class Data Matrix, seen in mild perspective.  -> (BGR image, true corners)."""
    code = np.array(zxingcpp.create_barcode(TEXT, zxingcpp.BarcodeFormat.DataMatrix).to_image(scale=1, add_quiet_zones=False))
    n = code.shape[0]
    label = cv2.copyMakeBorder(cv2.resize(code, None, fx=px, fy=px, interpolation=cv2.INTER_NEAREST), *[3 * px] * 4, cv2.BORDER_CONSTANT, value=255)
    w = label.shape[0]
    x, y = size[1] * 0.3 + turn[0], size[0] * 0.25 + turn[1]
    dst = np.float32([[x, y], [x + w, y + 0.08 * w], [x + 0.95 * w, y + 1.02 * w], [x - 0.06 * w, y + 0.93 * w]])
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, w], [0, w]]), dst)
    bg = np.full(size, 120, np.uint8)
    img = cv2.warpPerspective(label, H, (size[1], size[0]), dst=bg, borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_LINEAR)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    inner = np.float32([[3 * px, 3 * px], [(3 + n) * px, 3 * px], [(3 + n) * px, (3 + n) * px], [3 * px, (3 + n) * px]])
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), cv2.perspectiveTransform(inner[None], H)[0], n


def error_modules(code, truth, n):
    side = np.linalg.norm(np.roll(truth, -1, 0) - truth, axis=1).mean()
    return min(np.linalg.norm(np.roll(code.corners, k, 0) - truth, axis=1).mean() for k in range(4)) / side * n


BACKENDS = ["opencv"]
try:
    import onnxruntime  # noqa: F401
    BACKENDS.append("onnxruntime")
except ImportError:
    pass


@pytest.fixture(scope="module", params=BACKENDS)
def locate(request):
    return dmquad.Locator(backend=request.param)


def test_finds_the_code_to_within_half_a_module(locate):
    img, truth, n = scene()
    codes = locate(img)
    assert len(codes) == 1
    assert error_modules(codes[0], truth, n) < 0.5


def test_gray_and_bgr_agree(locate):
    img, _, _ = scene()
    a, b = locate(img), locate(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert np.allclose(a[0].corners, b[0].corners, atol=0.5)


def test_a_large_photo_is_tiled_and_coordinates_come_back(locate):
    img, truth, n = scene(size=(1500, 2000), turn=(700, 500))        # well away from the first tile
    codes = locate(img)
    assert any(error_modules(c, truth, n) < 0.5 for c in codes)


def test_a_close_up_is_found_at_a_coarse_scale(locate):
    img, truth, n = scene(px=80, size=(2000, 2400))                  # an 800 px code
    codes = locate(img)
    assert any(error_modules(c, truth, n) < 1.0 for c in codes)


def test_blank_image_has_no_codes(locate):
    assert locate(np.full((320, 320), 128, np.uint8)) == []


def test_rectified_crop_decodes(locate):
    img, _, _ = scene()
    crop, H = dmquad.rectify(img, locate(img)[0].corners, size=100)
    assert crop.shape[:2] == (160, 160) and H.shape == (3, 3)
    assert [r.text for r in zxingcpp.read_barcodes(crop)] == [TEXT]


def test_rejects_what_is_not_an_image(locate):
    with pytest.raises(ValueError):
        locate(np.zeros((10, 10), np.float32))


def test_a_local_folder_does_not_shadow_a_bundled_set(tmp_path, monkeypatch):
    (tmp_path / "dm").mkdir()
    (tmp_path / "dm" / "model.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    assert dmquad.Locator("dm").meta["patch"]["size"] == 128


@pytest.mark.parametrize("model", ["dm", "all"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_each_bundled_set_runs_on_each_backend(model, backend):
    img, truth, n = scene()
    assert any(error_modules(c, truth, n) < 0.5 for c in dmquad.Locator(model, backend=backend)(img))
