"""Photo to quads: find Data Matrix codes and give their four corners.

    import cv2, dmquad
    locate = dmquad.Locator()                      # load once
    photo = cv2.imread("photo.jpg")
    for code in locate(photo):
        crop, H = dmquad.rectify(photo, code.corners)

Needs numpy and OpenCV.  onnxruntime, if installed, runs the nets 1.5-3x faster.
"""
from .locator import Code, Locator, rectify

__all__ = ["Code", "Locator", "rectify"]
__version__ = "0.1.0"
