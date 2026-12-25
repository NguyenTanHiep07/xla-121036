import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from danh_gia import ghep, iou


def test_iou():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert np.allclose(iou(a, b), [[1, 50 / 150, 0]])


def test_moi_du_doan_khop_mot_bien():
    that = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])
    du_doan = np.array([[0, 0, 10, 9], [0, 0, 10, 10], [50, 50, 60, 60]])
    assert ghep(du_doan, that).tolist() == [0, -1]


def test_khong_co_du_doan_hoac_khong_co_bien():
    assert ghep(np.zeros((0, 4)), np.array([[0, 0, 1, 1]])).tolist() == [-1]
    assert ghep(np.array([[0, 0, 1, 1]]), np.zeros((0, 4))).tolist() == []
