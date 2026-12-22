"""Test hợp đồng T02 – mục 8 "Tiêu chí hoàn thành" (bản 1 SV: 2 seed).

(1) Chỉ tham số cổng thay đổi sau bước tối ưu giai đoạn hai.
(2) Cổng hằng số tái hiện bộ trộn tương ứng.
(3) Có bảng kết quả và phân bố cổng trên cả 2 seed.
"""

import math

import numpy as np
import torch

from models import T02_gate as T
from tests.contract_helpers import call_or_pending, require_csv


class ToyData:
    num_users, num_items = 2, 3

    @staticmethod
    def sample_data_to_train_all():
        return np.array([[0, 0, 2], [1, 1, 2], [0, 1, 0]])


def test_tc1_only_gate_parameters_change():
    """TC1: cổng có đúng 3 tham số; sau khi học, vector user/phim/prototype không đổi"""
    gate = call_or_pending(T.SigmoidGate, 0.5)
    assert sum(p.numel() for p in gate.parameters() if p.requires_grad) == 3
    users, items = torch.randn(2, 4), torch.randn(3, 4)
    taxonomy = torch.randn(3, 4)
    snapshot = [users.clone(), items.clone(), taxonomy.clone()]
    before = [p.detach().clone() for p in gate.parameters()]
    z = torch.tensor([[1.0, -1.0], [0.0, 0.5], [-1.0, 1.0]])
    call_or_pending(T.train_gate, gate, users, items, taxonomy, torch.tensor([True, True, True]), z, ToyData(),
                    epochs=3, lr=0.1)
    assert all(torch.equal(a, b) for a, b in zip(snapshot, [users, items, taxonomy]))
    assert any(not torch.equal(a, p.detach()) for a, p in zip(before, gate.parameters()))


def test_tc2_constant_gate_reproduces_fixed_mix():
    """TC2: cổng khởi tạo a = b = 0, c = logit(0,3) cho g = 0,3 với mọi phim"""
    gate = call_or_pending(T.SigmoidGate, 0.3)
    g = gate(torch.randn(5, 2)).detach().numpy()
    assert np.allclose(g, 0.3, atol=1e-6)


def test_tc2b_features_and_count_rule():
    """TC2b: đặc trưng log(1 + n), log(1 + hỗ trợ trung bình); chuẩn hóa theo phim train; quy tắc n/(n+τ)"""
    x = call_or_pending(T.gate_features, np.array([0, 3, 7]), np.array([[1, 0], [1, 1], [0, 0]], dtype=bool),
                        np.array([4, 2]))
    assert np.allclose(x[1], [math.log(4), math.log(1 + 3)]) and x[2, 1] == 0
    z, mean, std = call_or_pending(T.standardize, np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]]), np.array([1, 1, 0]))
    assert np.allclose(mean, [2.0, 2.0]) and np.allclose(z[:2, 0], [-1.0, 1.0]) and np.all(np.isfinite(z))
    assert np.allclose(call_or_pending(T.count_rule, np.array([5]), 5), [0.5])


def test_tc3_results_and_gate_distribution_two_seeds():
    """TC3: bảng test và phân bố cổng theo nhóm có đủ 2 seed"""
    rows = require_csv("results/T02_gate_distribution.csv", ["seed", "group", "g_mean", "g_p50"])
    assert len({r["seed"] for r in rows}) >= 2
    tests = require_csv("results/T02_test.csv", ["seed", "family", "group", "ndcg@10"])
    assert {"gate", "fixed", "count_rule", "CF"} <= {r["family"] for r in tests}
