"""T02 bổ sung: học cổng trên một nửa validation, bỏ từng đặc trưng, so với CF và quy tắc số đếm.
Chạy: python -m tools.experiments.extra_T02 --split validation
Lưu ý: số trên validation của cổng sẽ lạc quan vì cổng đã học trên một nửa validation. Dùng để kiểm tra mã chạy đúng; kết luận dựa trên test.
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.experiments import common  # noqa: E402
from tools.experiments.extra_common import SEEDS, Paired, get_split, load_frozen, measure, summarize  # noqa: E402
from utility.utility_function import prototype as P  # noqa: E402

MODEL = "BPRMF"


def gate_features(counts, labels, support):
    """Hai đặc trưng của cổng, đã chuẩn hóa: log số tương tác, log số phim hỗ trợ trung bình của các nhãn."""
    valid = np.asarray(labels, dtype=bool) & (support > 0)[None, :]
    number = valid.sum(axis=1)
    mean_support = np.divide(valid @ support.astype(np.float64), number, out=np.zeros(valid.shape[0]), where=number > 0)
    z = np.column_stack([np.log1p(counts.astype(np.float64)), np.log1p(mean_support)])
    rows = z[counts > 0]
    return (z - rows.mean(axis=0)) / np.where(rows.std(axis=0) > 0, rows.std(axis=0), 1.0)


def validation_half(dataset, seed):
    """Một nửa cặp (người dùng, phim) của validation, và ma trận các cặp đã biết để tránh chọn nhầm làm mẫu âm."""
    pairs = np.array([(u, i) for u, its in dataset.validation_dict.items() for i in its], dtype=np.int64)
    known = (dataset.user_item_net.tocsr() != 0).astype(np.int8).tolil()
    for user, item in pairs:
        known[user, item] = 1
    return pairs[np.random.default_rng(seed).random(pairs.shape[0]) < 0.5], known.tocsr()


def fit_gate(pairs, known, users, items, taxonomy, valid, z, use, seed, steps=400, lr=0.05):
    """Học θ = (a, b, c) bằng BPR trên cặp chưa dùng huấn luyện vector. use = (1, 1) dùng đủ, (0, 0) chỉ hệ số chệch c."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    u, e, t = (torch.as_tensor(x, dtype=torch.float32) for x in (users, items, taxonomy))
    features = torch.as_tensor(z, dtype=torch.float32) * torch.tensor(use, dtype=torch.float32)[None, :]
    has_label = torch.as_tensor(valid)
    theta = torch.zeros(3, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr=lr, weight_decay=1e-4)
    who, positive = pairs[:, 0], pairs[:, 1]
    for _ in range(steps):
        negative = rng.integers(0, items.shape[0], size=who.size)
        clash = np.asarray(known[who, negative]).ravel() > 0
        negative[clash] = rng.integers(0, items.shape[0], size=int(clash.sum()))
        g = torch.where(has_label, torch.sigmoid(features @ theta[:2] + theta[2]), torch.ones(z.shape[0]))
        final = g[:, None] * e + (1 - g[:, None]) * t
        loss = -torch.log(torch.sigmoid((u[who] * final[positive]).sum(1) - (u[who] * final[negative]).sum(1)) + 1e-8).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    a, b, c = theta.detach().numpy().astype(np.float64)
    return 1.0 / (1.0 + np.exp(-(a * use[0] * z[:, 0] + b * use[1] * z[:, 1] + c)))


def main():
    split = get_split()
    rows, paired = [], Paired()
    for seed in SEEDS:
        dataset, users, items, labels, counts = load_frozen(MODEL, seed)
        taxonomy, valid, support = P.taxonomy_vectors(items, labels, counts)
        z = gate_features(counts, labels, support)
        half, known = validation_half(dataset, seed)
        methods = {"CF gốc": items}
        for name, use in (("Cổng: chỉ hệ số chệch", (0.0, 0.0)), ("Cổng: thêm số tương tác", (1.0, 0.0)), ("Cổng: đủ 3 tham số", (1.0, 1.0))):
            g = fit_gate(half, known, users, items, taxonomy, valid, z, use, seed)
            print("Seed {}, {}: g trung bình phim 1–5 = {:.3f}, phim > 10 = {:.3f}".format(seed, name, g[(counts >= 1) & (counts <= 5)].mean(), g[counts > 10].mean()))
            methods[name] = P.mix(items, taxonomy, g, valid)
        for name, vectors in methods.items():
            metrics, result = measure(dataset, common.dot_scores(users, vectors), split)
            rows.append({"method": name, **metrics})
            paired.add(name, result)
    tests = [paired.test("Cổng: đủ 3 tham số", "CF gốc"), paired.test("Cổng: thêm số tương tác", "Cổng: chỉ hệ số chệch"), paired.test("Cổng: đủ 3 tham số", "Cổng: thêm số tương tác")]
    summarize("T02", split, rows, tests=tests)


if __name__ == "__main__":
    main()
