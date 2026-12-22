"""Hàm dùng chung cho phần bổ sung. Đặt tệp này tại tools/experiments/extra_common.py (không sửa tệp lõi).

Dùng trong các script extra_<MÃ>.py:
    measure(...)    chấm một phương pháp, trả về các số đo
    Paired          kiểm định trên từng người dùng
    summarize(...)  lấy trung bình qua seed, in bảng và ghi results/extra_<MÃ>_<split>.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.experiments import common  # noqa: E402
from utility.utility_train import batch_test, posthoc  # noqa: E402
from utility.utility_train.group_evaluator import evaluate_rankings, load_protocol  # noqa: E402

SEEDS = [42, 0, 1]
KS = (10, 50, 100)
GROUPS = {"overall": "overall", "few": "very_few_1_5", "tail": "long_tail_1_10", "warm": "warm_gt10"}


def get_split():
    """Đọc tham số --split. Mặc định là validation; test chỉ chạy một lần ở tuần 8."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    split = parser.parse_args().split
    if split == "test":
        print("ĐANG MỞ TEST. Chỉ chạy lệnh này một lần, sau khi đã khóa cấu hình trong nhật ký.")
    return split


def load_frozen(model, seed, tag="base", dataset_name=common.DATASET_NAME, num_worker=None):
    """Nạp checkpoint đã huấn luyện. Trả về dataset, vector người dùng, vector phim, nhãn thể loại, số tương tác train."""
    bundle = common.load_base(model, seed, tag=tag, dataset_name=dataset_name, num_worker=num_worker)
    dataset = bundle.dataset
    users, items = posthoc.frozen_embeddings(bundle)
    labels, _ = common.item_labels(dataset, dataset_name)
    return dataset, users, items, labels, dataset.item_train_counts()


def measure(dataset, score_fn, split, dataset_name=common.DATASET_NAME, groups=GROUPS, extra=None, flag=None):
    """Chấm score_fn trên split. Trả về (số đo dạng dict, kết quả từng người dùng).

    extra: {tên: (tên nhóm gốc, mảng True/False theo phim)} để cắt thêm một nhóm đích, ví dụ phim đa nhãn.
    flag: mảng True/False theo phim; nếu có, đo tỉ lệ vị trí top-10 thuộc tập phim đó (khóa flag_share10).
    """
    config = {"dataset": dataset_name, "tiebreak_seed": "12345", "test_batch_size": "1024", "top_K": "[10, 20]"}
    rankings = batch_test.compute_rankings(dataset, score_fn, split, max(KS), 1024, 12345, "all")
    all_targets = load_protocol(batch_test.protocol_directory(config), split)[1]
    targets = {short: all_targets[full] for short, full in groups.items()}
    for name, (base, flg) in (extra or {}).items():
        targets[name] = {user: [item for item in items if flg[item]] for user, items in all_targets[base].items()}
    result = evaluate_rankings(rankings, targets, KS, keep_per_user=True)
    metrics = {}
    for name in targets:
        metrics[name + "_ndcg10"] = result[name]["ndcg"]["10"]
        metrics[name + "_recall10"] = result[name]["recall"]["10"]
        metrics[name + "_recall50"] = result[name]["recall"]["50"]
        metrics[name + "_recall100"] = result[name]["recall"]["100"]
    top10 = np.array([ranked[:10] for ranked in rankings.values()])
    counts = dataset.item_train_counts()
    metrics["coverage10"] = float(np.unique(top10).size) / dataset.num_items
    metrics["tail_share10"] = float(((counts[top10] >= 1) & (counts[top10] <= 10)).mean())
    metrics["mean_count10"] = float(counts[top10].mean())
    if flag is not None:
        metrics["flag_share10"] = float(np.asarray(flag)[top10].mean())
    return metrics, result


def best_on_validation(dataset, candidates, dataset_name=common.DATASET_NAME, groups=GROUPS):
    """candidates: {tên: score_fn}. Trả về (tên tốt nhất theo NDCG@10 toàn bộ, bảng NDCG@10 validation)."""
    scores = {name: measure(dataset, fn, "validation", dataset_name, groups)[0]["overall_ndcg10"] for name, fn in candidates.items()}
    return max(scores, key=scores.get), scores


class Paired:
    """Kiểm định trên từng người dùng. Gọi add() cho mỗi phương pháp và mỗi seed, rồi gọi test()."""

    def __init__(self):
        self.table = {}

    def add(self, method, result, groups=("overall", "tail"), metrics=("ndcg@10", "recall@100")):
        for group in groups:
            for user, values in result[group]["per_user"].items():
                entry = self.table.setdefault((method, group), {}).setdefault(user, {m: [] for m in metrics})
                for metric in metrics:
                    entry[metric].append(values[metric])

    def test(self, a, b, group="overall", metric="ndcg@10", resamples=10000):
        """So a với b. Chênh lệch của từng người dùng = trung bình qua seed của a trừ của b."""
        table_a, table_b = self.table[(a, group)], self.table[(b, group)]
        users = sorted(set(table_a) & set(table_b))
        diff = np.array([np.mean(table_a[u][metric]) - np.mean(table_b[u][metric]) for u in users])
        rng = np.random.default_rng(2026)
        means = diff[rng.integers(0, diff.size, size=(resamples, diff.size))].mean(axis=1)
        signs = rng.choice((-1.0, 1.0), size=(resamples, diff.size))
        p = float(((np.abs((signs * diff).mean(axis=1)) >= abs(diff.mean()) - 1e-15).sum() + 1) / (resamples + 1))
        low, high = np.quantile(means, 0.025), np.quantile(means, 0.975)
        print("{} - {} | {} | {}: {:+.5f}, khoảng tin cậy 95% [{:+.5f}; {:+.5f}], p = {:.4f}, {} người dùng".format(
            a, b, group, metric, diff.mean(), low, high, p, diff.size))
        return {"a": a, "b": b, "group": group, "metric": metric, "diff": float(diff.mean()), "low": float(low), "high": float(high), "p": p, "users": int(diff.size)}


def summarize(code, split, rows, columns=("overall_ndcg10", "tail_ndcg10", "tail_recall100", "coverage10", "tail_share10"), tests=None):
    """rows: danh sách dict có khóa "method". Lấy trung bình và độ lệch chuẩn qua các dòng cùng phương pháp, in và ghi CSV."""
    order, grouped = [], {}
    for row in rows:
        if row["method"] not in grouped:
            order.append(row["method"])
        grouped.setdefault(row["method"], []).append(row)
    output = []
    print("\n{:<42}".format("Phương pháp") + "".join("{:>24}".format(c) for c in columns))
    for method in order:
        group = grouped[method]
        record = {"method": method, "runs": len(group)}
        for key, value in group[0].items():
            if isinstance(value, float):
                values = [r[key] for r in group]
                record[key] = float(np.mean(values))
                record[key + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        output.append(record)
        print("{:<42}".format(method[:41]) + "".join("{:>24.4f}".format(record[c]) for c in columns))
    common.write_csv("extra_{}_{}.csv".format(code, split), output)
    if tests:
        common.write_csv("extra_{}_{}_kiem_dinh.csv".format(code, split), tests)
