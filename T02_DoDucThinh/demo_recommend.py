"""
DEMO CHẠY THỬ GỢI Ý PHIM TRÊN TERMINAL (CLI)
Cách chạy:
  python demo_recommend.py --user 42
  python demo_recommend.py --user 100 --top 10
"""

import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.experiments import common
from utility.utility_train import posthoc
from utility.utility_function import prototype as P
from models import T02_gate as T


def main():
    parser = argparse.ArgumentParser(description="Demo Hệ thống gợi ý phim thích nghi T02")
    parser.add_argument("--user", type=int, default=42, help="User ID (0 đến 937)")
    parser.add_argument("--top", type=int, default=10, help="Số lượng phim gợi ý (mặc định: 10)")
    args = parser.parse_args()

    user_id = args.user
    top_k = args.top

    print("=" * 75)
    print(f" ĐỘNG CƠ GỢI Ý THÍCH NGHI T02 (BPR-MF + PROTOTYPE G2 + SIGMOID GATE)")
    print(f" Đang tính toán gợi ý cho Người dùng: #{user_id}")
    print("=" * 75)

    # Nạp catalog
    movie_catalog = {}
    with open(ROOT / "metadata" / "ml-100k" / "item_genres.csv", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        genre_cols = header[3:]
        for row in reader:
            mid = int(row[0])
            movie_catalog[mid] = {
                "title": row[2],
                "genres": [genre_cols[i] for i, v in enumerate(row[3:]) if v == "1"]
            }

    # Nạp checkpoint và mô hình
    bundle = common.load_base("BPRMF", 42, tag="base", dataset_name="ml-100k")
    dataset = bundle.dataset
    users, items = posthoc.frozen_embeddings(bundle)
    labels, _ = common.item_labels(dataset)
    train_counts = dataset.item_train_counts()

    # Tính prototype và cổng
    taxonomy, has_valid, support = P.taxonomy_vectors(items, labels, train_counts)
    features = T.gate_features(train_counts, labels, support)
    z, _, _ = T.standardize(features, train_counts)

    gate = T.SigmoidGate(init_g=0.5)
    gate.a.data.fill_(0.4386)
    gate.b.data.fill_(0.1226)
    gate.c.data.fill_(3.4065)

    with torch.no_grad():
        g = gate(torch.as_tensor(z, dtype=torch.float32)).numpy().astype(np.float64)

    # 3 không gian vector: Gate, CF gốc, và Trộn cố định
    vecs_gate = P.mix(items, taxonomy, g, has_valid)
    vecs_cf = items
    vecs_fixed = P.mix(items, taxonomy, 0.5, has_valid)

    # Loại trừ phim đã xem trong tập train
    exclude = dataset.get_user_pos_items_for_evaluation([user_id], "test")[0]

    def rank(vecs):
        scores = users[user_id] @ vecs.T
        scores[exclude] = -1e9
        return np.argsort(scores)[::-1][:top_k], scores

    top_gate, scores_gate = rank(vecs_gate)
    top_cf, _ = rank(vecs_cf)
    top_fixed, _ = rank(vecs_fixed)

    # Lịch sử sở thích người dùng
    u_mask = dataset.train_user == user_id
    u_items = dataset.train_item[u_mask]
    print(f"\n[1] HỒ SƠ NGƯỜI DÙNG #{user_id}:")
    print(f"  - Tổng số phim đã xem trong Train: {len(u_items)} phim.")
    sample_titles = [movie_catalog[it]['title'] for it in u_items[:4]]
    print(f"  - Một số phim đã thích: {', '.join(sample_titles)}...")

    print(f"\n[2] TOP {top_k} PHIM GỢI Ý BỞI CỔNG SIGMOID T02 (ĐỀ XUẤT):")
    print(f"  {'Hạng':<5} {'Tên phim':<40} {'Thể loại':<25} {'Cổng g':<10} {'Điểm số'}")
    print("  " + "-" * 88)
    for r, it in enumerate(top_gate, 1):
        m = movie_catalog[it]
        genres_str = ", ".join(m["genres"][:2])
        print(f"  #{r:<4} {m['title'][:38]:<40} {genres_str:<25} {g[it]:.4f} ({g[it]*100:.1f}%)   {scores_gate[it]:.3f}")

    print(f"\n[3] SO SÁNH TOP 5 GIỮA CÁC PHƯƠNG PHÁP:")
    print(f"  {'Hạng':<5} {'Cổng T02 (Đề xuất)':<30} {'BPR-MF Gốc (CF)':<30} {'Trộn cố định (g=0.5)'}")
    print("  " + "-" * 88)
    for r in range(5):
        t_g = movie_catalog[top_gate[r]]['title'][:28]
        t_c = movie_catalog[top_cf[r]]['title'][:28]
        t_f = movie_catalog[top_fixed[r]]['title'][:28]
        print(f"  #{r+1:<4} {t_g:<30} {t_c:<30} {t_f}")

    print("\n" + "=" * 75)
    print(" KẾT THÚC DEMO THÀNH CÔNG")
    print("=" * 75)


if __name__ == "__main__":
    main()
