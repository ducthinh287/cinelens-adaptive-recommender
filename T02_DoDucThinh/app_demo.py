"""
HỆ THỐNG GỢI Ý PHIM THÍCH NGHI T02 (WEB DEMO TRỰC QUAN)
Tác giả: Đỗ Đức Thịnh - Đề tài T02 (Đồ án 3)
Chạy bằng Python chuẩn, không yêu cầu cài thêm thư viện ngoài.
Truy cập: http://localhost:8000
"""

import csv
import json
import os
import sys
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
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

PORT = int(os.getenv("DEMO_PORT", "8000"))
posters = json.loads((ROOT / "demo_posters.json").read_text())

print("=" * 60)
print("ĐANG KHỞI TẠO ĐỘNG CƠ GỢI Ý T02...")
print("=" * 60)

# 1. Đọc metadata phim và thể loại
print("-> Đang nạp danh mục 1,008 phim và thể loại...")
movie_catalog = {}
with open(ROOT / "metadata" / "ml-100k" / "item_genres.csv", encoding="utf-8") as f:
    reader = csv.reader(f)
    header = next(reader)
    genre_names = header[3:]
    for row in reader:
        mid = int(row[0])
        movie_catalog[mid] = {
            "item_id": mid,
            "orig_id": int(row[1]),
            "title": row[2],
            "genres": [genre_names[i] for i, v in enumerate(row[3:]) if v == "1"]
        }

# 2. Nạp checkpoint mô hình nền BPR-MF seed 42
print("-> Đang nạp checkpoint mô hình nền BPR-MF (Seed 42)...")
bundle = common.load_base("BPRMF", 42, tag="base", dataset_name="ml-100k")
dataset = bundle.dataset
with (ROOT / "dataset_verify/ml-100k/user_list.txt").open(encoding="utf-8") as mapping:
    next(mapping)
    internal_ids = dict(tuple(map(int, line.split())) for line in mapping if line.strip())
original_ids = {internal: original for original, internal in internal_ids.items()}
user_embeddings, item_embeddings = posthoc.frozen_embeddings(bundle)
labels, _ = common.item_labels(dataset)
train_counts = dataset.item_train_counts()

# 3. Xây dựng Prototype thể loại G2
print("-> Đang tính toán không gian Prototype thể loại G2...")
taxonomy_vectors, has_valid, support = P.taxonomy_vectors(item_embeddings, labels, train_counts)

# 4. Tính toán Cổng Sigmoid T02 (tham số đã học của Seed 42: a=0.4386, b=0.1226, c=3.4065)
print("-> Đang nạp trọng số Cổng thích nghi Sigmoid T02...")
features = T.gate_features(train_counts, labels, support)
z, mean, std = T.standardize(features, train_counts)

gate = T.SigmoidGate(init_g=0.5)
with (ROOT / "results/T02_params.csv").open(encoding="utf-8-sig") as f:
    params42 = next(r for r in csv.DictReader(f) if r["seed"] == "42")
with torch.no_grad():
    for name in ("a", "b", "c"):
        getattr(gate, name).fill_(float(params42[name]))
    g_gate = gate(torch.as_tensor(z, dtype=torch.float32)).numpy().astype(np.float64)

# Tạo các không gian vector kết hợp
vectors_gate = P.mix(item_embeddings, taxonomy_vectors, g_gate, has_valid)
vectors_cf = item_embeddings
vectors_fixed = P.mix(item_embeddings, taxonomy_vectors, 0.75, has_valid)
# Seed 42 của MovieLens 100K chọn tau=5 trên validation.
count_tau = 5
g_count = T.count_rule(train_counts, count_tau)
vectors_count = P.mix(item_embeddings, taxonomy_vectors, g_count, has_valid)

print(f"-> Khởi tạo thành công! Sẵn sàng phục vụ gợi ý cho {dataset.num_users} người dùng.")
print(f"-> Mở trình duyệt tại: http://localhost:{PORT}")
print("=" * 60)


def get_recommendations(user_id, method="gate", top_k=10):
    user_vec = user_embeddings[user_id]
    if method == "gate":
        vecs = vectors_gate
    elif method == "cf":
        vecs = vectors_cf
    elif method == "fixed":
        vecs = vectors_fixed
    elif method == "count":
        vecs = vectors_count
    else:
        vecs = vectors_gate

    scores = user_vec @ vecs.T
    # Loại trừ phim dương của train và validation
    exclude = dataset.get_user_pos_items_for_evaluation([user_id], "test")[0]
    scores[exclude] = -1e9

    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for rank, idx in enumerate(top_indices, 1):
        idx_int = int(idx)
        meta = movie_catalog.get(idx_int, {"title": f"Phim #{idx_int}", "genres": []})
        weight = {"cf": 1., "fixed": .75, "count": g_count[idx], "gate": g_gate[idx]}[method] if has_valid[idx] else 1.
        results.append({
            "rank": rank,
            "item_id": idx_int,
            "title": meta["title"],
            "genres": meta["genres"],
            "score": round(float(scores[idx]), 3),
            "gate_g": round(float(weight), 4),
            "train_count": int(train_counts[idx]),
            "cf_pct": round(float(weight * 100), 1),
            "proto_pct": round(float((1.0 - weight) * 100), 1)
        })
    return results


def get_user_history(user_id):
    # Lấy các phim người dùng đã thích (rating >= 4) trong tập train
    u_mask = dataset.train_user == user_id
    u_items = dataset.train_item[u_mask]
    history = []
    genre_freq = {}
    for it in u_items:
        meta = movie_catalog.get(it, {"title": f"Phim #{it}", "genres": []})
        history.append({
            "item_id": int(it),
            "title": meta["title"],
            "genres": meta["genres"]
        })
        for g in meta["genres"]:
            genre_freq[g] = genre_freq.get(g, 0) + 1

    top_genres = sorted(genre_freq.items(), key=lambda x: x[1], reverse=True)[:4]
    return {
        "user_id": user_id,
        "total_watched_train": int(len(u_items)),
        "history_samples": history,
        "top_genres": [g[0] for g in top_genres]
    }


def profile(uid):
    history = get_user_history(uid)
    rankings = {m: get_recommendations(uid, m) for m in ("cf", "fixed", "count", "gate")}
    # Chỉ đối chiếu với test sau khi đã xếp hạng.
    targets = [movie_catalog[i] for i in dataset.test_dict[uid]]
    for group in [history["history_samples"], targets, *rankings.values()]:
        for movie in group:
            movie["imdb"] = posters.get(str(movie["item_id"]))
    return dict(history, original_id=original_ids[uid], targets=targets, rankings=rankings)


class RecommenderHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write((ROOT / "cinema.html").read_bytes())

        elif path in ("/api/profile", "/api/user_info", "/api/recommend"):
            try:
                uid = int(params.get("user_id", [42])[0])
                if path == "/api/profile" and "original_id" in params:
                    original = int(params["original_id"][0])
                    if not 1 <= original <= 943:
                        raise ValueError
                    if original not in internal_ids:
                        return self.send_error(404, "Profile unavailable")
                    uid = internal_ids[original]
                k = int(params.get("k", [10])[0])
                method = params.get("method", ["gate"])[0]
                if not 0 <= uid < dataset.num_users or not 1 <= k <= 1008 or method not in ("cf","fixed","count","gate"):
                    raise ValueError
            except ValueError:
                return self.send_error(400)
            if path == "/api/profile":
                data = profile(uid)
            elif path == "/api/user_info":
                data = get_user_history(uid)
            else:
                data = get_recommendations(uid, method, k)
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode("utf-8"))

        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        # Ẩn bớt log request để console gọn gàng
        return


def main():
    url = f"http://localhost:{PORT}"
    try:
        server = ThreadingHTTPServer(("localhost", PORT), RecommenderHandler)
    except OSError:
        from urllib.request import urlopen
        with urlopen(url, timeout=2) as response:
            if b"<title>CineLens" not in response.read(1024):
                raise
        webbrowser.open(url)
        return
    print(f"\n[OK] WEB DEMO ĐANG CHẠY TẠI: {url}")
    print("Nhấn Ctrl + C trong terminal để dừng server.\n")
    try:
        if not os.getenv("DEMO_HEADLESS"):
            webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng server.")


if __name__ == "__main__":
    main()

