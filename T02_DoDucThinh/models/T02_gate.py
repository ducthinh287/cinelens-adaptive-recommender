
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def gate_features(train_counts, item_labels, support):
    """Trả về x [số phim x 2] = [log(1 + n_i), log(1 + mức hỗ trợ trung bình nhãn hợp lệ)]; phim không nhãn: x2 = 0."""
    num_items = len(train_counts)
    x = np.zeros((num_items, 2), dtype=np.float64)
    x[:, 0] = np.log1p(train_counts)

    support_arr = np.asarray(support, dtype=np.float64)
    item_labels_arr = np.asarray(item_labels, dtype=bool)

    for i in range(num_items):
        active_genres = np.where(item_labels_arr[i])[0]
        if len(active_genres) > 0:
            mean_supp = float(np.mean(support_arr[active_genres]))
            x[i, 1] = math.log1p(mean_supp)
        else:
            x[i, 1] = 0.0
    return x


def standardize(features, train_counts):
    """Chuẩn hóa theo trung bình / độ lệch chuẩn tính trên phim train (n > 0). Trả về (z, mean, std); std = 0 → 1."""
    train_mask = np.asarray(train_counts) > 0
    if not np.any(train_mask):
        train_features = features
    else:
        train_features = features[train_mask]

    mean = np.mean(train_features, axis=0)
    std = np.std(train_features, axis=0)
    std = np.where(std == 0, 1.0, std)

    z = (features - mean) / std
    return z, mean, std


class SigmoidGate(nn.Module):
    """Đúng 3 tham số học được: a, b, c. Khởi tạo a = b = 0, c = logit(init_g)."""

    def __init__(self, init_g=0.5):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        init_c = math.log(init_g / (1.0 - init_g)) if 0.0 < init_g < 1.0 else 0.0
        self.c = nn.Parameter(torch.tensor([init_c], dtype=torch.float32))

    def forward(self, z):
        """z: tensor [số phim x 2] → g: tensor [số phim] trong (0, 1)."""
        z1 = z[:, 0]
        z2 = z[:, 1]
        logits = self.a * z1 + self.b * z2 + self.c
        return torch.sigmoid(logits)


def count_rule(train_counts, tau):
    """Đối chứng quy tắc theo số đếm (như T01): g = n / (n + τ)."""
    n = np.asarray(train_counts, dtype=np.float64)
    return n / (n + float(tau))


def train_gate(gate, users, items, taxonomy, has_valid, z, dataset, epochs=30, lr=0.01, l2=0.0, seed=2026):
    """Học tham số cổng bằng BPR trên train với vector đóng băng.

    users, items, taxonomy: tensor (KHÔNG requires_grad); has_valid: tensor bool [số phim] (phim không nhãn → g = 1);
    z: tensor [số phim x 2]; dataset.sample_data_to_train_all() cho bộ ba (user, phim dương, phim âm) mỗi epoch.
    Mỗi epoch duyệt hết các bộ ba theo lô dataset.config["batch_size"] (1024, như vòng huấn luyện lõi), mỗi lô một
    bước Adam. Không gộp cả epoch thành một bước: 30 bước Adam với lr = 0,01 chưa đủ để cổng hội tụ.
    Trả về danh sách loss trung bình theo epoch. Chỉ tối ưu gate.parameters().
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Đảm bảo các vector nền KHÔNG nhận gradient
    users = users.detach()
    items = items.detach()
    taxonomy = taxonomy.detach()
    z = z.detach()
    has_valid = has_valid.detach()

    device = next(gate.parameters()).device
    users = users.to(device)
    items = items.to(device)
    taxonomy = taxonomy.to(device)
    z = z.to(device)
    has_valid = has_valid.to(device)

    optimizer = torch.optim.Adam(gate.parameters(), lr=lr, weight_decay=l2)

    batch_size = 1024
    if hasattr(dataset, "config") and isinstance(dataset.config, dict):
        batch_size = int(dataset.config.get("batch_size", 1024))

    loss_history = []

    for epoch in range(epochs):
        gate.train()
        triplets = dataset.sample_data_to_train_all()
        n_samples = len(triplets)
        indices = np.random.permutation(n_samples)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            batch_idx = indices[start : start + batch_size]
            batch = triplets[batch_idx]

            u_ids = torch.as_tensor(batch[:, 0], dtype=torch.long, device=device)
            pos_ids = torch.as_tensor(batch[:, 1], dtype=torch.long, device=device)
            neg_ids = torch.as_tensor(batch[:, 2], dtype=torch.long, device=device)

            # Tính Cổng g cho toàn bộ danh mục phim
            g_raw = gate(z)
            g = torch.where(has_valid, g_raw, torch.ones_like(g_raw))

            # Trộn vector: e' = g * e_CF + (1 - g) * e_taxonomy
            mixed_items = g.unsqueeze(1) * items + (1.0 - g.unsqueeze(1)) * taxonomy

            u_emb = users[u_ids]
            pos_emb = mixed_items[pos_ids]
            neg_emb = mixed_items[neg_ids]

            pos_score = (u_emb * pos_emb).sum(dim=1)
            neg_score = (u_emb * neg_emb).sum(dim=1)

            # BPR Loss: -log(sigmoid(pos_score - neg_score)) = softplus(-(pos_score - neg_score))
            loss = F.softplus(-(pos_score - neg_score)).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(1, n_batches)
        loss_history.append(avg_loss)

    return loss_history