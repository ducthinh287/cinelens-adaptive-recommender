"""Thí nghiệm T02 (phương án 1 SV): BPR-MF nền, 3 seed, 1 cấu hình cổng; đối chứng: trộn cố định, quy tắc số đếm.

Bước 1:  python main.py --model BPRMF --seeds 42 0 1 --tag base
Bước 2:  python -m tools.experiments.run_T02
Đối chứng cố định và quy tắc mỗi họ 3 ứng viên, chọn theo NDCG@10 validation toàn bộ; cổng dùng 1 cấu hình
(gate_l2 trong configure/T02.txt). Chỉ ứng viên đã chọn được đánh giá trên test.
Đầu ra: results/T02_validation.csv, results/T02_test.csv, results/T02_gate_distribution.csv, results/T02_params.csv.
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import T02_gate as T  # noqa: E402
from tools.experiments import common  # noqa: E402
from utility.utility_function import prototype as P  # noqa: E402
from utility.utility_train import posthoc  # noqa: E402

GROUPS = {"very_few_1_5": (1, 5), "long_tail_1_10": (1, 10), "warm_gt10": (11, None)}


def main():
    config = common.topic_config("T02")
    validation_rows, test_rows, distribution, params = [], [], [], []
    for seed in common.json_value(config, "seeds", [42, 0, 1]):
        bundle = common.load_base("BPRMF", seed, tag=config.get("base_tag", "base"),
                                  num_worker=config.get("num_worker", 4))
        dataset = bundle.dataset
        users, items = posthoc.frozen_embeddings(bundle)
        labels, _ = common.item_labels(dataset)
        counts = dataset.item_train_counts()
        taxonomy, has_valid, support = P.taxonomy_vectors(items, labels, counts)
        z, _, _ = T.standardize(T.gate_features(counts, labels, support), counts)
        torch.manual_seed(seed)
        np.random.seed(seed)
        gate = T.SigmoidGate(init_g=0.5)
        history = T.train_gate(gate, torch.as_tensor(users, dtype=torch.float32), torch.as_tensor(items, dtype=torch.float32),
                               torch.as_tensor(taxonomy, dtype=torch.float32), torch.as_tensor(has_valid),
                               torch.as_tensor(z, dtype=torch.float32), dataset,
                               epochs=int(config.get("gate_epochs", 30)), lr=float(config.get("gate_lr", 0.01)),
                               l2=float(config.get("gate_l2", 0.0)), seed=seed)
        with torch.no_grad():
            g_gate = gate(torch.as_tensor(z, dtype=torch.float32)).numpy().astype(np.float64)
        params.append({"seed": seed, "trainable_parameters": sum(p.numel() for p in gate.parameters() if p.requires_grad),
                       "final_loss": history[-1] if history else None,
                       **{name: float(p.detach().reshape(-1)[0]) for name, p in gate.named_parameters()}})
        candidates = {("gate", "learned"): g_gate}
        for value in common.json_value(config, "fixed_g", [0.25, 0.5, 0.75]):
            candidates[("fixed", "g={}".format(value))] = value
        for tau in common.json_value(config, "taus", [2, 5, 10]):
            candidates[("count_rule", "tau={}".format(tau))] = T.count_rule(counts, tau)
        candidates[("CF", "g=1")] = 1.0
        best = {}
        for (family, variant), g in candidates.items():
            vectors = P.mix(items, taxonomy, g, has_valid)
            result, definitions = common.evaluate(dataset, config, common.dot_scores(users, vectors), "validation")
            validation_rows += common.rows(result, definitions, config, seed=seed, family=family, variant=variant)
            value = result["overall"]["ndcg"]["10"]
            if family not in best or value > best[family][0]:
                best[family] = (value, variant, vectors)
        for family, (_, variant, vectors) in best.items():
            result, definitions = common.evaluate(dataset, config, common.dot_scores(users, vectors), "test")
            test_rows += common.rows(result, definitions, config, seed=seed, family=family, variant=variant)
        effective = np.where(has_valid, g_gate, 1.0)
        for group, (low, high) in GROUPS.items():
            mask = (counts >= low) & ((counts <= high) if high is not None else True)
            values = effective[mask]
            distribution.append({"seed": seed, "group": group, "items": int(mask.sum()), "g_mean": float(values.mean()),
                                 "g_p10": float(np.percentile(values, 10)), "g_p50": float(np.percentile(values, 50)),
                                 "g_p90": float(np.percentile(values, 90))})
    common.write_csv("T02_validation.csv", validation_rows)
    common.write_csv("T02_test.csv", test_rows)
    common.write_csv("T02_gate_distribution.csv", distribution)
    common.write_csv("T02_params.csv", params)
    return 0


if __name__ == "__main__":
    sys.exit(main())
