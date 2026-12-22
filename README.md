# CineLens — Adaptive Movie Recommender

CineLens learns how much to rely on a movie’s own embedding and how much to borrow from films in the same genres. A sigmoid gate uses two signals to set the blend for each movie. The experiment compares it with BPR-MF, a fixed blend and a rule based on interaction counts.

## Findings

Across MovieLens 100K and 1M, the learned gate beat the fixed blend on overall NDCG@10 but fell short of the count rule. For films with only 1–10 positive training interactions, the gate did not improve Recall@10 over BPR-MF. The [results](T02_DoDucThinh/results/) include per-seed metrics for both datasets.

## Run the experiments

Use Python 3.10 in a fresh virtual environment. Run the following in PowerShell from the repository root.

```powershell
cd T02_DoDucThinh
python -m pip install -r requirements.txt
$env:P3_DATASET = "ml-100k"
python -m tools.data.prepare
python main.py --model BPRMF --seeds 42 0 1 --tag base
python -m tools.experiments.run_T02
```

For MovieLens 1M, change the dataset to `ml-1m` and repeat the preparation, training and evaluation commands. Preparation downloads MovieLens from GroupLens. Datasets and trained checkpoints are excluded from Git.

## Web demo

After running the 100K experiment, use `python app_demo.py` from the same directory. Open [localhost:8000](http://localhost:8000). The Windows launcher in the repository root expects a local interpreter at `T02_DoDucThinh/.venv/python310/python.exe`.

## Project files

- [Report in Vietnamese](BAO_CAO_T02_CINELENS_HIEU_CHINH.docx)
- [Defense slides](Bảo%20vệ%20Đồ%20án%203%20–%20T02%20–%20Đỗ%20Đức%20Thịnh.pptx)
- [Source and data credits](T02_DoDucThinh/NOTICE.md)

Đỗ Đức Thịnh · T02
