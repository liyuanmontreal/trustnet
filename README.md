
# TrustNet  — Trust-Driven Federated Learning (Minimal Prototype)

This is a **minimal, dependency-light** prototype of *TrustNet*: a federated learning simulator
that maintains a **dynamic, bidirectional trust matrix** among clients and uses **trust-weighted aggregation**.

## Features
- Synthetic binary classification dataset (NumPy only)
- Local client training via logistic regression (implemented from scratch)
- Trust matrix update:
  T_ij <- alpha * T_ij + (1-alpha) * exp(-lambda * ||w_i - w_j||^2)
- Trust-weighted aggregation:
  w_global = sum_i (sum_j T_ij) * w_i  / sum_{i,j} T_ij
- Heterogeneous Dirichlet partition across clients

## Quickstart
```bash
python run_trustnet.py
```

Expected output: per-round test accuracy, last local loss, and min/max aggregation weight.

## File Structure
```
trustnet_v1/
  ├─ trustnet/
  │   ├─ __init__.py
  │   ├─ data.py
  │   ├─ federated.py
  │   └─ models.py
  ├─ run_trustnet.py
  └─ README.md
```

## Roadmap
- Add baselines (FedAvg, FLTrust) for comparison
- Support adversarial clients (label-flip / noise) + robust metrics
- Visualize trust evolution (heatmap over rounds)
- Plug into real datasets when dependencies are available

