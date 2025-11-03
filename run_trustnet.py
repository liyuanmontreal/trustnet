
import numpy as np
from trustnet.data import make_synthetic_binary, train_test_split, partition_clients
from trustnet.federated import TrustNetTrainer

def main():
    X, y = make_synthetic_binary(n_samples=12000, dim=20, seed=42, shift=0.5)
    (Xtr, ytr), (Xte, yte) = train_test_split(X, y, test_ratio=0.2, seed=0)

    n_clients = 10
    parts = partition_clients(Xtr, ytr, n_clients=n_clients, hetero_alpha=0.5, seed=1)

    trainer = TrustNetTrainer(n_clients=n_clients, dim=X.shape[1], alpha=0.85, lam=0.2, seed=0)
    init_params = np.zeros(X.shape[1] + 1)
    trainer.set_global(init_params)

    rounds = 20
    for t in range(rounds):
        client_params, last_loss = trainer.local_train_round(parts, lr=0.2, batch=64, epochs=1)
        trainer.update_trust(client_params)
        agg, weights = trainer.aggregate(client_params)
        acc = trainer.evaluate(Xte, yte)
        print(f"Round {t+1:02d} | test_acc={acc:.4f} | last_loss={last_loss:.4f} | min/max weight={weights.min():.4f}/{weights.max():.4f}")

    print("Done.")

if __name__ == '__main__':
    main()
