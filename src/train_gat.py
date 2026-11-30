"""GAT and MLP (no-graph control) for node-level targets.

Two kinds of targets:
- scalar scores (mean toxicity): linear output, MSE loss.
- distributions (fuzzy-set memberships, rows sum to 1): `distribution=True`. The model outputs
  logits, the loss is the cross-entropy with the soft target (= KL up to the target's
  entropy), and predict() applies a softmax, so every prediction sums to 1.

The GAT's attention uses the edge attributes of the graphs (edge_dim = their width: the edge
cols + the direction flag, see build_weekly_user_graphs); the MLP ignores the graph entirely.
"""

from __future__ import annotations

import torch
from torch.nn import Linear, Sequential, Dropout, ReLU, Sigmoid, ELU, Softmax
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.data import Dataset
from torch_geometric.nn import GATv2Conv
from pathlib import Path
import numpy as np
from sklearn.metrics import mean_squared_error

print("Cuda available:", torch.cuda.is_available())


class GAT(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int = 64,
        attention_heads: int = 4,
        dropout: float = 0.3,
        distribution: bool = False,
        edge_dim: int | None = None,
    ):
        super().__init__()
        self.dropout = dropout
        self.distribution = distribution
        # self-loops get the mean attribute of a node's incoming edges (GATv2 default)
        self.conv1 = GATv2Conv(
            in_channels,
            hidden_channels,
            heads=attention_heads,
            dropout=dropout,
            edge_dim=edge_dim,
        )

        self.conv2 = GATv2Conv(
            hidden_channels * attention_heads,
            hidden_channels,
            heads=attention_heads,
            dropout=dropout,
            edge_dim=edge_dim,
        )

        self.mlp = Sequential(
            Linear(hidden_channels * attention_heads, hidden_channels),
            ELU(),
            Linear(hidden_channels, out_channels),
        )

    def forward(self, x, edge_index, edge_attr=None):
        x = self.conv1(x, edge_index, edge_attr).relu()
        x = self.conv2(x, edge_index, edge_attr).relu()
        x = F.dropout(x, training=self.training, p=self.dropout)
        x = self.mlp(x)
        return x

    def predict(self, data: Dataset | DataLoader) -> torch.Tensor:
        if isinstance(data, Dataset):
            data = DataLoader(data, batch_size=32)
        elif not isinstance(data, DataLoader):
            raise TypeError(
                f"`data` must be a Dataset or DataLoader type. Not: {type(data)}"
            )

        return _predict(self, data)

    def save(self, path: Path | str):
        if not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)


class MLP(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int = 64,
        dropout: float = 0.3,
        distribution: bool = False,
    ):
        super().__init__()
        self.distribution = distribution
        self.net = Sequential(
            Linear(in_channels, hidden_channels),
            ELU(),
            Dropout(dropout),
            Linear(hidden_channels, hidden_channels // 2),
            ELU(),
            Dropout(dropout),
            Linear(hidden_channels // 2, out_channels),
        )

    def forward(self, x, edge_index=None, edge_attr=None):  # graph ignored
        return self.net(x)

    def save(self, path: Path | str):
        if not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def predict(self, data: Dataset | DataLoader) -> torch.Tensor:
        if isinstance(data, Dataset):
            data = DataLoader(data, batch_size=32)
        elif not isinstance(data, DataLoader):
            raise TypeError(
                f"`data` must be a Dataset or DataLoader type. Not: {type(data)}"
            )

        return _predict(self, data)


def _predict(model, loader: DataLoader) -> torch.Tensor:
    """Predictions for the labelled nodes; softmax for distribution targets."""
    model.eval()
    device = next(model.parameters()).device
    preds = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_attr)[batch.node_mask]
            preds.append(F.softmax(out, dim=-1) if model.distribution else out)
    return torch.concat(preds).cpu()


def load_gat(path: Path | str, *args, **kwargs):
    model = GAT(*args, **kwargs)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model


def masked_mse(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """MSE on real nodes only. Virtual nodes carry NaN labels — never include them."""
    return F.mse_loss(pred[mask], target[mask])


def masked_ce(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """Cross-entropy of soft targets (rows sum to 1) with the logits, on real nodes only."""
    logits = pred[mask]  # raw, no softmax
    p = target[mask]
    return -(p * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def run_epoch(model, loader, device, optimizer=None) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss, total_nodes = 0.0, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = batch.to(device)
            n = batch.node_mask.sum().item()
            if n == 0:  # no modelled user-weeks: an empty loss is NaN, and NaN * 0 still NaN
                continue
            pred = model(
                batch.x, batch.edge_index, batch.edge_attr
            )  # node-level: no batch arg
            loss_fn = masked_ce if model.distribution else masked_mse
            loss = loss_fn(pred, batch.y, batch.node_mask)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * n
            total_nodes += n
    return total_loss / max(total_nodes, 1)


def get_loss_reference_values(ds_train, ds_test, distribution: bool = False) -> dict:
    """Test loss of predicting the training mean (and, for distributions, the uniform
    distribution and the target itself, i.e. the entropy floor of the cross-entropy)."""
    train_y = torch.cat([d.y[d.node_mask] for d in ds_train]).numpy()
    test_y = torch.cat([d.y[d.node_mask] for d in ds_test]).numpy()
    mean_pred = np.full_like(test_y, train_y.mean(axis=0))
    if not distribution:
        return {
            "predict mean": float(mean_squared_error(test_y, mean_pred)),
            "perfect": 0.0,
        }

    def ce(q):
        return float(-(test_y * np.log(np.clip(q, 1e-12, None))).sum(axis=1).mean())

    return {
        "predict uniform": ce(np.full_like(test_y, 1 / test_y.shape[1])),
        "predict mean": ce(mean_pred),
        "perfect (entropy)": ce(test_y),
    }


def train(
    ds_train,
    ds_val,
    ds_test,
    *,
    hidden_channels: int = 64,
    attention_heads: int = 4,
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    epochs: int = 500,
    patience: int = 15,
    batch_size: int = 4,
    baseline: bool = False,
    distribution: bool = False,
    seed: int = 0,
) -> torch.nn.Module:
    # weight init, dropout and batch shuffling; GPU scatter ops can still add a little noise
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False)
    in_channels = ds_train[0].x.shape[1]
    out_channels = ds_train[0].y.shape[1]
    if baseline:
        model = MLP(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
            dropout=dropout,
            distribution=distribution,
        ).to(device)
    else:
        model = GAT(
            in_channels,
            out_channels,
            hidden_channels=hidden_channels,
            attention_heads=attention_heads,
            dropout=dropout,
            distribution=distribution,
            edge_dim=ds_train[0].edge_attr.shape[1],
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_epoch = 0
    early_stopped = False
    patience_count = 0
    best_state = None
    history = []  # per epoch (train loss, val loss), kept with the run

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer)
        val_loss = run_epoch(model, val_loader, device)
        history.append((train_loss, val_loss))

        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1

        if epoch % 10 == 0 or improved:
            print(
                f"epoch {epoch:04d}  train {train_loss:.4f}  val {val_loss:.4f}"
                + ("  *" if improved else "")
            )

        if patience_count >= patience:
            print(f"early stop at epoch {epoch}")
            early_stopped = True
            break

    model.load_state_dict(best_state)
    model.best_val_loss = best_val  # the hyperparameter search selects on this
    # how training went, saved in the run's metrics.json (convergence checks for the thesis)
    model.trace = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "max_epochs": epochs,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "early_stopped": early_stopped,
        "n_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "train_loss": [round(t, 6) for t, _ in history],
        "val_loss": [round(v, 6) for _, v in history],
    }
    test_loss = run_epoch(model, test_loader, device)

    print(
        f"Test loss ({'cross-entropy' if distribution else 'MSE'}): {test_loss:.4f}; reference values:"
    )
    for name, value in get_loss_reference_values(
        ds_train, ds_test, distribution
    ).items():
        print(f"  {name}: {value:.4f}")
    return model
