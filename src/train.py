"""Training loop with validation checkpointing (shared by GDM-GCN and the baselines).

Full-batch Adam, cross-entropy on the training nodes, early stopping on validation loss,
and the best-validation checkpoint restored before the test accuracy is read.  The learned
operator parameters (model.raw_lambdas, the log self-weights log c) are excluded from weight decay;
models without them (plain GCN) are handled transparently.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def accuracy(logits, labels, mask):
    prediction = logits[mask].argmax(dim=1)
    return float((prediction == labels[mask]).float().mean().item())


def make_optimizer(model, lr, weight_decay):
    """Adam, with model.raw_lambdas (log c) excluded from weight decay."""
    lambda_param = getattr(model, "raw_lambdas", None)
    if lambda_param is None:
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    regular_parameters = [p for p in model.parameters() if p is not lambda_param]
    return torch.optim.Adam(
        [
            {"params": regular_parameters, "weight_decay": weight_decay},
            {"params": [lambda_param], "weight_decay": 0.0},
        ],
        lr=lr,
    )


class BestCheckpoint:
    def __init__(self):
        self.val_loss = float("inf")
        self.val_acc = 0.0
        self.epoch = 0
        self.state_dict = None

    def consider(self, model, val_loss, val_acc, epoch):
        if val_loss >= self.val_loss:
            return False
        self.val_loss = float(val_loss)
        self.val_acc = float(val_acc)
        self.epoch = int(epoch)
        self.state_dict = {
            name: value.detach().cpu().clone() for name, value in model.state_dict().items()
        }
        return True

    def restore(self, model):
        if self.state_dict is None:
            raise RuntimeError("no validation checkpoint was recorded")
        model.load_state_dict(self.state_dict)


@dataclass(frozen=True)
class TrainingResult:
    val_accuracy: float
    test_accuracy: float
    best_epoch: int
    lambdas: tuple


def _model_lambdas(model):
    """Mean graphon coefficient per layer for GDM-GCN; NaN placeholders for plain GCN."""
    lambda_fn = getattr(model, "lambdas", None)
    if lambda_fn is None:
        return (float("nan"), float("nan"))
    return tuple(float(value) for value in lambda_fn().cpu())


def train_model(model, x, labels, train_mask, val_mask, test_mask, *,
                lr, weight_decay, max_epochs, patience):
    optimizer = make_optimizer(model, lr=lr, weight_decay=weight_decay)
    checkpoint = BestCheckpoint()
    wait = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits[train_mask], labels[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(x)
            val_loss = F.cross_entropy(logits[val_mask], labels[val_mask]).item()
            val_acc = accuracy(logits, labels, val_mask)
        if checkpoint.consider(model, val_loss, val_acc, epoch):
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    checkpoint.restore(model)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        test_acc = accuracy(logits, labels, test_mask)
        lambdas = _model_lambdas(model)
    return TrainingResult(
        val_accuracy=checkpoint.val_acc,
        test_accuracy=test_acc,
        best_epoch=checkpoint.epoch,
        lambdas=lambdas,
    )
