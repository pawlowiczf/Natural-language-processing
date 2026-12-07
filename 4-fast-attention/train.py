import math
import time

import torch
import torch.nn.functional as F
from torch import nn
from tqdm.auto import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    # No weight decay for biases and normalization parameters (1D tensors).
    return [
        {
            "params": [p for p in model.parameters() if p.ndim > 1],
            "weight_decay": weight_decay,
        },
        {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0},
    ]


def lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    # Linear warmup from 0 to 1, then cosine decay from 1 to 0.1.
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def compute_loss(model: nn.Module, batch: dict, dtype: torch.dtype) -> torch.Tensor:
    """
    Mean cross-entropy of predicting the next token.
    A dtype of float32 means full precision, float16 or bfloat16 means mixed precision.
    """
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)

    with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
        logits = model(input_ids)

        # The output at position t predicts the token at position t + 1.
        return F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())


@torch.no_grad()
def evaluate(model: nn.Module, loader, dtype: torch.dtype = torch.float16) -> dict:
    """
    Loss and perplexity on a loader.
    """
    model.eval()
    loss_sum, n = 0.0, 0
    for batch in loader:
        loss = compute_loss(model, batch, dtype)

        # The last batch may be smaller, so weight by its size.
        loss_sum += loss.item() * len(batch["input_ids"])
        n += len(batch["input_ids"])

    loss = loss_sum / n
    return {"loss": loss, "perplexity": math.exp(loss)}


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    *,
    epochs: int = 1,
    lr: float = 5e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.05,
    grad_clip: float = 1.0,
    dtype: torch.dtype = torch.float16,
    save_path: str | None = None,
) -> dict:
    """
    Trains the model and validates it after every epoch.
    The weights with the lowest validation loss are saved to save_path.

    Returns:
        A history dict with train_loss, val_loss, val_perplexity and epoch_time per epoch.
    """
    model.to(device)
    opt = torch.optim.AdamW(
        make_param_groups(model, weight_decay), lr=lr, betas=(0.9, 0.95)
    )
    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(warmup_ratio * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: lr_multiplier(step, total_steps, warmup_steps)
    )

    # Loss scaling is needed only for float16.
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)

    history = {"train_loss": [], "val_loss": [], "val_perplexity": [], "epoch_time": []}
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        start, loss_sum = time.time(), 0.0

        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{epochs}"):
            loss = compute_loss(model, batch, dtype)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()

            # Unscale first, so that the clipping threshold is in real gradient units.
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            loss_sum += loss.item()
        epoch_time = time.time() - start

        val = evaluate(model, val_loader, dtype)
        history["train_loss"].append(loss_sum / len(train_loader))
        history["val_loss"].append(val["loss"])
        history["val_perplexity"].append(val["perplexity"])
        history["epoch_time"].append(epoch_time)
        tqdm.write(
            f"epoch {epoch}/{epochs} | train loss {history['train_loss'][-1]:.4f} "
            f"| val loss {val['loss']:.4f} | val perplexity {val['perplexity']:.2f} "
            f"| {epoch_time:.0f} s"
        )

        if save_path and val["loss"] < best_loss:
            best_loss = val["loss"]
            torch.save(model.state_dict(), save_path)

    return history
