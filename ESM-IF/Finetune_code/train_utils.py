import os, json
import torch
from torch.optim.lr_scheduler import _LRScheduler

import torch

# ------------------
# Save / Load helpers
# ------------------
def save_config(save_dir, args_dict, log=print):
    os.makedirs(save_dir, exist_ok=True)
    cfg_path = os.path.join(save_dir, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(args_dict, f, indent=2, sort_keys=True)
    log(f"[INFO] Saved config to {cfg_path}")


def save_checkpoint(model, optimizer, epoch, loss, save_dir, scheduler=None, earlystopper=None, config=None, log=print):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"checkpoint_epoch_{epoch:03d}.pt")
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "earlystop_state": earlystopper.state_dict() if earlystopper else None,
        "loss": loss,
        "config": config,
    }
    torch.save(payload, path)
    log(f"[INFO] Saved checkpoint to {path}")


def load_checkpoint(path, model, optimizer=None, scheduler=None, earlystopper=None, log=print):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    if optimizer and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler and "scheduler_state" in checkpoint and checkpoint["scheduler_state"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    if earlystopper and "earlystop_state" in checkpoint and checkpoint["earlystop_state"] is not None:
        earlystopper.load_state_dict(checkpoint["earlystop_state"])
    cfg = checkpoint.get("config")
    if cfg is not None:
        log("[INFO] Checkpoint contains config; not overriding CLI, just showing diff opportunity.")
    log(f"[INFO] Loaded checkpoint from {path}, starting at epoch {checkpoint['epoch']}")
    return checkpoint["epoch"], checkpoint.get("loss", None), cfg

# ------------------
# Build Optimizer / Scheduler
# ------------------
# def build_optimizer(model, optimizer, lr, betas, eps, weight_decay):
#     params = [p for p in model.parameters() if p.requires_grad]

#     if optimizer == "adam":
#         return torch.optim.Adam(params, lr=lr)
#     elif optimizer == "adamw":
#         return torch.optim.AdamW(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
#     else:
#         raise ValueError(f"Unknown optimizer: {optimizer}")
def build_optimizer(
    model,
    optimizer_name,
    lr,
    adam_betas,
    adam_epsilon,
    adam_weight_decay,
    film_gate_lr=None,
):
    if film_gate_lr is not None:
        film_gate_params = []
        other_params = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            if name == "film_gate" or name.endswith(".film_gate"):
                film_gate_params.append(param)
            else:
                other_params.append(param)

        params = [
            {
                "params": other_params,
                "lr": lr,
            },
            {
                "params": film_gate_params,
                "lr": film_gate_lr,
            },
        ]

    else:
        params = [
            p for p in model.parameters()
            if p.requires_grad
        ]


    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            params,
            lr=lr,
            betas=adam_betas,
            eps=adam_epsilon,
            weight_decay=adam_weight_decay,
        )

    raise ValueError(f"Unsupported optimizer: {optimizer_name}")

def build_scheduler(optimizer, lr, scheduler_type, scheduler_kwargs):
    if scheduler_type == "constant" or scheduler_type is None:
        return None
    
    skw = json.loads(scheduler_kwargs)

    if scheduler_type == "inverse_sqrt":
        return InverseSquareRootScheduler(
            optimizer, 
            warmup_updates=skw.get("warmup_updates", 2000), 
            init_lr=lr,
            peak_lr=skw.get("peak_lr", lr * 10**3),
        )
    
    elif scheduler_type == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=skw.get("step_size", 10),
            gamma=skw.get("gamma", 0.5),
        )
    
    elif scheduler_type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=skw.get("mode", "min"),
            factor=skw.get("factor", 0.5),
            patience=skw.get("patience", 5),
            min_lr=skw.get("min_lr", 0.0),
        )

    return None

# ------------------
# Early Stopping
# ------------------
class EarlyStopping():
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

    def state_dict(self):
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "counter": self.counter,
            "best_loss": self.best_loss,
            "early_stop": self.early_stop,
        }

    def load_state_dict(self, state):
        self.patience = state.get("patience", self.patience)
        self.min_delta = state.get("min_delta", self.min_delta)
        self.counter = state.get("counter", 0)
        self.best_loss = state.get("best_loss", None)
        self.early_stop = state.get("early_stop", False)

# ------------------
# Inverse sqrt Scheduler
# ------------------
# Custom Inverse Square Root Scheduler with warmup (Modified from fairseq.optim.lr_scheduler.inverse_square_root_schedule <- which ESM-IF used)
# Fairseq (from Meta) Link: https://fairseq.readthedocs.io/en/latest/_modules/fairseq/optim/lr_scheduler/inverse_square_root_schedule.html
class InverseSquareRootScheduler(_LRScheduler):
    def __init__(self, optimizer, warmup_updates, init_lr, peak_lr, last_epoch=-1):
        self.warmup_updates = warmup_updates
        self.init_lr = init_lr
        self.peak_lr = peak_lr

        # Warm-up Stage
        self.lr_step = (peak_lr - init_lr) / warmup_updates if warmup_updates > 0 else 0.0

        # Inverse Sqrt Stage: lr = decay_factor * sqrt(step)^-1
        self.decay_factor = peak_lr * warmup_updates**0.5 if warmup_updates > 0 else peak_lr

        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch
        if step < self.warmup_updates:
            lr = self.init_lr + step * self.lr_step
        else:
            step = max(step, 1)
            lr = self.decay_factor * step**-0.5
        return [lr for _ in self.optimizer.param_groups]