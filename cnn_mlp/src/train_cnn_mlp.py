"""Simple, independent training script for CNN+MLP (TokaMark task_1-3).

How CNN+MLP works in plain English:
  1. Read a 5 ms snapshot of 8 wall sensor groups (115 probes total).
  2. Each sensor group goes through its own tiny 1D CNN reader.
  3. If a sensor group is broken (health flag = 0), multiply its output by 0
     and tell the network which groups are dead.
  4. Mix all features in a small MLP brain and draw the 65x65 magnetic map.
  5. Check the map against EFIT truth AND 15 real wall flux loops (PINN loss).

Run:
    python train_cnn_mlp.py --split random --variant mask_pinn
    python train_cnn_mlp.py --smoke-test
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pipeline as P


def build_cnn_mlp(loader, meta, variant="mask_pinn", dropout=0.0):
    """Create either the plain CNN+MLP or the failure-aware CNN+MLP."""
    P.setup_imports()
    import torch
    import torch.nn as nn
    from torch.utils.checkpoint import checkpoint
    from src.multi_conv_mlp_model import MultiConv_MLP as Base, bb_factor, create_cnn_architecture
    from tokamark.tools.utils import get_device

    device = get_device()
    if variant == "plain":
        model = create_cnn_architecture(dataloader_=loader, dict_metadata=meta, verbose=False)
        return P.add_latent_dropout(model, dropout).to(device)

    in_shapes, exo_shapes, out_shapes = P._first_shapes(loader)

    class SimpleFailureAwareMLP(Base):
        """CNN+MLP that knows which sensor groups are working vs broken."""

        def __init__(self, in_sh, exo_sh, out_sh, dict_meta):
            super().__init__(in_sh, exo_sh, out_sh, dict_meta, D=16)
            self.n_in = len(self.input_branches)
            # Input size = (8 sensor summaries) + (8 on/off health flags)
            in_features = self.D * bb_factor * self.n_in * self.W_in + self.n_in
            self.encoder_mlp = nn.Sequential(
                nn.Linear(in_features, 2 * self.D * bb_factor),
                nn.ReLU(),
                nn.Linear(2 * self.D * bb_factor, self.D * bb_factor),
            )

        def forward(self, *args, **kwargs):
            # Step 1: Split inputs and find which sensor groups are healthy (1) or dead (0)
            inputs, exogenous, mask = P._resolve_mask(self, args, kwargs)
            batch_size = inputs[0].shape[0]

            # Step 2: Encode each sensor group and zero out dead groups (feature * health_flag)
            branch_features = []
            for i, (encoder, sensor_data) in enumerate(zip(self.input_branches, inputs)):
                feat = checkpoint(self._run_cnn_encoder, encoder, sensor_data, use_reentrant=False)
                branch_features.append(feat * mask[:, i].view(-1, 1, 1))

            # Step 3: Combine features + health flags into one snapshot summary
            combined = torch.cat([torch.cat(branch_features, dim=2).reshape(batch_size, -1), mask], dim=1)
            summary = self.encoder_mlp(combined)
            if len(self.exogenous_branches) > 0 and len(exogenous) > 0:
                exo_feat = [checkpoint(self._run_cnn_encoder, b, x, use_reentrant=False)
                            for b, x in zip(self.exogenous_branches, exogenous)]
                summary = torch.cat([summary, torch.cat(exo_feat, dim=2).reshape(batch_size, -1)], dim=1)

            # Step 4: Decode the summary back into a 65x65 2D magnetic flux map
            decoded = self.decoder_mlp(summary).unsqueeze(1).repeat(1, self.W_out, 1)
            return [checkpoint(self._run_cnn_decoder, dec, shape, decoded, use_reentrant=False)
                    for dec, shape in zip(self.output_branches, self.output_shapes)]

    model = SimpleFailureAwareMLP(in_shapes, exo_shapes, out_shapes, meta)
    return P.add_latent_dropout(model, dropout).to(device)


def compute_loss(model, loss_fn, x, y, variant="mask_pinn", fail_aug_p=0.5, pinn_lambda=0.1):
    """Compute training loss: pixel error + optional 15-wall-loop physics check."""
    if variant == "plain":
        return loss_fn(model(*x), y)

    # Randomly turn off some sensor groups/slices during training so the model learns backups
    x_damaged, health_mask = P.apply_structured_failure(x, p_fail=fail_aug_p, per_channel=False)
    predicted_maps = model(*x_damaged, health_mask)
    pixel_loss = loss_fn(predicted_maps, y)

    if variant != "mask_pinn" or pinn_lambda <= 0:
        return pixel_loss

    # Check if predicted map matches real measurements at the 15 wall flux loops
    loop_health = health_mask[:, :1].expand(-1, 15)
    physics_loss = P.flux_loop_pinn_loss_measured(predicted_maps[0], x[0], loop_health)
    return pixel_loss + pinn_lambda * physics_loss


def measure_validation_loss(model, val_loader, loss_fn, device, move_fn, variant):
    """Score the model on clean validation shots (all 8 sensor groups healthy)."""
    import torch
    model.eval()
    total_loss, total_samples = 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            if batch is None:
                continue
            vx, vy = move_fn(batch, device)
            bs = vy[0].shape[0]
            if variant == "plain":
                loss = loss_fn(model(*vx), vy)
            else:
                all_healthy = torch.ones((bs, 8), device=device, dtype=vx[0].dtype)
                loss = loss_fn(model(*vx, all_healthy), vy)
            total_loss += loss.item() * bs
            total_samples += bs
    return total_loss / max(1, total_samples)


def train(args):
    """Load data, train CNN+MLP step by step, and save the best checkpoint."""
    P.setup_imports()
    import torch
    from src.trainer import MultiOutputMSELoss, move_batch_to_device
    from utils import set_seed

    P.CFG.update(model="mlp", variant=args.variant, failure_aware=(args.variant != "plain"),
                 pinn_lambda=args.pinn_lambda if args.variant == "mask_pinn" else 0.0,
                 fail_aug_p=args.fail_aug_p, lr=args.lr, weight_decay=args.weight_decay,
                 batch_size=args.batch_size, max_steps=args.max_steps, seed=args.seed,
                 run_tag=args.run_tag or f"cnn_mlp_{args.variant}_s{args.seed}")
    set_seed(args.seed)

    paths = P.paths(args.split)
    os.makedirs(paths["model_dir"], exist_ok=True)
    loaders, meta = P.build_data(args.split, ["train", "val"])
    P.set_flux_loop_stats(meta)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_cnn_mlp(loaders["train"], meta, variant=args.variant, dropout=args.dropout).to(device)
    runner, parallel_mode = P.pick_parallel(model, loaders["train"], device, MultiOutputMSELoss(), move_batch_to_device)

    loss_fn = MultiOutputMSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6)

    best_val, no_improve, step = float("inf"), 0, 0
    train_iter = iter(loaders["train"])
    t_start = time.time()

    while step < args.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(loaders["train"])
            continue
        if batch is None:
            continue

        runner.train()
        x, y = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss(runner, loss_fn, x, y, args.variant, args.fail_aug_p, args.pinn_lambda)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        step += 1

        if step % args.validate_every == 0:
            val_loss = measure_validation_loss(runner, loaders["val"], loss_fn, device, move_batch_to_device, args.variant)
            scheduler.step(val_loss)
            if val_loss < best_val:
                best_val, no_improve = val_loss, 0
                P.atomic_save(model.state_dict(), os.path.join(paths["model_dir"], "best_model.pt"))
            else:
                no_improve += 1
            print(f"[CNN+MLP] step={step} val_loss={val_loss:.5f} best={best_val:.5f} ({parallel_mode})", flush=True)
            if no_improve >= args.patience:
                break

    summary = {"model": "mlp", "variant": args.variant, "steps": step, "best_val": best_val,
               "params": P.count_params(model), "minutes": round((time.time() - t_start) / 60, 1)}
    with open(os.path.join(paths["out"], "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if args.eval_after:
        P.cmd_eval(args.split)


def run_smoke_test():
    """Quick CPU check with fake MAST-shaped tensors."""
    import torch
    shapes = [(1, 1, 25, 15), (1, 1, 25, 40), (1, 1, 25, 18), (1, 1, 25, 18),
              (1, 1, 250, 12), (1, 1, 20, 10), (1, 1, 20), (1, 1, 20)]
    fake_x = [torch.randn((2,) + s) for s in shapes]
    _, mask = P.apply_structured_failure(fake_x, p_fail=1.0, per_channel=False)
    assert mask.shape == (2, 8)
    print("[CNN+MLP smoke test] OK: group health mask shape =", tuple(mask.shape))


def main():
    ap = argparse.ArgumentParser(description="Simple CNN+MLP trainer for TokaMark task_1-3")
    ap.add_argument("--split", default="random", choices=["random", "temporal"])
    ap.add_argument("--variant", default="mask_pinn", choices=["plain", "mask", "mask_pinn"])
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--fail-aug-p", type=float, default=0.5)
    ap.add_argument("--pinn-lambda", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--validate-every", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--eval-after", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    run_smoke_test() if args.smoke_test else train(args)


if __name__ == "__main__":
    main()
