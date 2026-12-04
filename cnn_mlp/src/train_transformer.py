"""Simple, independent training script for Sensor Transformer (TokaMark task_1-3).

How Sensor Transformer works in plain English:
  1. Treat each of the 115 individual wall probes as its own "word" (token).
  2. Add a probe-ID tag and group tag so the model knows where each probe sits.
  3. If any probe is broken, tell self-attention to ignore it completely
     (no zero-padding needed).
  4. Combine all working probe tokens and decode the 65x65 magnetic map.

Run:
    python train_transformer.py --split random --variant mask_pinn
    python train_transformer.py --smoke-test
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pipeline as P


def build_transformer(loader, meta, d_model=64, tx_heads=4, tx_layers=3, dropout=0.0):
    """Create the 115-token Sensor Transformer sharing the standard 2D map decoder."""
    P.setup_imports()
    import torch
    import torch.nn as nn
    from src.multi_conv_mlp_model import MultiConv_MLP as Base, bb_factor
    from tokamark.tools.utils import get_device

    assert d_model % tx_heads == 0, f"d_model ({d_model}) must divide evenly by tx_heads ({tx_heads})"
    in_shapes, exo_shapes, out_shapes = P._first_shapes(loader)

    class ProbeTokenizer(nn.Module):
        """Turn each probe's 5 ms time series into a token vector of size d_model."""

        def __init__(self, shape):
            super().__init__()
            self.n_probes = int(shape[-1]) if len(shape) >= 4 else 1
            time_len = int(math.prod(shape)) // self.n_probes
            self.proj = nn.Sequential(nn.Linear(time_len, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        def flatten_probes(self, x):
            x = x.movedim(-1, 1) if x.dim() >= 5 else x.unsqueeze(1)
            return x.reshape(x.shape[0], self.n_probes, -1)

        def forward(self, x):
            return self.proj(self.flatten_probes(x))

    class SimpleSensorTransformer(Base):
        """Per-sensor Transformer that skips broken probes during attention."""

        def __init__(self):
            super().__init__(in_shapes, exo_shapes, out_shapes, meta, D=16)
            self.input_branches = nn.ModuleList([ProbeTokenizer(s) for s in in_shapes])
            self.n_in = len(self.input_branches)
            self.n_sensors = sum(b.n_probes for b in self.input_branches)
            self.register_buffer(
                "group_id",
                torch.tensor([g for g, b in enumerate(self.input_branches) for _ in range(b.n_probes)]),
                persistent=False,
            )
            self.sensor_emb = nn.Embedding(self.n_sensors, d_model)
            self.group_emb = nn.Embedding(self.n_in, d_model)
            self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
            self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            nn.init.normal_(self.sensor_emb.weight, std=0.02)
            nn.init.normal_(self.group_emb.weight, std=0.02)

            layer = nn.TransformerEncoderLayer(
                d_model, tx_heads, dim_feedforward=2 * d_model, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                layer, tx_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
            )
            self.pool = nn.MultiheadAttention(d_model, tx_heads, dropout=dropout, batch_first=True)
            ctx = self.D * bb_factor
            self.encoder_mlp = nn.Sequential(nn.Linear(2 * d_model, 2 * ctx), nn.ReLU(), nn.Linear(2 * ctx, ctx))

        def _working_probes(self, inputs, mask):
            """Return (B, 115) True/False table of which probes are alive."""
            B = inputs[0].shape[0]
            if mask is None:
                return torch.cat([b.flatten_probes(x).abs().sum(-1) != 0
                                  for b, x in zip(self.input_branches, inputs)], dim=1)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            if mask.shape[-1] == self.n_in:
                mask = mask[:, self.group_id]
            return (mask > 0.5).expand(B, -1)

        def forward(self, *args, **kwargs):
            # Step 1: Turn every probe into a token and tag its ID & group
            n_in, n_exo = self.n_in, len(self.exogenous_branches)
            inputs, exogenous = args[:n_in], args[n_in:n_in + n_exo]
            mask = kwargs.get("mask", args[n_in + n_exo] if len(args) > n_in + n_exo else None)
            B = inputs[0].shape[0]

            alive = self._working_probes(inputs, mask)
            tokens = torch.cat([b(x) for b, x in zip(self.input_branches, inputs)], dim=1)
            tokens = tokens + self.sensor_emb.weight + self.group_emb(self.group_id)

            # Step 2: Add an always-on summary token (CLS) and hide dead probes from attention
            seq = torch.cat([self.cls.expand(B, -1, -1), tokens], dim=1)
            valid = torch.cat([alive.new_ones(B, 1), alive], dim=1)
            encoded = self.encoder(seq, src_key_padding_mask=~valid)

            # Step 3: Average working probe tokens + attention-pool into one summary vector
            probe_tokens = encoded[:, 1:].masked_fill(~alive.unsqueeze(-1), 0.0)
            mean_vec = probe_tokens.sum(1) / alive.sum(1, keepdim=True).clamp(min=1).to(encoded.dtype)
            attn_vec = self.pool(
                self.query.expand(B, -1, -1), encoded, encoded, key_padding_mask=~valid, need_weights=False
            )[0].squeeze(1)
            summary = self.encoder_mlp(torch.cat([mean_vec, attn_vec], dim=1))

            if n_exo > 0 and len(exogenous) > 0:
                exo = torch.cat([self._run_cnn_encoder(b, x) for b, x in zip(self.exogenous_branches, exogenous)], dim=2)
                summary = torch.cat([summary, exo.reshape(B, -1)], dim=1)

            # Step 4: Decode the summary back into a 65x65 2D magnetic flux map
            decoded = self.decoder_mlp(summary).unsqueeze(1).repeat(1, self.W_out, 1)
            return [self._run_cnn_decoder(dec, shape, decoded)
                    for dec, shape in zip(self.output_branches, self.output_shapes)]

    model = SimpleSensorTransformer()
    return P.add_latent_dropout(model, dropout).to(get_device())


def compute_loss(model, loss_fn, x, y, variant="mask_pinn", fail_aug_p=0.5, pinn_lambda=0.1):
    """Compute Transformer loss with per-probe failure practice + 15-loop physics check."""
    x_damaged, probe_mask = P.apply_structured_failure(x, p_fail=fail_aug_p, per_channel=True)
    predicted_maps = model(*x_damaged, probe_mask)
    pixel_loss = loss_fn(predicted_maps, y)

    if variant != "mask_pinn" or pinn_lambda <= 0:
        return pixel_loss

    loop_health = probe_mask[:, :15]
    physics_loss = P.flux_loop_pinn_loss_measured(predicted_maps[0], x[0], loop_health)
    return pixel_loss + pinn_lambda * physics_loss


def measure_validation_loss(model, val_loader, loss_fn, device, move_fn):
    """Score the model on clean validation shots (all probes healthy)."""
    import torch
    model.eval()
    total_loss, total_samples = 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            if batch is None:
                continue
            vx, vy = move_fn(batch, device)
            bs = vy[0].shape[0]
            all_healthy = torch.ones((bs, 8), device=device, dtype=vx[0].dtype)
            loss = loss_fn(model(*vx, all_healthy), vy)
            total_loss += loss.item() * bs
            total_samples += bs
    return total_loss / max(1, total_samples)


def train(args):
    """Load data, train Sensor Transformer step by step, and save the best checkpoint."""
    P.setup_imports()
    import torch
    from src.trainer import MultiOutputMSELoss, move_batch_to_device
    from utils import set_seed

    P.CFG.update(model="transformer", variant=args.variant, failure_aware=True,
                 pinn_lambda=args.pinn_lambda if args.variant == "mask_pinn" else 0.0,
                 fail_aug_p=args.fail_aug_p, lr=args.lr, weight_decay=args.weight_decay,
                 batch_size=args.batch_size, max_steps=args.max_steps, d_model=args.d_model,
                 tx_heads=args.tx_heads, tx_layers=args.tx_layers, seed=args.seed,
                 run_tag=args.run_tag or f"transformer_{args.variant}_s{args.seed}")
    set_seed(args.seed)

    paths = P.paths(args.split)
    os.makedirs(paths["model_dir"], exist_ok=True)
    loaders, meta = P.build_data(args.split, ["train", "val"])
    P.set_flux_loop_stats(meta)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_transformer(loaders["train"], meta, args.d_model, args.tx_heads, args.tx_layers, args.dropout).to(device)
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
            val_loss = measure_validation_loss(runner, loaders["val"], loss_fn, device, move_batch_to_device)
            scheduler.step(val_loss)
            if val_loss < best_val:
                best_val, no_improve = val_loss, 0
                P.atomic_save(model.state_dict(), os.path.join(paths["model_dir"], "best_model.pt"))
            else:
                no_improve += 1
            print(f"[Transformer] step={step} val_loss={val_loss:.5f} best={best_val:.5f} ({parallel_mode})", flush=True)
            if no_improve >= args.patience:
                break

    summary = {"model": "transformer", "variant": args.variant, "steps": step, "best_val": best_val,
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
    _, mask = P.apply_structured_failure(fake_x, p_fail=1.0, per_channel=True)
    assert mask.shape == (2, 115)
    print("[Transformer smoke test] OK: per-probe health mask shape =", tuple(mask.shape))


def main():
    ap = argparse.ArgumentParser(description="Simple Sensor Transformer trainer for TokaMark task_1-3")
    ap.add_argument("--split", default="random", choices=["random", "temporal"])
    ap.add_argument("--variant", default="mask_pinn", choices=["mask", "mask_pinn"])
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--tx-heads", type=int, default=4)
    ap.add_argument("--tx-layers", type=int, default=3)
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
