"""Compare parameter-matched Q/K/V projections on the enwik8 byte task."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from train_block_residuals import ModelConfig, TinyGPT, autocast_context, get_lr


RESIDUAL_VARIANTS = {
    "linear": "",
    "q": "q",
    "qk": "qk",
    "qv": "qv",
    "qkv": "qkv",
    "qkv_no_gelu": "qkv",
}
VARIANTS = {**RESIDUAL_VARIANTS, "plain_qkv": "qkv"}


class PlainProjection(nn.Sequential):
    def __init__(self, width, hidden, depth=2):
        widths = [width] + [hidden] * (depth - 1) + [width]
        linears = [nn.Linear(d_in, d_out, bias=False) for d_in, d_out in zip(widths, widths[1:])]
        modules = [linears[0]]
        for linear in linears[1:]:
            modules.extend((nn.GELU(), linear))
        super().__init__(*modules)
        # Approximate the linear baseline's initial output variance for unit-RMS inputs.
        gelu_second_moment = 1 / 3 + 1 / (2 * math.pi * math.sqrt(3))
        nn.init.normal_(linears[0].weight, std=width ** -0.5)
        hidden_scale = (hidden * gelu_second_moment) ** -0.5
        for linear in linears[1:-1]:
            nn.init.normal_(linear.weight, std=hidden_scale)
        nn.init.normal_(linears[-1].weight, std=0.02 * math.sqrt(width / (hidden * gelu_second_moment)))


class ResidualProjection(nn.Module):
    def __init__(self, width, hidden, use_gelu):
        super().__init__()
        self.width = width
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.activation = nn.GELU() if use_gelu else nn.Identity()

    def forward(self, x):
        hidden = self.up(F.rms_norm(x, (self.width,), eps=1e-5))
        update = F.layer_norm(self.down(self.activation(hidden)), (self.width,))
        return (x + update) / 2


def build_model(args, variant, seed):
    torch.manual_seed(seed)
    config = ModelConfig(
        vocab_size=256, block_size=args.context, n_layer=args.layers,
        n_head=args.heads, n_embd=args.width, dropout=0.0, bias=False,
    )
    model = TinyGPT(config)
    if variant == "linear":
        return model

    replaced = VARIANTS[variant]
    for layer, block in enumerate(model.transformer.h):
        original = block.attn.c_attn.weight.detach()
        projections = []
        for index, name in enumerate("qkv"):
            if name in replaced:
                # Keep each replacement's initialization fixed across variants.
                torch.manual_seed(seed + 100_000 + 3 * layer + index)
                if variant == "plain_qkv":
                    projection = PlainProjection(args.width, args.projection_hidden, args.projection_layers)
                else:
                    projection = ResidualProjection(
                        args.width, args.projection_hidden, variant != "qkv_no_gelu"
                    )
                    projection.apply(model._init_weights)
            else:
                projection = nn.Linear(args.width, args.width, bias=False)
                with torch.no_grad():
                    projection.weight.copy_(original.chunk(3, dim=0)[index])
            projections.append(projection)
        block.attn.c_attn = ParallelProjections(projections)
    return model


class ParallelProjections(nn.Module):
    def __init__(self, projections):
        super().__init__()
        self.projections = nn.ModuleList(projections)

    def forward(self, x):
        return torch.cat([projection(x) for projection in self.projections], dim=-1)


def make_starts(data, batches, args, seed, seams=()):
    rng = torch.Generator().manual_seed(seed)
    count = len(data) - args.context * (1 + len(seams))
    starts = torch.randint(count, (batches, args.batch), generator=rng)
    for seam in seams:
        # Skip windows that would join unrelated bytes across the held-out region.
        starts += args.context * (starts >= seam - args.context)
    return starts


def batch_at(data, starts, offsets):
    tokens = data[starts[:, None] + offsets].long()
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


def self_attention_hook(args, values):
    def record(_module, _inputs, projected):
        batch, context, channels = projected.shape
        head_dim = channels // (3 * args.heads)
        q, k, _ = projected.float().view(batch, context, 3, args.heads, head_dim).unbind(2)
        scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)
        future = torch.ones(context, context, dtype=torch.bool, device=q.device).triu(1)
        weights = (scores / math.sqrt(head_dim)).masked_fill(future, -torch.inf).softmax(-1)
        values.append(weights.diagonal(dim1=-2, dim2=-1)[..., 1:].mean())
    return record


@torch.inference_mode()
def evaluate(model, data, starts, offsets, args, device, measure_attention=False):
    model.eval()
    losses = []
    self_attention = []
    for index, positions in enumerate(starts):
        x, y = batch_at(data, positions, offsets)
        handles = []
        if index == 0 and measure_attention:
            hook = self_attention_hook(args, self_attention)
            handles = [block.attn.c_attn.register_forward_hook(hook) for block in model.transformer.h]
        with autocast_context(device, args.dtype):
            _, loss = model(x, y)
        for handle in handles:
            handle.remove()
        losses.append(loss.detach())
    result = {"bits_per_byte": torch.stack(losses).mean().item() / math.log(2)}
    if self_attention:
        result["self_attention_mass"] = torch.stack(self_attention).mean().item()
    model.train()
    return result


def train(args, device, splits, data_metadata, extra_tests, variant, seed):
    model = build_model(args, variant, seed).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), betas=(0.9, 0.95),
                                  weight_decay=0.1, fused=device.type == "cuda")
    train_data, val_data, test_data = splits
    train_positions = make_starts(
        train_data, args.steps, args, seed + 1_000, seams=data_metadata["train_seams"]
    ).to(device)
    val_positions = make_starts(val_data, args.eval_batches, args, 900_001).to(device)
    test_positions = make_starts(test_data, args.eval_batches * 4, args, 900_002).to(device)
    offsets = torch.arange(args.context + 1, device=device)
    path = args.output / f"{variant}-{seed}.json"
    log = {"config": vars(args), **data_metadata, "variant": variant, "seed": seed,
           "parameters": parameters, "validation": []}
    start = time.monotonic()
    for step in range(args.steps + 1):
        if step:
            x, y = batch_at(train_data, train_positions[step - 1], offsets)
            optimizer.param_groups[0]["lr"] = get_lr(step - 1, args)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, args.dtype):
                _, loss = model(x, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, val_data, val_positions, offsets, args, device,
                               measure_attention=step in (0, args.steps))
            if not math.isfinite(metrics["bits_per_byte"]):
                raise RuntimeError(f"Nonfinite loss for {variant}, seed {seed}, step {step}")
            log["validation"].append({"step": step, **metrics})
            if step == args.steps:
                log["test"] = evaluate(model, test_data, test_positions, offsets, args, device)
                if extra_tests:
                    scores = {}
                    for name, segment in extra_tests.items():
                        positions = make_starts(segment, args.eval_batches * 4, args, 900_003).to(device)
                        scores[name] = evaluate(model, segment, positions, offsets, args, device)
                    log["extra_test"] = {
                        "bits_per_byte": sum(s["bits_per_byte"] for s in scores.values()) / len(scores),
                        "by_segment": scores,
                    }
                if args.save_final_model:
                    checkpoint = path.with_suffix(".pt")
                    staging = checkpoint.with_suffix(".pt.tmp")
                    checkpoint_config = json.loads(json.dumps(vars(args), default=str))
                    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                "config": checkpoint_config, "variant": variant, "seed": seed,
                                "step": step}, staging)
                    staging.replace(checkpoint)
            log["elapsed_sec"] = time.monotonic() - start
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(log, default=str, indent=2) + "\n")
            temporary.replace(path)
            print(variant, seed, step, f"{metrics['bits_per_byte']:.5f}",
                  f"{log['elapsed_sec']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--train-extra-data", type=Path,
                        help="Additional raw bytes used exclusively for training")
    parser.add_argument("--train-extra-metadata", type=Path,
                        help="Checksums and segment boundaries for concatenated training bytes")
    parser.add_argument("--extra-test-data", type=Path, nargs="+",
                        help="Independent raw test segments, evaluated only at the final step")
    parser.add_argument("--save-final-model", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(RESIDUAL_VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--projection-hidden", type=int,
                        help="Internal MLP width for replaced projections (default: half the model width)")
    parser.add_argument("--projection-layers", type=int, choices=(2, 3), default=2,
                        help="Number of linear layers in each plain Q/K/V MLP")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--warmup-iters", type=int,
                        help="Learning-rate warmup steps (default: 5%% of training steps)")
    args = parser.parse_args()
    if args.width % 2 or args.width % args.heads or args.context < 2:
        parser.error("width must be divisible by two and by heads, and context must be at least two")
    if args.projection_hidden is None:
        args.projection_hidden = args.width // 2
    elif args.projection_hidden < 1:
        parser.error("--projection-hidden must be positive")
    if args.train_extra_metadata is not None and args.train_extra_data is None:
        parser.error("--train-extra-metadata requires --train-extra-data")
    if args.warmup_iters is None:
        args.warmup_iters = max(1, args.steps // 20)
    elif not 0 <= args.warmup_iters < args.steps:
        parser.error("--warmup-iters must be nonnegative and less than --steps")
    args.lr_decay_iters = args.steps - 1
    args.min_lr = args.learning_rate / 10
    torch.set_num_threads(2)
    device = torch.device(args.device)
    raw = np.fromfile(args.data, dtype=np.uint8)
    if len(raw) != 100_000_000:
        parser.error("expected the original 100,000,000 enwik8 bytes")
    digest = hashlib.sha256(raw).hexdigest()
    data = torch.from_numpy(raw).to(device)
    train_data = data[:90_000_000]
    data_metadata = {"data_sha256": digest, "train_seam": None, "train_seams": []}
    if args.train_extra_data is not None:
        extra = np.fromfile(args.train_extra_data, dtype=np.uint8)
        if len(extra) <= args.context:
            parser.error("--train-extra-data must contain more bytes than the context length")
        extra_digest = hashlib.sha256(extra).hexdigest()
        extra_seams = []
        if args.train_extra_metadata is not None:
            metadata = json.loads(args.train_extra_metadata.read_text())
            if (metadata["enwik8_sha256"], metadata["extra_sha256"], metadata["extra_bytes"]) != (
                digest, extra_digest, len(extra)
            ):
                parser.error("training files differ from their metadata")
            extra_seams = metadata["extra_seams"]
            limits = [0, *extra_seams, len(extra)]
            if any(end - start <= args.context for start, end in zip(limits, limits[1:])):
                parser.error("training segment boundaries are out of order or too close")
        data_metadata["train_extra_data_sha256"] = extra_digest
        data_metadata["train_seam"] = len(train_data)
        data_metadata["train_seams"] = [len(train_data) + offset for offset in [0, *extra_seams]]
        train_data = torch.cat((train_data, torch.from_numpy(extra).to(device)))
    data_metadata["train_corpus_bytes"] = len(train_data)
    splits = train_data, data[90_000_000:95_000_000], data[95_000_000:]
    extra_tests = {}
    if args.extra_test_data:
        test_hashes = {}
        for path in args.extra_test_data:
            segment = np.fromfile(path, dtype=np.uint8)
            if path.stem in extra_tests or len(segment) <= args.context:
                parser.error("each extra test segment needs a unique name and more bytes than the context")
            test_hashes[path.stem] = hashlib.sha256(segment).hexdigest()
            extra_tests[path.stem] = torch.from_numpy(segment).to(device)
        data_metadata["extra_test_sha256"] = test_hashes
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for variant in args.variants:
            path = args.output / f"{variant}-{seed}.json"
            if path.exists() and "test" in json.loads(path.read_text()):
                raise FileExistsError(f"Completed run at {path}; choose a fresh output directory")
            train(args, device, splits, data_metadata, extra_tests, variant, seed)


if __name__ == "__main__":
    main()
