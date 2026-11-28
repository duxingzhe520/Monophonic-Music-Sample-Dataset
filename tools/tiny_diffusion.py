#!/usr/bin/env python3
"""A CPU-friendly conditional DDPM for the shared melody JSONL format."""

import argparse
import json
from pathlib import Path
import random
from uuid import uuid4

import torch
from torch import nn
from torch.nn import functional as F

from build_melody_samples import (
    HOLD, METERS, PAD, REST, STEPS, STEPS_PER_QUARTER, STYLE_TO_ID,
    sample_tokens, segment_layout,
)

DIFFUSION_STEPS = 32
VOCAB = REST + 1
METER_TO_ID = {meter: i for i, meter in enumerate(METERS)}


class MelodyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        width = 48
        self.time = nn.Embedding(DIFFUSION_STEPS, width)
        self.style = nn.Embedding(len(STYLE_TO_ID), width)
        self.meter = nn.Embedding(len(METER_TO_ID), width)
        self.input_conv = nn.Conv1d(VOCAB + 1, width, 3, padding=1)
        self.output = nn.Sequential(
            nn.SiLU(), nn.Conv1d(width, width, 3, padding=1),
            nn.SiLU(), nn.Conv1d(width, VOCAB, 1),
        )

    def forward(self, noisy, step, style, meter, mask):
        condition = self.time(step) + self.style(style) + self.meter(meter)
        features = self.input_conv(torch.cat((noisy, mask.to(noisy.dtype)), dim=1))
        return self.output(features + condition.unsqueeze(-1))


def schedule(device):
    time = torch.linspace(0, 1, DIFFUSION_STEPS + 1, device=device)
    curve = torch.cos((time + 0.008) / 1.008 * torch.pi / 2).square()
    beta = (1 - curve[1:] / curve[:-1]).clamp(0.0001, 0.999)
    alpha = 1 - beta
    return beta, alpha, alpha.cumprod(dim=0)


def load_training(paths):
    buckets = {label: [] for label in STYLE_TO_ID}
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if row.get("split") != "train":
                        continue
                    tokens, length = sample_tokens(row)
                    buckets[row["style"]].append((tokens, length, METER_TO_ID[row["meter"]]))
                except (ValueError, KeyError, AttributeError, TypeError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
    missing = [label for label, rows in buckets.items() if not rows]
    if missing:
        raise ValueError(f"missing training samples for: {', '.join(missing)}")
    return buckets


def train(args):
    rng = random.Random(args.seed)
    buckets = load_training(args.data)
    labels = tuple(STYLE_TO_ID)
    device = torch.device(args.device)
    model = MelodyDenoiser().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    _, _, alpha_bar = schedule(device)
    positions = torch.arange(STEPS, device=device)
    for step in range(args.steps):
        styles = [labels[(step * args.batch_size + i) % len(labels)]
                  for i in range(args.batch_size)]
        batch = [rng.choice(buckets[label]) for label in styles]
        tokens, lengths, meters = zip(*batch)
        style = torch.tensor([STYLE_TO_ID[label] for label in styles], device=device)
        meter = torch.tensor(meters, device=device)
        mask = (positions < torch.tensor(lengths, device=device)[:, None]).unsqueeze(1)
        ids = torch.tensor(tokens, device=device)
        clean = F.one_hot(ids.masked_fill(~mask[:, 0], REST), VOCAB)
        clean = clean.transpose(1, 2).float().mul(2).sub(1) * mask
        t = torch.randint(DIFFUSION_STEPS, (args.batch_size,), device=device)
        retention = alpha_bar[t, None, None]
        noise = torch.randn_like(clean) * mask
        noisy = retention.sqrt() * clean + (1 - retention).sqrt() * noise
        prediction = model(noisy, t, style, meter, mask)
        loss = ((prediction - noise).square() * mask).sum() / (mask.sum() * VOCAB)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) == args.steps:
            print(f"step {step + 1}/{args.steps}, loss {loss.item():.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as handle:
        torch.save(model.state_dict(), handle)


def decode_scores(scores, valid_steps):
    """Pick one token per frame and allow a HOLD only after a sounding frame."""
    tokens, sounding = [], False
    for scores_at_frame in scores[:valid_steps]:
        if not sounding:
            scores_at_frame = scores_at_frame.clone()
            scores_at_frame[HOLD] = -torch.inf
        token = int(scores_at_frame.argmax())
        tokens.append(token)
        sounding = token != REST
    if all(token == REST for token in tokens):
        confidence = scores[:valid_steps, :HOLD].amax(dim=1) - scores[:valid_steps, REST]
        frame = int(confidence.argmax())
        tokens[frame] = int(scores[frame, :HOLD].argmax())
    return tokens + [PAD] * (STEPS - valid_steps)


@torch.inference_mode()
def generate(args):
    device = torch.device(args.device)
    model = MelodyDenoiser().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()
    beta, alpha, alpha_bar = schedule(device)
    bars, length = segment_layout(args.meter)
    mask = (torch.arange(STEPS, device=device) < length)[None, None, :]
    style = torch.tensor([STYLE_TO_ID[args.style]], device=device)
    meter = torch.tensor([METER_TO_ID[args.meter]], device=device)
    x = torch.randn((1, VOCAB, STEPS), device=device) * mask
    for i in reversed(range(DIFFUSION_STEPS)):
        t = torch.tensor([i], device=device)
        prediction = model(x, t, style, meter, mask)
        mean = (x - beta[i] / (1 - alpha_bar[i]).sqrt() * prediction) / alpha[i].sqrt()
        if i > 0:
            variance = beta[i] * (1 - alpha_bar[i - 1]) / (1 - alpha_bar[i])
            mean += variance.sqrt() * torch.randn_like(x)
        x = mean * mask
    tokens = decode_scores(x[0].transpose(0, 1).cpu(), length)
    song_id = f"generated:{uuid4().hex}"
    row = {
        "sample_id": f"{song_id}@0", "song_id": song_id, "group_id": song_id,
        "source_dataset": "generated", "source_path": args.checkpoint.name,
        "split": "generated", "style": args.style, "meter": args.meter,
        "steps_per_quarter": STEPS_PER_QUARTER, "start_bar_index": 0,
        "bar_numbers": ["1", str(bars)], "start_quarters": "0",
        "valid_steps": length, "tokens": tokens,
    }
    sample_tokens(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, nargs="+", required=True)
    training.add_argument("--steps", type=positive_int, default=20)
    training.add_argument("--batch-size", type=positive_int, default=8)
    generation = commands.add_parser("generate")
    generation.add_argument("--checkpoint", type=Path, required=True)
    generation.add_argument("--style", choices=STYLE_TO_ID, required=True)
    generation.add_argument("--meter", choices=METERS, default="4/4")
    for command in (training, generation):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--device", default="cpu")
        command.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(2)
    try:
        (train if args.command == "train" else generate)(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
