from __future__ import annotations

# Inspired by the MLX T5 example:
# https://github.com/ml-explore/mlx-examples/tree/main/t5
# The benchmark stays synthetic and lightweight so it can compare transformer
# behavior on MPS and MLX without downloading pretrained weights.

import math
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from typing import Any

import psutil


PROCESS = psutil.Process()


@dataclass
class BackendSummary:
    backend: str
    available: bool
    reason: str
    train_step_s: float | None = None
    loss_start: float | None = None
    loss_end: float | None = None
    memory_delta_mb: float | None = None
    attention_1024_ms: float | None = None
    longest_sequence: int | None = None
    long_seq_step_s: float | None = None
    curve_note: str = "-"
    stability_note: str = "-"


def print_header(title: str) -> None:
    print(f"\n=== {title} ===")


def version_of(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def rss_mb() -> float:
    return PROCESS.memory_info().rss / (1024 * 1024)


def fmt(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def median(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.median(values)


def print_environment() -> None:
    print_header("Environment")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {version_of('torch')}")
    print(f"MLX: {version_of('mlx')}")


def synthetic_tokens_torch(torch_module: Any, batch: int, seq_len: int, vocab: int, device: Any) -> Any:
    base = torch_module.arange(seq_len, device=device).unsqueeze(0).repeat(batch, 1)
    noise = torch_module.randint(0, vocab // 8, (batch, seq_len), device=device)
    return (base + noise) % vocab


def run_torch_mps() -> BackendSummary:
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:  # noqa: BLE001
        return BackendSummary("PyTorch(MPS)", False, str(exc))

    if not torch.backends.mps.is_available():
        return BackendSummary("PyTorch(MPS)", False, "MPS device not available")

    device = torch.device("mps")
    vocab_size = 512
    dims = 128
    heads = 4
    layers = 2
    batch = 8
    seq_len = 128
    steps = 12

    class TinyTorchTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_embed = nn.Embedding(vocab_size, dims)
            self.pos_embed = nn.Embedding(2048, dims)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dims,
                nhead=heads,
                dim_feedforward=dims * 4,
                batch_first=True,
                norm_first=True,
                dropout=0.0,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.lm_head = nn.Linear(dims, vocab_size)

        def forward(self, tokens: Any) -> Any:
            positions = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
            x = self.token_embed(tokens) + self.pos_embed(positions)
            causal_mask = torch.full((tokens.shape[1], tokens.shape[1]), float("-inf"), device=tokens.device)
            causal_mask = torch.triu(causal_mask, diagonal=1)
            x = self.encoder(x, mask=causal_mask)
            return self.lm_head(x)

    model = TinyTorchTransformer().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()

    losses: list[float] = []
    step_times: list[float] = []
    mem_before = rss_mb()
    stable = True

    for _ in range(steps):
        tokens = synthetic_tokens_torch(torch, batch, seq_len, vocab_size, device)
        optimizer.zero_grad(set_to_none=True)
        start = time.perf_counter()
        logits = model(tokens)
        loss = criterion(logits[:, :-1, :].reshape(-1, vocab_size), tokens[:, 1:].reshape(-1))
        loss.backward()
        total_grad = 0.0
        for param in model.parameters():
            if param.grad is not None:
                total_grad += float(param.grad.detach().norm().cpu())
        stable = stable and math.isfinite(total_grad)
        optimizer.step()
        torch.mps.synchronize()
        step_times.append(time.perf_counter() - start)
        losses.append(float(loss.detach().cpu()))

    mem_after = rss_mb()

    mha = nn.MultiheadAttention(embed_dim=dims, num_heads=heads, batch_first=True, device=device)
    x = torch.randn(2, 1024, dims, device=device)
    attn_times: list[float] = []
    for _ in range(3):
        start = time.perf_counter()
        mha(x, x, x, need_weights=False)
        torch.mps.synchronize()
        attn_times.append((time.perf_counter() - start) * 1000.0)

    longest_ok = None
    longest_time = None
    for test_len in [256, 512, 1024, 1536]:
        try:
            tokens = synthetic_tokens_torch(torch, 2, test_len, vocab_size, device)
            start = time.perf_counter()
            logits = model(tokens)
            loss = criterion(logits[:, :-1, :].reshape(-1, vocab_size), tokens[:, 1:].reshape(-1))
            loss.backward()
            torch.mps.synchronize()
            longest_ok = test_len
            longest_time = time.perf_counter() - start
            model.zero_grad(set_to_none=True)
        except Exception:  # noqa: BLE001
            break

    decrease_count = sum(curr <= prev for prev, curr in zip(losses, losses[1:]))
    curve_note = "natural" if losses[-1] < losses[0] and decrease_count >= len(losses) // 2 else "noisy"
    stability_note = "stable" if stable else "unstable"

    return BackendSummary(
        backend="PyTorch(MPS)",
        available=True,
        reason="",
        train_step_s=median(step_times),
        loss_start=losses[0],
        loss_end=losses[-1],
        memory_delta_mb=max(mem_after - mem_before, 0.0),
        attention_1024_ms=median(attn_times),
        longest_sequence=longest_ok,
        long_seq_step_s=longest_time,
        curve_note=curve_note,
        stability_note=stability_note,
    )


def mlx_probe() -> tuple[bool, str]:
    code = "import mlx.core as mx; import mlx.nn as nn; print(nn.MultiHeadAttention)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    output = f"{result.stdout}\n{result.stderr}".strip()
    if "No Metal device available" in output:
        return False, "No Metal device available"
    if result.returncode != 0:
        return False, output or "MLX import failed"
    return True, ""


def run_mlx() -> BackendSummary:
    ok, reason = mlx_probe()
    if not ok:
        return BackendSummary("MLX", False, reason)

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    vocab_size = 512
    dims = 128
    heads = 4
    layers = 2
    batch = 8
    seq_len = 128
    steps = 12

    class TinyMLXTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_embed = nn.Embedding(vocab_size, dims)
            self.pos_embed = nn.Embedding(2048, dims)
            self.encoder = nn.TransformerEncoder(
                num_layers=layers,
                dims=dims,
                num_heads=heads,
                mlp_dims=dims * 4,
                dropout=0.0,
                norm_first=True,
            )
            self.lm_head = nn.Linear(dims, vocab_size)

        def __call__(self, tokens: Any) -> Any:
            positions = mx.arange(tokens.shape[1])[None, :]
            x = self.token_embed(tokens) + self.pos_embed(positions)
            mask = nn.MultiHeadAttention.create_additive_causal_mask(tokens.shape[1], dtype=x.dtype)
            x = self.encoder(x, mask)
            return self.lm_head(x)

    def synthetic_tokens(batch_size: int, current_seq_len: int) -> Any:
        base = mx.arange(current_seq_len)[None, :]
        base = mx.broadcast_to(base, (batch_size, current_seq_len))
        noise = mx.random.randint(0, vocab_size // 8, (batch_size, current_seq_len))
        return (base + noise) % vocab_size

    model = TinyMLXTransformer()
    optimizer = optim.Adam(learning_rate=3e-3)
    mx.eval(model.parameters(), optimizer.state)

    def loss_fn(tokens: Any) -> Any:
        logits = model(tokens)
        return nn.losses.cross_entropy(logits[:, :-1, :], tokens[:, 1:], reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    losses: list[float] = []
    step_times: list[float] = []
    mem_before = rss_mb()
    stable = True

    for _ in range(steps):
        tokens = synthetic_tokens(batch, seq_len)
        start = time.perf_counter()
        loss, grads = loss_and_grad(tokens)
        optimizer.update(model, grads)
        mx.eval(loss, model.parameters(), optimizer.state)
        step_times.append(time.perf_counter() - start)
        loss_value = float(loss.item())
        losses.append(loss_value)
        stable = stable and math.isfinite(loss_value)

    mem_after = rss_mb()

    mha = nn.MultiHeadAttention(dims, heads)
    q = mx.random.normal((2, 1024, dims))
    k = mx.random.normal((2, 1024, dims))
    v = mx.random.normal((2, 1024, dims))
    mx.eval(q, k, v, mha.parameters())
    attn_times: list[float] = []
    for _ in range(3):
        start = time.perf_counter()
        out = mha(q, k, v)
        mx.eval(out)
        attn_times.append((time.perf_counter() - start) * 1000.0)

    longest_ok = None
    longest_time = None
    for test_len in [256, 512, 1024, 1536]:
        try:
            tokens = synthetic_tokens(2, test_len)
            start = time.perf_counter()
            loss, grads = loss_and_grad(tokens)
            optimizer.update(model, grads)
            mx.eval(loss, model.parameters(), optimizer.state)
            longest_ok = test_len
            longest_time = time.perf_counter() - start
        except Exception:  # noqa: BLE001
            break

    decrease_count = sum(curr <= prev for prev, curr in zip(losses, losses[1:]))
    curve_note = "natural" if losses[-1] < losses[0] and decrease_count >= len(losses) // 2 else "noisy"
    stability_note = "stable" if stable else "unstable"

    return BackendSummary(
        backend="MLX",
        available=True,
        reason="",
        train_step_s=median(step_times),
        loss_start=losses[0],
        loss_end=losses[-1],
        memory_delta_mb=max(mem_after - mem_before, 0.0),
        attention_1024_ms=median(attn_times),
        longest_sequence=longest_ok,
        long_seq_step_s=longest_time,
        curve_note=curve_note,
        stability_note=stability_note,
    )


def print_summary(results: list[BackendSummary]) -> None:
    print_header("Summary")
    print("| Backend | Train Step[s] | Loss Start | Loss End | Mem Delta[MB] | Attn 1024[ms] | Longest Seq | Long Seq Step[s] | Curve | Backward | Status |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for row in results:
        status = "OK" if row.available else f"SKIP: {row.reason}"
        print(
            f"| {row.backend} | {fmt(row.train_step_s)} | {fmt(row.loss_start)} | {fmt(row.loss_end)} | "
            f"{fmt(row.memory_delta_mb)} | {fmt(row.attention_1024_ms)} | {fmt(row.longest_sequence, 0)} | "
            f"{fmt(row.long_seq_step_s)} | {row.curve_note} | {row.stability_note} | {status} |"
        )


def print_takeaways(results: list[BackendSummary]) -> None:
    print_header("Takeaways")
    available = [row for row in results if row.available]
    if not available:
        print("- No benchmark backend was available in this session.")
        return

    fastest_train = min(available, key=lambda row: row.train_step_s if row.train_step_s is not None else math.inf)
    fastest_attn = min(available, key=lambda row: row.attention_1024_ms if row.attention_1024_ms is not None else math.inf)
    longest_context = max(available, key=lambda row: row.longest_sequence if row.longest_sequence is not None else -1)
    best_loss = min(available, key=lambda row: row.loss_end if row.loss_end is not None else math.inf)

    print(f"- Fastest training step: {fastest_train.backend}")
    print(f"- Best final loss: {best_loss.backend}")
    print(f"- Fastest 1024-token attention: {fastest_attn.backend}")
    print(f"- Best long-context tolerance: {longest_context.backend} (up to {longest_context.longest_sequence} tokens)")


def main() -> None:
    print_environment()

    results = [
        run_torch_mps(),
        run_mlx(),
    ]

    print_summary(results)
    print_takeaways(results)


if __name__ == "__main__":
    main()
