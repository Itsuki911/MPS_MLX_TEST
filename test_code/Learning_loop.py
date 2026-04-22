from __future__ import annotations

import math
import time
from dataclasses import dataclass
from importlib import metadata
from typing import Any


@dataclass
class TaskResult:
    backend: str
    task: str
    status: str
    loss_start: float | None = None
    loss_end: float | None = None
    epochs: int | None = None
    seconds: float | None = None
    note: str = ""


def print_header(title: str) -> None:
    print(f"\n=== {title} ===")


def fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def get_version(package_name: str) -> str:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return "not installed"


def available_backends() -> list[tuple[str, Any]]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print_header("Environment")
        print(f"PyTorch import failed: {exc}")
        return []

    backends: list[tuple[str, Any]] = [("PyTorch(CPU)", torch.device("cpu"))]
    if torch.backends.mps.is_available():
        backends.append(("PyTorch(MPS)", torch.device("mps")))
    return backends


def set_seed(torch_module: Any, seed: int = 42) -> None:
    torch_module.manual_seed(seed)


def sync(torch_module: Any, device: Any) -> None:
    if device.type == "mps":
        torch_module.mps.synchronize()


def make_regression_data(torch_module: Any, device: Any) -> tuple[Any, Any]:
    x = torch_module.linspace(-2.0, 2.0, 256, device=device).unsqueeze(1)
    noise = 0.1 * torch_module.randn_like(x)
    y = 3.0 * x + 2.0 + noise
    return x, y


def make_mlp_data(torch_module: Any, device: Any) -> tuple[Any, Any]:
    x = torch_module.randn(512, 2, device=device)
    score = x[:, 0] * x[:, 1] + 0.3 * x[:, 0] ** 2 - 0.2 * x[:, 1]
    y = (score > 0.0).float().unsqueeze(1)
    return x, y


def make_cnn_data(torch_module: Any, device: Any) -> tuple[Any, Any]:
    images = torch_module.zeros(256, 1, 8, 8, device=device)
    labels = torch_module.zeros(256, dtype=torch_module.long, device=device)

    for idx in range(128):
        images[idx, 0, :, 3:5] = 1.0
        labels[idx] = 0
    for idx in range(128, 256):
        images[idx, 0, 3:5, :] = 1.0
        labels[idx] = 1

    images += 0.05 * torch_module.randn_like(images)
    return images, labels


def run_simple_regression(torch_module: Any, nn: Any, optim: Any, device: Any, backend_name: str) -> TaskResult:
    set_seed(torch_module, 1)
    x, y = make_regression_data(torch_module, device)
    model = nn.Linear(1, 1).to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    criterion = nn.MSELoss()

    losses: list[float] = []
    start = time.perf_counter()
    for _ in range(80):
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        sync(torch_module, device)
        losses.append(float(loss.detach().cpu()))
    elapsed = time.perf_counter() - start

    return TaskResult(
        backend=backend_name,
        task="simple_regression",
        status="OK" if losses[-1] < losses[0] else "NG",
        loss_start=losses[0],
        loss_end=losses[-1],
        epochs=80,
        seconds=elapsed,
        note="loss down" if losses[-1] < losses[0] else "loss not improved",
    )


def run_mlp_custom(torch_module: Any, nn: Any, optim: Any, device: Any, backend_name: str) -> TaskResult:
    set_seed(torch_module, 2)
    x, y = make_mlp_data(torch_module, device)

    class CustomLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch_module.ones(1))
            self.bias = nn.Parameter(torch_module.zeros(1))

        def forward(self, inputs: Any) -> Any:
            return inputs * self.scale + self.bias

    class MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(2, 32),
                nn.ReLU(),
                CustomLayer(),
                nn.Linear(32, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, inputs: Any) -> Any:
            return self.net(inputs)

    def custom_loss(logits: Any, targets: Any) -> Any:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
        penalty = 0.001 * logits.pow(2).mean()
        return bce + penalty

    model = MLP().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.03)

    losses: list[float] = []
    start = time.perf_counter()
    for _ in range(100):
        optimizer.zero_grad()
        logits = model(x)
        loss = custom_loss(logits, y)
        loss.backward()
        optimizer.step()
        sync(torch_module, device)
        losses.append(float(loss.detach().cpu()))
    elapsed = time.perf_counter() - start

    with torch_module.no_grad():
        pred = (torch_module.sigmoid(model(x)) > 0.5).float()
        acc = float((pred.eq(y)).float().mean().cpu())

    return TaskResult(
        backend=backend_name,
        task="mlp_custom_loss_layer",
        status="OK" if losses[-1] < losses[0] and acc > 0.9 else "NG",
        loss_start=losses[0],
        loss_end=losses[-1],
        epochs=100,
        seconds=elapsed,
        note=f"acc={acc:.3f}",
    )


def run_cnn(torch_module: Any, nn: Any, optim: Any, device: Any, backend_name: str) -> TaskResult:
    set_seed(torch_module, 3)
    x, y = make_cnn_data(torch_module, device)

    class SimpleCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 4, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(4, 8, kernel_size=3, padding=1),
                nn.ReLU(),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(8 * 8 * 8, 2),
            )

        def forward(self, inputs: Any) -> Any:
            return self.classifier(self.features(inputs))

    model = SimpleCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.02)
    criterion = nn.CrossEntropyLoss()

    losses: list[float] = []
    start = time.perf_counter()
    for _ in range(60):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        sync(torch_module, device)
        losses.append(float(loss.detach().cpu()))
    elapsed = time.perf_counter() - start

    with torch_module.no_grad():
        acc = float((model(x).argmax(dim=1) == y).float().mean().cpu())

    return TaskResult(
        backend=backend_name,
        task="cnn_training",
        status="OK" if losses[-1] < losses[0] and acc > 0.95 else "NG",
        loss_start=losses[0],
        loss_end=losses[-1],
        epochs=60,
        seconds=elapsed,
        note=f"acc={acc:.3f}",
    )


def run_gradient_check(torch_module: Any, device: Any, backend_name: str) -> TaskResult:
    x = torch_module.tensor([1.5], dtype=torch_module.float32, device=device, requires_grad=True)
    y = x**3 + 2.0 * x
    y.backward()
    auto_grad = float(x.grad.detach().cpu())
    expected = 3.0 * (1.5**2) + 2.0
    error = abs(auto_grad - expected)

    return TaskResult(
        backend=backend_name,
        task="gradient_correctness",
        status="OK" if error < 1e-5 else "NG",
        note=f"grad={auto_grad:.6f}, expected={expected:.6f}, error={error:.6e}",
    )


def run_gradient_stability(torch_module: Any, nn: Any, device: Any, backend_name: str) -> TaskResult:
    set_seed(torch_module, 4)
    x = torch_module.randn(128, 16, device=device)
    y = torch_module.randn(128, 1, device=device)

    class DeepNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[Any] = []
            width = 16
            for _ in range(6):
                layers.append(nn.Linear(width, width))
                layers.append(nn.Tanh())
            layers.append(nn.Linear(width, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, inputs: Any) -> Any:
            return self.net(inputs)

    model = DeepNet().to(device)
    pred = model(x)
    loss = nn.functional.mse_loss(pred, y)
    loss.backward()
    sync(torch_module, device)

    grad_norms: list[float] = []
    for param in model.parameters():
        if param.grad is not None:
            grad_norms.append(float(param.grad.detach().norm().cpu()))

    max_grad = max(grad_norms) if grad_norms else 0.0
    min_grad = min(grad_norms) if grad_norms else 0.0
    stable = 1e-7 < max_grad < 1e3 and min_grad > 0.0

    return TaskResult(
        backend=backend_name,
        task="gradient_stability",
        status="OK" if stable else "NG",
        note=f"min_grad={min_grad:.3e}, max_grad={max_grad:.3e}",
    )


def print_environment(backends: list[tuple[str, Any]]) -> None:
    print_header("Environment")
    print(f"PyTorch: {get_version('torch')}")
    backend_names = ", ".join(name for name, _ in backends) if backends else "none"
    print(f"Available backends: {backend_names}")


def print_summary(results: list[TaskResult]) -> None:
    print_header("Summary")
    print("| Backend | Task | Status | Start Loss | End Loss | Time[s] | Note |")
    print("|---|---|---|---:|---:|---:|---|")
    for row in results:
        print(
            f"| {row.backend} | {row.task} | {row.status} | "
            f"{fmt(row.loss_start)} | {fmt(row.loss_end)} | {fmt(row.seconds)} | {row.note} |"
        )


def print_takeaways(results: list[TaskResult]) -> None:
    print_header("Takeaways")
    for backend in sorted({row.backend for row in results}):
        subset = [row for row in results if row.backend == backend]
        ok_count = sum(row.status == "OK" for row in subset)
        total = len(subset)
        notes = ", ".join(row.task for row in subset if row.status != "OK") or "all core checks passed"
        print(f"- {backend}: {ok_count}/{total} checks passed, {notes}")


def main() -> None:
    backends = available_backends()
    print_environment(backends)
    if not backends:
        return

    import torch
    import torch.nn as nn
    import torch.optim as optim

    results: list[TaskResult] = []
    for backend_name, device in backends:
        print_header(backend_name)
        backend_results = [
            run_simple_regression(torch, nn, optim, device, backend_name),
            run_mlp_custom(torch, nn, optim, device, backend_name),
            run_cnn(torch, nn, optim, device, backend_name),
            run_gradient_check(torch, device, backend_name),
            run_gradient_stability(torch, nn, device, backend_name),
        ]
        results.extend(backend_results)
        for row in backend_results:
            if row.loss_start is not None and row.loss_end is not None:
                print(
                    f"{row.task}: {row.status} "
                    f"(loss {row.loss_start:.4f} -> {row.loss_end:.4f}, time {fmt(row.seconds)}s, {row.note})"
                )
            else:
                print(f"{row.task}: {row.status} ({row.note})")

    print_summary(results)
    print_takeaways(results)


if __name__ == "__main__":
    main()
