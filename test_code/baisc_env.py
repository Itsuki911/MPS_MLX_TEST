from __future__ import annotations

import platform
import subprocess
import sys
from importlib import metadata


def print_header(title: str) -> None:
    print(f"\n=== {title} ===")


def print_result(name: str, ok: bool, detail: str) -> None:
    status = "OK" if ok else "NG"
    print(f"[{status}] {name}: {detail}")


def get_pip_version() -> tuple[bool, str]:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            check=True,
            capture_output=True,
            text=True,
        )
        return True, result.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def get_package_version(package_name: str) -> tuple[bool, str]:
    try:
        version = metadata.version(package_name)
        return True, version
    except metadata.PackageNotFoundError:
        return False, "not installed"


def check_torch() -> None:
    print_header("PyTorch")

    installed, version = get_package_version("torch")
    if not installed:
        print_result("torch import", False, version)
        return

    try:
        import torch

        print_result("torch version", True, torch.__version__)

        mps_built = torch.backends.mps.is_built()
        print_result("torch.backends.mps.is_built()", mps_built, str(mps_built))

        mps_available = torch.backends.mps.is_available()
        print_result("torch.backends.mps.is_available()", mps_available, str(mps_available))

        if mps_available:
            device = torch.device("mps")
            tensor = torch.ones((2, 2), device=device)
            print_result("MPS tensor creation", True, f"device={tensor.device}, value={tensor}")
        else:
            print_result("MPS tensor creation", False, "MPS device not available")
    except Exception as exc:  # noqa: BLE001
        print_result("torch runtime", False, str(exc))


def check_mlx() -> None:
    print_header("MLX")

    installed, version = get_package_version("mlx")
    if not installed:
        print_result("mlx import", False, version)
        return

    try:
        print_result("mlx version", True, version)

        code = """
import mlx.core as mx
a = mx.array([1.0, 2.0, 3.0])
b = mx.array([4.0, 5.0, 6.0])
c = a + b
x = mx.random.normal((3, 4))
y = mx.random.normal((4, 5))
z = x @ y
print(f"mlx add={c}")
print(f"mlx matmul shape={z.shape}")
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            detail = result.stdout.strip().replace("\n", " / ")
            print_result("mlx runtime", True, detail)
        else:
            detail = (result.stderr or result.stdout).strip().replace("\n", " / ")
            print_result("mlx runtime", False, detail)
    except Exception as exc:  # noqa: BLE001
        print_result("mlx runtime", False, str(exc))


def main() -> None:
    print_header("System")
    print_result("python", True, sys.version.replace("\n", " "))
    print_result("platform", True, platform.platform())
    print_result("machine", True, platform.machine())

    print_header("pip")
    pip_ok, pip_detail = get_pip_version()
    print_result("pip", pip_ok, pip_detail)

    check_torch()
    check_mlx()


if __name__ == "__main__":
    main()
