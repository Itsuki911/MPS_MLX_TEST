1. basic environment
=== System ===
[OK] python: 3.10.12 (main, Oct  9 2025, 11:25:11) [Clang 15.0.0 (clang-1500.3.9.4)]
[OK] platform: macOS-14.5-arm64-arm-64bit
[OK] machine: arm64

=== pip ===
[OK] pip: pip 26.0.1 from /Users/adachiitsuki/Desktop/MPS_TEST/.venv/lib/python3.10/site-packages/pip (python 3.10)

=== PyTorch ===
[OK] torch version: 2.11.0
[OK] torch.backends.mps.is_built(): True
[OK] torch.backends.mps.is_available(): True
[OK] MPS tensor creation: device=mps:0, value=tensor([[1., 1.],
        [1., 1.]], device='mps:0')

=== MLX ===
[OK] mlx version: 0.31.2
[OK] mlx runtime: mlx add=array([5, 7, 9], dtype=float32) / mlx matmul shape=(3, 5)

2. Basic numerical performance

=== Environment ===
Python: 3.10.12
NumPy: 2.2.6
PyTorch: 2.11.0
MLX: 0.31.2

=== Summary ===
| Backend | Operation | Size | Time[s] | Throughput | Mem Delta[MB] | Status |
|---|---|---:|---:|---:|---:|---|
| NumPy(CPU) | vector_add | 5,000,000 | 0.004948 | 1.01 G/s | 0.00 | OK |
| NumPy(CPU) | matmul | 512x512 | 0.000535 | 250.95 G/s | 0.00 | OK |
| NumPy(CPU) | tensor_op | 192x192x16 | 0.001673 | 352.54 M/s | 0.00 | OK |
| NumPy(CPU) | broadcasting | 1024x1024 | 0.000925 | 1.13 G/s | 0.00 | OK |
| NumPy(CPU) | transform | 1024x1024x4 | 0.000002 | 2187.81 G/s | 0.00 | OK |
| NumPy(CPU) | reduction | 2048x2048 | 0.004916 | 853.20 M/s | 0.00 | OK |
| NumPy(CPU) | linalg | 192x192 | 0.003813 | 1.86 G/s | 0.61 | OK |
| PyTorch(CPU) | vector_add | 5,000,000 | 0.001684 | 2.97 G/s | 0.00 | OK |
| PyTorch(CPU) | matmul | 512x512 | 0.000420 | 319.79 G/s | 0.00 | OK |
| PyTorch(CPU) | tensor_op | 192x192x16 | 0.002559 | 230.49 M/s | 1.84 | OK |
| PyTorch(CPU) | broadcasting | 1024x1024 | 0.003106 | 337.61 M/s | 4.00 | OK |
| PyTorch(CPU) | transform | 1024x1024x4 | 0.000015 | 275.77 G/s | 0.00 | OK |
| PyTorch(CPU) | reduction | 2048x2048 | 0.000959 | 4.37 G/s | 0.00 | OK |
| PyTorch(CPU) | linalg | 192x192 | 0.003329 | 2.13 G/s | 0.02 | OK |
| PyTorch(MPS) | vector_add | 5,000,000 | 0.001053 | 4.75 G/s | 0.00 | OK |
| PyTorch(MPS) | matmul | 512x512 | 0.000779 | 172.37 G/s | 0.00 | OK |
| PyTorch(MPS) | tensor_op | 192x192x16 | 0.000632 | 933.45 M/s | 0.00 | OK |
| PyTorch(MPS) | broadcasting | 1024x1024 | 0.001551 | 675.97 M/s | 0.00 | OK |
| PyTorch(MPS) | transform | 1024x1024x4 | 0.000014 | 307.83 G/s | 0.00 | OK |
| PyTorch(MPS) | reduction | 2048x2048 | 0.001482 | 2.83 G/s | 0.00 | OK |
| PyTorch(MPS) | linalg | 192x192 | - | - | - | SKIP: The operator 'aten::_linalg_svd.U' is not currently implemented for the MPS device. If you want this op to be considered for addition please comment on https://github.com/pytorch/pytorch/issues/141287 and mention use-case, that resulted in missing op as well as commit hash 70d99e998b4955e0049d13a98d77ae1b14db1f45. As a temporary fix, you can set the environment variable `PYTORCH_ENABLE_MPS_FALLBACK=1` to use the CPU as a fallback for this op. WARNING: this will be slower than running natively on MPS. |
| MLX | vector_add | 5,000,000 | 0.001396 | 3.58 G/s | 0.08 | OK |
| MLX | matmul | 512x512 | 0.000525 | 255.59 G/s | 0.00 | OK |
| MLX | tensor_op | 192x192x16 | 0.000590 | 1.00 G/s | 0.00 | OK |
| MLX | broadcasting | 1024x1024 | 0.000410 | 2.56 G/s | 0.00 | OK |
| MLX | transform | 1024x1024x4 | 0.000414 | 10.12 G/s | 0.02 | OK |
| MLX | reduction | 2048x2048 | 0.001325 | 3.17 G/s | 0.00 | OK |
| MLX | linalg | 192x192 | - | - | - | SKIP: [linalg::svd] This op is not yet supported on the GPU. Explicitly pass a CPU stream to run it. |

=== Takeaways ===
- vector_add: fastest is PyTorch(MPS) (0.001053s)
- matmul: fastest is PyTorch(CPU) (0.000420s)
- tensor_op: fastest is MLX (0.000590s)
- broadcasting: fastest is MLX (0.000410s)
- transform: fastest is NumPy(CPU) (0.000002s)
- reduction: fastest is PyTorch(CPU) (0.000959s)
- linalg: fastest is PyTorch(CPU) (0.003329s)

3. Automatic Differentiation, Learning Loop
=== Environment ===
PyTorch: 2.11.0
Available backends: PyTorch(CPU), PyTorch(MPS)

=== PyTorch(CPU) ===
simple_regression: OK (loss 9.9168 -> 0.0106, time 0.0187s, loss down)
mlp_custom_loss_layer: OK (loss 0.7422 -> 0.0503, time 0.0878s, acc=0.998)
cnn_training: OK (loss 0.6873 -> 0.0000, time 1.7739s, acc=1.000)
gradient_correctness: OK (grad=8.750000, expected=8.750000, error=0.000000e+00)
gradient_stability: OK (min_grad=9.389e-03, max_grad=3.670e-01)

=== PyTorch(MPS) ===
simple_regression: OK (loss 14.3306 -> 0.0097, time 2.6408s, loss down)
mlp_custom_loss_layer: OK (loss 0.6772 -> 0.0510, time 4.9357s, acc=1.000)
cnn_training: OK (loss 0.6900 -> 0.0000, time 5.2697s, acc=1.000)
gradient_correctness: OK (grad=8.750000, expected=8.750000, error=0.000000e+00)
gradient_stability: OK (min_grad=3.312e-03, max_grad=1.296e-01)


=== Takeaways ===
- PyTorch(CPU): 5/5 checks passed, all core checks passed
- PyTorch(MPS): 5/5 checks passed, all core checks passed

4. Transformer
   
=== Summary ===
| Backend | Train Step[s] | Loss Start | Loss End | Mem Delta[MB] | Attn 1024[ms] | Longest Seq | Long Seq Step[s] | Curve | Backward | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| PyTorch(MPS) | 0.0334 | 6.5828 | 5.0747 | 0.0000 | 15.3735 | 1536 | 0.7745 | natural | stable | OK |
| MLX | 0.0163 | 6.3848 | 4.7665 | 0.0000 | 3.4701 | 1536 | 0.4901 | natural | stable | OK |

=== Takeaways ===
- Fastest training step: MLX
- Best final loss: MLX
- Fastest 1024-token attention: MLX
- Best long-context tolerance: PyTorch(MPS) (up to 1536 tokens)
(.venv) adachiitsuki@MacBook-Air MPS_TEST % 

