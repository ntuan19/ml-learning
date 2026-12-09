"""Debug drill D1 (fixed): a weight-only INT8 linear layer (W8A16).

The bug: `(w / scale).to(torch.int8)` truncates toward zero instead of rounding.
Every code moves toward 0, so |w_hat| <= |w| always: the error can reach a whole
scale step instead of half of one, and it has a sign (it shrinks every weight).
Random signs hide the bias in one output, but with positive weights and inputs
the dot product adds up n biased errors of about -scale / 2 each, so the
shortfall grows with the input dimension. Fix: round to nearest before the cast,
torch.round(w / scale), which bounds the error by scale / 2 and makes it zero mean.
"""
import torch


class Int8Linear:
    """y = x @ W_hat^T + b with W_hat = q * scale, q int8, one scale per output row."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        w = weight.float()  # (out_features, in_features)
        self.scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0  # (out, 1)
        # FIX: round to nearest; .to(torch.int8) alone truncates toward zero.
        self.qweight = torch.round(w / self.scale).clamp(-127, 127).to(torch.int8)
        self.bias = None if bias is None else bias.float()

    def dequantized_weight(self) -> torch.Tensor:
        return self.qweight.float() * self.scale

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() @ self.dequantized_weight().T
        return y if self.bias is None else y + self.bias

    def memory_bytes(self) -> int:
        return self.qweight.numel() + 4 * self.scale.numel()


if __name__ == "__main__":
    torch.manual_seed(0)
    w = torch.randn(256, 1024)
    layer = Int8Linear(w)
    err = (layer.dequantized_weight() - w).abs()
    print(f"max |w - w_hat| / scale: {(err / layer.scale).max():.3f}  (the INT8 bound is 0.5)")
    print(f"memory: {layer.memory_bytes() / 2**10:.0f} KiB vs {w.numel() * 2 / 2**10:.0f} KiB in bf16")
    w_pos, x_pos = torch.rand(64, 4096), torch.rand(8, 4096)
    rel = (Int8Linear(w_pos)(x_pos) - x_pos @ w_pos.T) / (x_pos @ w_pos.T)
    print(f"positive layer: mean relative output error {rel.mean():+.2e} (should be about 0)")
