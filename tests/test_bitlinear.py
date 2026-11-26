import torch
from pichu.modules.bitlinear import BitLinear, RMSNorm, weight_quant, activation_quant


def test_bitlinear():
    print("Testing BitLinear Module...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    in_features = 2048
    out_features = 2048
    batch_size = 2
    seq_len = 16

    layer = BitLinear(in_features, out_features, bias=False).to(device)
    x = torch.randn(batch_size, seq_len, in_features, device=device, requires_grad=True)

    # Forward pass
    out = layer(x)
    assert out.shape == (batch_size, seq_len, out_features), f"Output shape mismatch: {out.shape}"
    
    # Backward pass & gradient flow check
    loss = out.sum()
    loss.backward()
    assert layer.weight.grad is not None, "Gradients failed to flow to layer weights!"
    assert x.grad is not None, "Gradients failed to flow to input!"
    
    # Verify ternary values of quantized weight
    w_q = weight_quant(layer.weight)
    gamma = layer.weight.abs().mean()
    unique_vals = torch.unique(torch.round(w_q / gamma))
    print(f"Unique normalized weight values: {unique_vals.tolist()}")
    assert set(unique_vals.long().tolist()).issubset({-1, 0, 1}), "Weights are not strictly ternary!"
    
    print("✅ BitLinear tests passed successfully!")


if __name__ == "__main__":
    test_bitlinear()

