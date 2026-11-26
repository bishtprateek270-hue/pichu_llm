"""Comprehensive unit tests for Pichu LLM Architecture and Checkpointing."""

import os
import tempfile
import torch
from pichu.config import PichuConfig
from pichu.model import PichuForCausalLM


def test_pichu_architecture_and_checkpointing():
    print("\n⚡ Testing Pichu LLM Architecture & Checkpointing...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Target Device: {device}")

    # Use a compact 4-layer config for quick unit testing (3 SSM layers + 1 Attention layer)
    test_config = PichuConfig(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        ssm_ratio=3,
        sliding_window=64,
        max_position_embeddings=512,
        ssm_d_state=8,
        ssm_d_conv=4,
        ssm_expand=2,
    )

    model = PichuForCausalLM(test_config).to(device)
    print(f"Test Model Total Parameters: {model.get_num_params():,}")

    batch_size = 2
    seq_len = 16
    input_ids = torch.randint(0, test_config.vocab_size, (batch_size, seq_len), device=device)
    labels = input_ids.clone()

    # 1. Forward Pass & Loss Computation
    outputs = model(input_ids=input_ids, labels=labels)
    loss = outputs["loss"]
    logits = outputs["logits"]

    assert loss is not None, "Loss should not be None when labels are provided!"
    assert logits.shape == (batch_size, seq_len, test_config.vocab_size), f"Logits shape mismatch: {logits.shape}"
    print(f"✅ Initial Forward Pass Loss: {loss.item():.4f}")

    # 2. Backward Pass & Gradient Flow
    loss.backward()
    grad_count = sum(1 for p in model.parameters() if p.grad is not None)
    total_params = sum(1 for p in model.parameters())
    print(f"✅ Gradients verified on {grad_count}/{total_params} parameter tensors.")
    assert grad_count == total_params, "Some parameters did not receive gradients!"

    # 3. Checkpoint Saving & Resumption Test
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.step()

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = os.path.join(tmp_dir, "pichu_test_step_100.pt")
        
        # Save checkpoint
        model.save_checkpoint(
            filepath=ckpt_path,
            optimizer=optimizer,
            step=100,
            tokens_seen=3200,
            loss=loss.item(),
        )
        assert os.path.exists(ckpt_path), "Checkpoint file was not created!"

        # Create a fresh model instance and restore from checkpoint
        new_model = PichuForCausalLM(test_config).to(device)
        new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-3)
        metadata = new_model.load_checkpoint(ckpt_path, optimizer=new_optimizer, map_location=device)

        assert metadata["step"] == 100
        assert metadata["tokens_seen"] == 3200

        # Verify that restored model produces IDENTICAL logits
        with torch.no_grad():
            orig_logits = model(input_ids)["logits"]
            restored_logits = new_model(input_ids)["logits"]
            diff = (orig_logits - restored_logits).abs().max().item()
            print(f"Max absolute logit difference after restoration: {diff:.6e}")
            assert diff < 1e-5, "Restored model logits do not match original model!"
        print("✅ Checkpoint Save & Restore passed with perfect numerical fidelity!")

    # 4. Autoregressive Generation Test
    prompt = torch.tensor([[10, 20, 30]], device=device)
    generated = model.generate(prompt, max_new_tokens=10, temperature=0.7)
    assert generated.shape == (1, 13), f"Generated sequence shape mismatch: {generated.shape}"
    print(f"✅ Generation output shape: {generated.shape}")
    print("🎉 All Phase 2 Architecture & Checkpointing tests PASSED!")


if __name__ == "__main__":
    test_pichu_architecture_and_checkpointing()

