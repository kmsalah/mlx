"""Convert EAGLE-3 PyTorch checkpoint to MLX format.

Downloads the EAGLE-3 draft head weights from HuggingFace and converts
them to MLX safetensors format. Also extracts the config and vocabulary
mapping tensors (d2t, t2d).

Usage:
    python eagle_convert.py [--model yuhuili/EAGLE3-LLaMA3.1-Instruct-8B] [--output eagle3-mlx]
"""

import argparse
import json
import os
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def download_eagle_checkpoint(model_id: str, cache_dir: str = None) -> Path:
    """Download EAGLE-3 checkpoint from HuggingFace."""
    from huggingface_hub import hf_hub_download, snapshot_download

    # Download all files from the repo
    local_dir = snapshot_download(
        model_id,
        cache_dir=cache_dir,
        allow_patterns=["*.bin", "*.json", "*.safetensors", "*.txt"],
    )
    return Path(local_dir)


def convert_torch_to_mlx(checkpoint_dir: Path, output_dir: Path):
    """Convert PyTorch EAGLE-3 weights to MLX safetensors."""
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)

    # Find the checkpoint file
    bin_files = list(checkpoint_dir.glob("*.bin"))
    safetensor_files = list(checkpoint_dir.glob("*.safetensors"))

    if safetensor_files:
        from safetensors.torch import load_file
        state_dict = load_file(str(safetensor_files[0]))
    elif bin_files:
        state_dict = torch.load(str(bin_files[0]), map_location="cpu", weights_only=False)
    else:
        raise FileNotFoundError(f"No .bin or .safetensors files found in {checkpoint_dir}")

    print(f"Loaded {len(state_dict)} weight tensors")

    # Convert to MLX arrays
    mlx_weights = {}
    vocab_data = {}

    for key, tensor in sorted(state_dict.items()):
        np_array = tensor.numpy() if tensor.dtype != torch.bfloat16 else tensor.float().numpy()

        if key in ("d2t", "t2d"):
            # Save vocab mapping separately
            vocab_data[key] = np_array
            # Also include in weights for loading
            mlx_weights[key] = mx.array(np_array)
        else:
            # Convert to float16 for model weights
            if np_array.dtype in (np.float32, np.float64):
                np_array = np_array.astype(np.float16)
            mlx_weights[key] = mx.array(np_array)

        print(f"  {key:50s} {str(mlx_weights[key].shape):30s} {mlx_weights[key].dtype}")

    # Save weights
    weights_path = output_dir / "weights.safetensors"
    mx.save_safetensors(str(weights_path), mlx_weights)
    print(f"\nSaved weights to {weights_path}")

    # Save config
    config = {
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "draft_vocab_size": int(mlx_weights["lm_head.weight"].shape[0]),
        "target_vocab_size": int(mlx_weights["t2d"].shape[0]),
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "hidden_state_layers": [2, 16, 29],
    }

    # Try to read config from checkpoint dir
    config_path = checkpoint_dir / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            original_config = json.load(f)
        # Override with values from original config if available
        for key in ["hidden_size", "intermediate_size", "num_attention_heads",
                     "num_key_value_heads", "rms_norm_eps", "rope_theta"]:
            if key in original_config:
                config[key] = original_config[key]
        if "hidden_state_layers" in original_config:
            config["hidden_state_layers"] = original_config["hidden_state_layers"]

    config_out = output_dir / "config.json"
    with open(config_out, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved config to {config_out}")

    return config


def load_eagle_weights(model_dir: str):
    """Load converted MLX EAGLE-3 weights and config.

    Args:
        model_dir: Path to directory with weights.safetensors and config.json

    Returns:
        weights: dict of MLX arrays
        config: dict with model configuration
    """
    model_path = Path(model_dir)
    weights = mx.load(str(model_path / "weights.safetensors"))
    with open(model_path / "config.json") as f:
        config = json.load(f)
    return weights, config


def main():
    parser = argparse.ArgumentParser(description="Convert EAGLE-3 checkpoint to MLX")
    parser.add_argument(
        "--model",
        type=str,
        default="yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
        help="HuggingFace model ID",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eagle3-mlx",
        help="Output directory for MLX weights",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Local checkpoint directory (skip download)",
    )
    args = parser.parse_args()

    if args.checkpoint_dir:
        checkpoint_dir = Path(args.checkpoint_dir)
    else:
        print(f"Downloading {args.model}...")
        checkpoint_dir = download_eagle_checkpoint(args.model)

    print(f"Converting from {checkpoint_dir}...")
    config = convert_torch_to_mlx(checkpoint_dir, Path(args.output))
    print(f"\nDone! Config: {json.dumps(config, indent=2)}")


if __name__ == "__main__":
    main()
