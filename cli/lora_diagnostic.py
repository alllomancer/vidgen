#!/usr/bin/env python3
"""LoRA diagnostic tool for debugging upload failures.

This script helps you diagnose why LoRAs fail server validation before uploading.
Run: python lora_diagnostic.py inspect /path/to/file.safetensors
     python lora_diagnostic.py train-check /path/to/training/output
"""

import os
import sys
import json
import argparse
import struct


def read_safetensors_header(path):
    """Read the safetensors header from a file."""
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 2 <= n <= 100 * 1024 ** 2:
                return None, "Invalid header size"
            header = json.loads(f.read(n))
        if not isinstance(header, dict):
            return None, "Header is not a dict"
        return header, None
    except Exception as e:
        return None, f"Cannot read file: {e}"


def inspect_lora(path):
    """Inspect a LoRA file and show diagnostic information."""
    print(f"\n{'='*70}")
    print(f"LoRA Diagnostic Tool - {path}")
    print(f"{'='*70}")
    
    if not os.path.exists(path):
        print(f"ERROR: File '{path}' does not exist")
        return None
    
    header, error = read_safetensors_header(path)
    if error:
        print(f"ERROR: {error}")
        return None
    
    keys = [k for k in header if k != "__metadata__"]
    
    # Check for LoRA weights
    lora_keys = [k for k in keys 
                 if any(marker in k.lower() for marker in ['lora_a', 'lora_b', 'lora_down', 'lora_up'])]
    
    print(f"\n📊 File Info:")
    print(f"   Size: {os.path.getsize(path) / (1024**2):.1f} MB")
    print(f"   Total tensors: {len(keys)}")
    print(f"   LoRA weight tensors: {len(lora_keys)}")
    
    if not lora_keys:
        print(f"\n❌ CRITICAL ERROR: No LoRA weights found!")
        print(f"   Possible causes:")
        print(f"   1. This is a FULL CHECKPOINT, not a LoRA (check training output path)")
        print(f"   2. Training failed or didn't complete")
        print(f"   3. Wrong file type - you may need to extract from a .safetensors index file")
        
        # Check if this looks like a full checkpoint
        model_markers = ['unet.', 'text_model.', 'model.diffusion_model']
        full_checkpoint_keys = [k for k in keys if any(k.startswith(m) for m in model_markers)]
        
        if full_checkpoint_keys:
            print(f"\n⚠️  This appears to be a FULL MODEL CHECKPOINT")
            print(f"   It has {len(full_checkpoint_keys)} non-LoRA tensors")
            print(f"   Examples: {full_checkpoint_keys[:3]}")
            print(f"\n   SOLUTION: Look for the actual LoRA output file:")
            print(f"   - Training should produce 't2v_low_r0.safetensors' and/or 't2v_high_r0.safetensors'")
            print(f"   - Check your training output directory (usually called 'out/')")
            print(f"   - Or check if you have a 'model_index.json' that needs to be processed")
        else:
            print(f"\n   SOLUTION: This file format is not recognized as a LoRA or checkpoint.")
        
        return {
            "path": path,
            "success": False,
            "has_lora_weights": False,
            "loose_tensors": len(keys)
        }
    
    print(f"\n✅ Has LoRA weights!")
    print(f"   Sample LoRA keys:")
    for k in lora_keys[:5]:
        shape = header.get(k, {}).get("shape", [])
        dtype = header.get(k, {}).get("dtype", "unknown")
        print(f"     {k}: {shape} ({dtype})")
    
    # Check dimensions
    dims = set()
    dtype_counts = {}
    for k in lora_keys:
        shape = header[k].get("shape", [])
        if shape and len(shape) >= 2:
            dims.add(shape[1])  # embedding dimension
        dtype = str(header[k].get("dtype", "unknown"))
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
    
    print(f"\n📐 Dimension Analysis:")
    print(f"   Embedding dimensions: {sorted(set(d for d in dims if d > 0))}")
    print(f"   Dtypes: {', '.join(f'{dt}: {cnt}' for dt, cnt in dtype_counts.items())}")
    
    # Check Wan 14B (5120) and Krea 2 (6144)
    has_5120 = 5120 in dims
    has_6144 = 6144 in dims
    
    print(f"\n🎯 Model Compatibility:")
    print(f"   Wan 14B (requires 5120-dim): {'✅' if has_5120 else '❌'}")
    print(f"   Krea 2 (requires 6144-dim): {'✅' if has_6144 else '❌'}")
    
    # Check for other model markers
    other_markers = {
        "diffusers": ["unet", "text_encoder"],
        "sd_xl": ["double_blocks", "single_blocks"],
        "flux": ["joint_blocks", "input_blocks"],
    }
    
    detected_other = []
    for model, markers in other_markers.items():
        if any(marker in str(keys) for marker in markers):
            detected_other.append(model)
    
    if detected_other:
        print(f"\n⚠️  Detected as other model type: {', '.join(detected_other)}")
        print(f"   This LoRA is NOT compatible with Wan or Krea")
    
    # Check metadata
    metadata = header.get("__metadata__", {})
    if metadata:
        print(f"\n📝 Metadata:")
        for k, v in list(metadata.items())[:5]:
            print(f"   {k}: {v}")
    
    # Overall assessment
    print(f"\n{'='*70}")
    print(f"🔍 ASSESSMENT:")
    if has_5120:
        print(f"✅ This is a VALID Wan 14B LoRA - should upload successfully")
    elif has_6144:
        print(f"✅ This is a VALID Krea 2 LoRA - should upload successfully")
    else:
        print(f"❌ WARNING: Missing required dimensions for Wan (5120) or Krea (6144)")
        print(f"   This will fail server validation!")
    print(f"{'='*70}\n")
    
    return {
        "path": path,
        "success": True,
        "has_lora_weights": True,
        "loRA_count": len(lora_keys),
        "dims": list(dims),
        "has_5120": has_5120,
        "has_6144": has_6144,
        "other_models": detected_other
    }


def check_training_output(path):
    """Check a training output directory for proper LoRA files."""
    print(f"\n{'='*70}")
    print(f"Training Output Checker: {path}")
    print(f"{'='*70}")
    
    if not os.path.exists(path):
        print(f"ERROR: Directory '{path}' does not exist")
        return
    
    files = os.listdir(path)
    print(f"\nFiles in directory: {len(files)} total")
    
    # Look for LoRA files
    lora_patterns = ["t2v_low", "t2v_high", "lora", "r0"]
    lora_files = [f for f in files if any(p in f.lower() for p in lora_patterns) and f.endswith(".safetensors")]
    
    print(f"Potential LoRA files: {len(lora_files)}")
    for f in lora_files:
        size = os.path.getsize(os.path.join(path, f))
        print(f"  - {f}: {size / (1024**2):.1f} MB")
    
    # Look for model_index.json or other config files
    config_files = [f for f in files if f.endswith((".json", ".yaml", ".toml"))]
    if config_files:
        print(f"\nConfig files found:")
        for f in config_files:
            print(f"  - {f}")
    
    # Look for checkpoints or full model outputs
    checkpoint_patterns = ["diffusion_model", "unet", "model_0"]
    checkpoints = [f for f in files if any(p in f.lower() for p in checkpoint_patterns)]
    
    if len(checkpoints) > 0 and len(lora_files) == 0:
        print(f"\n⚠️  WARNING: Found checkpoint-like files but NO LoRA files!")
        print(f"   This suggests training may have failed or saved to wrong path.")
        print(f"   Checkpoint examples:")
        for c in checkpoints[:5]:
            print(f"     - {c}")
    
    # Look for error logs
    log_files = [f for f in files if f.endswith(".log")]
    if log_files:
        print(f"\nLog files found:")
        for f in log_files[:3]:
            size = os.path.getsize(os.path.join(path, f))
            print(f"  - {f}: {size} bytes")
    
    print(f"\n{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description="LoRA diagnostic tool")
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # inspect command
    inspect_parser = subparsers.add_parser("inspect", help="Inspect a LoRA file")
    inspect_parser.add_argument("file", help=".safetensors LoRA file path")
    
    # train-check command
    check_parser = subparsers.add_parser("train-check", help="Check training output directory")
    check_parser.add_argument("directory", help="Training output directory path")
    
    args = parser.parse_args()
    
    if args.command == "inspect":
        inspect_lora(args.file)
    elif args.command == "train-check":
        check_training_output(args.directory)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
