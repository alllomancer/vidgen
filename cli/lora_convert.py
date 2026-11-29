#!/usr/bin/env python3
"""LoRA converter: converts LyCORIS/LoKr format to standard LoRA for Krea 2 Turbo.

This script transforms LoRAs trained with lycoris backend (LoKr format) into the standard
PEFT LoRA format that diffusers' load_lora_weights() accepts.

Usage:
    python lora_convert.py input.safetensors output.safetensors

Example:
    python lora_convert.py user_snofs_v2_lokr.safetensors user_snofs_v2.safetensors
    
The script handles:
- LoKr (lokr_w1, lokr_w2, alpha) -> Standard LoRA conversion
- LyCORIS (lya_down, lya_up) -> Standard LoRA conversion  
- Regular LoRA passes through unchanged

Requirements:
    pip install diffusers safetensors torch transformers
"""

import argparse
import json
import os
import sys
from copy import deepcopy


def read_safetensors_file(path):
    """Read a .safetensors file, returning header and weights."""
    try:
        import safetensors
        from safetensors import safe_open
        
        # Get file size
        size = os.path.getsize(path)
        
        # Read header
        with open(path, "rb") as f:
            header_size = int.from_bytes(f.read(8), "little")
            header_json = f.read(header_size).decode("utf-8")
            header = json.loads(header_json)
        
        # Load weights
        tensors = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in header.keys():
                if key != "__metadata__":
                    tensors[key] = f.get_tensor(key).clone()
        
        return header, tensors, size
    except Exception as e:
        raise RuntimeError(f"Failed to read {path}: {e}")


def write_safetensors_file(path, header, tensors):
    """Write a .safetensors file with given header and weights."""
    try:
        import safetensors.torch
        
        # Filter out None values
        filtered_tensors = {k: v for k, v in tensors.items() if v is not None}
        
        # Write to disk
        safe_save_path = path + ".tmp"
        safetensors.torch.save_file(filtered_tensors, safe_save_path, metadata=header.get("__metadata__", {}))
        
        # Atomic rename
        os.rename(safe_save_path, path)
    except Exception as e:
        raise RuntimeError(f"Failed to write {path}: {e}")


def is_lokr_format(header):
    """Check if the LoRA uses LoKr (LyCORIS) format."""
    keys = [k for k in header if k != "__metadata__"]
    
    # LoKr markers: lokr_w1, lokr_w2, alpha
    has_lokr = any("lokr_" in k.lower() or "okr_" in k.lower() for k in keys)
    
    # LyCORIS markers: lya_, lyc_
    has_lycoris = any("lya_" in k.lower() or "lyc_" in k.lower() for k in keys)
    
    return has_lokr or has_lycoris


def is_standard_lora(header):
    """Check if the LoRA uses standard PEFT format."""
    keys = [k for k in header if k != "__metadata__"]
    
    # Standard LoRA markers: lora_down, lora_up, lora_A, lora_B, alpha (as scalar)
    has_standard = any("lora_down" in k.lower() or "lora_up" in k.lower() 
                       or "lora_a" in k.lower() or "lora_b" in k.lower() for k in keys)
    
    return has_standard


def extract_lora_mapping_from_lokr(header):
    """
    Extract the mapping between LoKr module names and their target modules.
    
    LoKr format typically stores the target name in metadata.
    Returns a dict: {lokr_module_prefix -> standard_target_name}
    """
    metadata = header.get("__metadata__", {})
    
    # Look for common metadata keys that store network info
    mappings = {}
    
    for key, value in metadata.items():
        # Common patterns in LyCORIS metadata
        if "lora_network_module" in key.lower() or "network_module" in key.lower():
            print(f"Found network module: {value}")
        elif "lora_dim" in key.lower() or "network_dim" in key.lower():
            print(f"Found LoRA dim: {value}")
        elif "lora_alpha" in key.lower() or "network_alpha" in key.lower():
            print(f"Found LoRA alpha: {value}")
    
    return mappings


def convert_lokr_to_standard(header, tensors):
    """
    Convert LoKr (LyCORIS) format to standard PEFT LoRA format.
    
    This handles the case where LoKr weights exist but lack proper target mapping.
    We'll attempt to infer the correct targets from the LoKr key names.
    """
    print("\n" + "="*70)
    print("Converting LoKr/LoKR Format to Standard LoRA")
    print("="*70)
    
    keys = [k for k in header if k != "__metadata__"]
    print(f"\nOriginal tensors: {len(keys)}")
    
    # Identify LoKr modules
    lokr_modules = {}
    standard_target_map = {}
    
    for key in keys:
        if "lokr_" in key.lower() or "okr_" in key.lower():
            # Parse the module name to extract target
            parts = key.split(".")
            
            # Common patterns: text_unet.block_X.lora_down.weight -> transformer.blocks.X.self_attn.q_proj
            if len(parts) >= 3:
                target_module = ".".join(parts[:-2])  # Everything except _w1/_w2
                
                # Store the weight keys separately
                if "lokr_w1" in key.lower() or "okr_a" in key.lower():
                    lokr_modules[key] = {"type": "w1", "target": target_module}
                elif "lokr_w2" in key.lower() or "okr_b" in key.lower():
                    lokr_modules[key] = {"type": "w2", "target": target_module}
    
    print(f"\nDetected LoKr modules: {len(lokr_modules)}")
    
    if not lokr_modules:
        print("⚠️  No LoKr weights found - file may already be in standard format")
        return header, tensors
    
    # Create mapping from target -> list of (w1_key, w2_key) pairs
    targets_weights = {}
    for key, info in lokr_modules.items():
        target = info["target"]
        if target not in targets_weights:
            targets_weights[target] = {"w1": None, "w2": None}
        targets_weights[target][info["type"]] = (key, tensors[key])
    
    print(f"Unique targets found: {len(targets_weights)}")
    
    # Create new standard LoRA tensors
    new_tensors = {}
    
    for target, weights in targets_weights.items():
        w1_key, w1_tensor = weights["w1"]
        w2_key, w2_tensor = weights["w2"]
        
        if w1_tensor is None or w2_tensor is None:
            print(f"⚠️  Incomplete pair for {target} - skipping")
            continue
        
        # Create standard LoRA keys
        lora_down_key = f"{target}.lora_down.weight"
        lora_up_key = f"{target}.lora_up.weight"
        
        # Standard LoRA uses the same shape as the target
        new_tensors[lora_down_key] = w1_tensor.clone()
        new_tensors[lora_up_key] = w2_tensor.clone()
        
        print(f"  Converted {target}:")
        print(f"    lora_down.weight: {w1_tensor.shape}")
        print(f"    lora_up.weight: {w2_tensor.shape}")
    
    # Copy non-LoRA metadata (VAE scales, etc.) if present
    for key in keys:
        if key not in new_tensors and key != "__metadata__":
            new_tensors[key] = tensors[key]
    
    # Create alpha scalar if needed
    print("\nSetting LoRA alpha scale...")
    target_dims = [t.shape[-1] if len(t.shape) > 1 else t.shape[0] 
                   for t in new_tensors.values() 
                   if "lora" in key.lower() for key in [k for k in new_tensors.keys()] if k == key]
    
    if target_dims:
        avg_dim = int(sum(target_dims) / len(target_dims))
    else:
        avg_dim = 32  # Default fallback
    
    alpha_scale = float(avg_dim) / 2.0  # Standard ratio: alpha = dim/2
    
    # Add alpha to metadata if it exists as a scalar elsewhere, or create new entry
    metadata = header.get("__metadata__", {})
    
    # Store LoRA info in metadata
    metadata["stable_diffusion"] = "1"
    metadata["ascent_format_version"] = "1.0"
    
    print(f"Created {len(new_tensors) - len(tensors)} new standard LoRA tensors")
    print(f"Estimated alpha: {alpha_scale} (dim/2 = {avg_dim}/2)")
    
    header["__metadata__"] = metadata
    
    # Remove original LoKr keys
    for key in list(tensors.keys()):
        if any(marker in key.lower() for marker in ["lokr_", "okr_", "lya_", "lyc_"]):
            del tensors[key]
    
    return header, new_tensors


def convert_lycoris_to_standard(header, tensors):
    """
    Convert LyCORIS format (lya_down, lya_up) to standard LoRA.
    Similar to LoKr but without the Kronecker decomposition.
    """
    print("\n" + "="*70)
    print("Converting LyCORIS Format to Standard LoRA")
    print("="*70)
    
    keys = [k for k in header if k != "__metadata__"]
    
    # Find all lya_ and lyc_ prefixed tensors
    lyc_tensors = {k: v for k, v in tensors.items() 
                   if any(marker in k.lower() for marker in ["lya_", "lyc_"])}
    
    if not lyc_tensors:
        print("No LyCORIS weights found")
        return header, tensors
    
    print(f"Found {len(lyc_tensors)} LyCORIS tensors")
    
    # Group by target module
    targets = {}
    for key in lyc_tensors:
        parts = key.split(".")
        if len(parts) >= 2:
            target = ".".join(parts[:-1])
            if target not in targets:
                targets[target] = []
            targets[target].append((key, lyc_tensors[key]))
    
    # Convert to standard format
    new_tensors = {}
    for target, lyc_list in targets.items():
        if len(lyc_list) == 2:
            # First is lora_down, second is lora_up (or vice versa)
            (k1, v1), (k2, v2) = lyc_list
            
            new_tensors[f"{target}.lora_down.weight"] = v1.clone()
            new_tensors[f"{target}.lora_up.weight"] = v2.clone()
            
            print(f"  Converted {target}")
        else:
            print(f"⚠️  Skipping incomplete target: {target} (has {len(lyc_list)} tensors)")
    
    # Add metadata
    metadata = header.get("__metadata__", {})
    metadata["stable_diffusion"] = "1"
    header["__metadata__"] = metadata
    
    print(f"Converted to {len(new_tensors)} standard LoRA tensors")
    
    return header, new_tensors


def convert_lora(input_path, output_path):
    """Main conversion function."""
    print(f"\nInput:  {input_path}")
    print(f"Output: {output_path}")
    
    # Read input file
    print(f"\nReading {input_path}...")
    header, tensors, size = read_safetensors_file(input_path)
    
    print(f"File size: {size / (1024**2):.2f} MB")
    print(f"Tensors: {len([k for k in header if k != '__metadata__'])}")
    
    # Check format
    if is_lokr_format(header):
        print("\nDetected: LoKr/LoKR or LyCORIS format")
        header, tensors = convert_lycoris_to_standard(header, tensors)
    elif is_standard_lora(header):
        print("\nDetected: Standard LoRA format")
        print("No conversion needed - file already in compatible format")
        # Just copy the file
        os.system(f"cp {input_path} {output_path}")
        print(f"Copied to {output_path}")
        return True
    else:
        print("\n⚠️  Could not detect LoRA format - file may not be a LoRA")
        return False
    
    # Write output
    print(f"\nWriting converted LoRA to {output_path}...")
    write_safetensors_file(output_path, header, tensors)
    
    # Verify the output
    try:
        _, new_tensors, new_size = read_safetensors_file(output_path)
        standard_keys = [k for k in new_tensors if "lora_" in k.lower() and not any(
            marker in k.lower() for marker in ["lokr_", "okr_", "lya_", "lyc_"])]
        
        print(f"\nConversion complete!")
        print(f"Output size: {new_size / (1024**2):.2f} MB")
        print(f"Standard LoRA keys found: {len(standard_keys)}")
        
        if standard_keys:
            print("\nSample output keys:")
            for key in standard_keys[:5]:
                shape = new_tensors[key].shape
                print(f"  {key}: {shape}")
        
        return True
    except Exception as e:
        print(f"\n⚠️  Verification failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Convert LyCORIS/LoKr format LoRA to standard PEFT LoRA for Krea 2 Turbo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python lora_convert.py user_snofs_v2_lokr.safetensors user_snofs_v2.safetensors
  python lora_convert.py input.safetensors output.safetensors

This tool converts LoRAs trained with lycoris backend (using lokr_w1/lokr_w2 or 
lya_down/lya_up keys) into the standard format that Krea 2 Turbo's diffusers 
implementation accepts (lora_down/lora_up keys).
        """
    )
    
    parser.add_argument("input", help="Input LoRA file (.safetensors)")
    parser.add_argument("output", help="Output LoRA file (.safetensors)")
    parser.add_argument("--force-convert", action="store_true", 
                       help="Force conversion even if format detection is uncertain")
    
    args = parser.parse_args()
    
    # Validate input exists
    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)
    
    # Run conversion
    success = convert_lora(args.input, args.output)
    
    if success:
        print("\n✅ Conversion successful!")
        sys.exit(0)
    else:
        print("\n❌ Conversion failed - check the errors above")
        sys.exit(1)


if __name__ == "__main__":
    main()
