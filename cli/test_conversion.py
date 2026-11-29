#!/usr/bin/env python3
"""Test script to verify LoKR-to-LoRA conversion."""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))


def test_convert(input_path, output_path):
    """Convert a LoRA and report results."""
    
    print("="*70)
    print("Testing LoKr-to-Standard LoRA Conversion")
    print("="*70)
    
    # Step 1: Inspect input file
    print(f"\n📁 Input file: {input_path}")
    
    if not os.path.exists(input_path):
        print(f"❌ Input file not found!")
        return False
    
    try:
        import json
        from safetensors import safe_open
        
        # Read header
        with open(input_path, "rb") as f:
            header_size = int.from_bytes(f.read(8), "little")
            header_json = f.read(header_size).decode("utf-8")
            header = json.loads(header_json)
        
        keys = [k for k in header if k != "__metadata__"]
        
        print(f"  Total tensors: {len(keys)}")
        print(f"  File size: {os.path.getsize(input_path) / (1024**2):.2f} MB")
        
        # Check for LoKr format
        has_lokr = any("lokr_" in k.lower() or "okr_" in k.lower() 
                       for k in keys)
        has_lycoris = any(k.startswith("lya_") or k.startswith("lyc_") 
                         for k in keys)
        
        print(f"\n🔍 Format detection:")
        print(f"  LoKr format detected: {'✅' if has_lokr else '❌'}")
        print(f"  LyCORIS format detected: {'✅' if has_lycoris else '❌'}")
        
        # Sample LoKr keys
        lokr_keys = [k for k in keys if any(m in k.lower() 
                     for m in ["lokr_", "okr_", "lya_", "lyc_"])]
        
        if lokr_keys:
            print(f"\n📋 Sample LoKr/LyCORIS keys:")
            for key in lokr_keys[:5]:
                shape = header[key].get("shape", [])
                print(f"   {key}: {shape}")
        
    except Exception as e:
        print(f"❌ Error inspecting input: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 2: Run conversion
    print(f"\n🔄 Running conversion...")
    
    try:
        from lora_convert import convert_lora
        
        success = convert_lora(input_path, output_path)
        
        if not success:
            print("❌ Conversion failed!")
            return False
        
        # Step 3: Verify output
        print(f"\n✅ Verifying output file...")
        
        with open(output_path, "rb") as f:
            header_size = int.from_bytes(f.read(8), "little")
            header_json = f.read(header_size).decode("utf-8")
            header = json.loads(header_json)
        
        keys = [k for k in header if k != "__metadata__"]
        
        print(f"  Total tensors: {len(keys)}")
        print(f"  File size: {os.path.getsize(output_path) / (1024**2):.2f} MB")
        
        # Check for standard LoRA format
        has_standard = any("lora_down" in k.lower() or "lora_up" in k.lower() 
                          for k in keys)
        
        print(f"\n🔍 Output format:")
        print(f"  Standard LoRA format: {'✅' if has_standard else '❌'}")
        
        # Sample standard keys
        std_keys = [k for k in keys if "lora_down" in k.lower() or "lora_up" in k.lower()]
        
        if std_keys:
            print(f"\n📋 Sample standard LoRA keys:")
            for key in std_keys[:5]:
                shape = header[key].get("shape", [])
                print(f"   {key}: {shape}")
        
        print(f"\n{'='*70}")
        print("✅ Conversion test complete!")
        print(f"Output saved to: {output_path}")
        print("="*70)
        
        return True
        
    except Exception as e:
        print(f"❌ Conversion error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    if len(sys.argv) < 3:
        print("Usage: python test_conversion.py <input.safetensors> <output.safetensors>")
        print("\nExample:")
        print("  python test_conversion.py user_snofs_v2_lokr.safetensors user_snofs_v2_converted.safetensors")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    success = test_convert(input_path, output_path)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
