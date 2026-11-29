#!/usr/bin/env python3
"""Download, convert, and re-upload user_snofs_v2 LoRA."""

import os
import sys
import json
import tempfile
import boto3
from datetime import datetime

# Add project root to path for imports
sys.path.insert(0, '/Users/dani.yelovitch/Documents/private/myproject/cli')

def main():
    bucket = os.environ.get('BUCKET', '')
    if not bucket:
        print("ERROR: BUCKET environment variable not set")
        sys.exit(1)
    
    lora_name = 'user_snofs_v2'
    model_type = 'krea2'
    version = 1
    
    # Construct S3 key (following the same pattern as the API handler)
    s3_key = f"loras/{lora_name}/v{version}/{model_type}.safetensors"
    
    print("="*70)
    print(f"Converting {lora_name} LoRA from LoKr to standard format")
    print("="*70)
    
    print(f"\n📦 S3 bucket: {bucket}")
    print(f"📁 Current location: s3://{bucket}/{s3_key}")
    
    # Step 1: Download from S3
    print(f"\n⬇️  Downloading from S3...")
    
    s3 = boto3.client('s3')
    
    try:
        response = s3.head_object(Bucket=bucket, Key=s3_key)
        size_bytes = response['ContentLength']
        print(f"   Current size: {size_bytes / (1024**2):.2f} MB")
        
        # Download to temp file
        with tempfile.NamedTemporaryFile(suffix='.safetensors', delete=False) as tmp:
            input_path = tmp.name
        
        s3.download_file(bucket, s3_key, input_path)
        print(f"   Downloaded to: {input_path}")
        
    except Exception as e:
        print(f"❌ Error downloading from S3: {e}")
        sys.exit(1)
    
    # Step 2: Inspect LoRA format
    print(f"\n🔍 Inspecting LoRA format...")
    
    try:
        with open(input_path, 'rb') as f:
            header_size = int.from_bytes(f.read(8), 'little')
            header_json = f.read(header_size).decode('utf-8')
            header = json.loads(header_json)
        
        keys = [k for k in header if k != '__metadata__']
        
        print(f"   Total tensors: {len(keys)}")
        
        # Check for LoKr format
        has_lokr = any("lokr_" in k.lower() or "okr_" in k.lower() 
                       for k in keys)
        has_lycoris = any(k.startswith("lya_") or k.startswith("lyc_") 
                         for k in keys)
        
        print(f"\n   Format detection:")
        print(f"     LoKr format: {'✅' if has_lokr else '❌'}")
        print(f"     LyCORIS format: {'✅' if has_lycoris else '❌'}")
        
        if has_lokr or has_lycoris:
            print(f"\n   📋 Sample LoKr/LyCORIS keys:")
            lokr_keys = [k for k in keys if any(m in k.lower() 
                         for m in ["lokr_", "okr_", "lya_", "lyc_"])]
            for key in lokr_keys[:5]:
                shape = header[key].get('shape', [])
                print(f"     {key}: {shape}")
        else:
            print(f"\n   ✅ Already in standard format!")
            print("   No conversion needed.")
            
    except Exception as e:
        print(f"❌ Error inspecting LoRA: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Step 3: Convert if needed
    print(f"\n🔄 Running conversion...")
    
    output_path = input_path.replace('.safetensors', '_converted.safetensors')
    
    try:
        from lora_convert import convert_lora
        
        success = convert_lora(input_path, output_path)
        
        if not success:
            print("❌ Conversion failed!")
            sys.exit(1)
        
    except Exception as e:
        print(f"❌ Conversion error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Step 4: Verify conversion
    print(f"\n✅ Verifying converted LoRA...")
    
    try:
        with open(output_path, 'rb') as f:
            header_size = int.from_bytes(f.read(8), 'little')
            header_json = f.read(header_size).decode('utf-8')
            header = json.loads(header_json)
        
        keys = [k for k in header if k != '__metadata__']
        
        print(f"   Total tensors: {len(keys)}")
        print(f"   Output size: {os.path.getsize(output_path) / (1024**2):.2f} MB")
        
        # Check for standard LoRA format
        has_standard = any("lora_down" in k.lower() or "lora_up" in k.lower() 
                          for k in keys)
        
        print(f"\n   Output format:")
        print(f"     Standard LoRA: {'✅' if has_standard else '❌'}")
        
        if has_standard:
            std_keys = [k for k in keys if "lora_down" in k.lower() or "lora_up" in k.lower()]
            print(f"\n   Sample standard LoRA keys:")
            for key in std_keys[:5]:
                shape = header[key].get('shape', [])
                print(f"     {key}: {shape}")
        
    except Exception as e:
        print(f"❌ Error verifying output: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Step 5: Upload converted version to S3
    print(f"\n⬆️  Uploading converted LoRA to S3...")
    
    try:
        s3.upload_file(output_path, bucket, s3_key)
        print(f"   Uploaded to: s3://{bucket}/{s3_key}")
        
        # Verify upload
        response = s3.head_object(Bucket=bucket, Key=s3_key)
        new_size = response['ContentLength']
        print(f"   New size: {new_size / (1024**2):.2f} MB")
        print(f"\n✅ Conversion complete!")
        print(f"\n📋 Next steps:")
        print(f"   1. Test with a photos generation job")
        print(f"   2. If it fails, check worker logs: GET /api/worker/logs")
        
    except Exception as e:
        print(f"❌ Error uploading to S3: {e}")
        sys.exit(1)
    
    # Cleanup
    try:
        if os.path.exists(input_path):
            os.unlink(input_path)
        if os.path.exists(output_path):
            os.rename(output_path, output_path.replace('_converted', ''))
    except:
        pass
    
    print(f"\n{'='*70}")

if __name__ == "__main__":
    main()
