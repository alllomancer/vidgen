#!/usr/bin/env python3
"""Quick inspection of user_snofs_v2 LoRA in S3."""

import boto3
import json
import tempfile
import sys

def main():
    print("="*70)
    print("Inspecting user_snofs_v2 LoRA from S3")
    print("="*70 + "\n")
    
    # Initialize S3 client
    s3 = boto3.client('s3')
    
    # Try to find the LoRA
    bucket_candidates = [
        'ai-video-production',
        'ai-video-worker-api',
    ]
    
    for bucket in bucket_candidates:
        print(f"Checking bucket: {bucket}")
        
        for path in [
            'loras/user-snofs-v2/v1/krea2.safetensors',
            'loras/user-snofs-v2/current/krea2.safetensors',
            'models/loras/user-snofs-v2/snofs_v2_krea2.safetensors',
        ]:
            try:
                response = s3.head_object(Bucket=bucket, Key=path)
                print(f"  ✅ Found at: {path}")
                print(f"     Size: {response['ContentLength']} bytes")
                
                # Download and inspect
                with tempfile.NamedTemporaryFile(suffix='.safetensors', delete=False) as tmp:
                    s3.download_file(bucket, path, tmp.name)
                    
                    with open(tmp.name, 'rb') as f:
                        header_size = int.from_bytes(f.read(8), 'little')
                        header_json = f.read(header_size).decode('utf-8')
                        header = json.loads(header_json)
                    
                    keys = [k for k in header if k != '__metadata__']
                    print(f"\n  Total tensors: {len(keys)}\n")
                    
                    # Check format
                    has_lokr = any('lokr_' in k.lower() or 'okr_' in k.lower() 
                                   for k in keys)
                    has_lycoris = any(k.startswith('lya_') or k.startswith('lyc_') 
                                     for k in keys)
                    
                    print(f"  LoKr format: {'✅ YES' if has_lokr else '❌ NO'}")
                    print(f"  LyCORIS format: {'✅ YES' if has_lycoris else '❌ NO'}\n")
                    
                    if has_lokr or has_lycoris:
                        print("  Sample LoKr/LyCORIS keys:")
                        lokr_keys = [k for k in keys 
                                    if any(m in k.lower() for m in ['lokr_', 'okr_', 'lya_', 'lyc_'])]
                        for key in lokr_keys[:5]:
                            shape = header[key].get('shape', [])
                            print(f"    {key}: {shape}")
                        
                        print("\n  ✅ Will need conversion to standard LoRA format")
                    else:
                        print("  ✅ Already in standard format - no conversion needed")
                    
                    break
                
            except s3.exceptions.NoSuchKey:
                continue
            except Exception as e:
                if 'ExpiredToken' in str(e):
                    print(f"  ❌ Expired credentials")
                else:
                    print(f"  ⚠️  Error: {e}")
            
        print()

if __name__ == '__main__':
    main()
