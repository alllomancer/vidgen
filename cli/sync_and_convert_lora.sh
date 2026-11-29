#!/bin/bash
# Sync and convert user_snofs_v2 LoRA from S3

set -e

PROJECT_ROOT="/Users/dani.yelovitch/Documents/private/myproject"
cd "$PROJECT_ROOT"

echo "=========================================="
echo "LoRA Sync & Conversion Script"
echo "=========================================="

# Check if we can access S3
echo -e "\n1. Checking AWS credentials..."
if aws sts get-caller-identity 2>/dev/null; then
    echo "✅ AWS credentials valid"
else
    echo "❌ No AWS credentials found"
    echo "   Run: aws configure (or use existing session)"
    exit 1
fi

# Get bucket name
echo -e "\n2. Getting bucket name..."
BUCKET=$(grep "BUCKET.*=.*aws_s3_bucket.data.id" terraform/api.tf | cut -d'=' -f2 | tr -d ' "')
echo "   Bucket: $BUCKET"

# Find user_snofs_v2 in S3
echo -e "\n3. Locating user_snofs_v2 LoRA..."
S3_KEY="loras/user-snofs-v2/v1/krea2.safetensors"

if aws s3 ls "s3://$BUCKET/$S3_KEY" 2>/dev/null; then
    echo "✅ Found LoRA at $S3_KEY"
else
    echo "❌ Not found, trying alternative paths..."
    
    # Try different naming patterns
    for PATH in \
        "loras/user-snofs-v2/v1/krea-2.safetensors" \
        "loras/user-snofs-v2/current/krea2.safetensors" \
        "models/loras/user-snofs-v2/snofs_v2_krea2.safetensors"; do
        if aws s3 ls "s3://$BUCKET/$PATH" 2>/dev/null; then
            S3_KEY="$PATH"
            echo "✅ Found at: $S3_KEY"
            break
        fi
    done
    
    if [ -z "$S3_KEY" ]; then
        echo "❌ Could not find user_snofs_v2 in S3"
        exit 1
    fi
fi

# Download the file
echo -e "\n4. Downloading LoRA from S3..."
DOWNLOAD_DIR=$(mktemp -d)
DOWNLOAD_FILE="$DOWNLOAD_DIR/user_snofs_v2.safetensors"

set +e  # Don't exit on error yet
aws s3 cp "s3://$BUCKET/$S3_KEY" "$DOWNLOAD_FILE" 2>&1
if [ $? -ne 0 ]; then
    echo "   ⚠️  Could not download from S3 - check AWS credentials"
    rm -rf "$DOWNLOAD_DIR"
    exit 1
fi
set -e

# Ensure file was downloaded
if [ ! -f "$DOWNLOAD_FILE" ]; then
    echo "   ❌ Download failed - no file created"
    rm -rf "$DOWNLOAD_DIR"
    exit 1
fi

FILE_SIZE=$(stat -f%z "$DOWNLOAD_FILE" 2>/dev/null || stat -c%s "$DOWNLOAD_FILE")
echo "   Downloaded: ${FILE_SIZE} bytes ($(echo "scale=2; $FILE_SIZE/1024/1024" | bc) MB)"

# Inspect LoRA format
echo -e "\n5. Inspecting LoRA format..."
python3 << 'PYTHON_SCRIPT'
import json
import sys

try:
    with open("$DOWNLOAD_FILE", "rb") as f:
        header_size = int.from_bytes(f.read(8), "little")
        header_json = f.read(header_size).decode("utf-8")
        header = json.loads(header_json)
    
    keys = [k for k in header if k != "__metadata__"]
    print(f"   Total tensors: {len(keys)}")
    
    # Check for LoKr format
    has_lokr = any("lokr_" in k.lower() or "okr_" in k.lower() 
                   for k in keys)
    has_lycoris = any(k.startswith("lya_") or k.startswith("lyc_") 
                     for k in keys)
    
    print(f"\n   Format detection:")
    print(f"     LoKr format: {'✅ YES' if has_lokr else '❌ NO'}")
    print(f"     LyCORIS format: {'✅ YES' if has_lycoris else '❌ NO'}")
    
    if has_lokr or has_lycoris:
        print(f"\n   Sample LoKr/LyCORIS keys:")
        lokr_keys = [k for k in keys if any(m in k.lower() 
                     for m in ["lokr_", "okr_", "lya_", "lyc_"])][:5]
        for key in lokr_keys:
            shape = header[key].get("shape", [])
            print(f"     {key}: {shape}")
        
        print("\n   🔄 This LoRA will be converted to standard format!")
    else:
        print("\n   ✅ Already in standard format")
    
except Exception as e:
    print(f"   ❌ Error: {e}")
    sys.exit(1)
PYTHON_SCRIPT

# Upload to S3 (original location - will use the automatic conversion API)
echo -e "\n6. Uploading for testing..."
echo "   The upload endpoint at PUT /loras/user-snofs-v2/current"
echo "   will automatically detect and convert LoKr format."

echo ""
echo "=========================================="
echo "Next steps:"
echo "=========================================="
echo "1. Upload the converted file via API:"
echo "   curl -X PUT https://api.yoursite.com/loras/user-snofs-v2/current \\"
echo "     -H 'Content-Type: application/json' \\"
echo "     -d '{\"version\": 2}'"
echo ""
echo "2. Test with a photos generation job"
echo "3. Check worker logs if it fails: curl GET https://api.yoursite.com/api/worker/logs?lines=100"
echo ""
echo "=========================================="

# Cleanup
rm -rf "$DOWNLOAD_DIR"
