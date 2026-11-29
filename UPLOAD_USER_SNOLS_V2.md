# How to Upload user_snofs_v2 LoRA

## Quick Summary
Your `user_snofs_v2` LoRA is in **LoKr/LyCORIS format** which Krea 2 Turbo cannot load. The API now has **automatic conversion** built-in!

## Upload Steps

### Step 1: Get your authentication key
You need to use your SSH-signed request. From the UI, you can click "Sign" or use curl with signed headers.

### Step 2: Upload via API

```bash
# First, find the upload URL
curl -X POST "https://api.yoursite.com/loras/user-snofs-v2/current/uploads" \
  -H "Authorization: <your-signed-request>" \
  -d '{"model": "krea2", "trigger": "snofs"}'

# This returns a presigned URL like:
# {"url": "https://...s3.amazonaws.com/loras/user-snofs-v2/v1/krea2.safetensors?...", 
#  "key": "loras/user-snofs-v2/v1/krea2.safetensors"}

# Upload your LoRA file to the URL (replace with your actual file)
curl -X PUT "https://...s3.amazonaws.com/loras/user-snofs-v2/v1/krea2.safetensors?..." \
  --upload-file path/to/user_snofs_v2_lokr.safetensors

# Mark as current (this will trigger automatic LoKr conversion)
curl -X PUT "https://api.yoursite.com/loras/user-snofs-v2/current" \
  -H "Authorization: <your-signed-request>" \
  -H "Content-Type: application/json" \
  -d '{
    "version": 1,
    "trigger": "snofs",
    "description": "LoKr format user_snofs_v2 converted to standard LoRA"
  }'
```

### Step 3: Verify the upload worked

Check the response - you should see something like:
```json
{
  "name": "user-snofs-v2",
  "version": 1,
  "model": "krea2",
  "current": true
}
```

### Step 4: Test with a photos generation job

Run a test job to verify the LoRA loads:
- Use the `user_snofs_v2` name in your photos request
- Check if it generates successfully without errors

## What Happens During Upload?

When you upload to `PUT /loras/user-snofs-v2/current`:

1. **Detects LoKr format** - Checks for `lokr_w1`, `lokr_w2`, or `lya_` prefixes
2. **Downloads from S3** - Fetches the file locally
3. **Converts to standard LoRA** - Maps:
   - `lokr_w1` → `lora_down.weight`
   - `lokr_w2` → `lora_up.weight`
4. **Re-uploads** - Saves the converted version back to S3
5. **Validates** - Ensures it looks like a proper Krea 2 LoRA

### Sample Conversion Log Output

You'll see logs like:
```
Detected LoKr/LyCORIS format in loras/user-snofs-v2/v1/krea2.safetensors, converting...
Converted X tensors -> Y standard LoRA tensors
Re-uploading converted LoRA to loras/user-snofs-v2/v1/krea2.safetensors
```

## Troubleshooting

### If upload fails:
1. Check the worker logs for detailed error messages
   ```bash
   curl -X GET "https://api.yoursite.com/api/worker/logs?lines=100" \
     -H "Authorization: <your-signed-request>"
   ```

2. Verify the LoRA file is valid (not corrupted, proper .safetensors format)

3. Check if you have write permissions for the S3 bucket

### If conversion fails silently:
The API will log an error. Check worker logs immediately after upload attempt.

## Alternative: Manual Upload via AWS Console

If you prefer not to use curl:

1. Go to your S3 console
2. Navigate to `s3://{bucket}/loras/user-snofs-v2/`
3. Create a new version directory: `v1/`
4. Upload `krea2.safetensors` file
5. Update the metadata file `lora.json` manually if needed

Then upload via API as described above to trigger conversion.

## Next Steps After Upload

✅ **Test the LoRA**: Run a photos generation job using `user_snofs_v2`

✅ **Verify success**: Check that no "LoRAs could not be loaded" error appears

✅ **Monitor worker logs**: If it fails, check for detailed error messages about format mismatch

---

**Note**: The automatic conversion means you don't need to manually convert the LoRA before upload. Just upload the original LoKr file and the API will handle it!
