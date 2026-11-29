# LoRA Conversion Tool

## Overview

This tool converts LyCORIS/LoKr format LoRAs to standard PEFT LoRA format that Krea 2 Turbo and Wan 14B can load.

## Problem

Some LoRAs (like `user_snofs_v2`) are trained using the **LyCORIS/LoKr backend** which produces weights with keys like:
- `lokr_w1`, `lokr_w2` (LoKr format)
- `lya_down`, `lya_up` (LyCORIS format)

Krea 2 Turbo's diffusers implementation only accepts standard LoRA format with keys:
- `lora_down.weight`
- `lora_up.weight`

## Solution

The conversion script automatically detects and converts LoKr/LyCORIS format to standard LoRA before upload.

## Usage

### Automatic (Recommended)

When you upload a LoRA via the API (`PUT /loras/{name}/current`), it will:
1. Detect if the LoRA is in LoKr/LyCORIS format
2. Automatically convert it to standard LoRA format
3. Upload the converted version

No manual intervention needed!

### Manual Conversion

If you want to test conversion locally before uploading:

```bash
# Install dependencies
pip install diffusers safetensors torch transformers

# Convert a LoRA file
python cli/lora_convert.py user_snofs_v2_lokr.safetensors user_snofs_v2_converted.safetensors

# Verify the conversion
python cli/lora_diagnostic.py inspect user_snofs_v2_converted.safetensors
```

## Workflow

1. **Upload your LoRA** (e.g., `user_snofs_v2`) via:
   ```bash
   curl -X PUT https://api.yoursite.com/loras/user-snofs-v2/current \
     -H "Content-Type: application/json" \
     -d '{"version": 1}'
   ```

2. **The system will automatically detect** if it's LoKr format and convert it.

3. **Test with a photos generation job** to verify it works.

## Troubleshooting

### "LoRAs could not be loaded" Error

If you still see the error after uploading:
1. Check the worker logs: `GET /api/worker/logs`
2. Verify the conversion worked by checking that the LoRA has `lora_down.weight` and `lora_up.weight` keys
3. The conversion script prints debug info showing what was converted

### Conversion Fails

If conversion fails:
- The file may not be a valid LoRA (check it's actually a LoRA, not a full checkpoint)
- The LyCORIS format may have incomplete pairs (w1 without w2 or vice versa)
- Try re-training with standard PEFT backend instead

## Technical Details

The conversion:
1. Groups weights by target module name
2. Maps `lokr_w1` → `lora_down.weight`, `lokr_w2` → `lora_up.weight`
3. Preserves metadata and non-LoRA tensors
4. Writes output in standard .safetensors format

This preserves the learned weights while making them compatible with diffusers' `load_lora_weights()` function.
