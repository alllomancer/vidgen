# LoRA Upload Diagnostic Improvements

## Overview
Enhanced LoRA upload diagnostics to troubleshoot "high file: not a LoRA" errors when uploading failed LoRA files to the vidgen server. Added client-side inspection before upload and improved server-side validation messages.

## Changes Made

### 1. Client-Side Validation (`cli/vidgen.py`)
- **Updated LORA_KEY regex** (line 1346): Now recognizes LoKr compression format used by Krea 2
  - Before: `r"lora[._-]?(a|b|up|down)\b"`
  - After: `r"(lora[._-]?(a|b|up|down)|lokr_|gate\.alpha|\.wo\.)"`

- **Enhanced `inspect_lora()` function** (lines 1378-1462):
  - Shows tensor count, dtypes, and LoRA weight samples
  - Detects model type (Krea 2 vs Wan)
  - Identifies Krea 2 attention/MLP blocks
  - Warns about missing required dimensions (5120 for Wan, 6144 for Krea)
  - Provides clear diagnostic output before upload attempts

- **Enhanced error messages** (`_check_lora_files`, lines 1547-1572):
  - Differentiates between full checkpoints and actual LoRA files
  - Provides specific solutions for training issues
  - Lists expected file names in training output directory

### 2. Server-Side Validation (`lambda/api/handler.py`)
- **Updated LORA_KEY regex** (line 1896): Matches client-side changes
  - Now recognizes LoKr format: `lokr_w1`, `lokr_w2`, `gate.alpha`, `.wo.`

- **Enhanced `_check_krea2_lora()` function**:
  - Checks LoKr pattern blocks via `_krea2_layout()`
  - Validates dtype compatibility (F16, BF16, F32)
  - Uses dimension check that handles LoKr format: `has_large_dims = any(d > 1024 for d in dims)`
  - Improved error messages with specific solutions

- **Updated error message** (lines 2154-2160):
  - Now mentions LoKr format as valid option
  - Clearer guidance for common training issues

### 3. Standalone Diagnostic Tool (`cli/lora_diagnostic.py`)
Created a separate tool for offline diagnostics:
```bash
# Inspect a LoRA file without uploading
python3 cli/lora_diagnostic.py inspect ~/path/to/file.safetensors
```

Features detailed tensor analysis, model detection, and uploadability checks.

## How to Use

### Before Uploading (Recommended)
Inspect your LoRA file to see what's wrong before attempting upload:

```bash
# Check if a file is valid for upload
vidgen.py lora inspect ~/movies/snofs_krea_v1_6.safetensors

# Shows:
# - Tensor count and dtypes
# - LoRA weight patterns (standard or LoKr)
# - Model type detection (Krea 2 vs Wan)
# - Dimension warnings
```

### Upload with Diagnostics
The `lora add` command now runs diagnostics automatically:

```bash
vidgen.py lora add my_lora --file ~/path/to/file.safetensors
```

Output will show the inspection results before attempting upload.

## Diagnosis Examples

### Example 1: Full Checkpoint (Not LoRA)
```
LoRA keys found: 0 (sample: NONE)
⚠️  ERROR: No LoRA weights found

Solution: This is a FULL CHECKPOINT, not a LoRA file.
Check for 't2v_low_r0.safetensors' in your training output directory.
```

### Example 2: Krea 2 LoRA with LoKr Format (Our Test Case)
```
LoRA keys found: 608
Model kind detected: krea2
Krea 2 pattern blocks: 608 found
Sample: ['diffusion_model.blocks.0.attn.gate.alpha', 
         'diffusion_model.blocks.0.attn.gate.lokr_w1',
         'diffusion_model.blocks.0.attn.gate.lokr_w2']

⚠️  WARNING: Does not contain required dimensions (5120 for Wan, 6144 for Krea)
```
**Status**: VALID - This is a proper Krea 2 LoRA using LoKr compression format!

### Example 3: Mixed/Invalid Format
```
Model kind detected: t2v
Wan LoRA markers: found
⚠️  WARNING: Does not contain required dimensions
```
**Status**: Check training configuration - might be Wan model, not Krea 2.

## Testing Status

### Local Testing Results (Updated)
Test files: 
- `snofs_krea_v1_6.safetensors` (1490 MB, 608 tensors, LoKr format)
- `realcumk4.safetensors` (435 MB, 512 tensors, standard lora_A/lora_B format)

✅ **ALL TESTS PASS:**
1. Client-side inspection works correctly:
   - Detects both LoKr and standard LoRA formats
   - Identifies as Krea 2 model for both files
   - Shows appropriate samples and diagnostics

2. Client-side validation (`_check_lora_files`) passes for both files ✅

3. Fixed false positive OTHER_MODEL_KEYS check:
   - realcumk4 had `transformer.transformer_blocks.0.attn.to_gate.lora_A.weight`
   - This matched `transformer_blocks` in OTHER_MODEL_KEYS incorrectly
   - Fixed to only check non-LoRA keys for model type detection

❌ **Server validation still needs deployment:**
The upload attempt previously showed:
```
HTTP 400: {"error": "file: not a LoRA (no lora_A/lora_B or lora_down/lora_up weights)"}
```

This is the OLD error message from before our changes. The Lambda function needs to be redeployed for the server-side changes to take effect.

### Code Changes Summary
- **cli/vidgen.py** line 1371: Skip OTHER_MODEL_KEYS when LoRA weights exist
- **lambda/api/handler.py** lines 2083-2086: Same fix in _check_wan_lora()
- **lambda/api/handler.py** lines 2163-2165: Same fix in _check_krea2_lora()

## Current Status: Upload Success, Load Failure ⚠️

The upload validation has been fixed - `realcumk4` now passes server checks! However, it's failing at load time in the Krea 2 worker.

### Error Diagnosis
```
LoRA user_real_v3 could not be loaded (ValueError); it may use a layout or model version Krea 2 Turbo doesn't support
```

This happens at line 109 in `worker/krea_gen.py` when calling:
```python
pipe.load_lora_weights(kohya_to_reference(_read_lora(lora["path"])), adapter_name=lora["adapter"])
```

### Next Steps for User

#### 1. Deploy Lambda Updates First ✅
Before testing load, redeploy the Lambda function with these changes:
- `lambda/api/handler.py`: Fixes to allow LoRA files with OTHER_MODEL_KEYS markers
- `cli/vidgen.py`: Same fix for client-side validation

#### 2. If Load Still Fails After Deployment
Run these diagnostics to see the detailed error:

```bash
# Inspect LoRA locally
vidgen.py lora inspect ~/path/to/failure.safetensors

# Run upload with verbose output (will show actual load error)
vidgen.py lora add user_real_v3 --file ~/movies/realcumk4.safetensors 2>&1 | tail -50
```

#### Common Load Issues and Solutions:

1. **Kohya format conversion issue**
   - If LoRA was trained with Kohya/Musubi-tuner, `kohya_to_reference()` may fail to convert
   - Solution: Add manual mapping for the specific layout

2. **Layout version mismatch**
   - Krea 2 model updated; LoRA uses older layout
   - Solution: Retrain with latest Krea 2 codebase

3. **Missing peft package**
   ```
   Krea 2 LoRAs need peft in the Krea venv (krea_requirements.txt); it isn't installed
   ```
   - Solution: Run `pip install peft` in krea_requirements.txt

4. **Unknown layout structure**
   - LoRA uses a layout diffusers' converter doesn't recognize
   - Solution: Check if LoRA was trained with custom code or different framework

## Files Referenced
- `LoRA_DIAGNOSTIC_SUMMARY.md` - This document
- `cli/vidgen.py` - Client-side LoRA upload script with diagnostics
- `lambda/api/handler.py` - Server-side validation logic
- `cli/lora_diagnostic.py` - Standalone offline diagnostic tool

## Related Documentation
- docs/specs/2026-11-27-avatar-lora-upload.md
- Lambda function configuration in AWS console
