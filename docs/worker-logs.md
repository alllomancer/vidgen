# Worker Logs Feature

## Overview
A new UI button allows users to fetch recent worker logs from the render machine for debugging LoRA loading issues and other errors.

## How It Works

### Backend Changes
1. **Systemd Configuration** (`terraform/templates/user_data.sh.tpl`):
   - Worker logs are now written to `/var/log/ai-video-worker.log` via `StandardOutput` and `StandardError`
   - A cron job syncs logs to S3 every minute at `s3://${bucket}/logs/worker.log`

2. **API Endpoint** (`lambda/api/handler.py`):
   - New endpoint: `GET /api/logs?lines=N`
   - Returns: `{log_lines: [...], total_lines: N, client: "..."}`
   - Fetches last N log lines (1-500) from S3

### Frontend Changes (`cli/ui.html`)
- **New Button**: "Fetch logs" appears next to "Restart worker"
- **Behavior**:
  - Only enabled when GPU instance is running
  - Downloads a `.txt` file with up to 100 log lines
  - Shows toast notification with total line count

## Use Cases
- Diagnose LoRA loading failures (e.g., Krea 2 models)
- Debug rendering errors
- Monitor worker health and performance
- Troubleshoot model loading issues

## Log Rotation
Logs are appended to S3 indefinitely. Consider implementing log rotation in the future to prevent unlimited growth.

## Future Enhancements
- Add timestamp filtering (e.g., "last hour")
- Add search/filter UI for logs
- Implement automatic log rotation
- Add colored output support for better readability
