#!/opt/ai-video/venv/bin/python3
"""Sync worker logs to S3 for remote access.

This script is called by cron every minute to upload the latest log file to S3.
Can also be triggered manually via POST /api/worker/logs endpoint.
"""
import boto3
from pathlib import Path
import sys
import os

# Read bucket from environment
BUCKET = os.environ.get("BUCKET", "ai-video-production")
LOG_FILE = Path("/var/log/ai-video-worker.log")
S3_KEY = "logs/worker.log"

def main():
    try:
        # Initialize S3 client with proper region
        s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))
        
        if not LOG_FILE.exists():
            print(f"No log file found at {LOG_FILE}")
            return
        
        file_size = LOG_FILE.stat().st_size
        with open(LOG_FILE, "r") as f:
            content = f.read()
        
        if not content.strip():
            print("Log file is empty")
            return
        
        s3.put_object(
            Bucket=BUCKET,
            Key=S3_KEY,
            Body=content.encode("utf-8"),
            ContentType="text/plain"
        )
        print(f"✓ Synced {file_size} bytes to s3://{BUCKET}/{S3_KEY}")
        
    except Exception as e:
        error_msg = f"Failed to sync logs: {e}"
        print(error_msg)
        # Log the error locally too
        try:
            with open("/var/log/ai-video-worker.log", "a") as f:
                f.write(f"\n{error_msg}\n")
        except:
            pass

if __name__ == "__main__":
    main()
