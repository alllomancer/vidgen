#!/usr/bin/env python3
"""Get Lambda logs from CloudWatch for ai-video-api."""

import boto3
from datetime import datetime, timedelta
import sys

def main():
    print("="*70)
    print("Fetching Lambda Logs from CloudWatch")
    print("="*70)
    
    # Initialize client
    try:
        cloudwatch_logs = boto3.client('logs')
    except Exception as e:
        print(f"ERROR: Cannot connect to CloudWatch - {e}")
        print("   Check: AWS credentials valid? Run: aws sts get-caller-identity")
        return
    
    # Get logs from the API Lambda (project = ai-video)
    log_group_name = "/aws/lambda/ai-video-api"
    
    try:
        print(f"\nChecking log group: {log_group_name}")
        
        log_streams = cloudwatch_logs.describe_log_streams(
            logGroupName=log_group_name,
            limit=10,
            orderBy='LastEventTime',
            descending=True
        )
        
        if 'logStreams' not in log_streams or not log_streams['logStreams']:
            print("NO LOG STREAMS FOUND")
            print("\n   Possible reasons:")
            print("   1. Lambda function not deployed yet")
            print("   2. No requests have been made to the API")
            print("   3. Wrong project name (expected: ai-video)")
            return
        
        print(f"\nFound {len(log_streams['logStreams'])} log streams:")
        
        # Get last 3 most recent streams
        for i, stream in enumerate(log_streams['logStreams'][:3]):
            created = datetime.fromtimestamp(stream['creationTime']/1000)
            print(f"\n  [{i+1}] {stream['logStreamName']}")
            print(f"      Created: {created}")
            print(f"      Events:  {stream.get('eventsIngested', 'N/A')}")
        
        # Get logs from the most recent stream
        last_stream = log_streams['logStreams'][0]['logStreamName']
        print(f"\nFetching logs from most recent stream: {last_stream}")
        
        logs = cloudwatch_logs.get_log_events(
            logGroupName=log_group_name,
            logStreamName=last_stream,
            limit=100  # Last 100 events
        )
        
        if 'events' not in logs or not logs['events']:
            print("\nNo log events found in this stream")
            return
        
        print(f"\n{'='*70}")
        print("LATEST LOGS (last 50 events):")
        print("="*70)
        
        for event in logs['events'][-50:]:
            timestamp = datetime.fromtimestamp(event['timestamp']/1000).strftime('%Y-%m-%d %H:%M:%S')
            print(f"\n[{timestamp}]")
            
            # Decode if it's bytes
            message = event.get('message', '')
            if isinstance(message, bytes):
                message = message.decode('utf-8', errors='replace')
            
            # Print with proper indentation
            for line in message.strip().split('\n'):
                print(f"  {line}")
                
    except Exception as e:
        print(f"\nERROR fetching logs: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
