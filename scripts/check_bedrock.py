"""
Check that a Bedrock Claude model answers, using an explicit AWS profile.

Usage (from the ai/ folder):
    uv run python scripts/check_bedrock.py
    uv run python scripts/check_bedrock.py --model in.anthropic.claude-haiku-4-5-20251001-v1:0

What it does:
- Opens a boto3 session with profile_name="nearsite" explicitly. AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY
  from .env (LocalStack placeholders) are NOT used, so they cannot override the company profile.
- Sends one short Converse request, the same API that DocMind's ChatBedrockConverse uses.
- Prints model, region, latency, token usage and the reply. It never prints keys or tokens.

It does not read or change .env, ~/.aws/credentials or ~/.aws/config.
"""

import argparse
import sys
import time

import boto3
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError, ProfileNotFound

PROMPT = "Explain what a PDF summarization application does in three sentences."


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a Bedrock model with the nearsite AWS profile.")
    parser.add_argument("--profile", default="nearsite", help="AWS profile to use (default: nearsite)")
    parser.add_argument("--region", default="ap-south-1", help="AWS region (default: ap-south-1)")
    parser.add_argument("--model", default="in.anthropic.claude-haiku-4-5-20251001-v1:0",
                        help="Bedrock model ID or inference profile ID")
    args = parser.parse_args()

    print(f"profile={args.profile} region={args.region} model={args.model}")

    try:
        session = boto3.Session(profile_name=args.profile)
        runtime = session.client("bedrock-runtime", region_name=args.region)
    except ProfileNotFound:
        print(f"FAILED: AWS profile '{args.profile}' does not exist in ~/.aws/config or ~/.aws/credentials")
        return 2

    started = time.perf_counter()
    try:
        response = runtime.converse(
            modelId=args.model,
            messages=[{"role": "user", "content": [{"text": PROMPT}]}],
            inferenceConfig={"maxTokens": 300},
        )
    except NoCredentialsError:
        print(f"FAILED: no credentials found for profile '{args.profile}'")
        return 3
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "UnknownError")
        message = error.response.get("Error", {}).get("Message", "")
        print(f"FAILED: {code}: {message}")
        return 4
    except BotoCoreError as error:
        print(f"FAILED: connection or SDK error: {type(error).__name__}")
        return 5
    wall_ms = (time.perf_counter() - started) * 1000

    usage = response.get("usage", {})
    text = "".join(block.get("text", "") for block in response["output"]["message"]["content"])
    print("OK")
    print(f"latency_ms(client)={wall_ms:.0f} latency_ms(server)={response.get('metrics', {}).get('latencyMs')}")
    print(f"tokens in={usage.get('inputTokens')} out={usage.get('outputTokens')}")
    print("reply:")
    print(text.strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
