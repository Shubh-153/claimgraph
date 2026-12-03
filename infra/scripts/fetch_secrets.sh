#!/usr/bin/env bash
set -euo pipefail

# Fetch SecureString parameters from AWS SSM Parameter Store and write /opt/claimgraph/.env.
PREFIX="${SSM_PREFIX:-/claimgraph/prod}"
OUTPUT_ENV="${OUTPUT_ENV:-/opt/claimgraph/.env}"
AWS_REGION="${AWS_REGION:-us-east-1}"

mkdir -p "$(dirname "$OUTPUT_ENV")"
umask 077

aws ssm get-parameters-by-path \
  --region "$AWS_REGION" \
  --path "$PREFIX" \
  --with-decryption \
  --query "Parameters[*].[Name,Value]" \
  --output text | while IFS=$'\t' read -r name value; do
    key="${name##*/}"
    printf '%s=%s\n' "$key" "$value"
done > "$OUTPUT_ENV"

echo "Wrote SSM parameters from $PREFIX to $OUTPUT_ENV"
