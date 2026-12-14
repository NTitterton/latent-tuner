#!/usr/bin/env bash
set -euo pipefail

STACK_NAME="${STACK_NAME:-latent-tuner}"
AWS_REGION="${AWS_REGION:-us-east-1}"

if [[ "${ALLOW_DIRTY:-0}" != "1" ]] && [[ -n "$(git status --porcelain)" ]]; then
  echo "Refusing to deploy with uncommitted changes. Commit first or run with ALLOW_DIRTY=1." >&2
  exit 1
fi

echo "==> Running Python checks..."
uv run ruff check src backend tests
uv run pytest

echo "==> Running frontend checks & build..."
npm --prefix web run check

echo "==> Deploying CloudFormation stack (${STACK_NAME} in ${AWS_REGION})..."
aws cloudformation deploy \
  --stack-name "$STACK_NAME" \
  --template-file infra/template.yaml \
  --capabilities CAPABILITY_IAM \
  --region "$AWS_REGION" \
  --no-fail-on-empty-changeset

BUCKET_NAME="$(aws cloudformation describe-stacks --stack-name "$STACK_NAME" --region "$AWS_REGION" --query 'Stacks[0].Outputs[?OutputKey==`BucketName`].OutputValue' --output text)"
DISTRIBUTION_ID="$(aws cloudformation describe-stacks --stack-name "$STACK_NAME" --region "$AWS_REGION" --query 'Stacks[0].Outputs[?OutputKey==`DistributionId`].OutputValue' --output text)"
API_FUNCTION="$(aws cloudformation describe-stacks --stack-name "$STACK_NAME" --region "$AWS_REGION" --query 'Stacks[0].Outputs[?OutputKey==`ApiFunctionName`].OutputValue' --output text)"
SITE_URL="$(aws cloudformation describe-stacks --stack-name "$STACK_NAME" --region "$AWS_REGION" --query 'Stacks[0].Outputs[?OutputKey==`SiteUrl`].OutputValue' --output text)"

echo "==> Packaging & updating Lambda backend (${API_FUNCTION})..."
mkdir -p backend/.build
rm -f backend/.build/lambda.zip
(cd backend && zip -q .build/lambda.zip handler.py)
aws lambda update-function-code \
  --function-name "$API_FUNCTION" \
  --zip-file fileb://backend/.build/lambda.zip \
  --region "$AWS_REGION" \
  --no-cli-pager >/dev/null
aws lambda wait function-updated --function-name "$API_FUNCTION" --region "$AWS_REGION"

echo "==> Syncing static frontend & catalog to s3://${BUCKET_NAME}..."
aws s3 sync web/dist/assets/ "s3://${BUCKET_NAME}/assets/" --region "$AWS_REGION" \
  --cache-control 'public,max-age=31536000,immutable'
aws s3 sync web/dist/catalog/ "s3://${BUCKET_NAME}/catalog/" --region "$AWS_REGION" \
  --cache-control 'public,max-age=3600'
aws s3 sync web/dist/ "s3://${BUCKET_NAME}/" --region "$AWS_REGION" \
  --exclude 'assets/*' --exclude 'catalog/*' --exclude 'index.html' \
  --cache-control 'no-cache'
aws s3 cp web/dist/index.html "s3://${BUCKET_NAME}/index.html" --region "$AWS_REGION" \
  --content-type 'text/html' --cache-control 'no-cache'

echo "==> Invalidating CloudFront (${DISTRIBUTION_ID})..."
INVALIDATION_ID="$(aws cloudfront create-invalidation --distribution-id "$DISTRIBUTION_ID" \
  --paths '/*' --query 'Invalidation.Id' --output text)"
aws cloudfront wait invalidation-completed --distribution-id "$DISTRIBUTION_ID" --id "$INVALIDATION_ID"

echo "==> Verifying live endpoints at ${SITE_URL}..."
curl -fsSL --compressed "$SITE_URL" | cmp - web/dist/index.html
curl -fsSL "${SITE_URL}/api/health" | grep -q '"ok": true'
echo "Verified deployment at ${SITE_URL}"
