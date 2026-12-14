# Latent Tuner — Agent & Project Guide

Read `README.md`, `docs/system-design.md`, and `docs/log.md` before making architectural, modeling, or infrastructure changes.

## Overview
Latent Tuner is a YouTube Music latent-space discovery player hosted at `https://latent-tuner.nicktitterton.com`. Songs and users live in a shared 256-D unit hypersphere ($\mathbb{S}^{255}$). The user manipulates their active latent vector directly (perturb, steer along PCA/concept axes, slerp, vector arithmetic, teleport, click on 2D map) to explore and play music.

## Stack
- **ML & Data Pipeline (`src/latent_tuner/`)**: Python 3.12 (`uv`), `ytmusicapi`, PyTorch (Apple MPS / CPU), scikit-learn, NumPy.
- **Frontend (`web/`)**: Vite + React + TypeScript (strict) + Vitest. In-browser 256-D cosine search over compact quantized song embeddings (`Float16` / `Int8` binary) + YouTube IFrame Player API for real audio playback.
- **Backend (`backend/`)**: Lightweight Python AWS Lambda behind CloudFront `/api/*` + DynamoDB (`PAY_PER_REQUEST`) storing likes, dislikes, playlists, latent bookmarks, and active latent state keyed by `userId` (default `nick`, ready for future OAuth account linking).
- **Infrastructure (`infra/template.yaml`)**: CloudFormation stack in `us-east-1` owning private S3 + CloudFront OAC + ACM + Route 53 (`Z3NPD7ZKTNMKES` for `nicktitterton.com`) + Lambda Function URL + DynamoDB table.

## Engineering Rules
- **Docs in Sync**: Keep `README.md`, `docs/system-design.md`, `docs/log.md`, and `AGENTS.md` updated whenever architecture, training results, data sources, or deployment configuration change.
- **Privacy & Secret Hygiene**: NEVER commit `.local/`, `browser.json`, raw personal listening exports (`data/raw/`), or AWS/Google credentials to Git. This is a public repository.
- **Pure Vector Math Separation**: Keep all 256-D latent-space math (`normalize`, `cosineSim`, `perturb`, `orthogonalPerturb`, `slerp`, `vectorArithmetic`, `rankCatalog`, `applyAxisDelta`) in pure TypeScript modules under `web/src/latent/` with zero DOM imports so they are fast-tested in Vitest.
- **Verification**: Run `uv run pytest`, `uv run ruff check src backend tests`, and `npm --prefix web run check` (`tsc --noEmit`, `vitest run`, `vite build`) before committing or deploying.
- **GitHub Actions**: CI-only (`.github/workflows/ci.yml`). Never store AWS deploy keys in GitHub Actions.
- **AWS Cost Discipline**: Keep hosting near-$0/month (private S3 + CloudFront `PriceClass_100` + serverless Lambda + DynamoDB on-demand). No always-on EC2/RDS instances.
