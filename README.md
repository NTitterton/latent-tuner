# Latent Tuner

**Live app:** [latent-tuner.nicktitterton.com](https://latent-tuner.nicktitterton.com) · **Pretrained v3 Embeddings & Weights:** [huggingface.co/nicktitterton/latent-tuner-v3](https://huggingface.co/nicktitterton/latent-tuner-v3)  
**Documentation:** [System design](docs/system-design.md) · [Development log](docs/log.md) · [Agent guide](AGENTS.md)

**Latent Tuner** is a YouTube Music discovery player that lets you directly manipulate your user embedding inside a shared **256-dimensional unit-hypersphere latent space** ($\mathbb{S}^{255}$) containing both listeners and songs. Instead of passively accepting black-box algorithmic feeds, you can perturb, steer, interpolate, perform vector arithmetic, and teleport your listener vector across musical space to discover new songs—while enjoying full music-player controls, likes, playlists, and cloud-synced bookmarks.

## Core capabilities

- **Direct Latent Space Navigation ($\mathbb{S}^{255}$)**
  - **Perturb & Drift**: Nudge your user vector by controllable step radius $\varepsilon$ (random hypersphere drift, orthogonal exploration perpendicular to your history, or repel from the current song/artist).
  - **Semantic & PCA Axis Sliders**: Steer along interpretable taste axes (genre, mood, energy, era) and raw principal components (`PC1`–`PC16`) labeled by their positive/negative exemplar poles.
  - **Teleport**: Jump directly to any song, artist, playlist centroid, genre cluster, archetypal listener from the training cohort, random hypersphere coordinate, or your exact **antipode** ($-u_{\text{home}}$).
  - **Geodesic Interpolation (Slerp) & Vector Arithmetic**: Blend smoothly along great-circle arcs between your taste and any target, or compute analogies such as $u' = \mathrm{norm}(u + \alpha(v_A - v_B))$.
  - **Interactive Latent Constellation Map**: Explore a 2D projection of the full catalog showing your home vector, active cursor, movement trail, liked tracks, and nearest-neighbor recommendation halo. Click anywhere to teleport.
- **Full Music Player**
  - Real audio playback via the YouTube IFrame Player API using real YouTube Music `videoId`s (play/pause, next/prev, seek, volume, shuffle, repeat, auto-queue).
  - Live-ranked **Recommended Songs** ordered by cosine similarity $\langle u, v_s \rangle$ with *Discover New Only* filtering.
  - **Likes & Live Gravity**: Like/dislike tracks with optional live vector gravity (likes gently pull your cursor; dislikes push it away).
  - **Playlists & Latent Bookmarks**: Browse imported YouTube Music playlists, create/edit custom playlists, teleport to any playlist's centroid, and save named coordinates in latent space—all synced via AWS Lambda + DynamoDB.

## Quick start

### 1. Install dependencies

```bash
uv sync --extra dev
npm --prefix web ci
```

### 2. Import your YouTube Music library (`ytmusicapi` browser headers)

```bash
uv run latent-tuner auth
uv run latent-tuner ingest-ytm
```

`auth` saves your browser headers to `.local/browser.json` (gitignored). `ingest-ytm` downloads your liked songs, playlists, recent listening history, and expands a playable multi-genre YouTube Music song graph with verified `videoId`s.

### 3. Collect public multi-user dataset & train the 256-D embedder

```bash
uv run latent-tuner ingest-public
uv run latent-tuner train
uv run latent-tuner export-web
```

### 4. Run locally

```bash
npm --prefix web run dev
```

### 5. Run checks & deploy to AWS

```bash
uv run pytest
npm --prefix web run check
./scripts/deploy-aws.sh
```

## Repository layout

- `src/latent_tuner/` — Data ingestion (`ytmusicapi` + public multi-user dataset), PyTorch 256-D two-tower contrastive embedder, evaluation, PCA/concept probe extraction, and quantized browser artifact export.
- `web/` — Vite + React + TypeScript frontend: latent space navigator, interactive constellation canvas, YouTube IFrame music player, playlists, likes, and API sync client.
- `backend/` — Lightweight Python AWS Lambda HTTP API backed by DynamoDB for persistent user likes, playlists, latent bookmarks, and active cursor state (designed with a `userId` partition key for future multi-user account linking).
- `infra/template.yaml` — CloudFormation stack: private S3 + CloudFront OAC + ACM + Route 53 (`latent-tuner.nicktitterton.com`) + Lambda Function URL + DynamoDB (`PAY_PER_REQUEST`).
- `docs/` — [System design](docs/system-design.md) and chronological [development log](docs/log.md).

## Privacy & data hygiene

- Authentication headers (`.local/browser.json`), raw YouTube Music exports (`data/raw/`), and public training dumps (`data/public/`) are excluded from Git via `.gitignore`.
- No AWS credentials or tokens are stored in GitHub Actions; CI runs lint, typecheck, unit tests, and build verification only.
