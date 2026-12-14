# Latent Tuner — Development Log

## 2026-12-13 — Initial Build, Training & AWS Deployment

### Architecture & Decisions
- **Location & Domain**: `~/latent-tuner`, public GitHub repo `NTitterton/latent-tuner`, live at `https://latent-tuner.nicktitterton.com`.
- **YouTube Music Data (`ytmusicapi`)**: Authenticated locally via browser request headers (`.local/browser.json`, gitignored). Downloaded Nick's library (**111 liked songs**, **200 recent plays**, **118 library tracks**, **3 personal playlists** totaling **1,400 unique personal tracks**) and expanded via personal watch-radio, 29-genre global anchors, and **116 YouTube Music community playlists** into **15,440 verified playable tracks** (`videoId`s) and **311 co-occurrence sessions**.
- **Public Multi-User Data**: Downloaded HetRec 2011 Last.fm 2K (**1,877 real users**, **11,579 tagged artists**, **1,438 valid community tags**). **1,831 Last.fm users** matched directly into the playable catalog via normalized artist names, yielding **1,948 total training users** and **76,575 song–song co-occurrence pairs**.
- **Hosting**: CloudFormation stack `latent-tuner` in `us-east-1` — private S3 (OAC, AES-256, TLS-only) + CloudFront (`latent-tuner.nicktitterton.com`, ACM DNS-validated cert, Route 53 `Z3NPD7ZKTNMKES`) + Python 3.12 arm64 Lambda (`/api/*`) + DynamoDB `PAY_PER_REQUEST` (`latent-tuner-state`).

### Training & Evaluation Notes
- **Run 1 bug caught by held-out evaluation**: Repeating `nick` 12× in the user sampling pool caused the same user to appear multiple times in a single InfoNCE minibatch, creating in-batch false negatives that repelled Nick's user embedding from his own held-out songs (`evalNickHeldOut` Recall@20 = 0.0 despite 55.3% Recall@50 on the multi-user cohort).
- **Run 2 fix**:
  - Enforced strictly unique users per minibatch + full false-negative masking in `_symmetric_infonce`.
  - Added per-song residual dropout (`0.25 * Dropout(0.45)(song_res)`) so unseen/held-out songs remain strictly aligned in the same 256-D subspace as heavily connected tracks.
  - Removed the 96-track truncation in `encode_user_np` so all 1,400 personal tracks contribute via attention pooling.
  - Optimized training to encode only the unique songs touched in each minibatch (~8× faster, exact gradients).
- **Run 2 Results (256-D Two-Tower Contrastive Embedder, 35 epochs)**:
  - **Nick's Held-Out 20% Split (280 held-out songs out of 14,320 unmasked candidates)**:
    - Random: `Recall@20 = 0.71%`, `NDCG@20 = 0.068`, `MRR = 0.067`
    - Content-Only SVD: `Recall@20 = 2.14%`, `Recall@50 = 7.50%`, `NDCG@20 = 0.287`, `MRR = 0.500`
    - **Two-Tower 256-D**: **`Recall@20 = 3.93%` (11/20 = 55% Precision@20)**, **`Recall@50 = 8.57%`**, **`NDCG@20 = 0.594` (+107% over SVD)**, **`MRR = 1.000`**
  - **Multi-User Cohort Held-Out**: `Recall@50 = 32.02%` (vs `30.10%` Content-SVD).
  - **Hypersphere Geometry**: Effective rank **55.02**, mean pairwise cosine **0.1006**, Int8 quantization mean cosine error **0.000025** (`roundTripMeanCosine = 0.999975`).
  - **Interpretability**: Extracted 20 labeled PCA axes, **16 semantic concept steering vectors** (linear probe AUCs **0.982–1.000**), 14 color-coded musical clusters, 12 real-cohort archetypal listeners, and a 2D cosine t-SNE constellation layout.
  - **Browser Bundle**: `embeddings.i8` (4.01 MB), `songs.json` (6.21 MB), `space.json` (159 KB).

### Milestones
- [x] Inspected sibling project conventions (`missfop`, `skyscrapers`, `sts2-card-selector`, `tb2-tools`, `packing`)
- [x] Verified GitHub (`NTitterton`) and AWS (`369782989801`) CLI auth
- [x] Scaffolded repo, `uv` environment, `ytmusicapi` auth/ingestion CLI, pushed to `NTitterton/latent-tuner`
- [x] Imported Nick's YouTube Music data (15,440 playable tracks) + Last.fm 2K multi-user dataset (1,877 users)
- [x] Trained, diagnosed, fixed, and evaluated 256-D two-tower neural embedder (`NDCG@20 = 0.594`, `MRR = 1.000`)
- [x] Built Python Lambda + DynamoDB backend and React/Vite Latent Tuner web player
- [x] Provisioned CloudFormation stack (`latent-tuner` in `us-east-1`)
- [x] Deploy Lambda + static frontend + catalog bundle and verify live at `https://latent-tuner.nicktitterton.com` (HTML, `/api/health`, `/api/state`, `/catalog/embeddings.i8`, and GitHub Actions CI all verified green)

## 2026-12-13 (Night) — v2 Data Expansion (ListenBrainz 2026 + Deep YT Music + S3 Data Lake)

### Motivation
Diagnostics on v1 revealed that 2011 Last.fm 2K barely overlapped modern/niche personal artists (`femtanyl`, `Good Kid`, `Hippo Campus`, `Jamie Paige`, `Tanger`, `Rory in early 2020s`, `Snail's House`, `Kasane Teto`), leaving 27/30 near-Home discoveries on already-known artists and hurting multi-user cohort top-20 recall.

### Upgrades Shipped
- **ListenBrainz 2026 Streaming Ingester (`src/latent_tuner/listenbrainz.py`)**: Stream-parsed 3 consecutive days of 2026 ListenBrainz incremental dumps (**32,351,542 listens**, **43,909 raw users** -> **24,959 diverse active users**, **237,557 artists**).
  - **585 / 645 (90.7%)** of Nick's personal artists matched directly in 2026 ListenBrainz across **15,997 overlapping listeners**.
  - Computed PMI-weighted niche bridge artists (`STOMACH BOOK`, `Flavor Foley`, `Black Pontiac`, `passengerprincess`, `Cynthoni`, `Mili`, `Sasuke Haraguchi`, `acloudyskye`, `FREE.99`, etc.).
- **Concurrent YouTube Music Catalog Expander (`src/latent_tuner/ytm_expand.py`)**: Expanded from 15,440 → **44,151 verified playable tracks** (17,853 unique normalized artists), 116 → **606 community playlists** (across 65 personal artists + 59 expanded subgenres), **930 sessions**, plus seeded **129 ListenBrainz bridge artists** with watch-radio neighborhoods.
- **Cross-Dataset Coverage**: **21,416** ListenBrainz 2026 users matched with `≥5` catalog artists (avg **19.5** matched artists/user), **14,102** users with `≥3` exact `(artist, track)` matches (**117,178 exact track hits**), plus **606** YT Music curators and **1,837** Last.fm 2K users (**~23,860 total matched multi-user profiles**, **12.2×** v1).
- **Private AWS S3 Data Lake (`DataBucket` in `infra/template.yaml` + `src/latent_tuner/cloud_sync.py`)**: Archived curated datasets (`lastfm_2k.json`, `listenbrainz_2026.json`, `ytm_catalog.json`) to `s3://latent-tuner-databucket-jtvenhfmikg6/snapshots/v2/` (private, SSE-AES256, TLS-only, versioned; no secrets uploaded).

### Next Steps
- Decide on audio embeddings (Step 2) and v2 training + unseen-artist benchmark + calibrated steering (Step 3).
