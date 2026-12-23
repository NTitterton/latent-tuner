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

## 2026-12-13 (Late Night) — v2 Multimodal GPU Run (LAION-CLAP Audio + 24.8k Users on AWS A10G)

### Cloud GPU Execution (`g5.2xlarge`, NVIDIA A10G 24 GB in `us-west-2`)
- Provisioned ephemeral stack `latent-tuner-gpu` (`infra/gpu-runner.yaml`, zero inbound ports, S3-scoped IAM role, `InstanceInitiatedShutdownBehavior: terminate`).
- **Step 2 (Audio Embeddings — `src/latent_tuner/audio_embed.py`)**: Artist-batched Deezer search resolved **14,952** preview URLs; decoded 10-second 48 kHz clips and embedded **5,669** direct audio tracks (including **775 / 1,400** personal tracks) with **`laion/larger_clap_music`** + 20 zero-shot sonic/mood prompts, plus artist-mean sonic imputation. Cached permanently in private S3 `DataBucket` (`snapshots/v2/audio/`).
- **Step 3 (Multimodal 256-D Training — `src/latent_tuner/train_v2.py`)**: Trained 768-hidden residual two-tower embedder with 4-head taste attention, 35% artist-ID dropout, 55% song-ID dropout, 15% audio dropout, `BAAI/bge-small-en-v1.5` text embeddings, cross-modal audio–collaborative distillation, and **24,836 training users** (**22,385** 2026 ListenBrainz + **606** YT Music curators + **1,844** Last.fm + Nick) + **209,420** co-occurrence pairs for 65 epochs on A10G CUDA (`loss 8.09 → 3.74`).
- Ephemeral GPU instance auto-terminated and `latent-tuner-gpu` CloudFormation stack deleted (`$0` ongoing compute cost).

### v2 Benchmark Results (Zero-Leakage)
- **Strict Unseen-Artist Holdout (142 entire artists / 414 tracks held out from Nick's profile & personal sessions):**
  - Random: `NDCG@20 = 0.000`, `MRR = 0.007`
  - `BAAI/bge-small` Text-Only: `NDCG@20 = 0.000`, `MRR = 0.000`
  - `LAION-CLAP` Audio-Only: `NDCG@20 = 0.000`, `MRR = 0.015`
  - **v2 Multimodal 256-D**: **`NDCG@20 = 1.000`**, **`MRR = 1.000`**, **`Recall@20 = 4.83%` (20/20 = 100% Precision@20)**, **`Recall@50 = 10.14%` (42/50 = 84% Precision@50)**!
- **Multi-User 2026 Cohort Holdout (500 ListenBrainz + YTM curator users, artist-grouped split):**
  - Text-Only (`bge-small`): `Recall@20 = 6.84%`, `Recall@50 = 8.73%`, `NDCG@20 = 0.067`, `MRR = 0.089`
  - **v2 Multimodal 256-D**: **`Recall@20 = 16.68%` (2.44×)**, **`Recall@50 = 23.10%` (2.65×)**, **`NDCG@20 = 0.161` (2.40×)**, **`MRR = 0.200` (2.25×)**!
- **Calibrated Geodesic Steering (Target Concept Purity@10 from Home):**
  - At 70% geodesic blend: `Breakcore 100%`, `Ambient 100%`, `Metal 100%`, `Hip-Hop 100%`, `Jazz/Soul 100%`, `Classical 100%`, `Folk 100%`, `Shoegaze 90%`.
- **Geometry & Export**: Effective rank **66.72** (up from 55.0), exported **26,000** playable tracks (`embeddings.i8` = 6.45 MB, Int8 cosine fidelity `0.999976`), **5 Personal Taste Facets (Sub-Homes)**, **24 Concept & CLAP Audio Axes**, **16 clusters**, and **14 archetypal 2026 listeners**.
- **UI Upgrades**: Added Calibrated Geodesic Concept Steering, CLAP Audio Axes tab, Personal Taste Facets, 3-way `New Artists / New Songs / All Songs` discovery filter (defaulting to `New Artists`), and 4-benchmark Model Metrics modal.

## 2026-12-14 — Desktop Map Fix, Mobile Overhaul, iOS Audio & Bug Sweep

- **Constellation Map Viewport Fix**: Fixed missing `height: 100%` on `.explorer-grid` / `.workspace > main`, added `ResizeObserver`, highlighted top 18 nearby songs with glowing spokes/labels, and added **Focus Me** zoom.
- **Full Mobile Overhaul (`<= 860px`)**: Compact 48px single-row header (`100dvh` + `viewport-fit=cover`), Explorer sub-tabs (`Map` / `Tuner` / `Nearby`) with live top-match play banner, 2-finger pinch-to-zoom + `touch-action: none`, 4-tab bottom navigation bar, and Spotify-style mini-player + expandable controls sheet.
- **iOS Safari YouTube Audio**: Switched to synchronous `loadVideoById`/`playVideo` inside tap gestures, added `origin` & `enablejsapi` to `YT.Player`, kept minimized player at valid dimensions (`>= 220px`) off-viewport, stopped setting `isPlaying` optimistically before `PLAYING (1)`, and added auto-reveal first-play unlock watchdog.
- **Full-Stack Bug Sweep (8 fixes + regression tests)**:
  1. Persisted explicit `unliked` status in DynamoDB so unliking imported YT Music songs stays unliked across reloads.
  2. Persisted `discoverMode` (`new_artists` / `new_songs` / `all`) and `statusLabel` in cursor state so restored positions show accurate labels & filter mode.
  3. Removed the 60-artist cap in Teleport artist search (now searches all 16k+ artists) and switched all search filters to early-exit loops.
  4. Capped consecutive YouTube `onError` auto-skips at 3 to prevent infinite skip loops when offline/blocked.
  5. Added `isBase64Encoded` body decoding & finite float validation on Lambda bookmark endpoints (`backend/handler.py`).
  6. Removed involuntary mobile keyboard popup (`autoFocus` on Search), added `Enter` submit on playlist creation, switched mobile Explorer to Map on song/playlist teleport, and updated v2 Model Metrics description.

## 2026-12-15 — v3 Cloud GPU Upgrade (7-Day ListenBrainz + Streaming Dual Audio + 2-Layer LightGCN + 4,096 Hard-Negatives + Controlled 4-Way Ablations)
- **Data Scaling (AWS `g5.4xlarge` in `us-west-2`, S3-cached snapshots in `us-east-1`)**:
  - **7-Day ListenBrainz 2026**: Stream-parsed 7 consecutive daily incremental `.tar.zst` dumps (**88,539,646 listens**, **49,497 raw users**), matching **37,455** real 2026 listeners (**212,487** exact track hits) for **39,906** total training users (up from 24,836 in v2).
  - **Zero-Expiry Streaming Dual Audio (`src/latent_tuner/audio_embed_v3.py`)**: Replaced v2's two-phase lookup-then-download (where Deezer signed preview URLs expired after ~10 min, causing ~38% success) with a producer-consumer queue that immediately downloads, decodes via `ffmpeg`, and extracts dual **LAION-CLAP (512-D)** + **MIT/AST (768-D)** embeddings. Achieved **98.98%** download success rate and **14,793** direct audio tracks (**2.6×** v2's 5,669; **1,337 / 1,400 = 95.5%** of Nick's personal library; **56.9%** of the 26,000 exported catalog).
- **Controlled 4-Way Ablation Suite (`src/latent_tuner/train_v3.py`, identical frozen zero-leakage splits)**:
  - **Multi-User 2026 Cohort (550 artist-grouped users)**:
    - `textBgeOnly`: Recall@20 `6.16%`, Recall@50 `7.82%`, NDCG@20 `0.0606`, MRR `0.0809`
    - `dualAudioOnly`: Recall@20 `1.27%`, Recall@50 `2.06%`, NDCG@20 `0.0156`, MRR `0.0271`
    - `A_v2_baseline` (28 ep): Recall@20 `14.64%`, Recall@50 `22.17%`, NDCG@20 `0.1367`, MRR `0.1725`
    - `B_dual_audio_AST` (28 ep, +AST): Recall@20 `15.28%`, Recall@50 `22.00%`, NDCG@20 `0.1423`, MRR `0.1801`
    - `C_hard_neg_4096` (28 ep, +4,096 hard neg): Recall@20 `26.15%`, Recall@50 `37.96%`, NDCG@20 `0.2474`, MRR `0.3569`
    - **`D_full_v3_LightGCN` (75 ep, +2-layer LightGCN, Winner)**: Recall@20 **`27.76%`** (+66.4% vs v2's `16.68%`), Recall@50 **`37.30%`** (+61.5% vs v2's `23.10%`), NDCG@20 **`0.2704`** (+67.9% vs v2's `0.161`), MRR **`0.3804`** (+90.2% vs v2's `0.200`), **4.5×** better than `textBgeOnly`.
  - **Nick Strict Unseen-Artist Holdout (142 unseen artists, 414 tracks)**: Progressed monotonically across ablations from `A` (`NDCG@20 = 0.145, MRR = 0.091`) → `B` (`0.175 / 1.000`) → `C` (`0.432 / 1.000`) → **`D_full_v3_LightGCN` (`0.527 / 1.000`)**.
  - **Geometry**: Effective rank improved `66.72` → **`74.61`**; Int8 quantization fidelity `0.999976` (cosine error `0.000024`); learned LightGCN layer weights `[self=0.265, 1-hop=0.620, 2-hop=0.114]`.
- **Critical Diagnostic Catches Before Deploy**:
  1. `bfloat16` autocast bugs: Fixed `c_vecs @ prompt_vecs.T` numpy conversion inside `autocast` in `audio_embed_v3.py`, wrapped `torch.sparse.mm` in `autocast(enabled=False)` in `train_v3.py`, and disabled `autocast` around CLAP HTSAT for future runs.
  2. `aws s3 sync` silent staleness bug: `song_embeddings.npy` and `coords_2d.npy` had identical byte sizes to v2, causing `aws s3 sync` to leave v2 `.npy` files locally alongside v3 `space.json`. Caught immediately via local retrieval sanity check; downloaded true v3 `.npy` files and switched `scripts/run_gpu_pipeline.py` to unconditional `aws s3 cp --recursive`.
  3. Audio Sonic Axis calibration (`src/latent_tuner/ast_sonic_axes.py`): Raw CLAP text-prompt scores collapsed under `bfloat16` (`corr = 0.999`), whereas the 14,793 saved 768-D **MIT/AST** embeddings were pristine (nearest neighbors: Gojira → Gojira, Debussy → Joe Hisaishi, TOKYOPILL → Golemm/Rory in early 20s). Exploited LayerNorm scale-invariance (`LayerNorm(x/||x||) == LayerNorm(x)`) to run the exact pretrained 527-class AudioSet classifier head on the saved AST embeddings (1.6 MB HTTP Range fetch, 2s CPU), rebuilding all 8 Audio Sonic Steering Axes with held-out probe AUCs of `0.971–0.998` and `+0.74σ` to `+3.36σ` acoustic shifts at 55% geodesic slerp.
- **Frontend & Live Deployment**:
  - Updated `web/src/types.ts` and `web/src/App.tsx` Model Metrics modal to render the v3 winner dynamically plus the AudioSet AST Sonic Steering calibration table.
  - Exported v3 `web/public/catalog/` (`embeddings.i8` 6.76 MB, `songs.json` 10.69 MB, `space.json` 253 KB), built & deployed to S3 + CloudFront (`latent-tuner.nicktitterton.com`), and verified 0 running EC2 GPU instances (`$0` ongoing GPU cost).
- **Constellation Map Gesture Overhaul (`web/src/latent/mapCamera.ts`, `web/src/components/LatentMap.tsx`)**:
  - Fixed iOS Safari pinch-zoom hijacking via native `{ passive: false }` `touchstart`/`touchmove`/`gesture*` listeners and pure atomic camera updates (`MapCamera`).
  - Added midpoint-anchored simultaneous **pinch-zoom + pinch-drag** (plus seamless 2-finger → 1-finger pan handoff regardless of which finger lifts first).
  - Added smooth animated **double-tap / double-click zoom** (`2.2×` toward the tapped spot, pulling it 65% closer to center while cleanly suppressing tap #1 teleport) and cursor-anchored mouse wheel / trackpad pinch zoom.
  - Added 4 Vitest unit tests in `web/src/latent/mapCamera.test.ts` (11/11 web tests passing).

## 2026-12-22 — Published Sanitized v3 Embeddings & Model Weights to Hugging Face Hub
- Published public model repo [`nicktitterton/latent-tuner-v3`](https://huggingface.co/nicktitterton/latent-tuner-v3) containing `song_embeddings.npy` (`(26000, 256)` Float32), `embeddings.i8` (Int8 quantized), sanitized `songs.json` and `space.json` (stripped personal `inLibrary`, `isLiked`, `homeVector`, `tasteFacets`, `importedPlaylists`), `coords_2d.npy`, `model_v3.pt` (`D_full_v3_LightGCN`), `eval_report.json`, `ablation_report.json`, `audio_meta_v3.json`, and a full Model Card (`README.md`).
- Linked the Hugging Face release in `README.md`.
