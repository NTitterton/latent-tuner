# Latent Tuner — System Design

[README](../README.md) · [Development log](log.md) · [Agent guide](../AGENTS.md)

## 1. Architecture Overview

Latent Tuner splits responsibilities cleanly between **offline ML training & artifact generation**, **instant client-side 256-D latent-space math & YouTube audio playback**, and a **serverless AWS backend** for persistent playlists, likes, dislikes, and latent bookmarks.

```mermaid
flowchart LR
    subgraph Offline["Offline Data & Training Pipeline (Local Python / MPS)"]
        YTM["YouTube Music\n(ytmusicapi + personal library)"] --> Builder["Dataset & Graph Builder"]
        Pub["Public Multi-User Data\n(ListenBrainz / Last.fm + Tags)"] --> Builder
        Builder --> Trainer["PyTorch 256-D Two-Tower\nContrastive Embedder"]
        Trainer --> Export["Artifact Exporter\n(Int8/F16 Embeddings + PCA/Axes + 2D UMAP)"]
    end

    subgraph AWS["AWS Serverless Production (us-east-1)"]
        S3[(Private S3 Bucket\nSPA + Embeddings)]
        CF["CloudFront Distribution\nlatent-tuner.nicktitterton.com"]
        R53["Route 53 + ACM\nZ3NPD7ZKTNMKES"]
        Lambda["Python Lambda API\n/api/*"]
        DDB[(DynamoDB Table\nUser State & Playlists)]

        R53 --> CF
        CF -->|Static Assets / OAC| S3
        CF -->|/api/*| Lambda
        Lambda --> DDB
    end

    subgraph Browser["Browser Client (Vite + React + TS)"]
        Engine["256-D Latent Engine\n(Perturb / Steer / Slerp / Teleport)"]
        Map["2D Constellation Map\n(HTML5 Canvas)"]
        Player["YouTube IFrame Player\n(Real Audio Playback)"]
    end

    Export -->|scripts/deploy-aws.sh| S3
    Browser <-->|HTTPS| CF
    Player -.->|Video Stream| YT["YouTube CDN"]
```

### Why this split?
1. **Sub-5ms latent space manipulation**: Moving a slider, perturbing, or dragging on the 2D constellation map runs dot products over $N \times 256$ directly in browser memory (`Float32Array` unpacked from compact `Int8` quantized vectors, ~2–4 MB gzipped for 10k–20k tracks). Zero server round-trip latency while tuning!
2. **Real audio playback with zero licensing/storage cost**: Every track in the catalog carries a verified YouTube Music `videoId`. Playback uses the official YouTube IFrame Player API directly in the browser.
3. **Server-side sync from day one, pennies/month**: A single Python Lambda behind CloudFront `/api/*` + DynamoDB `PAY_PER_REQUEST` stores likes, dislikes, custom playlists, saved latent bookmarks, and active cursor state across devices with $0 idle cost.
4. **Future multi-user ready**: Every DynamoDB record is partitioned by `PK = USER#<userId>` (defaulting to `USER#nick`). In the future, adding Google OAuth / YouTube Music account linking simply provisions a new `userId` and projects the user's liked songs through the same exported User Tower weights (`u = normalize(sum(w_i * v_i))` or lightweight MLP forward pass in JS/Lambda).

---

## 2. Shared 256-D Latent Space & Neural Embedder

### 2.1 Geometric Formulation
All songs $s \in \mathcal{S}$ and users $u \in \mathcal{U}$ are embedded onto the **256-dimensional unit hypersphere**:

$$v_s \in \mathbb{S}^{255} \quad (\|v_s\|_2 = 1), \qquad u \in \mathbb{S}^{255} \quad (\|u\|_2 = 1)$$

Recommendation affinity is cosine similarity:

$$\mathrm{score}(u, s) = u^\top v_s \in [-1, 1]$$

Geodesic distance on the hypersphere is $\theta(u, s) = \arccos(\mathrm{clip}(u^\top v_s, -1, 1))$.

### 2.2 Training Data Sources (v3 Live)
To construct a meaningful, globally navigable latent space where both local neighborhood discovery and long-range teleportation work:

1. **Nick's YouTube Music Library (`ytmusicapi`)**:
   - Liked songs (111), listening history (200), library tracks (118), and personal playlists (`csm`, `Replay Mix`, `Alternative Melodic Rhythms`) totaling 1,400 unique tracks across 645 artists.
2. **Playable YouTube Music Song Graph (`ytmusicapi` catalog expansion)**:
   - **44,151** verified playable YouTube Music tracks (`videoId`s) across 16,243 artists, 606 community playlists, and 209,420 co-occurrence edges seeded with 129 PMI-weighted 2026 ListenBrainz bridge artists.
   - Top **26,000** tracks (100% of Nick's personal library + 100% of direct-audio tracks + highest-degree catalog songs) are exported to the browser bundle.
3. **Multi-User Listening Interactions (7-Day ListenBrainz 2026 + HetRec Last.fm 2K)**:
   - Stream-parsed 7 consecutive daily incremental ListenBrainz 2026 dumps (**88,539,646** total listens across **49,497** raw users) matching **37,455** real 2026 listeners (**212,487** exact track hits) plus 1,844 Last.fm 2K users and 606 YT Music community curators (**39,906** total training users).
4. **Dual Pretrained Audio Waveforms (Streaming Zero-Expiry Pipeline)**:
   - Artist-batched Deezer 30s MP3 preview resolver with immediate producer-consumer download & ffmpeg decode (**98.98%** download success rate, avoiding short-lived signed URL expiration).
   - **14,793** tracks (**95.5%** of Nick's library, **56.9%** of the exported catalog) directly embedded with **MIT/AST (`MIT/ast-finetuned-audioset-10-10-0.4593`, 768-D)** + **LAION-CLAP (`laion/larger_clap_music`, 512-D)**, plus **BAAI/bge-small-en-v1.5** (384-D) semantic text embeddings for all 44,151 tracks.

### 2.3 v3 Multimodal LightGCN Two-Tower Neural Embedder
Trained on an ephemeral AWS `g5.4xlarge` (NVIDIA A10G 24 GB) in `us-west-2` (auto-terminated via CloudFormation on completion, with snapshots cached in private S3):

- **Song Tower $f_{\text{song}}(s)$ (`V3GraphMultimodalEmbedder`, `hidden_dim = 768`, `dim = 256`)**:
  - Fuses dual audio branches (`CLAP 512-D` + `AST 768-D` with confidence indicator), `BGE 384-D` text features, learnable 256-D artist embeddings (35% artist-ID dropout), and track residual ID embeddings (55% residual dropout, 15% audio dropout) through two Residual MLP blocks onto $\mathbb{S}^{255}$.
  - **End-to-End 2-Layer LightGCN Song Graph Propagation**: Propagates song representations over the symmetric degree-normalized 44,151-node, 413,569-edge song co-occurrence graph ($\tilde{A} = D^{-1/2} A D^{-1/2}$) in fp32 with learnable layer weights $\alpha = \mathrm{softmax}([\alpha_0, \alpha_1, \alpha_2])$ (learned `[0.265, 0.620, 0.114]`):
    $$v_s = \mathrm{norm}\!\left(\alpha_0 e^{(0)} + \alpha_1 \tilde{A} e^{(0)} + \alpha_2 \tilde{A}^2 e^{(0)}\right)$$
- **4-Head Taste-Attention User Tower $f_{\text{user}}(u)$**:
  - Attends over a user's interacted songs via 4 learned taste query heads + weighted residual pooling, so *any* user or updated like set projects directly into $\mathbb{S}^{255}$ without retraining.
- **Multi-Task Contrastive Objective with 4,096 Hard Negatives**:
  1. **User–Song Hard-Negative InfoNCE Loss** (strictly unique users per batch, false-negative masking, plus a 4,096-song sampled negative pool with semi-hard negative emphasis $\beta = 0.30$).
  2. **Song–Song Co-Occurrence InfoNCE Loss**: aligns YouTube Music watch-radio and playlist co-occurring pairs.
  3. **Multi-Label Tag Alignment + Dual-Audio Distillation + Hyperspherical Uniformity Loss**: keeps semantic & acoustic axes smooth and isotropic (effective rank `74.61`, Int8 quantization cosine error `0.000024`).

### 2.4 Interpretability & Manipulation Primitives
After training, the exporter computes:
- **Home Vector ($u_{\text{home}}$)** & **Personal Taste Facets (Sub-Homes)**: Nick's global projected vector plus 5 K-means sub-taste centroids across his library.
- **Top-20 Principal Taste Axes (PCA)**: Eigenvectors of the centered song embedding matrix, labeled at both poles (`+` / `-`) using representative tags and artists.
- **Calibrated Genre & AudioSet-527 Acoustic Steering Axes**:
  - **Genre Concept Axes**: L2-regularized logistic probes + manifold centroids in $\mathbb{S}^{255}$ (achieving 80–100% purity@10 at 70% geodesic slerp from Home).
  - **Audio Sonic Axes (`ast_sonic_axes.py`)**: Uses the exact pretrained 527-class AudioSet classifier head of `MIT/ast-finetuned-audioset-10-10-0.4593` applied directly to the saved L2-normalized 768-D AST embeddings (exact identity via LayerNorm scale invariance) to calibrate 8 orthogonal acoustic axes (`Warm & Acoustic`, `Heavy & Distorted`, `Chill & Ambient`, `High Energy & Electronic`, `Piano & Orchestral`, `Sad & Melancholic`, `Bright & Upbeat`, `Purely Instrumental`), achieving held-out probe AUCs of `0.971–0.998` and `+0.74σ` to `+3.36σ` acoustic shifts at 55% geodesic slerp.
- **14 Archetypal 2026 Listener Anchors** & **16 Constellation Clusters** + **2D Cosine t-SNE Projection**.

### 2.5 Latent Space Operations (Client-Side Pure Math)
All operations keep $u \in \mathbb{S}^{255}$:
- **Perturb**: $u' = \mathrm{norm}(u + \varepsilon \cdot \mathrm{norm}(z))$, $z \sim \mathcal{N}(0, I_{256})$.
- **Orthogonal Perturb** (escape local echo chamber): project $z_\perp = z - (z^\top u) u$, then $u' = \cos(\theta) u + \sin(\theta) \mathrm{norm}(z_\perp)$ for exact angular step $\theta$.
- **Steer along axis $a$**: $u' = \mathrm{norm}(u + \delta \cdot a)$.
- **Slerp (Geodesic Interpolation)** between $u_0$ and $u_1$ at $t \in [0, 1]$:
  $$\mathrm{slerp}(u_0, u_1; t) = \frac{\sin((1-t)\Omega)}{\sin \Omega} u_0 + \frac{\sin(t\Omega)}{\sin \Omega} u_1, \qquad \Omega = \arccos(u_0^\top u_1)$$
- **Vector Arithmetic (Song Alchemy)**: $u' = \mathrm{norm}(u + \alpha(v_A - v_B))$.
- **Teleport**: $u' = v_{\text{target}}$ (song, artist centroid, playlist centroid, cluster centroid, archetypal user, random $\mathbb{S}^{255}$ point, or antipode $-u_{\text{home}}$).
- **Live Gravity**: When enabled, liking song $s$ updates $u \leftarrow \mathrm{slerp}(u, v_s; 0.12)$; disliking pushes $u \leftarrow \mathrm{norm}(u - 0.18 v_s)$.

---

## 3. Data Formats & Quantization

To keep initial page load fast (~1–3 MB transferred over CloudFront gzip/brotli):
- `catalog/songs.json` — Compact column-oriented or array metadata (`id`, `videoId`, `title`, `artist`, `album`, `durationSec`, `thumb`, `tags`, `cluster`, `x`, `y`, `inLibrary`, `isLiked`).
- `catalog/embeddings.i8` — Raw binary `Int8Array` (`N × 256` bytes) + per-vector `Float32` scale factor (or uniform unit-norm scale `1/127`), reconstructed to unit `Float32Array` on load with `< 0.002` cosine error.
- `catalog/space.json` — `homeVector` (256 floats), `pcaAxes` (top 16–24 axes with pole labels & explained variance), `conceptAxes` (named semantic probe vectors), `clusters` (names, colors, centroids), `archetypes` (real training-cohort user vectors), `importedPlaylists`, and `metrics` (model eval stats).

---

## 4. Backend API & DynamoDB Schema

### 4.1 DynamoDB Single-Table Design (`latent-tuner-state`)
Billing mode: `PAY_PER_REQUEST`. Partition key `pk` (String), sort key `sk` (String).

| Entity | `pk` | `sk` | Attributes |
| --- | --- | --- | --- |
| User Profile / Active State | `USER#<userId>` | `STATE` | `activeVector` (float[256] or base64 f16), `history` (trail points), `liveGravity`, `updatedAt` |
| Track Feedback (Like/Dislike) | `USER#<userId>` | `FEEDBACK#<songId>` | `songId`, `status` (`like` \| `dislike`), `updatedAt` |
| Playlist | `USER#<userId>` | `PLAYLIST#<playlistId>` | `id`, `name`, `description`, `songIds` (list), `source` (`custom` \| `ytm`), `createdAt`, `updatedAt` |
| Latent Bookmark | `USER#<userId>` | `BOOKMARK#<bookmarkId>` | `id`, `name`, `note`, `vector` (float[256]), `x`, `y`, `createdAt` |

### 4.2 REST API Endpoints (served at `/api/*` via CloudFront → Lambda)
- `GET /api/health` — Service health and table connectivity check.
- `GET /api/state` — Hydrates full user state (`likes`, `dislikes`, `playlists`, `bookmarks`, `activeState`) in one request on page load.
- `PUT /api/state/cursor` — Persists active latent position & settings (`liveGravity`).
- `PUT /api/feedback/{songId}` — Sets `like`, `dislike`, or clears (`none`).
- `POST /api/playlists` — Creates a new playlist.
- `PUT /api/playlists/{playlistId}` — Updates playlist metadata or track list.
- `DELETE /api/playlists/{playlistId}` — Deletes a custom playlist.
- `POST /api/bookmarks` — Saves a named 256-D latent coordinate.
- `DELETE /api/bookmarks/{bookmarkId}` — Deletes a bookmark.

All endpoints accept an optional `X-User-Id` header (validated slug, defaulting to `nick`) so future authenticated accounts slot in without breaking schema or clients.

---

## 5. AWS Infrastructure & Security

Declared in `infra/template.yaml` (stack `latent-tuner` in `us-east-1`):
- **Private S3 Bucket**: SSE-AES256, versioning enabled, all public access blocked, TLS-only bucket policy, CloudFront OAC read-only access.
- **CloudFront Distribution**:
  - Custom domain `latent-tuner.nicktitterton.com` with ACM DNS-validated certificate and Route 53 A + AAAA alias records (`Z3NPD7ZKTNMKES`).
  - Default behavior (`/*`): S3 origin with caching and SPA fallback (`403`/`404` -> `/index.html` only for non-API paths, or CloudFront Function URI rewrite so `/api/*` errors are never masked!).
  - `/api/*` behavior: Lambda Function URL origin, `CachingDisabled`, `AllViewerExceptHostHeader`, all HTTP methods (`GET, HEAD, OPTIONS, PUT, POST, PATCH, DELETE`).
  - Security headers policy aligned with YouTube IFrame Player (`frame-src https://www.youtube.com https://www.youtube-nocookie.com`, `script-src 'self' https://www.youtube.com https://s.ytimg.com`, `img-src 'self' data: blob: https://lh3.googleusercontent.com https://i.ytimg.com https://yt3.ggpht.com`).
- **Lambda Function**: Python 3.12 ZIP package (`arm64`, 256 MB RAM, 15s timeout), least-privilege IAM policy scoped exclusively to `latent-tuner-state` DynamoDB table + CloudWatch Logs (14-day retention).
- **DynamoDB Table**: `PAY_PER_REQUEST`, Point-in-Time Recovery optional/off for zero fixed cost, SSE enabled.

---

## 6. Evaluation & Testing Strategy

1. **ML Evaluation (`src/latent_tuner/evaluate.py`)**:
   - Held-out 20% split on Nick's library AND held-out multi-user interactions.
   - Metrics: `Recall@10`, `Recall@20`, `Recall@50`, `NDCG@20`, `MRR`, plus embedding isotropy / uniformity (effective rank & mean pairwise cosine) so the hypersphere does not collapse!
   - Baselines: Random, Popularity, Content-Only SVD vs. Trained 256-D Two-Tower Embedder.
2. **Backend Tests (`tests/test_backend.py`)**:
   - Unit & handler integration tests with in-memory DynamoDB mock covering CRUD for feedback, playlists, bookmarks, cursor state, input validation, and error handling.
3. **Frontend Tests (`web/src/**/*.test.ts`)**:
   - Vitest coverage for 256-D latent math (unit norm invariants, orthogonal step exactness, slerp endpoints/midpoints, antipode cosine `-1`, vector arithmetic, ranking/discovery filtering) and store/API reconciliation.
4. **Deployment Verification (`scripts/deploy-aws.sh`)**:
   - Verifies clean build, runs all checks, deploys CloudFormation + Lambda + S3 sync + CloudFront invalidation, and checks live `https://latent-tuner.nicktitterton.com/` and `https://latent-tuner.nicktitterton.com/api/health`.
