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

### 2.2 Training Data Sources
To construct a meaningful, globally navigable latent space where both local neighborhood discovery and long-range teleportation work:

1. **Nick's YouTube Music Library (`ytmusicapi`)**:
   - Liked songs, personal playlists, listening history, library songs & artists.
   - Provides Nick's ground-truth interaction signals and initial playlist definitions.
2. **Playable YouTube Music Song Graph (`ytmusicapi` catalog expansion)**:
   - Starting from Nick's library songs PLUS a curated multi-genre anchor set spanning the wider musical universe (jazz, classical, electronic, hip-hop, rock, indie, ambient, metal, folk, R&B/soul, funk, pop, Latin/bossa nova, afrobeat, synthwave, post-rock, country, soundtracks/VGM, experimental, etc.), we crawl YouTube Music watch-radio (`get_watch_playlist`) and song-related neighborhoods.
   - Produces:
     - Verified playable `videoId`, title, artists, album, duration, thumbnail URL.
     - Directed/undirected **song–song co-listen radio edges** reflecting YouTube Music's own transition graph.
3. **Multi-User Listening Interactions (Public Collaborative Data)**:
   - Public real-user listening/co-occurrence data (Last.fm / MusicBrainz / ListenBrainz multi-user taste profiles + community genre/mood tags) mapped onto artists and tracks, plus multi-user playlist/radio sessions.
   - Gives the neural network **thousands of real listeners** so user vectors occupy a true collaborative manifold rather than collapsing around a single user.

### 2.3 Two-Tower Hybrid Contrastive Neural Network
A lightweight PyTorch model trained on Apple Silicon MPS / CPU:

- **Song Tower $f_{\text{song}}(s)$**:
  - Fuses three complementary representations:
    1. **Content & Metadata Branch**: Multi-hot/TF-IDF + SVD semantic features over artist name, track title, album, genre/mood tags, decade/era, and duration, projected through a 2-layer Residual MLP (`LayerNorm + GELU + Dropout`).
    2. **Artist Embedding Branch**: Learnable 128-D artist embedding shared across tracks by the same artist (improves generalization and cold-start stability).
    3. **Track Residual ID Embedding**: Learnable 256-D residual offset regularized with weight decay so collaborative signals refine content priors without overfitting sparse tracks.
  - Output is L2-normalized onto $\mathbb{S}^{255}$.
- **User Tower $f_{\text{user}}(u)$**:
  - Attention-weighted history encoder over a user's interacted songs (plus optional learnable user residual during training):
    $$\tilde{u} = \mathrm{MLP}_{\text{user}}\!\left(\sum_{s \in \mathcal{H}_u} \alpha_s v_s\right), \qquad u = \frac{\tilde{u}}{\|\tilde{u}\|_2}$$
  - **Key property**: Because the User Tower is a function of song embeddings, *any* new user (or updated like set!) can be projected into $\mathbb{S}^{255}$ without retraining!
- **Multi-Task Contrastive Objective**:
  1. **User–Song InfoNCE Loss** (symmetric CLIP-style with learnable temperature $\tau$, in-batch + hard negatives): pulls users toward their listened/liked songs and separates non-interacted songs.
  2. **Song–Song Co-Occurrence InfoNCE Loss**: pulls YouTube Music watch-radio neighbors and playlist co-occurring songs together on $\mathbb{S}^{255}$.
  3. **Tag / Genre Alignment Loss**: multi-label BCE / cosine prototype loss against normalized genre/mood tag targets so semantic axes stay smooth and linear across the hypersphere.

### 2.4 Interpretability & Manipulation Primitives
After training, the exporter computes:
- **Home Vector ($u_{\text{home}}$)**: Nick's projected vector from his YouTube Music likes/history.
- **Top-24 Principal Taste Axes (PCA)**: Eigenvectors of the centered song embedding matrix, automatically labeled at both positive (`+`) and negative (`-`) poles using the top representative tags & exemplar artists.
- **Semantic Concept Steering Vectors**: L2-regularized Ridge/Logistic probe directions in $\mathbb{R}^{256}$ for major musical attributes (e.g., Electronic, Acoustic, Energetic, Chill/Ambient, Rock/Guitar, Hip-Hop/Rap, Jazz/Soul, Classical/Orchestral, Pop/Upbeat, Dark/Heavy, Experimental/Niche).
- **Archetypal Listener Anchors**: K-means / medoid real user vectors from the multi-user training set ("Jazz Purist", "Indie Dreamer", "Club & Synth", etc.) so Nick can teleport into another listener's shoes.
- **2D Constellation Projection**: UMAP (or PCA+t-SNE fallback) 2D coordinates `(x, y)` normalized to `[-1, 1]` for smooth interactive rendering.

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
