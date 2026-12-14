# Latent Tuner — Development Log

## 2026-12-13 — Project Kickoff & Architecture Decisions

### Decisions
- **Location & Domain**: `~/latent-tuner`, public GitHub repo `NTitterton/latent-tuner`, live at `https://latent-tuner.nicktitterton.com`.
- **YouTube Music Data**: Import Nick's library (liked songs, playlists, recent history, library artists) via `ytmusicapi` browser headers stored locally in `.local/browser.json` (gitignored), plus playable multi-genre YouTube Music radio/related catalog expansion.
- **Multi-User Training Data**: Combine Nick's library + YouTube Music radio co-occurrence graph with public multi-user collaborative listening data so the 256-D unit-hypersphere embedder learns true multi-user taste geometry across diverse musical regions.
- **Hosting Architecture**: Private S3 + CloudFront OAC + ACM + Route 53 (`Z3NPD7ZKTNMKES`) for the Vite/React/TS static app and quantized 256-D embeddings, plus a serverless Python Lambda + DynamoDB (`PAY_PER_REQUEST`) API at `/api/*` for cross-device synced likes, dislikes, custom playlists, and saved latent bookmarks.
- **Playback**: Embedded YouTube IFrame Player API using real YouTube Music `videoId`s.

### Milestones
- [x] Inspected sibling project conventions (`missfop`, `skyscrapers`, `sts2-card-selector`, `tb2-tools`, `packing`)
- [x] Verified GitHub (`NTitterton`) and AWS (`369782989801`) CLI auth
- [ ] Scaffold repo, `uv` environment, `ytmusicapi` auth/ingestion CLI, and push initial commit to GitHub
- [ ] Import Nick's YouTube Music data + public multi-user dataset
- [ ] Train & evaluate 256-D two-tower neural embedder (log benchmark metrics here)
- [ ] Build Lambda + DynamoDB backend and React/Vite Latent Tuner web app
- [ ] Deploy CloudFormation stack and verify live at `https://latent-tuner.nicktitterton.com`
