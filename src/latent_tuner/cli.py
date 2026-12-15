"""Command-line interface for Latent Tuner data ingestion, training, and export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_tuner.ytm_ingest import (
    DEFAULT_AUTH_PATH,
    RAW_DIR,
    IngestConfig,
    ingest_youtube_music,
    setup_browser_auth,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="latent-tuner",
        description="Latent Tuner data pipeline, 256-D embedder training, and web export.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    auth_p = sub.add_parser("auth", help="Save YouTube Music browser headers to .local/browser.json")
    auth_p.add_argument("--out", type=Path, default=DEFAULT_AUTH_PATH)
    auth_p.add_argument("--from-file", type=Path, default=None, help="Read headers or cURL from file")
    auth_p.add_argument(
        "--from-clipboard",
        action="store_true",
        help="Read headers or cURL directly from macOS clipboard (pbpaste)",
    )

    ytm_p = sub.add_parser("ingest-ytm", help="Download your YT Music library and expand song graph")
    ytm_p.add_argument("--auth", type=Path, default=DEFAULT_AUTH_PATH)
    ytm_p.add_argument("--out-dir", type=Path, default=RAW_DIR)
    ytm_p.add_argument("--user-seeds", type=int, default=80)
    ytm_p.add_argument("--radio-limit", type=int, default=25)
    ytm_p.add_argument("--genre-radio-limit", type=int, default=25)
    ytm_p.add_argument("--sleep", type=float, default=0.15)

    pub_p = sub.add_parser(
        "ingest-public",
        help="Download public multi-user listening & artist/genre tag data (Last.fm 2K)",
    )
    pub_p.add_argument("--out-dir", type=Path, default=Path("data/public"))
    pub_p.add_argument("--max-users", type=int, default=4000)

    lb_p = sub.add_parser(
        "ingest-listenbrainz",
        help="Download & stream-parse recent 2026 ListenBrainz multi-user listens",
    )
    lb_p.add_argument("--out-dir", type=Path, default=Path("data/public"))
    lb_p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    lb_p.add_argument("--days", type=int, default=3)
    lb_p.add_argument("--max-users", type=int, default=25000)
    lb_p.add_argument("--out-name", type=str, default="listenbrainz_2026.json")

    exp_ytm_p = sub.add_parser(
        "expand-ytm",
        help="Expand YT Music playable catalog with personal/bridge playlists & ListenBrainz neighbors",
    )
    exp_ytm_p.add_argument("--auth", type=Path, default=DEFAULT_AUTH_PATH)
    exp_ytm_p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    exp_ytm_p.add_argument("--public-dir", type=Path, default=Path("data/public"))
    exp_ytm_p.add_argument("--workers", type=int, default=5)
    exp_ytm_p.add_argument("--bridge-limit", type=int, default=180)
    exp_ytm_p.add_argument("--playlists-per-genre", type=int, default=5)

    s3_p = sub.add_parser("sync-s3", help="Archive datasets to private AWS S3 DataBucket")
    s3_p.add_argument("--snapshot", type=str, default="v2")
    s3_p.add_argument("--include-raw-archives", action="store_true")

    aud_p = sub.add_parser("embed-audio", help="Resolve audio previews & extract 512-D LAION-CLAP embeddings")
    aud_p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    aud_p.add_argument("--public-dir", type=Path, default=Path("data/public"))
    aud_p.add_argument("--out-dir", type=Path, default=Path("artifacts/audio"))
    aud_p.add_argument("--max-artist-queries", type=int, default=5000)
    aud_p.add_argument("--max-lookup-minutes", type=float, default=12.0)

    t2_p = sub.add_parser("train-v2", help="Train full-scale multimodal 256-D embedder (CLAP + BGE + 24k users)")
    t2_p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    t2_p.add_argument("--public-dir", type=Path, default=Path("data/public"))
    t2_p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    t2_p.add_argument("--epochs", type=int, default=65)
    t2_p.add_argument("--batch-size", type=int, default=512)
    t2_p.add_argument("--dim", type=int, default=256)
    t2_p.add_argument("--seed", type=int, default=42)

    aud3_p = sub.add_parser("embed-audio-v3", help="Streaming zero-expiry dual audio extractor (CLAP + AST)")
    aud3_p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    aud3_p.add_argument("--public-dir", type=Path, default=Path("data/public"))
    aud3_p.add_argument("--out-dir", type=Path, default=Path("artifacts/audio_v3"))
    aud3_p.add_argument("--max-artist-queries", type=int, default=8500)
    aud3_p.add_argument("--max-minutes", type=float, default=25.0)

    t3_p = sub.add_parser("train-v3", help="Train v3 LightGCN + 4096 Hard-Neg + Dual-Audio + 4-way ablations")
    t3_p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    t3_p.add_argument("--public-dir", type=Path, default=Path("data/public"))
    t3_p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    t3_p.add_argument("--ablation-epochs", type=int, default=28)
    t3_p.add_argument("--final-epochs", type=int, default=75)
    t3_p.add_argument("--batch-size", type=int, default=512)
    t3_p.add_argument("--seed", type=int, default=42)

    train_p = sub.add_parser("train", help="Train 256-D joint user-song two-tower neural embedder")
    train_p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    train_p.add_argument("--public-dir", type=Path, default=Path("data/public"))
    train_p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    train_p.add_argument("--epochs", type=int, default=45)
    train_p.add_argument("--dim", type=int, default=256)
    train_p.add_argument("--seed", type=int, default=42)

    exp_p = sub.add_parser("export-web", help="Export quantized 256-D embeddings and catalog for web")
    exp_p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    exp_p.add_argument("--out-dir", type=Path, default=Path("web/public/catalog"))

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "auth":
        info = setup_browser_auth(
            output_path=args.out,
            from_file=args.from_file,
            from_clipboard=args.from_clipboard,
        )
        print(json.dumps(info, indent=2))
        return

    if args.command == "ingest-ytm":
        stats = ingest_youtube_music(
            IngestConfig(
                auth_path=args.auth,
                output_dir=args.out_dir,
                user_radio_seeds=args.user_seeds,
                radio_limit=args.radio_limit,
                genre_radio_limit=args.genre_radio_limit,
                sleep_sec=args.sleep,
            )
        )
        print(json.dumps(stats, indent=2))
        return

    if args.command == "ingest-public":
        from latent_tuner.public_data import ingest_public_dataset

        stats = ingest_public_dataset(out_dir=args.out_dir, max_users=args.max_users)
        print(json.dumps(stats, indent=2))
        return

    if args.command == "ingest-listenbrainz":
        from latent_tuner.listenbrainz import ingest_listenbrainz

        stats = ingest_listenbrainz(
            out_dir=args.out_dir,
            raw_dir=args.raw_dir,
            num_days=args.days,
            max_users=args.max_users,
            out_filename=args.out_name,
        )
        print(json.dumps(stats, indent=2))
        return

    if args.command == "expand-ytm":
        from latent_tuner.ytm_expand import ExpandConfig, expand_ytm_catalog

        stats = expand_ytm_catalog(
            ExpandConfig(
                auth_path=args.auth,
                raw_dir=args.raw_dir,
                public_dir=args.public_dir,
                workers=args.workers,
                bridge_artist_limit=args.bridge_limit,
                playlists_per_genre=args.playlists_per_genre,
            )
        )
        print(json.dumps(stats, indent=2))
        return

    if args.command == "sync-s3":
        from latent_tuner.cloud_sync import sync_datasets_to_s3

        stats = sync_datasets_to_s3(
            snapshot=args.snapshot,
            include_raw_archives=args.include_raw_archives,
        )
        print(json.dumps(stats, indent=2))
        return

    if args.command == "embed-audio":
        from latent_tuner.audio_embed import AudioEmbedConfig, extract_clap_embeddings

        meta = extract_clap_embeddings(
            AudioEmbedConfig(
                raw_dir=args.raw_dir,
                public_dir=args.public_dir,
                out_dir=args.out_dir,
                max_artist_queries=args.max_artist_queries,
                max_lookup_minutes=args.max_lookup_minutes,
            )
        )
        print(json.dumps(meta, indent=2))
        return

    if args.command == "train-v2":
        from latent_tuner.train_v2 import TrainV2Config, train_v2_embedder

        report = train_v2_embedder(
            TrainV2Config(
                raw_dir=args.raw_dir,
                public_dir=args.public_dir,
                artifacts_dir=args.artifacts_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                dim=args.dim,
                seed=args.seed,
            )
        )
        print(json.dumps(report, indent=2))
        return

    if args.command == "embed-audio-v3":
        from latent_tuner.audio_embed_v3 import AudioV3Config, extract_dual_audio_streaming

        meta = extract_dual_audio_streaming(
            AudioV3Config(
                raw_dir=args.raw_dir,
                public_dir=args.public_dir,
                out_dir=args.out_dir,
                max_artist_queries=args.max_artist_queries,
                max_minutes=args.max_minutes,
            )
        )
        print(json.dumps(meta, indent=2))
        return

    if args.command == "train-v3":
        from latent_tuner.train_v3 import TrainV3Config, train_v3_and_ablations

        report = train_v3_and_ablations(
            TrainV3Config(
                raw_dir=args.raw_dir,
                public_dir=args.public_dir,
                artifacts_dir=args.artifacts_dir,
                ablation_epochs=args.ablation_epochs,
                final_epochs=args.final_epochs,
                batch_size=args.batch_size,
                seed=args.seed,
            )
        )
        print(json.dumps(report, indent=2))
        return

    if args.command == "train":
        from latent_tuner.train import TrainConfig, train_embedder

        report = train_embedder(
            TrainConfig(
                raw_dir=args.raw_dir,
                public_dir=args.public_dir,
                artifacts_dir=args.artifacts_dir,
                epochs=args.epochs,
                dim=args.dim,
                seed=args.seed,
            )
        )
        print(json.dumps(report, indent=2))
        return

    if args.command == "export-web":
        from latent_tuner.export_web import export_web_bundle

        stats = export_web_bundle(
            artifacts_dir=args.artifacts_dir,
            out_dir=args.out_dir,
        )
        print(json.dumps(stats, indent=2))
        return


if __name__ == "__main__":
    main()
