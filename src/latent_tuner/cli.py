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
        help="Download public multi-user listening & artist/genre tag data",
    )
    pub_p.add_argument("--out-dir", type=Path, default=Path("data/public"))
    pub_p.add_argument("--max-users", type=int, default=4000)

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
