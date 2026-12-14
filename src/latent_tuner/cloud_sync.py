"""Archive non-secret datasets and training artifacts to private AWS S3 data lake."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def resolve_data_bucket(stack_name: str = "latent-tuner", region: str = "us-east-1") -> str:
    out = subprocess.check_output(
        [
            "aws",
            "cloudformation",
            "describe-stacks",
            "--stack-name",
            stack_name,
            "--region",
            region,
            "--query",
            "Stacks[0].Outputs[?OutputKey==`DataBucketName`].OutputValue",
            "--output",
            "text",
        ],
        text=True,
    ).strip()
    if not out or out == "None":
        raise RuntimeError(f"DataBucketName output not found in stack {stack_name}")
    return out


def sync_datasets_to_s3(
    snapshot: str = "latest",
    stack_name: str = "latent-tuner",
    region: str = "us-east-1",
    include_raw_archives: bool = False,
) -> dict[str, Any]:
    """Upload curated datasets (excluding credentials/tokens) to private S3 DataBucket."""
    bucket = resolve_data_bucket(stack_name=stack_name, region=region)
    uploaded: list[str] = []

    files_to_upload = [
        (Path("data/public/lastfm_2k.json"), f"s3://{bucket}/snapshots/{snapshot}/public/lastfm_2k.json"),
        (Path("data/public/listenbrainz_2026.json"), f"s3://{bucket}/snapshots/{snapshot}/public/listenbrainz_2026.json"),
        (Path("data/raw/ytm_catalog.json"), f"s3://{bucket}/snapshots/{snapshot}/ytm/ytm_catalog.json"),
        (Path("artifacts/eval_report.json"), f"s3://{bucket}/snapshots/{snapshot}/artifacts/eval_report.json"),
    ]
    for local_path, s3_uri in files_to_upload:
        if local_path.exists():
            subprocess.check_call(["aws", "s3", "cp", str(local_path), s3_uri, "--region", region])
            uploaded.append(s3_uri)

    if include_raw_archives:
        lb_dir = Path("data/public/listenbrainz")
        if lb_dir.exists():
            s3_prefix = f"s3://{bucket}/raw/listenbrainz/"
            subprocess.check_call(
                ["aws", "s3", "sync", str(lb_dir), s3_prefix, "--region", region]
            )
            uploaded.append(s3_prefix)

    return {"bucket": bucket, "snapshot": snapshot, "uploaded": uploaded}
