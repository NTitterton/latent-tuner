#!/usr/bin/env python3
"""Launch ephemeral AWS g5.2xlarge GPU job for CLAP audio extraction & v2 multimodal training."""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

S3_REGION = "us-east-1"
GPU_REGION = "us-west-2"
MAIN_STACK = "latent-tuner"
GPU_STACK = "latent-tuner-gpu"


def run_cmd(cmd: list[str], capture: bool = False) -> str:
    if capture:
        return subprocess.check_output(cmd, text=True).strip()
    subprocess.check_call(cmd)
    return ""


def get_data_bucket() -> str:
    bucket = run_cmd(
        [
            "aws", "cloudformation", "describe-stacks",
            "--stack-name", MAIN_STACK,
            "--region", S3_REGION,
            "--query", "Stacks[0].Outputs[?OutputKey==`DataBucketName`].OutputValue",
            "--output", "text",
        ],
        capture=True,
    )
    if not bucket or bucket == "None":
        raise RuntimeError("DataBucketName not found in stack outputs.")
    return bucket


def build_code_tarball(repo_root: Path, out_tar: Path) -> None:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in ["pyproject.toml", "README.md", "src"]:
            p = repo_root / rel
            if p.exists():
                tf.add(p, arcname=rel, filter=lambda ti: None if "__pycache__" in ti.name else ti)


def launch_and_wait(instance_type: str, wait: bool) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bucket = get_data_bucket()
    run_id = datetime.now(UTC).strftime("v3-%Y%m%d-%H%M%S")
    s3_run = f"s3://{bucket}/runs/{run_id}"

    tar_path = repo_root / ".local" / "code.tar.gz"
    build_code_tarball(repo_root, tar_path)

    print(f"==> Uploading code & user_library.json to {s3_run}/", flush=True)
    run_cmd(["aws", "s3", "cp", str(tar_path), f"{s3_run}/code.tar.gz", "--region", S3_REGION])
    run_cmd([
        "aws", "s3", "cp",
        str(repo_root / "data/raw/user_library.json"),
        f"{s3_run}/user_library.json",
        "--region", S3_REGION,
    ])

    print(f"==> Deploying ephemeral GPU stack ({GPU_STACK} in {GPU_REGION}, {instance_type}, run_id={run_id})...", flush=True)
    run_cmd([
        "aws", "cloudformation", "deploy",
        "--stack-name", GPU_STACK,
        "--template-file", str(repo_root / "infra/gpu-runner.yaml"),
        "--capabilities", "CAPABILITY_IAM",
        "--region", GPU_REGION,
        "--parameter-overrides",
        f"DataBucketName={bucket}",
        f"RunId={run_id}",
        f"InstanceType={instance_type}",
    ])

    inst_id = run_cmd(
        [
            "aws", "cloudformation", "describe-stacks",
            "--stack-name", GPU_STACK,
            "--region", GPU_REGION,
            "--query", "Stacks[0].Outputs[?OutputKey==`InstanceId`].OutputValue",
            "--output", "text",
        ],
        capture=True,
    )
    print(f"==> Launched GPU instance {inst_id} (auto-terminates on completion).", flush=True)
    (repo_root / ".local" / "last_gpu_run.json").write_text(
        json.dumps({"runId": run_id, "bucket": bucket, "instanceId": inst_id, "s3Run": s3_run}, indent=2),
        encoding="utf-8",
    )

    if not wait:
        return

    job_ok = False
    try:
        print("==> Polling S3 status & log every 30s...", flush=True)
        last_log_lines = 0
        while True:
            time.sleep(30)
            # Print any new log lines
            log_check = subprocess.run(
                ["aws", "s3", "cp", f"{s3_run}/train.log", "-", "--region", S3_REGION],
                capture_output=True,
                text=True,
            )
            if log_check.returncode == 0 and log_check.stdout:
                lines = log_check.stdout.splitlines()
                if len(lines) > last_log_lines:
                    for line in lines[last_log_lines:]:
                        print(f"[GPU] {line}", flush=True)
                    last_log_lines = len(lines)

            # Check status.json
            st_check = subprocess.run(
                ["aws", "s3", "cp", f"{s3_run}/status.json", "-", "--region", S3_REGION],
                capture_output=True,
                text=True,
            )
            if st_check.returncode == 0 and st_check.stdout.strip():
                status = json.loads(st_check.stdout)
                print(f"==> GPU job finished: {status}", flush=True)
                job_ok = status.get("status") == "done"
                break

            # Safety check: if instance terminated unexpectedly without writing status.json
            state = run_cmd(
                [
                    "aws", "ec2", "describe-instances",
                    "--instance-ids", inst_id,
                    "--region", GPU_REGION,
                    "--query", "Reservations[0].Instances[0].State.Name",
                    "--output", "text",
                ],
                capture=True,
            )
            if state in ("terminated", "stopped", "shutting-down"):
                print(f"==> Instance state is {state}; stopping poll.", flush=True)
                break

        if job_ok:
            print("==> Downloading trained v3 artifacts from S3...", flush=True)
            run_cmd([
                "aws", "s3", "cp",
                f"{s3_run}/artifacts/",
                str(repo_root / "artifacts"),
                "--recursive",
                "--region", S3_REGION,
            ])
            (repo_root / "artifacts/audio_v3").mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "aws", "s3", "cp",
                    f"s3://{bucket}/snapshots/v3/audio/audio_meta_v3.json",
                    str(repo_root / "artifacts/audio_v3/audio_meta_v3.json"),
                    "--region", S3_REGION,
                ],
                check=False,
            )
    finally:
        print(f"==> Cleaning up ephemeral CloudFormation stack {GPU_STACK}...", flush=True)
        subprocess.run(
            ["aws", "cloudformation", "delete-stack", "--stack-name", GPU_STACK, "--region", GPU_REGION],
            check=False,
        )
        subprocess.run(
            ["aws", "cloudformation", "wait", "stack-delete-complete", "--stack-name", GPU_STACK, "--region", GPU_REGION],
            check=False,
        )
        print("==> Ephemeral GPU stack deleted cleanly ($0 ongoing cost).", flush=True)

    if not job_ok:
        raise RuntimeError("GPU training job failed; inspect S3 train.log above.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instance-type", default="g5.4xlarge")
    p.add_argument("--no-wait", action="store_true")
    args = p.parse_args()
    launch_and_wait(instance_type=args.instance_type, wait=not args.no_wait)


if __name__ == "__main__":
    main()
