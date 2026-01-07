import argparse
import os
import re
from pathlib import Path


def parse_kv_list(text: str) -> dict:
    metrics = {}
    for part in text.split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip()
        value = value.strip()
        try:
            value = float(value)
        except ValueError:
            pass
        metrics[key] = value
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload metrics parsed from HTGformer text logs to Weights & Biases."
    )
    parser.add_argument("--logfile", required=True, help="Path to a .log file.")
    parser.add_argument("--project", required=True, help="W&B project name.")
    parser.add_argument("--entity", default=None, help="W&B entity (user/org), optional.")
    parser.add_argument("--group", default=None, help="W&B group name, optional.")
    parser.add_argument(
        "--base-url",
        default=None,
        help="W&B server base URL (for iwandb), e.g. https://wandb.mycorp.com",
    )
    parser.add_argument(
        "--name-prefix",
        default=None,
        help="Prefix for W&B run names; defaults to logfile basename.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only parse and print what would be uploaded.",
    )
    args = parser.parse_args()

    log_path = Path(args.logfile).expanduser().resolve()
    if not log_path.exists():
        raise SystemExit(f"Log file not found: {log_path}")

    if args.base_url:
        os.environ["WANDB_BASE_URL"] = args.base_url

    epoch_re = re.compile(
        r"^\s*\[Run\s+(?P<run>\d+)\]\s+Epoch\s+(?P<epoch>\d+):\s+(?P<rest>.+?)\s*$"
    )
    result_re = re.compile(r"^\s*Run\s+(?P<run>\d+)\s+结果:\s+(?P<rest>.+?)\s*$")

    per_run_points: dict[int, list[tuple[int, dict]]] = {}
    per_run_result: dict[int, dict] = {}

    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = epoch_re.match(line)
            if m:
                run_idx = int(m.group("run"))
                epoch = int(m.group("epoch"))
                metrics = parse_kv_list(m.group("rest"))
                if metrics:
                    per_run_points.setdefault(run_idx, []).append((epoch, metrics))
                continue

            m = result_re.match(line)
            if m:
                run_idx = int(m.group("run"))
                metrics = parse_kv_list(m.group("rest"))
                if metrics:
                    per_run_result[run_idx] = metrics

    if not per_run_points:
        raise SystemExit(
            "No epoch metrics found. Expected lines like: [Run 1] Epoch  10: loss=..., ValAUC=..."
        )

    if args.dry_run:
        for run_idx in sorted(per_run_points.keys()):
            points = sorted(per_run_points[run_idx], key=lambda x: x[0])
            first_epoch = points[0][0]
            last_epoch = points[-1][0]
            keys = sorted({k for _, m in points for k in m.keys()})
            print(
                f"Run {run_idx}: epochs {first_epoch}..{last_epoch}, metrics={keys}, final={per_run_result.get(run_idx)}"
            )
        return 0

    import wandb

    name_prefix = args.name_prefix or log_path.stem
    for run_idx in sorted(per_run_points.keys()):
        run_name = f"{name_prefix}-run{run_idx}"
        wandb_run = wandb.init(
            project=args.project,
            entity=args.entity,
            group=args.group,
            name=run_name,
            config={
                "source_logfile": str(log_path),
                "parsed_run_index": run_idx,
            },
        )
        try:
            for epoch, metrics in sorted(per_run_points[run_idx], key=lambda x: x[0]):
                wandb.log(metrics, step=epoch)
            if run_idx in per_run_result:
                wandb_run.summary.update(per_run_result[run_idx])
        finally:
            wandb.finish()

    print(f"Uploaded parsed metrics from {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
