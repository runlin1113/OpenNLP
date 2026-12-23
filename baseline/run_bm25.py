"""Run the pinned RETECO official baseline for Track 1a."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from baseline.artifacts import environment, sha256_file, utc_now, write_json
from baseline.data_check import DOMAINS
from baseline.download_data import DATA_REVISION
from baseline.runtime import configure_runtime


PINNED_RETECO_COMMIT = "7ee8acfa711639290bed5ff5b5a5aad9480ba539"
PINNED_SOURCE_SHA256 = "d3165c6365f22e1cc0a6d570dfba321c9bf93664a775803235a70f40827f429f"
DEFAULT_STARTER = Path(__file__).resolve().parents[1] / "third_party" / "RETECO" / "starter_kit" / "official_baseline.py"


def domain_inputs_ready(domain_dir: Path, splits: list[str]) -> bool:
    required = ["documents.jsonl", *[f"{kind}_{split}.{extension}" for split in splits for kind, extension in (("examples", "jsonl"), ("qrels", "txt"))]]
    return all((domain_dir / filename).is_file() for filename in required)


def process_tree_rss(process) -> int:
    """Include the real Python child behind the Windows venv launcher."""
    import psutil

    total = 0
    try:
        members = [process, *process.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    for member in members:
        try:
            total += member.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def _check_official_checkout(script: Path) -> None:
    repo = script.parent.parent
    if not script.is_file():
        raise FileNotFoundError(
            f"official baseline not found at {script}; clone RETECO into third_party/RETECO "
            f"and checkout {PINNED_RETECO_COMMIT}"
        )
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout.strip() != PINNED_RETECO_COMMIT:
        raise ValueError(
            f"official RETECO checkout must be {PINNED_RETECO_COMMIT}, found {result.stdout.strip()}"
        )
    if sha256_file(script) != PINNED_SOURCE_SHA256:
        raise ValueError("Official baseline source hash does not match the pinned source")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="local RETECO v1.1 data root")
    parser.add_argument("--out", type=Path, required=True, help="new, dedicated output directory")
    parser.add_argument("--splits", nargs="+", choices=("train", "dev"), default=["train", "dev"])
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, help="optional Track 1 smoke-test domains")
    parser.add_argument("--official-script", type=Path, default=DEFAULT_STARTER)
    parser.add_argument("--mode", choices=("original", "track1a"), default="original", help="original runner or 1a-only adapter using the unchanged official retriever")
    parser.add_argument("--wait-data-seconds", type=int, default=0, help="optional bounded wait per domain while a pinned download is still running")
    args = parser.parse_args()
    if len(args.splits) != len(set(args.splits)) or (args.domains and len(args.domains) != len(set(args.domains))):
        parser.error("splits and domains must not contain duplicates")
    if args.wait_data_seconds < 0:
        parser.error("wait-data-seconds must be nonnegative")

    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"output directory is not empty; use a new run path: {args.out}")
    if not args.data.is_dir():
        raise FileNotFoundError(f"data directory not found: {args.data}")
    _check_official_checkout(args.official_script.resolve())
    args.out = args.out.resolve()
    args.data = args.data.resolve()
    args.official_script = args.official_script.resolve()
    runtime = configure_runtime()
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "environment.json", {**environment(), "runtime": runtime})
    manifest = {"started_utc": utc_now(), "status": "running", "mode": args.mode,
                "official_commit": PINNED_RETECO_COMMIT, "official_source_sha256": PINNED_SOURCE_SHA256,
                "data": str(args.data), "data_revision": DATA_REVISION, "splits": args.splits, "domains": args.domains or list(DOMAINS),
                "command": sys.argv, "deterministic": True, "seed": None,
                "input_fields": ["query", "document.content"], "parameters": {"k1": 0.9, "b": 0.4},
                "opennlp_base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "code_sha256": {str(path.relative_to(Path.cwd())): sha256_file(path) for path in sorted(Path("baseline").resolve().glob("*.py"))}}
    write_json(args.out / "manifest.json", manifest)

    command = [
        sys.executable,
        str(args.official_script.resolve()),
        "--data",
        str(args.data.resolve()),
        "--out",
        str(args.out.resolve()),
        "--splits",
        *args.splits,
    ]
    if args.domains:
        command.extend(["--track1", *args.domains])
    command.append("--track2")
    commands = [command]
    if args.mode == "track1a":
        commands = [[sys.executable, "-m", "baseline.track1a_worker", "--official-script", str(args.official_script.resolve()),
                     "--data", str(args.data), "--out", str(args.out / "track1_tempo" / domain),
                     "--domain", domain, "--splits", *args.splits] for domain in (args.domains or DOMAINS)]
    start = time.monotonic()
    try:
        import psutil
        resources = []
        for index, command in enumerate(commands):
            if args.mode == "track1a":
                domain = (args.domains or DOMAINS)[index]
                deadline = time.monotonic() + args.wait_data_seconds
                while not domain_inputs_ready(args.data / "track1_tempo" / domain, args.splits):
                    if time.monotonic() >= deadline:
                        raise FileNotFoundError(f"inputs not ready for {domain}")
                    print(f"Waiting for complete {domain} download...", flush=True)
                    time.sleep(5)
            print("Running:", subprocess.list2cmdline(command), flush=True)
            peak = 0
            with (args.out / f"process_{index:02}.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                monitored = psutil.Process(process.pid)
                child_start = time.monotonic()
                while process.poll() is None:
                    try:
                        peak = max(peak, process_tree_rss(monitored))
                    except psutil.NoSuchProcess:
                        pass
                    time.sleep(0.5)
                resources.append({"command": command, "returncode": process.returncode,
                                  "wall_seconds": time.monotonic() - child_start, "peak_process_tree_rss_bytes": peak,
                                  "memory_sampling_seconds": 0.5})
                write_json(args.out / "resources.json", resources)
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, command)
        manifest["status"] = "completed"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        manifest["finished_utc"] = utc_now()
        manifest["wall_seconds"] = time.monotonic() - start
        write_json(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
