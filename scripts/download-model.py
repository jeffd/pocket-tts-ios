#!/usr/bin/env python3
"""
Download upstream Pocket TTS language packs for the iOS bundle layout.

By default this downloads the English pack into:

    models/kyutai-pocket-ios/english/
        config.yaml
        model.safetensors
        tokenizer.model
        voices/*.safetensors
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

try:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError
except ImportError:
    print("ERROR: huggingface_hub not installed")
    print("Run: pip install huggingface_hub")
    sys.exit(1)


UPSTREAM_VARIANTS = [
    "english",
    "english_2026-01",
    "english_2026-04",
    "french_24l",
    "german",
    "german_24l",
    "italian",
    "italian_24l",
    "portuguese",
    "portuguese_24l",
    "spanish",
    "spanish_24l",
]

VOICE_SLUGS = [
    "alba",
    "anna",
    "azelma",
    "bill_boerst",
    "caro_davy",
    "charles",
    "cosette",
    "eponine",
    "eve",
    "fantine",
    "george",
    "jane",
    "javert",
    "jean",
    "marius",
    "mary",
    "michael",
    "paul",
    "peter_yearsley",
    "stuart_bell",
    "vera",
]

POCKET_TTS_RELEASE_TAG = "v2.0.0"
CLONING_REPO_REVISION = "39592ff23c9ef80098bb74895d104c26275fe2c9"
NON_CLONING_REPO_REVISION = "d29db7978e464fb90cb3359ee0c69a273b9142cc"
CONFIG_BASE_URL = f"https://raw.githubusercontent.com/kyutai-labs/pocket-tts/{POCKET_TTS_RELEASE_TAG}/pocket_tts/config"
CLONING_REPO = "kyutai/pocket-tts"
NON_CLONING_REPO = "kyutai/pocket-tts-without-voice-cloning"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Pocket TTS model packs")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent.parent / "models" / "kyutai-pocket-ios",
        help="Destination directory for the pack root",
    )
    parser.add_argument(
        "--variant",
        action="append",
        dest="variants",
        choices=UPSTREAM_VARIANTS,
        help="Language pack to download. Can be provided multiple times.",
    )
    parser.add_argument(
        "--all-variants",
        action="store_true",
        help="Download every known upstream language pack",
    )
    parser.add_argument(
        "--without-voice-cloning",
        action="store_true",
        help="Download the non-cloning gated-free weights instead of the cloning-enabled repo",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace any existing downloaded packs without prompting",
    )
    parser.add_argument(
        "--list-variants",
        action="store_true",
        help="Print the supported upstream variants and exit",
    )
    return parser.parse_args()


def selected_variants(args: argparse.Namespace) -> list[str]:
    if args.all_variants:
        return UPSTREAM_VARIANTS
    if args.variants:
        return args.variants
    return ["english"]


def describe_hf_error(repo_id: str, filename: str, exc: Exception) -> str:
    if isinstance(exc, GatedRepoError):
        return (
            f"Access denied for {repo_id}/{filename}. Accept the model terms on "
            f"https://huggingface.co/{repo_id} and authenticate locally with `hf auth login`."
        )
    if isinstance(exc, HfHubHTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            return (
                f"Access denied for {repo_id}/{filename} (HTTP {status}). "
                f"Authenticate locally with `hf auth login` and ensure the repo terms are accepted."
            )
        return f"Failed to download {repo_id}/{filename}: {exc}"
    return f"Failed to download {repo_id}/{filename}: {exc}"


def download_hf_file(repo_id: str, revision: str, filename: str) -> Path:
    try:
        return Path(hf_hub_download(repo_id=repo_id, revision=revision, filename=filename))
    except Exception as exc:  # pragma: no cover - network/auth path
        raise RuntimeError(describe_hf_error(repo_id, filename, exc)) from exc


def download_config(variant: str, destination: Path) -> None:
    url = f"{CONFIG_BASE_URL}/{variant}.yaml"
    try:
        with urllib.request.urlopen(url) as response:
            destination.write_bytes(response.read())
    except urllib.error.HTTPError as exc:  # pragma: no cover - network path
        raise RuntimeError(f"Failed to download upstream config {url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - network path
        raise RuntimeError(f"Failed to download upstream config {url}: {exc.reason}") from exc


def ensure_clean_dir(path: Path, force: bool) -> None:
    if path.exists():
        if not force:
            raise RuntimeError(f"{path} already exists. Re-run with --force to replace it.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def download_variant(output_root: Path, variant: str, repo_id: str, revision: str, force: bool) -> None:
    pack_dir = output_root / variant
    voices_dir = pack_dir / "voices"
    ensure_clean_dir(pack_dir, force=force)
    voices_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nDownloading {variant} from {repo_id}@{revision}...")

    model_file = download_hf_file(repo_id, revision, f"languages/{variant}/model.safetensors")
    shutil.copy2(model_file, pack_dir / "model.safetensors")

    tokenizer_file = download_hf_file(repo_id, revision, f"languages/{variant}/tokenizer.model")
    shutil.copy2(tokenizer_file, pack_dir / "tokenizer.model")

    download_config(variant, pack_dir / "config.yaml")

    for slug in VOICE_SLUGS:
        embedding_file = download_hf_file(repo_id, revision, f"languages/{variant}/embeddings/{slug}.safetensors")
        shutil.copy2(embedding_file, voices_dir / f"{slug}.safetensors")

    print(f"  -> {pack_dir}")


def main() -> None:
    args = parse_args()

    if args.list_variants:
        print("\n".join(UPSTREAM_VARIANTS))
        return

    repo_id = NON_CLONING_REPO if args.without_voice_cloning else CLONING_REPO
    revision = NON_CLONING_REPO_REVISION if args.without_voice_cloning else CLONING_REPO_REVISION
    variants = selected_variants(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        for variant in variants:
            download_variant(args.output_dir, variant, repo_id, revision, force=args.force)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    print("\nDownloaded packs:")
    for variant in variants:
        print(f"  {args.output_dir / variant}")


if __name__ == "__main__":
    main()
