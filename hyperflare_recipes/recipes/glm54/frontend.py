# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Annotate and verify frontend assets for GLM-5.4 checkpoints."""

from __future__ import annotations

from pathlib import Path

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.frontend import annotated_template_asset, downloaded_template_asset

ASSETS = Path(__file__).with_name("assets")


def chat_template_asset(snapshot: str | Path, *, cache_dir=None) -> dict[str, str]:
    """Return the message-boundary-annotated chat template asset for a GLM-5.4 snapshot."""
    template_path = Path(snapshot) / "chat_template.jinja"
    patch_path = ASSETS / "chat_template.patch.json"
    if template_path.is_file():
        try:
            return annotated_template_asset(template_path.read_bytes(), patch_path)
        except ValueError:
            pass
    return downloaded_template_asset(patch_path, cache_dir=cache_dir)


def runtime_assets(snapshot: str | Path, *, cache_dir=None) -> dict[str, dict[str, str]]:
    """Return verified tokenizer and annotated chat template descriptors for native core export."""
    root = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(root / "tokenizer.json"),
        "chat_template": chat_template_asset(root, cache_dir=cache_dir),
    }
