"""Write results/v2/channels.json from the training-only channel/regime analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cmapss  # noqa: E402


def main() -> None:
    manifest = cmapss.build_channels_manifest()
    out = REPO_ROOT / "results" / "v2" / "channels.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out.relative_to(REPO_ROOT).as_posix()}")
    for subset, info in manifest["subsets"].items():
        print(
            f"{subset}: regimes={info['regime_count']} "
            f"dropped={info['dropped_channels']} active={info['n_active_channels']}"
        )


if __name__ == "__main__":
    main()
