"""Training entrypoint.

This release focuses on model definition, checkpoint loading and evaluation.
Full retraining recipes should be adapted to the target dataset and hardware.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.parse_args()
    raise SystemExit("Training recipe is not bundled in this minimal release.")


if __name__ == "__main__":
    main()
