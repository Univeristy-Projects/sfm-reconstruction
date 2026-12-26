"""Calibrate a single camera from chessboard images and save K/distortion JSON.

Example
-------
python sfm/scripts/calibrate.py --images path/to/chessboard_images \
    --pattern 9 6 --square-size 25 --output sfm/results/calibration.json \
    --debug-dir sfm/results/calibration_debug

The output JSON can be passed to ``run_sfm.py --calibration``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Sequence

# Make ``sfm`` importable when this file is executed directly from any folder.
SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sfm.calibration import calibrate_chessboard, save_calibration  # noqa: E402
from sfm.io import list_image_paths  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chessboard camera calibration (single camera)."
    )
    parser.add_argument(
        "--images", nargs="+", required=True,
        help="Directory of chessboard images, or one or more image paths.",
    )
    parser.add_argument(
        "--pattern", nargs=2, type=int, metavar=("COLS", "ROWS"), default=[9, 6],
        help="Number of inner corners per row and column (default: 9 6).",
    )
    parser.add_argument(
        "--square-size", type=float, default=1.0,
        help="Board square size in any metric unit (default: 1.0).",
    )
    parser.add_argument(
        "--output", default="calibration.json",
        help="Output calibration JSON path (default: calibration.json).",
    )
    parser.add_argument(
        "--debug-dir", default=None,
        help="Optional directory for detected-corner debug images.",
    )
    return parser


def collect_calibration_images(items: Sequence[str]) -> List[Path]:
    """Expand directories to image paths while keeping explicit files."""
    paths: List[Path] = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            found = list_image_paths(p)
            if not found:
                raise FileNotFoundError(f"No images found in {p}")
            paths.extend(found)
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Input path does not exist: {p}")
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    paths = collect_calibration_images(args.images)
    pattern_size = (int(args.pattern[0]), int(args.pattern[1]))
    result = calibrate_chessboard(
        paths,
        pattern_size=pattern_size,
        square_size=float(args.square_size),
        save_debug_dir=args.debug_dir,
    )
    output = Path(args.output)
    metadata = {
        "used_images": result["used_images"],
        "per_image_mean_errors": result["per_image_mean_errors"],
        "pattern_size": result["pattern_size"],
        "square_size": result["square_size"],
    }
    save_calibration(
        output,
        result["K"],
        result["distortion"],
        image_size=result["image_size"],
        rms=result["rms_reprojection_error"],
        metadata=metadata,
    )
    print(f"Saved calibration to {output}")
    print(f"Used {len(result['used_images'])}/{len(paths)} images")
    print(f"RMS reprojection error: {result['rms_reprojection_error']:.4f} px")
    print("K =")
    print(json.dumps(result["K"].tolist(), indent=2))
    print("distortion =", result["distortion"].tolist())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
