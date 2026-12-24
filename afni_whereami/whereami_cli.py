import argparse, sys

from pathlib import Path
from typing import get_args

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "server"))

from fastapi import HTTPException
from whereami_middleman import Orientation, TemplateSpace, run_pipeline


def _get_cmd_args():
    parser = argparse.ArgumentParser(
        description="Pipeline for looking up MNI coordinates with AFNI's whereami."
    )

    parser.add_argument(
        "--mni_coordinate",
        dest="mni_coordinate",
        required=True,
        nargs=3,
        type=float,
        help="The X, Y, and Z coordinates in mm in the selected template space.",
    )
    parser.add_argument(
        "--input_orientation",
        dest="input_orientation",
        required=False,
        default="RAS",
        choices=list(get_args(Orientation)),
        help=(
            "Positive directions of the X, Y, and Z axes. Coordinates are converted "
            "to RAS before the lookup. Use RAS for AFNI LPI and LPS for AFNI RAI."
        ),
    )
    parser.add_argument(
        "--dst_dir",
        dest="plot_dst_dir",
        required=False,
        default=None,
        help=(
            "The root of the output directory for the plot. "
            "Nothing is saved if no location is given."
        ),
    )
    parser.add_argument(
        "--template_space",
        dest="template_space",
        required=True,
        choices=list(get_args(TemplateSpace)),
        help="Coordinate space the coordinate is in.",
    )
    parser.add_argument(
        "--transform_method",
        dest="transform_method",
        required=False,
        default="Lancaster",
        choices=["Lancaster", "Brett"],
        help="Method used to transform a Talairach coordinate to MNI space.",
    )

    return parser


if __name__ == "__main__":
    parser = _get_cmd_args()
    args = parser.parse_args()

    try:
        output_text, output, coordinate_transform_text, _ = run_pipeline(**vars(args))
    except HTTPException as error:
        parser.error(error.detail)

    if coordinate_transform_text != "Placeholder":
        print(coordinate_transform_text)

    if output:
        for content in output.values():
            if sphere_filename := content.get("afni_sphere_filename"):
                print(f"Plot saved to: {sphere_filename}")

    print(output_text)
