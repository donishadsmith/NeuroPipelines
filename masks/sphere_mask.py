"""
Better to use git submodule/lfs or fetch via OSF or AWS; however, this increases technical complexity
which defeats the purpose of the app and there may be firewall issues associated with downloading.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bidsaid.transforms import talairach_to_mni, transform_coordinates

from _general_utils import _check_coordinate, get_template_imgs


def create_transform_text(
    original_coordinate_space, original_coordinate, coordinate, transform_method, cohort
):
    if original_coordinate_space == "MNI":
        return "Placeholder"

    original_text = ", ".join(f"{value:g}" for value in original_coordinate)
    transformed_text = ", ".join(f"{value:g}" for value in coordinate)

    if cohort == "kids":
        text = (
            f"Converted the Talairach coordinates ({original_text}) to MNI space using "
            f"the {transform_method} method, then mapped the MNI estimate from "
            f"MNI152NLin2009cAsym to MNIPediatricAsym cohort-1 ({transformed_text})."
        )
    else:
        text = (
            f"Transformed the original Talairach coordinates ({original_text}) to MNI space "
            f"({transformed_text}) using the {transform_method} method."
        )

    return (
        f"{text}\n\n"
        "IMPORTANT: Talairach to MNI transforms are approximate and can be off by several millimeters. "
        "Coordinates near the cortical surface may land at the edge of the brain or just outside it."
    )


def run_pipeline(
    sphere_dst_dir,
    cohort,
    coordinate,
    sphere_radius,
    original_coordinate_space,
    transform_method,
    use_black_bg,
):
    import nibabel as nib, matplotlib.pyplot as plt
    from nilearn.plotting import plot_roi
    from matplotlib.colors import ListedColormap

    from bidsaid.files import get_entity_value
    from bidsaid.masking import create_sphere_mask

    _check_coordinate(coordinate)

    coordinate = list(map(float, coordinate))

    template_mask_path, template_img_path = get_template_imgs(cohort)

    template_mask = nib.load(template_mask_path)

    original_coordinate = coordinate
    if original_coordinate_space == "Talairach":
        coordinate = talairach_to_mni(coordinate, method=transform_method)

        if cohort == "kids":
            coordinate = transform_coordinates(
                coordinate,
                source="MNI152NLin2009cAsym",
                target="MNIPediatricAsym:cohort-1",
            )

    coord_name = "_".join(str(round(float(x), 6)) for x in coordinate)
    tpl = get_entity_value(template_mask_path, "tpl", return_entity_prefix=True)
    res = get_entity_value(template_mask_path, "res", return_entity_prefix=True)

    sphere_mask = create_sphere_mask(coordinate, sphere_radius, template_mask)

    figure, ax = plt.subplots(figsize=(10, 4))
    ax.remove()

    display = plot_roi(
        sphere_mask,
        figure=figure,
        bg_img=template_img_path,
        draw_cross=False,
        cmap=ListedColormap(["red"]),
        colorbar=False,
        black_bg=use_black_bg,
    )

    if sphere_dst_dir:
        sphere_name = (
            f"{tpl}_{res}_radius-{sphere_radius}mm_desc-sphere_mask_{coord_name}.nii.gz"
        )

        sphere_filename = Path(sphere_dst_dir) / sphere_name
        sphere_filename.parent.mkdir(parents=True, exist_ok=True)

        nib.save(sphere_mask, sphere_filename)

        plot_filename = sphere_filename.parent / sphere_filename.name.replace(
            ".nii.gz", ".png"
        )

        display.savefig(plot_filename, dpi=720)
    else:
        plot_filename = None
        sphere_filename = None

    return (
        sphere_filename,
        plot_filename,
        figure,
        create_transform_text(
            original_coordinate_space,
            original_coordinate,
            coordinate,
            transform_method,
            cohort,
        ),
    )
