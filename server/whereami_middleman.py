import requests, re
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from bidsaid.transforms import transform_coordinates
from fastapi import HTTPException

BASE_DIR = Path(__file__).parent
TEMPLATES_DIR = (
    BASE_DIR / "templates"
    if (BASE_DIR / "templates").exists()
    else BASE_DIR.parent / "templates"
)

TemplateSpace = Literal[
    "MNI pediatric cohort-1",
    "MNI pediatric cohort-2",
    "MNI pediatric cohort-3",
    "MNI pediatric cohort-4",
    "MNI pediatric cohort-5",
    "MNI pediatric cohort-6",
    "MNI adult",
    "Talairach",
]

PEDIATRIC_AGE_RANGES = {
    "cohort-1": "4.5-18.5",
    "cohort-2": "4.5-8.5",
    "cohort-3": "7-11",
    "cohort-4": "7.5-13.5",
    "cohort-5": "10-14",
    "cohort-6": "13-18.5",
}

COHORT_MAP = {
    **{
        cohort: {
            "template_mask_path": TEMPLATES_DIR
            / f"kids/tpl-MNIPediatricAsym_{cohort}_res-2_desc-brain_mask.nii.gz",
            "template_img_path": TEMPLATES_DIR
            / f"kids/tpl-MNIPediatricAsym_{cohort}_res-1_desc-brain_T1w.nii.gz",
        }
        for cohort in PEDIATRIC_AGE_RANGES
    },
    "adults": {
        "template_mask_path": TEMPLATES_DIR
        / "adults/tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz",
        "template_img_path": TEMPLATES_DIR
        / "adults/tpl-MNI152NLin2009cAsym_res-01_desc-brain_T1w.nii.gz",
    },
}
TARGETS_DICT = {
    "FS.afni.MNI2009c_asym": {
        "name": "Freesurfer MNI2009c DK parcellation",
        "target": "Atlas FS.afni.MNI2009c_asym: Freesurfer MNI2009c DK parcellation",
    },
    "Brodmann_Pijn_AFNI": {
        "name": "Brodmann atlas for MNI 2009c - Pijnenburg AFNI version",
        "target": "Atlas Brodmann_Pijn_AFNI: Brodmann atlas for MNI 2009c - Pijnenburg AFNI version",
    },
}

MNI_BOUNDS = {"x": (-96.0, 96.0), "y": (-132.0, 96.0), "z": (-78.0, 114.0)}


def get_template_imgs(cohort):
    return (
        COHORT_MAP[cohort]["template_mask_path"],
        COHORT_MAP[cohort]["template_img_path"],
    )


def to_cohort(template_space: TemplateSpace) -> str:
    match template_space:
        case _ if template_space.startswith("MNI pediatric"):
            return template_space.split(" ")[-1]
        case _:
            return "adults"


# https://github.com/fieldtrip/fieldtrip/blob/master/private/tal2mni.m
# Matthew Brent 2021 tal -> MNI
# https://brainmap.org/training/TalairachVersusMNI.pdf
def brett_transform(coord):
    rotn = np.array(
        [
            [1.0000, 0.0000, 0.0000, 0.0000],
            [0.0000, 0.9988, 0.0500, 0.0000],
            [0.0000, -0.0500, 0.9988, 0.0000],
            [0.0000, 0.0000, 0.0000, 1.0000],
        ]
    )

    upz = np.array(
        [
            [0.9900, 0.0000, 0.0000, 0.0000],
            [0.0000, 0.9700, 0.0000, 0.0000],
            [0.0000, 0.0000, 0.9200, 0.0000],
            [0.0000, 0.0000, 0.0000, 1.0000],
        ]
    )

    downz = np.array(
        [
            [0.9900, 0.0000, 0.0000, 0.0000],
            [0.0000, 0.9700, 0.0000, 0.0000],
            [0.0000, 0.0000, 0.8400, 0.0000],
            [0.0000, 0.0000, 0.0000, 1.0000],
        ]
    )

    coord = np.array(coord + [1.0])
    coord = np.dot(np.linalg.inv(rotn), coord)

    # Matrix used depends on if its below or above
    # the AC
    if coord[2] < 0:
        coord = np.dot(np.linalg.inv(downz), coord)
    else:
        coord = np.dot(np.linalg.inv(upz), coord)

    return (np.round(coord[:3], 1) + 0.0).tolist()


# Affine taken from nimare
# https://pmc.ncbi.nlm.nih.gov/articles/PMC6871323/
def lancaster_transform(coord):
    icbm_other_affine = np.array(
        [
            [0.9357, 0.0029, -0.0072, -1.0423],
            [-0.0065, 0.9396, -0.0726, -1.3940],
            [0.0103, 0.0752, 0.8967, 3.6475],
            [0.0000, 0.0000, 0.0000, 1.0000],
        ]
    )

    coord = np.dot(np.array(coord + [1]), np.linalg.inv(icbm_other_affine.T))[:3]

    return (np.round(coord[:3], 1) + 0.0).tolist()


TRANSFORM_DICT = {"Brett": brett_transform, "Lancaster": lancaster_transform}


def _check_mni_bounds(coordinate):
    for value, (low, high) in zip(coordinate, MNI_BOUNDS.values()):
        if not low <= value <= high:
            raise HTTPException(
                422,
                f"Transformed MNI coordinate ({', '.join(f'{item:g}' for item in coordinate)}) "
                "is outside the supported range.",
            )


def create_transform_text(
    original_template_space, original_coordinate, coordinate, transform_method
):
    if original_template_space == "MNI adult":
        return "Placeholder"

    original_text = ", ".join(f"{value:g}" for value in original_coordinate)
    transformed_text = ", ".join(f"{value:g}" for value in coordinate)

    if original_template_space == "Talairach":
        text = (
            f"Transformed the original Talairach coordinates ({original_text}) to MNI space "
            f"({transformed_text}) using the {transform_method} method."
        )
    else:
        cohort = to_cohort(original_template_space)
        text = (
            f"Transformed the original MNI pediatric coordinates ({original_text}) to MNI adult space "
            f"({transformed_text}) using a nonlinear registration (ANTs SyN) between the "
            f"MNIPediatricAsym {cohort} ({PEDIATRIC_AGE_RANGES[cohort]} years) and MNI152NLin2009cAsym templates. "
            "The adult-space coordinate is used for the AFNI lookup and 3D visualization, while figures drawn on the "
            "pediatric template use the original coordinate."
        )

    return text


def to_mni_adult(coordinate, template_space, transform_method="Lancaster"):
    coordinate = list(map(float, coordinate))

    match template_space:
        case "Talairach":
            return TRANSFORM_DICT[transform_method](coordinate)
        case _ if template_space.startswith("MNI pediatric"):
            cohort = template_space.split(" ")[-1]
            transformed_coordinate = transform_coordinates(
                coordinate,
                source=f"MNIPediatricAsym:{cohort}",
                target="MNI152NLin2009cAsym",
            )

            return (np.round(transformed_coordinate, 1) + 0.0).tolist()
        case _:
            return coordinate


@lru_cache(maxsize=1024)
def query_afni(x, y, z):
    request_data = {"x": x, "y": y, "z": z}

    response = requests.post(
        "https://whereami-brain-lookup.com/afni", json=request_data, timeout=30
    )
    response.raise_for_status()

    return response.json()["output"]


def identify_target(output_text):
    new_dict = {}
    for atlas, content in TARGETS_DICT.items():
        sphere_radius = None
        sphere_radius_text = None
        is_focus_point = False
        label = None
        label_text = None
        target_str = content["target"]

        if target_str in output_text:
            distance_info_index = output_text.index(target_str) + 1
            distance_info = output_text[distance_info_index]
            label = distance_info.split(":")[-1].strip()
            for additional_text in output_text[distance_info_index + 1 :]:
                if not additional_text.startswith("-AND-"):
                    break

                label += f"/{additional_text.removeprefix('-AND-').strip()}"
                label = f"\n{label}"

            if "Focus point" in distance_info:
                is_focus_point = True
                sphere_radius = 1.0
                label_text = "label"
                sphere_radius_text = "at the focus point"
            else:
                sphere_radius = float(
                    re.search(r"\d+(\.\d+)?", distance_info.split(":")[0]).group()
                )
                label_text = "closest label"
                sphere_radius_text = f"within {sphere_radius:g}mm"

        new_dict[atlas] = dict(content)
        new_dict[atlas].update(
            {
                "sphere_radius": sphere_radius,
                "sphere_radius_text": sphere_radius_text,
                "is_focus_point": is_focus_point,
                "label": label,
                "label_text": label_text,
            }
        )

    return new_dict


def create_figure_title(
    template_space, plotting_coordinate, original_coordinate, content, transform_method
):
    is_talairach = template_space == "Talairach"
    space_label = "MNI adult" if is_talairach else template_space
    plotting_text = ", ".join(f"{value:g}" for value in plotting_coordinate)

    title = (
        f"{space_label} ({plotting_text}): "
        f"{content['label_text']} {content['label']} ({content['sphere_radius_text']})\n"
        f"{content['name']}"
    )

    if is_talairach:
        original_text = ", ".join(f"{value:g}" for value in original_coordinate)
        title += (
            f"\nconverted from Talairach ({original_text}) "
            f"using the {transform_method} method"
        )

    return title


def run_pipeline(
    mni_coordinate,
    plot_dst_dir,
    template_space,
    transform_method="Lancaster",
    query=None,
):
    import nibabel as nib, matplotlib.pyplot as plt
    from nilearn.plotting import plot_roi
    from matplotlib.colors import ListedColormap

    from bidsaid.masking import create_sphere_mask
    from bidsaid.files import get_entity_value

    is_talairach = template_space == "Talairach"

    cohort = to_cohort(template_space)
    original_coordinate = [mni_coordinate[0], mni_coordinate[1], mni_coordinate[2]]

    if is_talairach:
        _check_mni_bounds(original_coordinate)

    lookup_coordinate = to_mni_adult(mni_coordinate, template_space, transform_method)

    coordinate_transform_text = create_transform_text(
        template_space, original_coordinate, lookup_coordinate, transform_method
    )

    response = (
        query_afni(lookup_coordinate[0], lookup_coordinate[1], lookup_coordinate[2])
        if query is None
        else query(lookup_coordinate[0], lookup_coordinate[1], lookup_coordinate[2])
    )
    output_text = [x.strip() for x in response.split("\n") if len(x) > 0]
    target_dict = identify_target(output_text)

    template_mask_path, template_img_path = get_template_imgs(cohort)
    tpl = get_entity_value(template_mask_path, "tpl", return_entity_prefix=True)
    res = get_entity_value(template_mask_path, "res", return_entity_prefix=True)

    output = {}

    plotting_coordinate = lookup_coordinate if is_talairach else mni_coordinate

    for atlas, content in target_dict.items():
        sphere_radius = content["sphere_radius"]
        output.update({atlas: content})
        sphere_filename = None
        figure = None

        if sphere_radius:
            sphere_mask = create_sphere_mask(
                plotting_coordinate, sphere_radius, nib.load(template_mask_path)
            )

            figure, ax = plt.subplots(figsize=(12, 6))
            ax.remove()

            display = plot_roi(
                sphere_mask,
                figure=figure,
                axes=(0, 0, 1, 0.86),
                bg_img=template_img_path,
                draw_cross=False,
                cmap=ListedColormap(["red"]),
                colorbar=False,
                black_bg=False,
                cut_coords=plotting_coordinate,
            )

            figure.suptitle(
                create_figure_title(
                    template_space,
                    plotting_coordinate,
                    original_coordinate,
                    content,
                    transform_method,
                ),
                fontsize=16,
                wrap=True,
            )

            if plot_dst_dir:
                sphere_name = f"{tpl}_{res}_radius-{sphere_radius}mm_atlas-{atlas}_desc-sphere_plot_{plotting_coordinate[0]}_{plotting_coordinate[1]}_{plotting_coordinate[2]}.png"

                sphere_filename = Path(plot_dst_dir) / sphere_name
                sphere_filename.parent.mkdir(parents=True, exist_ok=True)

                display.savefig(sphere_filename, dpi=720)

            output[atlas].update(
                {
                    "afni_sphere_filename": sphere_filename,
                    "afni_sphere_figure": figure,
                }
            )

    return response, output, coordinate_transform_text, lookup_coordinate
