import subprocess
from pathlib import Path
from textwrap import dedent

import nibabel as nib, numpy as np
from bidsaid.logging import setup_logger
from nibabel.affines import apply_affine
from scipy.ndimage import binary_dilation

LGR = setup_logger()

ROOT_DIR = Path(__file__).resolve().parent.parent
TRANSFORMS_DIR = ROOT_DIR / "transforms"
TRANSFORMS_DIR.mkdir(parents=True, exist_ok=True)

ANTS_IMAGE = "antsx/ants:v2.6.5"
ADULT_T1W = ROOT_DIR / "adults/tpl-MNI152NLin2009cAsym_res-01_desc-brain_T1w.nii.gz"
COHORT_IDS = range(1, 7)


def container_path(path):
    return f"/data/{path.relative_to(ROOT_DIR).as_posix()}"


def pull_ants_image():
    subprocess.run(["docker", "pull", ANTS_IMAGE], check=True)


def run_syn(kids_t1w_path, prefix):
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{ROOT_DIR}:/data",
            ANTS_IMAGE,
            "antsRegistrationSyN.sh",
            "-d",
            "3",
            "-f",
            container_path(ADULT_T1W),
            "-m",
            container_path(kids_t1w_path),
            "-o",
            container_path(TRANSFORMS_DIR / prefix),
        ],
        check=True,
    )


def voxels_to_mm(img):
    voxels = np.indices(img.shape).reshape(3, -1).T

    return apply_affine(img.affine, voxels).reshape(*img.shape, 3)


def convert_adult_to_pediatric_space(kids_mask_path, prefix):
    adult_img = nib.load(ADULT_T1W)
    adult_xyz = voxels_to_mm(adult_img)

    for index, axis in enumerate("xyz"):
        img = nib.Nifti1Image(
            adult_xyz[..., index].astype(np.float32),
            adult_img.affine,
            adult_img.header,
        )
        img.set_data_dtype(np.float32)

        nib.save(img, TRANSFORMS_DIR / f"adult_coord_{axis}.nii.gz")

    affine = container_path(TRANSFORMS_DIR / f"{prefix}0GenericAffine.mat")
    inverse_warp = container_path(TRANSFORMS_DIR / f"{prefix}1InverseWarp.nii.gz")

    for axis in "xyz":
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{ROOT_DIR}:/data",
                ANTS_IMAGE,
                "antsApplyTransforms",
                "-d",
                "3",
                "-i",
                container_path(TRANSFORMS_DIR / f"adult_coord_{axis}.nii.gz"),
                "-r",
                container_path(kids_mask_path),
                "-t",
                f"[{affine},1]",
                "-t",
                inverse_warp,
                "-n",
                "Linear",
                "-o",
                container_path(
                    TRANSFORMS_DIR / f"mni_adults_to_mni_pediatric_{axis}.nii.gz"
                ),
            ],
            check=True,
        )


def unlink_files():
    for axis in "xyz":
        (TRANSFORMS_DIR / f"adult_coord_{axis}.nii.gz").unlink()
        (TRANSFORMS_DIR / f"mni_adults_to_mni_pediatric_{axis}.nii.gz").unlink()


def main():
    for cohort_id in COHORT_IDS:
        prefix = f"mni_pediatric_cohort-{cohort_id}_to_mni_adults_"
        check_file = TRANSFORMS_DIR / f"{prefix}InverseWarped.nii.gz"

        kids_t1w_path = (
            ROOT_DIR
            / f"kids/tpl-MNIPediatricAsym_cohort-{cohort_id}_res-1_desc-brain_T1w.nii.gz"
        )
        kids_mask_path = (
            ROOT_DIR
            / f"kids/tpl-MNIPediatricAsym_cohort-{cohort_id}_res-2_desc-brain_mask.nii.gz"
        )
        output_nifti = (
            ROOT_DIR
            / f"kids/tpl-MNIPediatricAsym_cohort-{cohort_id}_res-2_to-MNI152NLin2009cAsym_desc-shift.nii.gz"
        )

        if not check_file.exists():
            pull_ants_image()

            run_syn(kids_t1w_path, prefix)

            if not check_file.exists():
                raise FileNotFoundError("Ants transform files were not created")

        convert_adult_to_pediatric_space(kids_mask_path, prefix)

        mni_adult_to_pediatric_xyz = np.stack(
            [
                nib.load(
                    TRANSFORMS_DIR / f"mni_adults_to_mni_pediatric_{axis}.nii.gz"
                ).get_fdata()
                for axis in "xyz"
            ],
            axis=-1,
        )

        kids_mask = nib.load(kids_mask_path)
        kids_brain = kids_mask.get_fdata() > 0.5
        kids_xyz = voxels_to_mm(kids_mask)

        # mni_adult_to_pediatric_xyz sits on the pediatric grid, and each voxel holds
        # the real-world coordinate of the matching location in the adult template.
        # Subtracting each pediatric voxel's own real-world coordinate gives the shift.
        # To use it: convert an MNI pediatric coordinate to voxel space, read the shift
        # at that voxel, and add it to the original coordinate. The result can be
        # looked up in atlases defined on the adult MNI template.
        kids_to_adult_shift = (mni_adult_to_pediatric_xyz - kids_xyz).astype(
            np.float32
        )

        brain_mask = binary_dilation(kids_brain, iterations=2)
        kids_to_adult_shift[~brain_mask] = 0

        shift_img = nib.Nifti1Image(kids_to_adult_shift, kids_mask.affine)
        shift_img.set_data_dtype(np.int16)
        nib.save(shift_img, output_nifti)

        magnitude = np.linalg.norm(kids_to_adult_shift, axis=-1)[kids_brain]
        origin_voxel = np.round(
            apply_affine(np.linalg.inv(kids_mask.affine), [0, 0, 0])
        ).astype(int)

        # Sanity checks
        report = f"""
        Saved: {output_nifti}
        File size (MB): {output_nifti.stat().st_size / 1e6:.2f}
        Median shift in brain (mm): {np.median(magnitude):.2f}
        95th percentile shift in brain (mm): {np.percentile(magnitude, 95):.2f}
        Shift at (0, 0, 0): {np.round(kids_to_adult_shift[tuple(origin_voxel)], 2)}
        """
        LGR.info(report)

        (TRANSFORMS_DIR / f"{prefix}report.txt").write_text(dedent(report))

        unlink_files()


if __name__ == "__main__":
    main()