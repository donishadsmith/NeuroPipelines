import base64, io, threading, requests
from functools import lru_cache
from pathlib import Path
from typing import Literal

import matplotlib, matplotlib.pyplot as plt
from bidsaid.logging import setup_logger
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from nilearn import plotting

from whereami_middleman import (
    PEDIATRIC_AGE_RANGES,
    TemplateSpace,
    run_pipeline,
    to_cohort,
    to_mni_adult,
)
from _server_utils import check_rate_limit
from whereami_podman import run_afni

matplotlib.use("Agg")

LGR = setup_logger(__name__)

PIPELINE_LOCK = threading.Lock()
PROGRESS = threading.BoundedSemaphore(5)

app = FastAPI(title="WhereAmI Web Lookup")


MNI_BOUNDS = {"x": (-96.0, 96.0), "y": (-132.0, 96.0), "z": (-78.0, 114.0)}


class LookupParameters(BaseModel):
    x: float = Field(ge=MNI_BOUNDS["x"][0], le=MNI_BOUNDS["x"][1])
    y: float = Field(ge=MNI_BOUNDS["y"][0], le=MNI_BOUNDS["y"][1])
    z: float = Field(ge=MNI_BOUNDS["z"][0], le=MNI_BOUNDS["z"][1])
    template_space: TemplateSpace
    transform_method: Literal["Lancaster", "Brett"] = "Lancaster"


# extra ccheck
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
            f"({transformed_text}) using the {transform_method} method.\n\n "
            "IMPORTANT: Talairach to MNI transforms are approximate and can be off by several millimeters. "
            "Coordinates near the cortical surface may land at the edge of the brain or outside it."
        )
    else:
        cohort = to_cohort(original_template_space)
        text = (
            f"Transformed the original MNI pediatric coordinates ({original_text}) to MNI adult space "
            f"({transformed_text}) using a nonlinear registration (ANTs SyN) between the "
            f"MNIPediatricAsym {cohort} ({PEDIATRIC_AGE_RANGES[cohort]} years) and MNI152NLin2009cAsym templates. "
            "The adult-space coordinate is used for the AFNI lookup, while figures drawn on the "
            "pediatric template use the original coordinate.\n\n "
            "IMPORTANT: Region labels come from adult atlases, so they are approximate for pediatric anatomy. "
            "Coordinates that fall outside the pediatric template brain are passed through unchanged."
        )

    return text


def to_base64(figure) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=100)

    return base64.b64encode(buffer.getvalue()).decode()


@lru_cache(maxsize=256)
def cached_lookup(
    x: float,
    y: float,
    z: float,
    template_space: str,
    transform_method: str,
) -> tuple[dict, list[float]]:
    if not PROGRESS.acquire(blocking=False):
        raise HTTPException(503, "Server is busy, try again soon.")

    try:
        with PIPELINE_LOCK:
            try:
                original_coordinate = [x, y, z]
                coordinate = to_mni_adult(
                    original_coordinate, template_space, transform_method
                )

                if template_space == "Talairach":
                    _check_mni_bounds(coordinate)

                coordinate_transform_text = create_transform_text(
                    template_space, original_coordinate, coordinate, transform_method
                )

                afni_text, output = run_pipeline(
                    original_coordinate,
                    None,
                    template_space,
                    transform_method,
                    query=run_afni,
                )
                atlases = []

                for content in output.values():
                    atlases.append(
                        (
                            to_base64(content.get("afni_sphere_figure"))
                            if content.get("afni_sphere_figure")
                            else None
                        )
                    )
            finally:
                plt.close("all")
    finally:
        PROGRESS.release()

    return {
        "afni_text": afni_text,
        "coordinate_transform_text": coordinate_transform_text,
        "atlases": atlases,
    }, coordinate


# the string is about 2.76 mb so i think i probably should have caddy compress this to be safe
def get_iframe(coordinate: list[float]) -> str:
    view = plotting.view_markers(
        [coordinate],
        marker_size=10,
    )
    iframe = view.get_iframe(width=600, height=500)

    return iframe.replace("<iframe ", '<iframe scrolling="no" ', 1)


@app.post("/lookup")
def lookup(parameters: LookupParameters, request: Request):
    check_rate_limit(request)

    try:
        output, coordinate = cached_lookup(
            parameters.x,
            parameters.y,
            parameters.z,
            parameters.template_space,
            parameters.transform_method,
        )

        return {**output, "iframe": get_iframe(coordinate), "coordinate": coordinate}
    except HTTPException:
        raise
    except requests.HTTPError as error:
        if (status := error.response.status_code) in [429, 503, 504]:
            try:
                detail = error.response.json().get("detail")
            except ValueError:
                detail = None

            raise HTTPException(
                status, detail if isinstance(detail, str) else "Try again soon."
            )

        raise HTTPException(502, "AFNI server could not answer that lookup.")
    except requests.RequestException:
        raise HTTPException(502, "The AFNI server did not answer. Try again shortly.")
    except Exception:
        LGR.exception(
            f"Lookup failed for MNI coordinate ({parameters.x}, {parameters.y}, {parameters.z}) for {parameters.template_space} cohort"
        )

        raise HTTPException(500, "Lookup failed.")


app.mount(
    "/",
    StaticFiles(directory=Path(__file__).parent / "static", html=True),
    name="static",
)
