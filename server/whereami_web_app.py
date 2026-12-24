import base64, io, threading, requests
from functools import lru_cache
from pathlib import Path
from typing import Literal

import matplotlib, matplotlib.pyplot as plt
from bidsaid.logging import setup_logger
from bidsaid.transforms import Orientation
from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from nilearn import plotting

from whereami_middleman import TemplateSpace, run_pipeline
from _server_utils import check_rate_limit
from whereami_podman import run_afni

matplotlib.use("Agg")

LGR = setup_logger(__name__)

PIPELINE_LOCK = threading.Lock()
PROGRESS = threading.BoundedSemaphore(5)

app = FastAPI(title="WhereAmI Web Lookup")

INPUT_BOUNDS = {
    "x": (-100.0, 100.0),
    "y": (-135.0, 135.0),
    "z": (-120.0, 120.0),
}


class LookupParameters(BaseModel):
    x: float = Field(ge=INPUT_BOUNDS["x"][0], le=INPUT_BOUNDS["x"][1])
    y: float = Field(ge=INPUT_BOUNDS["y"][0], le=INPUT_BOUNDS["y"][1])
    z: float = Field(ge=INPUT_BOUNDS["z"][0], le=INPUT_BOUNDS["z"][1])
    template_space: TemplateSpace
    transform_method: Literal["Lancaster", "Brett"] = "Lancaster"
    input_orientation: Orientation = "RAS"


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
    input_orientation: Orientation = "RAS",
) -> tuple[dict, list[float]]:
    if not PROGRESS.acquire(blocking=False):
        raise HTTPException(503, "Server is busy, try again soon.")

    try:
        with PIPELINE_LOCK:
            try:
                original_coordinate = [x, y, z]

                afni_text, output, coordinate_transform_text, lookup_coordinate = (
                    run_pipeline(
                        original_coordinate,
                        None,
                        template_space,
                        transform_method,
                        input_orientation=input_orientation,
                        query=run_afni,
                    )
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
    }, lookup_coordinate


# the string is about 2.76 mb so i think i probably should have caddy compress this to be safe
def get_iframe(coordinate: list[float]) -> str:
    view = plotting.view_markers(
        [coordinate],
        marker_size=10,
    )
    iframe = view.get_iframe(width=600, height=500)

    return iframe.replace("<iframe ", '<iframe scrolling="no" ', 1)


@app.post("/lookup", dependencies=[Depends(check_rate_limit)])
def lookup(parameters: LookupParameters):
    try:
        output, lookup_coordinate = cached_lookup(
            parameters.x,
            parameters.y,
            parameters.z,
            parameters.template_space,
            parameters.transform_method,
            parameters.input_orientation,
        )

        return {
            **output,
            "iframe": get_iframe(lookup_coordinate),
            "lookup_coordinate": lookup_coordinate,
        }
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
