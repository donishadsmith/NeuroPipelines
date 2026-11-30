"""
For documentation: a copy of the Python file running fastapi that is hosted on a continuously running instance
on Oracle Cloud. It's the ARM instance (VM.Standard.A1.Flex) with 2 ocpu and 12 gb ram
"""

import subprocess, threading
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from _server_utils import check_rate_limit

RUNNING = threading.BoundedSemaphore(2)
PROGRESS = threading.BoundedSemaphore(5)
app = FastAPI()


class Coordinate(BaseModel):
    x: int = Field(ge=-96, le=96)
    y: int = Field(ge=-132, le=96)
    z: int = Field(ge=-78, le=114)


@lru_cache(maxsize=1024)
def run_afni(x: int, y: int, z: int) -> str:
    if not PROGRESS.acquire(blocking=False):
        raise HTTPException(503, "Server is busy, try again soon.")

    try:
        with (
            RUNNING
        ):  # one thread can call afni at a time and the lock must first be released
            output = subprocess.run(
                [
                    "podman",
                    "exec",
                    "afni",
                    "whereami",
                    str(x),
                    str(y),
                    str(z),
                    "-lpi",
                    "-space",
                    "MNI_2009c_asym",
                    "-atlas",
                    "FS.afni.MNI2009c_asym",
                    "-atlas",
                    "Brodmann_Pijn_AFNI",
                ],
                capture_output=True,
                text=True,
                timeout=40,
            )
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "AFNI took too long. Try again.")
    finally:
        PROGRESS.release()

    if output.returncode != 0:
        raise HTTPException(503, "Sorry, AFNI failed. Try again.")

    return output.stdout


@app.post("/afni")
def whereami(coordinate: Coordinate, request: Request) -> dict[str, str]:
    check_rate_limit(request)

    return {"output": run_afni(coordinate.x, coordinate.y, coordinate.z)}
