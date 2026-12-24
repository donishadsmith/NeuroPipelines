import sys
from pathlib import Path
from typing import get_args

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "server"))

import streamlit as st
from fastapi import HTTPException

from _streamlit_utils import _select_content
from whereami_middleman import Orientation, run_pipeline


def clear_dir():
    st.session_state.plot_dst_dir = None


def create_converted_text():
    run_template_space = st.session_state.get("run_template_space")
    run_input_orientation = st.session_state.get("run_input_orientation", "RAS")

    if not run_template_space or (
        run_template_space == "MNI adult" and run_input_orientation == "RAS"
    ):
        return None

    original_text = ", ".join(
        f"{value:g}" for value in st.session_state.original_coordinate
    )
    converted_text = (
        f"converted from {run_template_space} ({original_text}) in "
        f"{run_input_orientation} orientation"
    )

    if run_template_space == "Talairach":
        converted_text += f" using the {st.session_state.run_transform_method} method"

    return converted_text


st.title("AFNI WhereAmI Pipeline")
st.divider()

st.markdown(
    "Pipeline for looking up MNI coordinates with AFNI's ``whereami``. "
    "Uses the Freesurfer MNI2009c DK parcellation and the "
    "Brodmann atlas for MNI 2009c - Pijnenburg AFNI version."
)

st.markdown(
    "**Note**: Coordinates are converted to RAS (right, anterior, superior) before "
    "transforming between spaces, querying AFNI, or plotting. Use RAS for AFNI's "
    "``-lpi`` convention and LPS for ``-rai``."
)

st.divider()

st.markdown("**Required Arguments**")

input_orientation = st.selectbox(
    "Input Orientation",
    options=get_args(Orientation),
    help="The letters indicate the positive directions of the X, Y, and Z axes.",
)

col1, col2, col3 = st.columns(3)


with col1:
    X = st.number_input(
        "X",
        help="X coordinate in MNI or Talairach space (mm).",
        format="%0.1f",
        value=0.0,
        step=0.5,
    )

with col2:
    Y = st.number_input(
        "Y",
        help="Y coordinate in MNI or Talairach space (mm).",
        format="%0.1f",
        value=0.0,
        step=0.5,
    )

with col3:
    Z = st.number_input(
        "Z",
        help="Z coordinate in MNI or Talairach space (mm).",
        format="%0.1f",
        value=0.0,
        step=0.5,
    )

template_space = st.selectbox(
    "Template Space",
    options=[
        "MNI pediatric (cohort-1, 4.5–18.5 y)",
        "MNI pediatric (cohort-2, 4.5–8.5 y)",
        "MNI pediatric (cohort-3, 7–11 y)",
        "MNI pediatric (cohort-4, 7.5–13.5 y)",
        "MNI pediatric (cohort-5, 10–14 y)",
        "MNI pediatric (cohort-6, 13–18.5 y)",
        "MNI adult (MNI152NLin2009cAsym)",
        "Talairach",
    ],
    help="Coordinate space the coordinate is in.",
)

transform_method = (
    st.selectbox(
        "Transform Method",
        options=["Lancaster", "Brett"],
        help="Method used to transform a Talairach coordinate to MNI space.",
    )
    if template_space == "Talairach"
    else "Lancaster"
)

if template_space.startswith("MNI pediatric"):
    cohort = template_space.split("(")[-1].split(",")[0]
    template_space = f"MNI pediatric {cohort}"
else:
    template_space = " ".join(template_space.split(" ")[:2])

st.divider()

st.markdown("**Optional Arguments**")

if st.button("Browse for output directory"):
    if folder := _select_content("directory"):
        st.session_state.plot_dst_dir = folder

if st.session_state.get("plot_dst_dir"):
    st.success(f"Output directory: {st.session_state.plot_dst_dir}")

st.button(
    "Clear output directory",
    help="Clear to not save to output directory",
    on_click=clear_dir,
)

kwargs = {
    "mni_coordinate": [X, Y, Z],
    "plot_dst_dir": st.session_state.get("plot_dst_dir"),
    "template_space": template_space,
    "transform_method": transform_method,
    "input_orientation": input_orientation,
}

if st.button("Run Pipeline", type="primary"):
    with st.spinner("Processing..."):
        try:
            (
                st.session_state.afni_output_text,
                st.session_state.sphere_output,
                st.session_state.coordinate_transform_text,
                st.session_state.lookup_coordinate,
            ) = run_pipeline(**kwargs)
        except HTTPException as error:
            st.error(error.detail)
            st.stop()

        st.session_state.original_coordinate = [X, Y, Z]
        st.session_state.run_template_space = template_space
        st.session_state.run_transform_method = transform_method
        st.session_state.run_input_orientation = input_orientation

        from nilearn import plotting
        import matplotlib.pyplot as plt

        plt.close("all")

        view = plotting.view_markers(
            [st.session_state.lookup_coordinate], marker_size=10
        )
        st.session_state.html = view.get_standalone()

lookup_text = ", ".join(
    f"{value:g}" for value in st.session_state.get("lookup_coordinate", [])
)
converted_text = create_converted_text()

if (
    coordinate_transform_text := st.session_state.get("coordinate_transform_text")
) and coordinate_transform_text != "Placeholder":
    st.divider()

    if st.session_state.run_template_space.startswith("MNI pediatric"):
        transform_title = "MNI pediatric coordinate to MNI adult coordinate"
    elif st.session_state.run_template_space == "Talairach":
        transform_title = "Talairach coordinate to MNI adult coordinate"
    else:
        transform_title = "MNI adult coordinate in RAS orientation"

    st.markdown(
        f"## {transform_title}",
        text_alignment="center",
    )

    st.text(
        st.session_state.coordinate_transform_text.strip(),
        width="content",
        text_alignment="center",
    )


if st.session_state.get("html"):
    st.divider()

    st.markdown(
        f"#### 3D location of MNI adult coordinate ({lookup_text})",
        text_alignment="center",
    )

    if converted_text:
        st.caption(converted_text, text_alignment="center")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.iframe(st.session_state.get("html"))

    st.caption(
        "**Note**: The 3D visualization uses an adult brain, regardless of the selected template space.",
        text_alignment="center",
    )

    st.divider()

if st.session_state.get("afni_output_text"):
    st.markdown(
        f"#### AFNI whereami output for MNI adult coordinate ({lookup_text})",
        text_alignment="center",
    )

    if converted_text:
        st.caption(converted_text, text_alignment="center")

    with st.container(horizontal_alignment="center"):
        st.text(
            st.session_state.afni_output_text.strip(),
            width="content",
            text_alignment="center",
        )

    st.divider()

    if output := st.session_state.get("sphere_output"):
        st.markdown(
            "#### Distance to closest atlas label",
            text_alignment="center",
        )

        has_figure = False

        for content in output.values():
            if sphere_filename := content.get("afni_sphere_filename"):
                st.success(f"Plot saved to: {sphere_filename}")

            if sphere_figure := content.get("afni_sphere_figure"):
                st.pyplot(sphere_figure)
                has_figure = True

        if has_figure:
            st.caption(
                "**Note**: The radius of each red sphere equals the distance to the closest label in that atlas.",
                text_alignment="center",
            )
