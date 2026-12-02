import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "server"))

import streamlit as st
from _streamlit_utils import _select_content
from whereami_middleman import run_pipeline


def clear_dir():
    st.session_state.plot_dst_dir = None


st.title("AFNI WhereAmI Pipeline")
st.divider()

st.markdown(
    "Pipeline for looking up MNI coordinates with AFNI's ``whereami``. "
    "Uses the Freesurfer MNI2009c DK parcellation and the "
    "Brodmann atlas for MNI 2009c - Pijnenburg AFNI version."
)

st.divider()

st.markdown("**Required Arguments**")

cohort = st.selectbox(
    "Cohort",
    ("Kids", "Adults"),
    help="Determines the template space used for visualization purposes.",
)

col1, col2, col3 = st.columns(3)

with col1:
    X = st.number_input("X", help="X coordinate in MNI space.", format="%d", value=0)

with col2:
    Y = st.number_input("Y", help="Y coordinate in MNI space.", format="%d", value=0)

with col3:
    Z = st.number_input("Z", help="Z coordinate in MNI space.", format="%d", value=0)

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
    "cohort": cohort.lower(),
    "mni_coordinate": [X, Y, Z],
    "plot_dst_dir": st.session_state.get("plot_dst_dir"),
}

if st.button("Run Pipeline", type="primary"):
    with st.spinner("Processing..."):

        (
            st.session_state.afni_output_text,
            st.session_state.sphere_output,
        ) = run_pipeline(**kwargs)

        from nilearn import plotting
        import matplotlib.pyplot as plt

        plt.close("all")

        view = plotting.view_markers([[X, Y, Z]], marker_size=10)
        st.session_state.html = view.get_standalone()
        st.session_state.current_coordinate = [X, Y, Z]

if st.session_state.get("html"):
    st.divider()

    current_x, current_y, current_z = st.session_state.current_coordinate
    st.markdown(
        f"## 3D location of MNI Coordinate ({current_x}, {current_y}, {current_z})",
        text_alignment="center",
    )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.iframe(st.session_state.get("html"))

    st.caption(
        "**Note**: The 3D visualization uses an adult brain, regardless of the selected cohort.",
        text_alignment="center",
    )

    st.divider()

if st.session_state.get("afni_output_text"):
    st.markdown("## AFNI whereami output", text_alignment="center")

    with st.container(horizontal_alignment="center"):
        st.text(st.session_state.afni_output_text.strip(), width="content", text_alignment="center")

    st.divider()

    if output := st.session_state.get("sphere_output"):
        st.markdown(
            "## Distance between MNI coordinate and closest label",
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
