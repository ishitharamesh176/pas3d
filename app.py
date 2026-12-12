
import streamlit as st

from ui.pages import upload, viewer

st.set_page_config(
    page_title="PAS-3D",
    layout="wide"
)

st.title("PAS-3D")
st.caption("Research software. Not for clinical diagnosis.")

page = st.sidebar.radio(
    "Navigation",
    ["Upload", "2D Viewer"]
)

if page == "Upload":
    upload.render()

elif page == "2D Viewer":
    viewer.render()
