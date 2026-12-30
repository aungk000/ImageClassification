import streamlit as st
from controller import AppController
from view import (
    apply_styles,
    render_data_section,
    render_header,
    render_preview_section,
    render_train_section,
)

st.set_page_config(page_title="Teachable Machine Clone", layout="wide")
apply_styles()

controller = AppController()
render_header()

tab_data, tab_train, tab_preview = st.tabs(["1. Data", "2. Train", "3. Preview"])
render_data_section(tab_data, controller)
render_train_section(tab_train, controller)
render_preview_section(tab_preview, controller)