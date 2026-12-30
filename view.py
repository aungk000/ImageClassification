import base64
from io import BytesIO
from PIL import Image
import streamlit as st

BAR_COLORS = ["#e67c73", "#4285f4", "#34a853", "#fbbc05", "#9c27b0", "#00acc1", "#ff7043"]


def _pil_to_data_uri(img, size=(160, 160)):
    thumb = img.convert("RGB").copy()
    thumb.thumbnail(size)
    buf = BytesIO()
    thumb.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def apply_styles():
    st.markdown("""
        <style>
        .tm-header {
            font-size: clamp(1.2rem, 3.2vw, 1.55rem);
            font-weight: 600;
            color: #1967d2;
            margin-bottom: 4px;
            line-height: 1.25;
        }
        .prob-bar-bg {
            background-color: #f1f3f4;
            border-radius: 6px;
            height: 24px;
            width: 100%;
            overflow: hidden;
            margin: 4px 0 12px 0;
        }
        .prob-bar-fill {
            height: 100%;
            border-radius: 6px;
            text-align: right;
            padding-right: 8px;
            color: white;
            font-size: 12px;
            line-height: 24px;
            font-weight: 600;
            white-space: nowrap;
            min-width: 42px;
            box-sizing: border-box;
        }

        /* Shrink-wrap the 3-dots popover trigger to its icon */
        div[data-testid="stPopover"] {
            width: fit-content !important;
            margin-left: auto;
        }
        div[data-testid="stPopover"] > button {
            width: auto !important;
            min-width: 2.4rem;
            padding: 0.35rem 0.45rem !important;
            white-space: nowrap;
        }

        /* Scoped square thumbnail grid for class samples (leaves Preview uncropped) */
        .tm-thumb-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 6px;
            margin-top: 6px;
        }
        .tm-thumb-grid img {
            width: 100%;
            aspect-ratio: 1 / 1;
            object-fit: cover;
            border-radius: 6px;
            display: block;
        }

        @media (min-width: 769px) {
            .tm-thumb-grid {
                grid-template-columns: repeat(4, minmax(0, 1fr));
            }
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 1rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
                padding-bottom: 2.5rem !important;
            }
            div[data-testid="stPopover"] > button {
                min-height: 40px;
            }
            button[kind="primary"], button[kind="secondary"] {
                min-height: 42px;
            }
            [data-testid="stHorizontalBlock"] {
                gap: 0.5rem !important;
            }
        }
        </style>
    """, unsafe_allow_html=True)


def render_header():
    st.markdown('<div class="tm-header">Teachable Machine — Image Project</div>', unsafe_allow_html=True)
    st.caption("Add classes, upload samples, train with validation, and test live.")
    st.divider()


def render_data_section(container, controller):
    with container:
        st.subheader("1. Data Classes")
        for idx, cls in enumerate(controller.classes):
            cls_id = cls["id"]
            with st.container(border=True):
                name_col, menu_col = st.columns([10, 1], gap="small", vertical_alignment="center")
                with name_col:
                    cls["name"] = st.text_input(
                        f"Class {idx + 1} Name",
                        value=cls["name"],
                        key=f"name_{cls_id}",
                        label_visibility="collapsed",
                    )
                with menu_col:
                    with st.popover(":material/more_vert:"):
                        if st.button(
                            "Clear samples",
                            icon=":material/backspace:",
                            key=f"clear_{cls_id}",
                            width="stretch",
                        ):
                            controller.clear_class_samples(cls)
                            st.rerun()
                        st.button(
                            "Delete class",
                            icon=":material/delete:",
                            key=f"del_{cls_id}",
                            disabled=len(controller.classes) <= 2,
                            help="Minimum 2 classes required",
                            width="stretch",
                            on_click=controller.delete_class,
                            args=(cls_id,),
                        )

                uploaded_files = st.file_uploader(
                    f"Upload images for {cls['name']}",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                    key=f"uploader_{cls_id}_{cls['uploader_key']}",
                )
                controller.set_class_images(cls, uploaded_files)

                count = len(cls["images"])
                st.caption(f"{count} Image Sample{'s' if count != 1 else ''}")
                if count > 0:
                    thumbs_html = "".join(
                        f'<img src="{_pil_to_data_uri(img)}" alt="Sample {i + 1}" />'
                        for i, img in enumerate(cls["images"][:4])
                    )
                    st.markdown(f'<div class="tm-thumb-grid">{thumbs_html}</div>', unsafe_allow_html=True)

        st.button("+ Add a class", width="stretch", on_click=controller.add_class)


def render_train_section(container, controller):
    with container:
        st.subheader("2. Training")
        with st.container(border=True):
            epochs = st.number_input("Epochs", min_value=1, max_value=200, value=20, step=5)
            batch_size = st.selectbox("Batch Size", [4, 8, 16, 32], index=1)
            lr = st.number_input("Learning Rate", min_value=0.0001, max_value=0.01, value=0.001, format="%.4f")
            val_split = st.slider("Validation Split", min_value=0.0, max_value=0.4, value=0.2, step=0.05)

            can_train = controller.can_train()
            if not can_train:
                st.info(f"Add at least 1 image to: {', '.join(controller.missing_classes())}")

            if st.button("Train Model", type="primary", width="stretch", disabled=not can_train):
                progress_bar = st.progress(0, text="Starting training...")
                metrics_box = st.empty()
                status_text = st.empty()

                def on_epoch_end(epoch, total, m):
                    pct = int((epoch / total) * 100)
                    progress_bar.progress(pct, text=f"Epoch {epoch}/{total}")
                    if m["val_acc"] is not None:
                        metrics_box.caption(
                            f"Acc: {m['acc']:.2%} · Val Acc: {m['val_acc']:.2%} · "
                            f"Loss: {m['loss']:.4f} · Val Loss: {m['val_loss']:.4f}"
                        )
                    else:
                        metrics_box.caption(f"Acc: {m['acc']:.2%} · Loss: {m['loss']:.4f}")

                n_train, n_val = controller.train(epochs, batch_size, lr, val_split, on_epoch_end)
                if n_val == 0:
                    st.warning("Not enough images per class for a validation holdout; trained on 100% of samples.")
                status_text.success(
                    f"Trained on {n_train} samples" + (f", validated on {n_val} samples." if n_val else ".")
                )

            if controller.training_done:
                st.caption(f"Ready: {len(controller.class_names)} classes in Preview.")


def render_preview_section(container, controller):
    with container:
        st.subheader("3. Preview")
        with st.container(border=True):
            if not controller.training_done:
                st.info("Train a model first to test predictions here.")
                return

            input_mode = st.radio("Input Source", ["Upload File", "Webcam"], horizontal=True)
            test_img = None
            if input_mode == "Upload File":
                uploaded_test = st.file_uploader("Choose an image to classify", type=["jpg", "jpeg", "png"], key="test_upload")
                if uploaded_test:
                    test_img = Image.open(uploaded_test)
            else:
                cam_img = st.camera_input("Take a picture")
                if cam_img:
                    test_img = Image.open(cam_img)

            if test_img is not None:
                st.image(test_img, caption="Input Image", width="stretch")
                probs = controller.predict(test_img)

                st.markdown("**Output**")
                for i, cls_name in enumerate(controller.class_names):
                    pct = float(probs[i]) * 100
                    color = BAR_COLORS[i % len(BAR_COLORS)]
                    st.markdown(f"**{cls_name}**")
                    st.markdown(
                        f'<div class="prob-bar-bg"><div class="prob-bar-fill" '
                        f'style="width: {max(pct, 12):.1f}%; background-color: {color};">{pct:.1f}%</div></div>',
                        unsafe_allow_html=True,
                    )