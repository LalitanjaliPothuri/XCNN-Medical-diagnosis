"""
XCNN Desktop App
Standalone medical image diagnosis with explainability.
Run: python app.py
"""

import os
import sys
import threading
import streamlit as st
from PIL import Image
import numpy as np
import torch
import cv2

# Server-safe placeholder: the desktop CustomTkinter class is not instantiated
# in the Streamlit entry point, but this keeps module-level class definitions valid.
from types import SimpleNamespace
ctk = SimpleNamespace(CTk=object)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.xcnn_model import build_model, load_model, DISEASE_CLASSES
from model.disease_info import get_disease_info
from utils.preprocess import preprocess_for_inference
from utils.gradcam import generate_heatmap, run_inference


# ── App Theme ──────────────────────────────────────────────────────────────
BG_COLOR     = "#0d1117"
PANEL_COLOR  = "#161b22"
ACCENT       = "#58a6ff"
SUCCESS      = "#3fb950"
WARNING      = "#d29922"
DANGER       = "#f85149"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED   = "#8b949e"
BORDER       = "#30363d"


class XCNNApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("XCNN — Medical Image Diagnosis")
        self.geometry("1200x860")
        self.minsize(1000, 750)
        self.configure(fg_color=BG_COLOR)

        self.model         = None
        self.image_type    = tk.StringVar(value="chest")
        self.model_path    = tk.StringVar(value="")
        self.current_image = None
        self.result_data   = None

        self._build_ui()
        self._load_default_model()

    # ── UI Construction ────────────────────────────────────────────────────

    def _build_ui(self):
        # Header
        header = ctk.CTkFrame(self, fg_color=PANEL_COLOR, height=64, corner_radius=0)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        ctk.CTkLabel(header, text="⚕  XCNN Medical Diagnosis",
                     font=ctk.CTkFont("Courier New", 22, "bold"),
                     text_color=ACCENT).pack(side="left", padx=24, pady=16)

        ctk.CTkLabel(header, text="Explainable AI • Transparent Predictions",
                     font=ctk.CTkFont("Courier New", 12),
                     text_color=TEXT_MUTED).pack(side="left", padx=4)

        self.status_badge = ctk.CTkLabel(header, text="● No Model Loaded",
                                          font=ctk.CTkFont(size=12),
                                          text_color=WARNING)
        self.status_badge.pack(side="right", padx=24)

        # Main body
        body = ctk.CTkFrame(self, fg_color=BG_COLOR)
        body.pack(fill="both", expand=True)

        sidebar = ctk.CTkFrame(body, fg_color=PANEL_COLOR, width=280, corner_radius=0)
        sidebar.pack(fill="y", side="left")
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        content = ctk.CTkFrame(body, fg_color=BG_COLOR)
        content.pack(fill="both", expand=True, side="left")
        self._build_content(content)

    def _build_sidebar(self, parent):
        ctk.CTkLabel(parent, text="CONFIGURATION",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color=TEXT_MUTED).pack(anchor="w", padx=20, pady=(20, 8))

        ctk.CTkLabel(parent, text="Image Type",
                     font=ctk.CTkFont(size=13),
                     text_color=TEXT_PRIMARY).pack(anchor="w", padx=20, pady=(12, 4))

        for itype in ["chest", "brain", "skin", "general"]:
            ctk.CTkRadioButton(
                parent, text=itype.capitalize(),
                variable=self.image_type, value=itype,
                command=self._on_type_change,
                text_color=TEXT_PRIMARY,
                border_color=ACCENT, fg_color=ACCENT,
            ).pack(anchor="w", padx=28, pady=3)

        ctk.CTkFrame(parent, fg_color=BORDER, height=1).pack(fill="x", padx=20, pady=16)

        ctk.CTkLabel(parent, text="Model Weights (.pth)",
                     font=ctk.CTkFont(size=13),
                     text_color=TEXT_PRIMARY).pack(anchor="w", padx=20, pady=(0, 6))

        ctk.CTkButton(parent, text="Browse Model File",
                      command=self._browse_model,
                      fg_color=BORDER, hover_color="#21262d",
                      text_color=TEXT_PRIMARY, height=36,
                      border_width=1, border_color=BORDER).pack(fill="x", padx=20)

        self.model_label = ctk.CTkLabel(parent, text="Using built-in weights",
                                         font=ctk.CTkFont(size=11),
                                         text_color=TEXT_MUTED,
                                         wraplength=230)
        self.model_label.pack(anchor="w", padx=20, pady=6)

        ctk.CTkFrame(parent, fg_color=BORDER, height=1).pack(fill="x", padx=20, pady=8)

        ctk.CTkLabel(parent, text="DISEASE CLASSES",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color=TEXT_MUTED).pack(anchor="w", padx=20, pady=(8, 6))

        self.class_frame = ctk.CTkFrame(parent, fg_color="transparent")
        self.class_frame.pack(fill="x", padx=20)
        self._refresh_class_list()

        ctk.CTkFrame(parent, fg_color=BORDER, height=1).pack(fill="x", padx=20, pady=16)

        ctk.CTkButton(
            parent, text="Upload Medical Image",
            command=self._upload_image,
            fg_color=ACCENT, hover_color="#1f6feb",
            text_color="white", height=44,
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(fill="x", padx=20, pady=(0, 20))

    def _build_content(self, parent):
        panels = ctk.CTkFrame(parent, fg_color=BG_COLOR)
        panels.pack(fill="both", expand=True, padx=16, pady=(16, 8))

        panels.columnconfigure(0, weight=1)
        panels.columnconfigure(1, weight=1)
        panels.rowconfigure(0, weight=1)

        orig_frame = ctk.CTkFrame(panels, fg_color=PANEL_COLOR,
                                   border_width=1, border_color=BORDER)
        orig_frame.grid(row=0, column=0, padx=(0, 8), sticky="nsew")

        ctk.CTkLabel(orig_frame, text="ORIGINAL IMAGE",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color=TEXT_MUTED).pack(pady=(12, 4))

        self.orig_canvas = ctk.CTkLabel(orig_frame, text="Upload an image to begin",
                                         text_color=TEXT_MUTED,
                                         font=ctk.CTkFont(size=13))
        self.orig_canvas.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        heat_frame = ctk.CTkFrame(panels, fg_color=PANEL_COLOR,
                                   border_width=1, border_color=BORDER)
        heat_frame.grid(row=0, column=1, padx=(8, 0), sticky="nsew")

        ctk.CTkLabel(heat_frame, text="GRAD-CAM HEATMAP",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color=TEXT_MUTED).pack(pady=(12, 4))

        self.heat_canvas = ctk.CTkLabel(heat_frame, text="Heatmap appears after diagnosis",
                                         text_color=TEXT_MUTED,
                                         font=ctk.CTkFont(size=13))
        self.heat_canvas.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        results_frame = ctk.CTkFrame(parent, fg_color=PANEL_COLOR, height=200,
                                      border_width=1, border_color=BORDER)
        results_frame.pack(fill="x", padx=16, pady=(0, 8))
        results_frame.pack_propagate(False)
        self._build_results_bar(results_frame)

        self.diagnose_btn = ctk.CTkButton(
            parent, text="RUN DIAGNOSIS",
            command=self._run_diagnosis,
            fg_color=SUCCESS, hover_color="#2ea043",
            text_color="white", height=52,
            font=ctk.CTkFont(size=16, weight="bold"),
            state="disabled",
        )
        self.diagnose_btn.pack(fill="x", padx=16, pady=(0, 16))

    def _build_results_bar(self, parent):
        # Left: diagnosis + explanation
        left = ctk.CTkFrame(parent, fg_color="transparent", width=260)
        left.pack(side="left", fill="y", padx=20, pady=12)
        left.pack_propagate(False)

        ctk.CTkLabel(left, text="DIAGNOSIS",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color=TEXT_MUTED).pack(anchor="w")

        self.result_label = ctk.CTkLabel(left, text="—",
                                          font=ctk.CTkFont("Courier New", 22, "bold"),
                                          text_color=TEXT_PRIMARY)
        self.result_label.pack(anchor="w")

        self.conf_label = ctk.CTkLabel(left, text="Confidence: —",
                                        font=ctk.CTkFont(size=12),
                                        text_color=TEXT_MUTED)
        self.conf_label.pack(anchor="w", pady=(2, 6))

        # Disease explanation section
        ctk.CTkFrame(left, fg_color=BORDER, height=1).pack(fill="x", pady=(0, 6))

        ctk.CTkLabel(left, text="ABOUT THIS CONDITION",
                     font=ctk.CTkFont(size=10, weight="bold"),
                     text_color=TEXT_MUTED).pack(anchor="w")

        self.info_summary = ctk.CTkLabel(left, text="",
                                          font=ctk.CTkFont(size=11, weight="bold"),
                                          text_color=ACCENT,
                                          wraplength=240, justify="left")
        self.info_summary.pack(anchor="w", pady=(3, 2))

        self.info_details = ctk.CTkLabel(left, text="",
                                          font=ctk.CTkFont(size=11),
                                          text_color=TEXT_MUTED,
                                          wraplength=240, justify="left")
        self.info_details.pack(anchor="w")

        # Divider
        ctk.CTkFrame(parent, fg_color=BORDER, width=1).pack(
            side="left", fill="y", padx=16, pady=12)

        # Right: probability bars
        right = ctk.CTkFrame(parent, fg_color="transparent")
        right.pack(side="left", fill="both", expand=True, pady=12, padx=8)

        ctk.CTkLabel(right, text="CLASS PROBABILITIES",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color=TEXT_MUTED).pack(anchor="w")

        self.prob_frame = ctk.CTkFrame(right, fg_color="transparent")
        self.prob_frame.pack(fill="both", expand=True, pady=4)

    # ── Logic ──────────────────────────────────────────────────────────────

    def _load_default_model(self):
        itype = self.image_type.get()
        self.model = build_model(itype)
        self.model.eval()
        self.status_badge.configure(text="● Demo Mode (no weights)", text_color=WARNING)

    def _on_type_change(self):
        self._refresh_class_list()
        if self.model_path.get():
            self._load_model_file(self.model_path.get())
        else:
            self._load_default_model()

    def _refresh_class_list(self):
        for w in self.class_frame.winfo_children():
            w.destroy()
        itype   = self.image_type.get()
        classes = DISEASE_CLASSES.get(itype, [])
        for cls in classes:
            ctk.CTkLabel(self.class_frame, text=f"  • {cls}",
                         font=ctk.CTkFont(size=12),
                         text_color=TEXT_MUTED).pack(anchor="w")

    def _browse_model(self):
        path = filedialog.askopenfilename(
            title="Select XCNN model weights",
            filetypes=[("PyTorch weights", "*.pth"), ("All files", "*.*")],
        )
        if path:
            self._load_model_file(path)

    def _load_model_file(self, path: str):
        try:
            self.model = load_model(path, self.image_type.get())
            self.model_path.set(path)
            name = os.path.basename(path)
            self.model_label.configure(text=name)
            self.status_badge.configure(
                text=f"● Model Loaded: {name}", text_color=SUCCESS)
        except Exception as e:
            messagebox.showerror("Model Error", str(e))

    def _upload_image(self):
        path = filedialog.askopenfilename(
            title="Select medical image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                       ("All files", "*.*")],
        )
        if not path:
            return

        self.image_path = path

        img   = Image.open(path).convert("RGB").resize((380, 340))
        photo = None
        self.orig_canvas.configure(image=photo, text="")
        self.orig_canvas.image = photo

        self.heat_canvas.configure(image=None, text="Ready — click Run Diagnosis")
        self.diagnose_btn.configure(state="normal")
        self.result_label.configure(text="—")
        self.conf_label.configure(text="Confidence: —")
        self.info_summary.configure(text="")
        self.info_details.configure(text="")

    def _run_diagnosis(self):
        self.diagnose_btn.configure(state="disabled", text="Analysing...")
        thread = threading.Thread(target=self._inference_thread, daemon=True)
        thread.start()

    def _inference_thread(self):
        try:
            tensor, img_float = preprocess_for_inference(self.image_path)
            itype   = self.image_type.get()
            classes = DISEASE_CLASSES.get(itype, DISEASE_CLASSES["general"])

            result = run_inference(self.model, tensor, classes)

            self.model.eval()
            tensor_grad = tensor.clone().requires_grad_(True)
            _, overlay  = generate_heatmap(
                self.model, tensor_grad, img_float,
                target_class=result["predicted_index"],
            )

            self.after(0, self._update_results, result, overlay)

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Inference Error", str(e)))
            self.after(0, lambda: self.diagnose_btn.configure(
                state="normal", text="RUN DIAGNOSIS"))

    def _update_results(self, result: dict, overlay: np.ndarray):
        # Heatmap
        heat_img   = Image.fromarray(overlay).resize((380, 340))
        heat_photo = None
        self.heat_canvas.configure(image=heat_photo, text="")
        self.heat_canvas.image = heat_photo

        # Diagnosis label
        conf  = result["confidence"]
        label = result["predicted_class"]
        color = SUCCESS if conf >= 70 else (WARNING if conf >= 45 else DANGER)

        self.result_label.configure(text=label, text_color=color)
        self.conf_label.configure(text=f"Confidence: {conf:.1f}%")

        # Disease explanation
        info = get_disease_info(label)
        self.info_summary.configure(text=info["summary"])
        self.info_details.configure(text=info["details"])

        # Probability bars
        for w in self.prob_frame.winfo_children():
            w.destroy()

        for cls, prob in sorted(result["probabilities"].items(),
                                 key=lambda x: -x[1]):
            row = ctk.CTkFrame(self.prob_frame, fg_color="transparent")
            row.pack(fill="x", pady=1)

            ctk.CTkLabel(row, text=cls, width=180, anchor="w",
                         font=ctk.CTkFont(size=12),
                         text_color=TEXT_PRIMARY).pack(side="left")

            bar_bg = ctk.CTkFrame(row, fg_color=BORDER, height=14, width=240,
                                   corner_radius=4)
            bar_bg.pack(side="left", padx=8)
            bar_bg.pack_propagate(False)

            fill_w   = max(4, int(240 * prob / 100))
            bar_fill = ctk.CTkFrame(bar_bg, fg_color=ACCENT, height=14,
                                     width=fill_w, corner_radius=4)
            bar_fill.place(x=0, y=0)

            ctk.CTkLabel(row, text=f"{prob:.1f}%",
                         font=ctk.CTkFont(size=12),
                         text_color=TEXT_MUTED).pack(side="left")

        self.diagnose_btn.configure(state="normal", text="RUN DIAGNOSIS")


# ── Streamlit entry point ─────────────────────────────────────────────────
@st.cache_resource
def get_web_model(image_type: str):
    model_path = os.getenv("MODEL_PATH", "")
    if model_path and os.path.exists(model_path):
        return load_model(model_path, image_type), True
    return build_model(image_type).eval(), False


if __name__ == "__main__":
    st.set_page_config(page_title="XCNN Medical Diagnosis", layout="wide")
    st.title("XCNN Medical Diagnosis")
    st.caption("Explainable AI for chest X-ray, brain MRI, and skin lesion images")

    if "diagnosis_result" not in st.session_state:
        st.session_state.diagnosis_result = None

    image_type = st.selectbox("Image type", ["chest", "brain", "skin", "general"])
    uploaded = st.file_uploader(
        "Upload a medical image",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        os.makedirs("uploads", exist_ok=True)
        temp_path = os.path.join("uploads", uploaded.name)
        image.save(temp_path)

        left, right = st.columns(2)
        left.image(image, caption="Original image", use_container_width=True)

        if st.button("Run diagnosis", type="primary"):
            try:
                with st.spinner("Running XCNN inference and generating Grad-CAM..."):
                    tensor, original_array = preprocess_for_inference(temp_path)
                    model, weights_loaded = get_web_model(image_type)
                    result = run_inference(
                        model,
                        tensor,
                        DISEASE_CLASSES[image_type],
                    )
                    _, overlay = generate_heatmap(
                        model,
                        tensor.clone(),
                        original_array,
                        target_class=result["predicted_index"],
                    )

                st.session_state.diagnosis_result = {
                    "result": result,
                    "overlay": overlay,
                    "weights_loaded": weights_loaded,
                }
            except Exception as error:
                st.session_state.diagnosis_result = None
                st.error(f"Inference Error: {error}")

        saved = st.session_state.diagnosis_result
        if saved:
            result = saved["result"]
            overlay = saved["overlay"]

            right.image(
                overlay,
                caption="Grad-CAM heatmap",
                use_container_width=True,
            )
            if saved["weights_loaded"]:
                st.success("Loaded trained model weights")
            else:
                st.warning("Demo mode: no trained .pth weights were configured")

            st.success(f"Predicted class: {result['predicted_class']}")
            st.write(f"Confidence: {result['confidence']:.1f}%")

            info = get_disease_info(result["predicted_class"])
            st.subheader("About this condition")
            st.write(info["summary"])
            st.write(info["details"])

            st.subheader("Class probabilities")
            st.bar_chart({
                name: probability
                for name, probability in sorted(
                    result["probabilities"].items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            })

    st.warning("Educational and research use only. Not for clinical diagnosis.")