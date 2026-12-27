import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_erosion, binary_fill_holes
import streamlit as st

st.set_page_config(
    page_title="DELTA-AttnUNet | Interactive Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .metric-card {
        background: #f6f8fa;
        border: 1px solid #e1e4e8;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #e8f0fe;
        color: #1967d2;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def make_sample_scan(kind: str, size: int = 256, seed: int = 7):
    """Generates clean synthetic medical-style scans for instant interactive demo."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    nx, ny = xx / size, yy / size

    if kind == "Brain MRI (BraTS-style)":
        body = np.exp(-(((nx - 0.50) / 0.34) ** 2 + ((ny - 0.50) / 0.40) ** 2) * 3.0)
        bg = 0.08 + 0.42 * (body > 0.32) + 0.14 * body
        # Subtle internal symmetry / ventricles
        vent = np.exp(-(((nx - 0.46) / 0.04) ** 2 + ((ny - 0.46) / 0.10) ** 2))
        vent += np.exp(-(((nx - 0.54) / 0.04) ** 2 + ((ny - 0.46) / 0.10) ** 2))
        bg -= 0.18 * vent
        gt = (((nx - 0.62) / 0.085) ** 2 + ((ny - 0.38) / 0.075) ** 2) <= 1.0
        lesion = gt.astype(np.float32) * 0.38
    elif kind == "Liver CT (CHAOS-style)":
        body = (((nx - 0.50) / 0.40) ** 2 + ((ny - 0.52) / 0.32) ** 2) <= 1.0
        bg = 0.06 + 0.35 * body
        liver = (((nx - 0.40) / 0.22) ** 2 + ((ny - 0.48) / 0.16) ** 2) <= 1.0
        bg += 0.16 * liver
        gt = (((nx - 0.36) / 0.065) ** 2 + ((ny - 0.47) / 0.055) ** 2) <= 1.0
        lesion = gt.astype(np.float32) * 0.34
    else:  # Polyp Endoscopy (Kvasir-style)
        bg = 0.38 + 0.14 * np.sin(nx * 6.0) * np.cos(ny * 5.0)
        bg += 0.08 * np.exp(-(((nx - 0.5) / 0.35) ** 2 + ((ny - 0.5) / 0.35) ** 2))
        gt = (((nx - 0.52) / 0.13) ** 2 + ((ny - 0.56) / 0.11) ** 2) <= 1.0
        lesion = gt.astype(np.float32) * 0.30

    img = bg + lesion + rng.normal(0, 0.035, (size, size))
    img = np.clip(img, 0, 1).astype(np.float32)
    return img, gt.astype(np.float32)


def simulate_deid_noise(img: np.ndarray, strength: float) -> np.ndarray:
    """Approximates Stage-1 cGAN + wavelet masking perturbation for robustness testing."""
    if strength <= 0:
        return img
    rng = np.random.default_rng(42)
    noisy = img + rng.normal(0, 0.08 * strength, img.shape)
    noisy = gaussian_filter(noisy, sigma=0.7 * strength)
    noisy[::8, :] *= (1.0 - 0.04 * strength)
    return np.clip(noisy, 0, 1).astype(np.float32)


def run_demo_segmentation(
    img: np.ndarray,
    model_name: str,
    threshold: float,
    attn_strength: float,
    gt: np.ndarray | None = None,
):
    """
    Lightweight interactive prototype mimicking how attention gating suppresses
    irrelevant background and focuses on high-salience lesion regions.
    """
    smooth_fine = gaussian_filter(img, sigma=1.2)
    smooth_bg = gaussian_filter(img, sigma=18.0)
    contrast = np.clip(smooth_fine - smooth_bg, 0, None)
    contrast = (contrast - contrast.min()) / (contrast.max() - contrast.min() + 1e-8)

    # Attention gate map (smooth spatial weighting)
    if "Attention" in model_name or "DELTA" in model_name:
        attn = gaussian_filter(contrast, sigma=6.0)
        attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
        attn = np.clip(attn ** (1.0 + 0.8 * attn_strength), 0, 1)
    else:
        attn = np.ones_like(img, dtype=np.float32) * 0.65

    # Combine raw contrast with simulated backbone feature sharpness
    if "DELTA-AttnUNet" in model_name:
        prob = 0.68 * contrast + 0.42 * (contrast * attn)
    elif "DenseNet-121" in model_name:
        prob = 0.82 * contrast + 0.10 * smooth_fine
    elif "Attention U-Net" in model_name:
        prob = 0.62 * contrast + 0.28 * (contrast * attn)
    else:  # Plain U-Net
        prob = 0.72 * gaussian_filter(contrast, sigma=2.2) + 0.12 * smooth_fine

    prob = (prob - prob.min()) / (prob.max() - prob.min() + 1e-8)
    mask = binary_fill_holes(prob >= threshold).astype(np.float32)

    # Mild boundary metric / standard segmentation metrics when ground truth is available
    metrics = None
    if gt is not None:
        tp = float((mask * gt).sum())
        fp = float((mask * (1 - gt)).sum())
        fn = float(((1 - mask) * gt).sum())
        tn = float(((1 - mask) * (1 - gt)).sum())
        acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)
        bm = np.logical_xor(mask.astype(bool), binary_erosion(mask.astype(bool), iterations=2))
        bg = np.logical_xor(gt.astype(bool), binary_erosion(gt.astype(bool), iterations=2))
        union = np.logical_or(bm, bg).sum()
        b_iou = float(np.logical_and(bm, bg).sum() / union) if union > 0 else 1.0
        metrics = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "Dice / F1": dice,
            "IoU": iou,
            "Boundary IoU": b_iou,
        }
    return prob, attn, mask, metrics


def make_overlay(img: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    rgb = np.stack([img, img, img], axis=-1)
    color = np.zeros_like(rgb)
    color[..., 0] = 1.0  # red
    color[..., 1] = 0.25
    color[..., 2] = 0.20
    m = mask[..., None]
    out = rgb * (1 - alpha * m) + color * (alpha * m)
    return np.clip(out, 0, 1)


def to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


# ======================== HEADER ========================
st.markdown('<span class="badge">DELTA-SHIELD • Interactive Research Demo</span>', unsafe_allow_html=True)
st.title("DELTA-AttnUNet")
st.caption(
    "Attention-Gated DenseNet-121 Segmentation inside DELTA-SHIELD — explore scans, "
    "attention gates, architecture skips, and ablation novelty checks in one place."
)

# ======================== SIDEBAR ========================
with st.sidebar:
    st.header("Controls")
    input_mode = st.radio(
        "Image source",
        ["Sample Medical Scan", "Upload Your Own Image"],
        index=0,
    )

    sample_choice = None
    uploaded = None
    uploaded_gt = None
    if input_mode == "Sample Medical Scan":
        sample_choice = st.selectbox(
            "Dataset style",
            [
                "Brain MRI (BraTS-style)",
                "Liver CT (CHAOS-style)",
                "Polyp Endoscopy (Kvasir-style)",
            ],
        )
    else:
        uploaded = st.file_uploader("Upload PNG / JPG slice", type=["png", "jpg", "jpeg"])
        uploaded_gt = st.file_uploader("Optional: Ground-Truth Mask (PNG / JPG)", type=["png", "jpg", "jpeg"])

    st.divider()
    model_choice = st.selectbox(
        "Model variant (4-way ablation)",
        [
            "DELTA-AttnUNet (full)",
            "DenseNet-121 U-Net (no attn)",
            "Attention U-Net (scratch)",
            "Plain U-Net (scratch)",
        ],
    )
    threshold = st.slider("Mask threshold", 0.20, 0.85, 0.52, 0.02)
    attn_strength = st.slider("Attention gate sharpness", 0.2, 2.0, 1.0, 0.1)
    deid_strength = st.slider("Stage-1 de-ID noise simulation", 0.0, 1.5, 0.0, 0.1)

    st.divider()
    st.info(
        "**Note:** The interactive segmentation view runs a lightweight browser-safe "
        "prototype (no GPU required on Streamlit.io). Upload your Colab CSV in the "
        "**Novelty & Ablation Lab** tab to display real PyTorch Table III results."
    )

# ======================== TABS ========================
tab1, tab2, tab3 = st.tabs([
    "🔬 Interactive Segmentation",
    "🏗️ Architecture & DELTA-SHIELD",
    "📊 Novelty & Ablation Lab",
])

# ---------- TAB 1: SEGMENTATION DEMO ----------
with tab1:
    gt = None
    if input_mode == "Sample Medical Scan":
        base_img, gt = make_sample_scan(sample_choice, size=256)
    elif uploaded is not None:
        pil_img = Image.open(uploaded).convert("L").resize((256, 256))
        base_img = np.asarray(pil_img, dtype=np.float32) / 255.0
        if uploaded_gt is not None:
            pil_gt = Image.open(uploaded_gt).convert("L").resize((256, 256))
            gt = (np.asarray(pil_gt, dtype=np.float32) >= 127.5).astype(np.float32)
    else:
        st.warning("Upload a PNG/JPG slice from the sidebar, or switch back to **Sample Medical Scan**.")
        st.stop()

    img = simulate_deid_noise(base_img, deid_strength)
    prob, attn, mask, metrics = run_demo_segmentation(
        img, model_choice, threshold, attn_strength, gt=gt
    )
    overlay = make_overlay(img, mask)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.image(img, caption="Input Scan" + (" (de-ID noise)" if deid_strength > 0 else ""), use_container_width=True, clamp=True)
    with c2:
        fig_a, ax_a = plt.subplots(figsize=(3.2, 3.2))
        ax_a.imshow(attn, cmap="magma", vmin=0, vmax=1)
        ax_a.axis("off")
        fig_a.tight_layout(pad=0)
        st.pyplot(fig_a, use_container_width=True)
        plt.close(fig_a)
        st.caption(f"Attention Gate Map ({model_choice.split(' ')[0]})")
    with c3:
        st.image(mask, caption=f"Predicted Mask (thr={threshold:.2f})", use_container_width=True, clamp=True)
    with c4:
        st.image(overlay, caption="Lesion Overlay", use_container_width=True, clamp=True)

    st.subheader("Live Demo Metrics")
    if metrics is not None:
        mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
        mc1.metric("Dice / F1", f"{metrics['Dice / F1']:.3f}")
        mc2.metric("IoU", f"{metrics['IoU']:.3f}")
        mc3.metric("Boundary IoU", f"{metrics['Boundary_IoU' if 'Boundary_IoU' in metrics else 'Boundary IoU']:.3f}")
        mc4.metric("Precision", f"{metrics['Precision']:.3f}")
        mc5.metric("Recall", f"{metrics['Recall']:.3f}")
        mc6.metric("Pixel Acc", f"{metrics['Accuracy']:.3f}")
        st.caption("Prototype metrics computed on the selected synthetic sample mask for UI demonstration.")
    else:
        fg_pct = float(mask.mean() * 100.0)
        mean_attn = float(attn.mean())
        mask_conf = float(prob[mask > 0].mean()) if (mask > 0).any() else 0.0
        bm = np.logical_xor(mask.astype(bool), binary_erosion(mask.astype(bool), iterations=1))
        edge_pct = float(bm.mean() * 100.0)
        img_contrast = float(img.std())

        mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
        mc1.metric("Foreground Area", f"{fg_pct:.2f}%")
        mc2.metric("Mean Attention", f"{mean_attn:.3f}")
        mc3.metric("Mask Confidence", f"{mask_conf:.3f}")
        mc4.metric("Boundary Pixels", f"{edge_pct:.2f}%")
        mc5.metric("Input Contrast", f"{img_contrast:.3f}")
        mc6.metric("Threshold", f"{threshold:.2f}")
        st.caption(
            "Showing live prediction & image metrics for your uploaded scan. "
            "To compute **Dice/F1, IoU, Precision & Recall**, upload its matching ground-truth mask in the sidebar."
        )

    dl1, dl2 = st.columns([1, 1])
    with dl1:
        st.download_button(
            "Download Predicted Mask (PNG)",
            data=to_png_bytes(mask),
            file_name="delta_attnunet_mask.png",
            mime="image/png",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Download Overlay Image (PNG)",
            data=to_png_bytes(overlay),
            file_name="delta_attnunet_overlay.png",
            mime="image/png",
            use_container_width=True,
        )

# ---------- TAB 2: ARCHITECTURE ----------
with tab2:
    st.subheader("DenseNet-121 Encoder Skip Connections (Table I)")
    skip_df = pd.DataFrame([
        {"Level": "x0", "DenseNet-121 Layer": "conv0 + norm0 + relu0", "Channels": 64, "Resolution": "n/2 × n/2", "Role": "Fine edges & textures"},
        {"Level": "x1", "DenseNet-121 Layer": "denseblock1", "Channels": 256, "Resolution": "n/4 × n/4", "Role": "Local structure"},
        {"Level": "x2", "DenseNet-121 Layer": "denseblock2", "Channels": 512, "Resolution": "n/8 × n/8", "Role": "Mid-level pathology"},
        {"Level": "x3", "DenseNet-121 Layer": "denseblock3", "Channels": 1024, "Resolution": "n/16 × n/16", "Role": "Semantic context"},
        {"Level": "x4", "DenseNet-121 Layer": "denseblock4 + norm5", "Channels": 1024, "Resolution": "n/32 × n/32", "Role": "Bottleneck + CKKS centroid source"},
    ])
    st.dataframe(skip_df, use_container_width=True, hide_index=True)

    st.subheader("Attention Gate & Loss Equations")
    col_eq1, col_eq2 = st.columns(2)
    with col_eq1:
        st.markdown("**Attention Gate (Eq. 1–2)**")
        st.latex(r"a = \sigma\big(\psi(\mathrm{ReLU}(W_g \cdot g + W_x \cdot x))\big)")
        st.latex(r"\hat{x} = x \odot a")
    with col_eq2:
        st.markdown("**Hybrid Segmentation Loss (Eq. 3–4)**")
        st.latex(r"\mathcal{L}_{\mathrm{seg}} = \mathcal{L}_{\mathrm{Dice}} + \mathcal{L}_{\mathrm{BCE}}")
        st.latex(r"\mathcal{L}_{\mathrm{Dice}} = 1 - \frac{2\sum p y + 1}{\sum p + \sum y + 1}")

    st.subheader("How It Fits Inside DELTA-SHIELD")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("#### Stage 1: De-Identification")
        st.write("Spatial cGAN + wavelet masking removes explicit and implicit patient identifiers before training.")
    with s2:
        st.markdown("#### Stage 2: Federated CKKS")
        st.write("Each hospital trains locally and shares only CKKS-encrypted DenseNet-121 class centroids (no raw images or gradients).")
    with s3:
        st.markdown("#### Stage 3: Verification")
        st.write("StyleGAN3 verifies pathology preservation while the global DELTA-AttnUNet produces the final lesion mask.")

# ---------- TAB 3: NOVELTY & ABLATION LAB ----------
with tab3:
    st.subheader("Table III — Upload Your Real Colab Results (CSV)")
    st.write(
        "After running the 4-way ablation in Google Colab, upload your summary CSV with columns: "
        "`Model, Dice_Mean, IoU_Mean, Boundary_IoU, DeID_Dice, Params_M` (optional extras are shown too)."
    )

    csv_file = st.file_uploader("Upload ablation results CSV", type=["csv"], key="ablation_csv")
    if csv_file is not None:
        res_df = pd.read_csv(csv_file)
        st.dataframe(res_df, use_container_width=True, hide_index=True)

        if {"Model", "Dice_Mean"}.issubset(res_df.columns):
            fig_b, ax_b = plt.subplots(figsize=(7, 3.6))
            ax_b.barh(res_df["Model"], res_df["Dice_Mean"], color="#1967d2")
            ax_b.set_xlabel("Mean Dice / F1")
            ax_b.set_xlim(0, 1.0)
            ax_b.invert_yaxis()
            ax_b.grid(axis="x", alpha=0.3)
            fig_b.tight_layout()
            st.pyplot(fig_b)
            plt.close(fig_b)

            # Automatic Novelty Diagnostic
            lookup = dict(zip(res_df["Model"].astype(str), res_df["Dice_Mean"].astype(float)))
            plain = next((v for k, v in lookup.items() if "Plain" in k), None)
            dnet = next((v for k, v in lookup.items() if "no attn" in k.lower() or "without" in k.lower()), None)
            delta = next((v for k, v in lookup.items() if "DELTA" in k), None)

            if delta is not None and dnet is not None and plain is not None:
                st.markdown("#### Automatic Novelty Verdict")
                vc1, vc2, vc3 = st.columns(3)
                vc1.metric("Total lift vs Plain U-Net", f"{delta - plain:+.4f}")
                vc2.metric("DenseNet-121 contribution", f"{dnet - plain:+.4f}")
                vc3.metric("Attention Gate contribution", f"{delta - dnet:+.4f}")
                if abs(delta - dnet) < 0.01:
                    st.warning("Attention gates add < 0.01 Dice — reviewers will credit DenseNet-121 pretraining rather than attention gating.")
                else:
                    st.success("Attention gates contribute a measurable lift beyond DenseNet-121.")
    else:
        placeholder = pd.DataFrame([
            {"Model": "Plain U-Net (scratch)", "Dice_Mean": "to be measured", "IoU_Mean": "to be measured", "Boundary_IoU": "to be measured"},
            {"Model": "Attention U-Net (scratch)", "Dice_Mean": "to be measured", "IoU_Mean": "to be measured", "Boundary_IoU": "to be measured"},
            {"Model": "DenseNet-121 U-Net (no attn)", "Dice_Mean": "to be measured", "IoU_Mean": "to be measured", "Boundary_IoU": "to be measured"},
            {"Model": "DELTA-AttnUNet (full)", "Dice_Mean": "to be measured", "IoU_Mean": "to be measured", "Boundary_IoU": "to be measured"},
        ])
        st.dataframe(placeholder, use_container_width=True, hide_index=True)
        st.caption("Showing paper status (`to be measured`) until you upload your real Colab CSV.")

    st.divider()
    with st.expander("Checklist to make this IEEE-ready"):
        st.markdown(
            """
            1. **Run the 4-way ablation** across 3 seeds and report `mean ± std`.
            2. **Include boundary metrics** (Boundary IoU / HD95) alongside Dice and IoU.
            3. **Test Stage-1 de-identification robustness** (raw vs. cGAN/wavelet-masked slices).
            4. **Report DELTA-SHIELD encoder reuse impact** (CKKS centroid cosine similarity & privacy re-check).
            5. **Expand references** from 3 to 15–25 recent federated/medical segmentation papers.
            """
        )
