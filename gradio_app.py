import cv2
import gradio as gr
import numpy as np
from predict_num import ARABIC_DIGITS, load_model, read_number

_MODEL_CACHE = {}


def get_model(model_choice):
    m_type = "resnet18" if model_choice == "ResNet18" else "custom_cnn"
    if m_type not in _MODEL_CACHE:
        _MODEL_CACHE[m_type] = load_model(model_type=m_type)
    return _MODEL_CACHE[m_type], m_type


def analyze_image(image_rgb, model_choice):
    if image_rgb is None:
        return (
            "<div class='result-card error-card'>Please upload an image first.</div>",
            None,
            None,
            [],
        )

    try:
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        model, m_type = get_model(model_choice)
        number, preds, confs, boxes, crops, thresh = read_number(
            image_bgr, model, model_type=m_type, return_debug=True
        )
    except Exception as exc:
        return (
            f"<div class='result-card error-card'>Prediction error: {exc}</div>",
            image_rgb,
            None,
            [],
        )

    if not boxes:
        return (
            "<div class='result-card warn-card'>No digits detected. Try a clearer image with higher contrast.</div>",
            image_rgb,
            thresh,
            [],
        )

    arabic_num = "".join(ARABIC_DIGITS[p] for p in preds)
    vis = image_rgb.copy()
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (34, 197, 94), 3)
        cv2.putText(
            vis,
            f"{preds[i]}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (239, 68, 68),
            2,
        )

    gallery_items = [
        (crop, f"#{i + 1}: {p} ({ARABIC_DIGITS[p]}) — {c:.2%}")
        for i, (crop, p, c) in enumerate(zip(crops, preds, confs))
    ]

    avg_conf = float(np.mean(confs))
    summary_html = f"""
    <div class='result-card'>
      <div class='model-pill'>Model: {model_choice} &bull; Digits: {len(preds)} &bull; Avg Confidence: {avg_conf:.2%}</div>
      <div class='big-number'>{number}</div>
      <div class='arabic-number'>{arabic_num}</div>
    </div>
    """
    return summary_html, vis, thresh, gallery_items


def clear_all():
    return None, "Custom CNN", "", None, None, []


CUSTOM_CSS = """
body, .gradio-container {
    background: #0b0f19 !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
.hero-header {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 45%, #1e3a8a 100%);
    border: 1px solid rgba(139, 92, 246, 0.35);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}
.hero-badge {
    display: inline-block;
    background: rgba(139, 92, 246, 0.25);
    border: 1px solid rgba(167, 139, 250, 0.5);
    color: #ddd6fe;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 10px;
}
.hero-title {
    margin: 0;
    font-size: 30px;
    font-weight: 700;
    color: #ffffff;
}
.hero-subtitle {
    margin: 6px 0 0;
    font-size: 15px;
    color: #c7d2fe;
}
.result-card {
    background: linear-gradient(145deg, #111827, #1e293b);
    border: 1px solid rgba(99, 102, 241, 0.4);
    border-radius: 14px;
    padding: 22px;
    text-align: center;
    margin-bottom: 12px;
}
.error-card { border-color: rgba(239, 68, 68, 0.6); color: #fca5a5; }
.warn-card { border-color: rgba(245, 158, 11, 0.6); color: #fcd34d; }
.model-pill {
    display: inline-block;
    background: rgba(59, 130, 246, 0.2);
    color: #93c5fd;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 13px;
    margin-bottom: 10px;
}
.big-number {
    font-size: 46px;
    font-weight: 800;
    letter-spacing: 6px;
    color: #ffffff;
    line-height: 1.15;
}
.arabic-number {
    font-size: 34px;
    font-weight: 700;
    letter-spacing: 6px;
    color: #a5b4fc;
    margin-top: 6px;
}
"""

with gr.Blocks(title="Arabic-Indic Number Recognition", css=CUSTOM_CSS, theme=gr.themes.Soft()) as demo:
    gr.HTML(
        """
        <div class='hero-header'>
          <div class='hero-badge'>2 Models Available: Custom CNN &amp; ResNet18</div>
          <h1 class='hero-title'>Arabic-Indic Number Recognition</h1>
          <p class='hero-subtitle'>AI-powered handwritten number recognition (٠–٩).</p>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(
                label="Upload Handwritten Number Image (PNG, JPG, JPEG)",
                type="numpy",
                sources=["upload"],
            )
            model_radio = gr.Radio(
                choices=["Custom CNN", "ResNet18"],
                value="Custom CNN",
                label="Select Model",
            )
            with gr.Row():
                analyze_btn = gr.Button("Analyze", variant="primary")
                clear_btn = gr.Button("Clear / Reset", variant="secondary")

        with gr.Column(scale=2):
            result_html = gr.HTML(label="Prediction")
            with gr.Row():
                boxes_out = gr.Image(label="Detected Digits (Bounding Boxes)", type="numpy")
                thresh_out = gr.Image(label="Preprocessed / Thresholded Image", type="numpy")
            crops_gallery = gr.Gallery(
                label="Segmented Digit Crops & Confidence (Left to Right)",
                columns=5,
                height="auto",
            )

    analyze_btn.click(
        fn=analyze_image,
        inputs=[img_input, model_radio],
        outputs=[result_html, boxes_out, thresh_out, crops_gallery],
    )
    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[img_input, model_radio, result_html, boxes_out, thresh_out, crops_gallery],
    )

if __name__ == "__main__":
    demo.launch()
