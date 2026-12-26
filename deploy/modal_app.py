import modal

VOLUME_NAME = "ibcd-ctranspath"
MODEL_DIR = "/vol/models"
THRESHOLD = 0.5
CTP_NAME = "hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath"


def cache_ctranspath_config():
    import timm
    timm.create_model(CTP_NAME, pretrained=False, num_classes=1)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.12.0", "torchvision==0.27.0", extra_index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("timm==1.0.27", "Pillow==12.2.0", "gradio==6.16.0", "fastapi[standard]")
    .env({"HF_HOME": "/root/hf"})
    .run_function(cache_ctranspath_config)
    .add_local_python_source("ensemble")
)

app = modal.App("ibcd-ctranspath-ensemble", image=image)
volume = modal.Volume.from_name(VOLUME_NAME)


@app.function(volumes={"/vol": volume}, cpu=4.0, memory=4096, scaledown_window=300, max_containers=1)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def web():
    import gradio as gr
    from fastapi import FastAPI
    from ensemble import Ensemble

    ens = Ensemble(model_dir=MODEL_DIR, threshold=THRESHOLD, device="cpu")

    def classify(img):
        if img is None:
            return None, ""
        r = ens.predict_image(img)
        p = r["prob_malignant"]
        folds = "\n".join(f"- fold {i + 1}: {q:.3f}" for i, q in enumerate(r["per_model"]))
        details = (f"**{r['label'].upper()}**: malignant probability {p:.3f} (threshold {r['threshold']:.2f})\n\n"
                   f"Per-fold model probabilities:\n{folds}")
        return {"malignant": p, "benign": 1 - p}, details

    with gr.Blocks(title="BreaKHis CTransPath ensemble") as demo:
        gr.Markdown("# Breast histopathology: benign vs malignant\n"
                    "5-fold CTransPath ensemble trained on BreaKHis. ")
        with gr.Row():
            inp = gr.Image(type="pil", label="Histopathology image")
            with gr.Column():
                out_label = gr.Label(label="Prediction")
                out_text = gr.Markdown()
        gr.Button("Classify").click(classify, inp, [out_label, out_text])

    return gr.mount_gradio_app(FastAPI(), demo, path="/")
