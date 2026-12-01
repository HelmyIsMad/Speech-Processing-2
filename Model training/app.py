"""Web interface:  python app.py   then open the printed local address."""
import gradio as gr

from predict import load_model, predict

model = load_model()


def identify(path):
    if not path:
        raise gr.Error("Upload or record audio first.")
    try:
        return dict(predict(path, model, top=5))
    except ValueError as e:
        raise gr.Error(str(e))


gr.Interface(
    fn=identify,
    inputs=gr.Audio(sources=["upload", "microphone"], type="filepath", format="wav", label="Audio"),
    outputs=gr.Label(num_top_classes=5, label="Speaker (model score)"),
    title="Speaker Identification",
    description="Recognizes only the 50 trained speakers. An unknown voice is still assigned to one of them.",
    flagging_mode="never",
).launch()
