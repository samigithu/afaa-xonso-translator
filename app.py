import os
import gradio as gr
import torch
import os
import uvicorn
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load from Hugging Face Hub (set HF_MODEL_ID in Render Environment Variables or edit below)
MODEL_ID = os.getenv("HF_MODEL_ID", "Samuelgesese/afaa-xonso-byt5")
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading {MODEL_ID} on {device}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID).to(device)
model.eval()

TASK_PREFIXES = {
    "Konso → English (Sentence)": "translate Konso to English: ",
    "English → Konso (Sentence)": "translate English to Konso: ",
    "Konso → Amharic (Word)": "translate Konso to Amharic: ",
    "Amharic → Konso (Word)": "translate Amharic to Konso: ",
    "English → Konso (Word)": "translate English word to Konso: ",
    "Konso → English (Word)": "define Konso word in English: ",
    "Complete Konso Sentence": "complete Konso sentence: ",
}

EXAMPLES = [
    ["Konso → English (Sentence)", "inantasik kutasi' i'akkiti"],
    ["English → Konso (Sentence)", "The girl planted the maize."],
    ["Konso → Amharic (Word)", "pisha"],
    ["Amharic → Konso (Word)", "መጽሐፍ"],
    ["English → Konso (Word)", "elephant"],
    ["Konso → English (Word)", "mataafa"],
    ["Complete Konso Sentence", "Katano ka Saara tika kollumaati"],
]

def translate(task_label: str, text: str) -> str:
    if not text or not text.strip():
        return ""
    prompt = TASK_PREFIXES[task_label] + text.strip()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

with gr.Blocks(title="Afaa Xonso Translator") as demo:
    gr.Markdown("# Afaa Xonso (Konso) – English – Amharic Translator")
    gr.Markdown("Select a translation direction or sentence completion task and enter your text below.")

    with gr.Row():
        with gr.Column():
            task_dropdown = gr.Dropdown(
                choices=list(TASK_PREFIXES.keys()),
                value="Konso → English (Sentence)",
                label="Task"
            )
            input_box = gr.Textbox(
                lines=3,
                placeholder="Enter Konso, English, or Amharic text...",
                label="Input Text"
            )
            submit_btn = gr.Button("Translate", variant="primary")

        with gr.Column():
            output_box = gr.Textbox(lines=3, label="Output", interactive=False)

    submit_btn.click(fn=translate, inputs=[task_dropdown, input_box], outputs=output_box)
    input_box.submit(fn=translate, inputs=[task_dropdown, input_box], outputs=output_box)

    gr.Examples(
        examples=EXAMPLES,
        inputs=[task_dropdown, input_box],
        outputs=output_box,
        fn=translate,
        cache_examples=False,
    )

if __name__ == "__main__":
    # Render injects the PORT environment variable automatically
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
