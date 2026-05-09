import gradio as gr
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import clean_text
from src.llm import explain_prediction


# =========================
# Load model & vectorizer
# =========================
model = pickle.load(open("model/best_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))


# =========================
# Load dataset
# =========================
data = pd.read_csv("data/spam.csv", encoding="latin-1")
data = data.rename(columns={"v1": "label", "v2": "text"})
data['clean_text'] = data['text'].apply(clean_text)

dataset_vectors = vectorizer.transform(data['clean_text'])


# =========================
# Spam keywords
# =========================
SPAM_KEYWORDS = set([
    "free", "win", "winner", "cash", "prize", "money",
    "offer", "limited", "urgent", "click", "buy now",
    "earn", "discount", "bonus", "claim", "guarantee",
    "exclusive", "act now", "congratulations", "won"
])


# =========================
# Clean display text (IMPORTANT)
# =========================
def clean_display_text(text):
    import re
    text = re.sub(r"&\w+;", "", text)   # remove html artifacts
    text = re.sub(r"[^\w\s]", "", text) # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text


# =========================
# Similar messages
# =========================
def get_similar_messages(input_text, top_k=3):
    cleaned = clean_text(input_text)
    input_vec = vectorizer.transform([cleaned])

    similarities = cosine_similarity(input_vec, dataset_vectors)[0]
    sorted_indices = similarities.argsort()[::-1]

    results = []
    seen = set()

    for idx in sorted_indices:
        score = similarities[idx]
        msg = data.iloc[idx]['text']

        if score < 0.4:
            continue

        if len(msg) < 5 or len(msg) > 80:
            continue

        if msg.isupper():
            continue

        msg_clean = clean_display_text(msg)

        if msg_clean in seen:
            continue

        seen.add(msg_clean)
        results.append(msg_clean)

        if len(results) == top_k:
            break

    if not results:
        return ["No clear similar messages found"]

    return results


# =========================
# Prediction function
# =========================
def predict_sms(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])

    # Base probability
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(vector)[0][1]
    else:
        score = model.decision_function(vector)[0]
        prob = 1 / (1 + np.exp(-score))

    # Keyword boost
    keyword_hits = sum(1 for k in SPAM_KEYWORDS if k in cleaned)
    prob += min(keyword_hits * 0.15, 0.4)

    if keyword_hits >= 2:
        prob = max(prob, 0.6)

    prob = min(prob, 1.0)

    # Classification
    threshold = 0.4
    label = "Spam" if prob >= threshold else "Ham"

    # Confidence
    confidence = prob if label == "Spam" else (1 - prob)
    confidence = round(confidence * 100, 2)

    # Explanation
    try:
        if confidence > 30:
            explanation = explain_prediction(text, label, confidence)
        else:
            explanation = "Low confidence prediction."
    except:
        explanation = "LLM explanation unavailable."

    # Similar messages
    try:
        similar_msgs = get_similar_messages(text)
        similar_msgs_str = "\n\n".join(similar_msgs)
    except:
        similar_msgs_str = "No similar messages found."

    return label, f"{confidence}%", explanation, similar_msgs_str


# =========================
# UI (PRO VERSION 🔥)
# =========================
with gr.Blocks(css="""
body {
    background-color: #f8f9fa;
}

.title {
    text-align: center;
    font-size: 32px;
    font-weight: bold;
    margin-bottom: 20px;
}

.card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
}

.spam {
    color: red;
    font-weight: bold;
}

.ham {
    color: green;
    font-weight: bold;
}

textarea {
    border-radius: 10px !important;
}

button {
    border-radius: 10px !important;
}
""") as demo:

    gr.Markdown("<div class='title'>📩 SMS Spam Detection System</div>")

    with gr.Row():

        # 🔹 LEFT (INPUT)
        with gr.Column(scale=1):
            with gr.Group(elem_classes="card"):
                text_input = gr.Textbox(
                    lines=4,
                    placeholder="Type your message...",
                    label="📨 Message"
                )

                with gr.Row():
                    clear_btn = gr.Button("🧹 Clear")
                    submit_btn = gr.Button("🚀 Analyze", variant="primary")

        # 🔹 RIGHT (OUTPUT)
        with gr.Column(scale=1):
            with gr.Group(elem_classes="card"):

                prediction = gr.Markdown()
                confidence = gr.Markdown()

                explanation = gr.Textbox(
                    label="🧠 Explanation",
                    lines=4
                )

                similar = gr.Textbox(
                    label="🔍 Similar Messages",
                    lines=6
                )

    # =========================
    # FORMAT OUTPUT (important)
    # =========================
    def format_output(label, conf, exp, sim):
        if label == "Spam":
            pred_html = f"<div class='spam'>🚨 SPAM</div>"
        else:
            pred_html = f"<div class='ham'>✅ HAM</div>"

        conf_html = f"**Confidence:** {conf}"

        return pred_html, conf_html, exp, sim

    # =========================
    # BUTTON ACTIONS
    # =========================
    submit_btn.click(
        fn=lambda x: format_output(*predict_sms(x)),
        inputs=text_input,
        outputs=[prediction, confidence, explanation, similar]
    )

    clear_btn.click(
        fn=lambda: ("", "", "", ""),
        outputs=[text_input, prediction, confidence, explanation, similar]
    )


demo.launch()

# =========================
# RUN
# =========================
if __name__ == "__main__":
    demo.launch()