import os
from google import genai

# set API key
client = genai.Client(api_key="AIzaSyABAUkZgIiow-OSqumtLxZ4_UctdM6mA4o")


def explain_prediction(text, prediction, confidence):
    prompt = f"""
    Explain why this SMS is classified as {prediction}.

    SMS: {text}
    Confidence: {confidence}%

    Keep it short (2-3 lines).
    """

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite-preview",
        contents=prompt
    )

    return response.text