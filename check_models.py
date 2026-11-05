
import os
from google import genai

api_key = os.environ["GEMINI_API_KEY"]

with genai.Client(api_key=api_key) as client:
    for model in client.models.list():
        actions = model.supported_actions or []

        if "generateContent" in actions:
            print(model.name)
