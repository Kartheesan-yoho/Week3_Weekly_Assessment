from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = FastAPI()

model_folder = "sentiment_model"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_folder)
model = AutoModelForSequenceClassification.from_pretrained(model_folder)

model.to(device)
model.eval()


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1)


@app.get("/")
def home():
    return {"message": "Sentiment prediction API is running"}


@app.post("/predict")
def predict(request: TextRequest):

    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=422,
            detail="Text cannot be empty"
        )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    predicted_id = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0][predicted_id].item()

    label = model.config.id2label[predicted_id]

    return {
        "text": text,
        "label": label,
        "confidence": round(confidence, 4)
    }
