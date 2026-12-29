import torch
import logging

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


logger = logging.getLogger(__name__)


class SentimentModelService:

    def __init__(
        self,
        model_path: str,
        max_length: int = 256
    ):
        self.model_path = Path(model_path)
        self.max_length = max_length

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = None
        self.model = None
        self.id2label = None

    def load_model(self):

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        logger.info("Loading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path),
            local_files_only=True
        )

        logger.info("Loading fine-tuned model...")

        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_path),
            local_files_only=True
        )

        self.model.to(self.device)
        self.model.eval()

        self.id2label = self.model.config.id2label

        logger.info(
            "Model loaded successfully on %s",
            self.device
        )

    def predict(self, texts: list[str]) -> list[dict]:

        if self.model is None:
            raise RuntimeError("Model has not been loaded")

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )

        results = []

        for text, probs in zip(texts, probabilities):

            predicted_id = int(torch.argmax(probs).item())

            label = self.id2label[predicted_id]

            results.append({
                "text": text,
                "label": label,
                "confidence": float(probs[predicted_id].item()),
                "probabilities": {
                    self.id2label[i]: float(probability.item())
                    for i, probability in enumerate(probs)
                }
            })

        return results