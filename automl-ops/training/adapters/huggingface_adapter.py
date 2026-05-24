"""
training/adapters/huggingface_adapter.py

HuggingFace Transformers ModelAdapter for NLP models.

Supports sequence classification (binary and multiclass) using any
HuggingFace AutoModel checkpoint. Also provides embedding extraction
for drift monitoring via cosine distance.

Blueprint reference: Section 5.5 (HuggingFaceAdapter), Section 10.4
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from training.adapters.base_adapter import ModelAdapter

logger = logging.getLogger(__name__)


class HuggingFaceAdapter(ModelAdapter):
    """ModelAdapter for HuggingFace sequence classification models.

    Fine-tunes a pre-trained transformer on tabular text data.
    Also exposes ``get_embeddings()`` for embedding-based drift monitoring.

    Attributes:
        model_name: HuggingFace model checkpoint (e.g. "distilbert-base-uncased").
        text_column: Name of the text feature column.
        num_labels: Number of output classes.
        max_length: Maximum tokenizer sequence length.
        device: "cpu" or "cuda".
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        text_column: str = "text",
        num_labels: int = 2,
        max_length: int = 128,
        device: str = "cpu",
    ) -> None:
        """Initialise the adapter.

        Args:
            model_name: HuggingFace checkpoint identifier.
            text_column: Column name containing the raw text.
            num_labels: Number of classification labels.
            max_length: Max tokenized sequence length.
            device: PyTorch device.
        """
        super().__init__()
        self.model_name = model_name
        self.text_column = text_column
        self.num_labels = num_labels
        self.max_length = max_length
        self.device = device
        self._tokenizer: Any = None
        self._baseline_centroid: Optional[np.ndarray] = None

    def _load_model_and_tokenizer(self) -> tuple[Any, Any]:
        """Load the model and tokenizer from HuggingFace hub.

        Returns:
            Tuple of (model, tokenizer).

        Raises:
            ImportError: If transformers or torch are not installed.
        """
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            import torch
        except ImportError as exc:
            raise ImportError(
                "transformers and torch are required: "
                "pip install transformers torch"
            ) from exc

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
        )
        return model.to(self.device), tokenizer

    def _tokenize(self, texts: list[str]) -> Any:
        """Tokenize a list of texts.

        Args:
            texts: Raw text strings.

        Returns:
            BatchEncoding dict with input_ids, attention_mask, etc.
        """
        return self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        params: dict[str, Any],
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> Any:
        """Fine-tune a HuggingFace transformer for sequence classification.

        Args:
            X_train: Training DataFrame (must include text_column).
            y_train: Training labels (integers).
            params: Hyperparameters (learning_rate, epochs, batch_size).
            X_val: Optional validation DataFrame.
            y_val: Optional validation labels.

        Returns:
            Fine-tuned transformer model.
        """
        try:
            import torch
            from torch.utils.data import DataLoader, TensorDataset
            from transformers import get_linear_schedule_with_warmup
        except ImportError as exc:
            raise ImportError("torch and transformers are required") from exc

        model, self._tokenizer = self._load_model_and_tokenizer()
        self.set_feature_names([self.text_column])
        device = torch.device(self.device)

        texts = X_train[self.text_column].astype(str).tolist()
        encodings = self._tokenize(texts)

        labels = torch.tensor(y_train.values, dtype=torch.long)
        dataset = list(zip(
            encodings["input_ids"],
            encodings["attention_mask"],
            labels,
        ))

        lr = params.get("learning_rate", 2e-5)
        epochs = params.get("epochs", 3)
        batch_size = params.get("batch_size", 16)

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        total_steps = len(loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=total_steps // 10,
            num_training_steps=total_steps,
        )

        model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for input_ids, attention_mask, batch_labels in loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                batch_labels = batch_labels.to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=batch_labels,
                )
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                epoch_loss += loss.item()

            logger.info("HuggingFace epoch %d/%d: loss=%.4f", epoch + 1, epochs, epoch_loss / len(loader))

        self.model = model

        # Compute baseline embedding centroid
        self._baseline_centroid = self._compute_centroid(texts[:min(500, len(texts))])
        logger.info("HuggingFace model fine-tuned: %s", self.model_name)
        return model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted class labels.

        Args:
            X: DataFrame with text_column.

        Returns:
            1-D integer array.
        """
        proba = self.predict_proba(X)
        if proba.ndim == 1:
            return (proba >= 0.5).astype(int)
        return proba.argmax(axis=1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability estimates.

        Args:
            X: DataFrame with text_column.

        Returns:
            2-D probability array or 1-D for binary.
        """
        import torch
        import torch.nn.functional as F

        if self.model is None or self._tokenizer is None:
            raise RuntimeError("Model not trained.")

        texts = X[self.text_column].astype(str).tolist()
        encodings = self._tokenize(texts)
        device = torch.device(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(
                input_ids=encodings["input_ids"].to(device),
                attention_mask=encodings["attention_mask"].to(device),
            )
            proba = F.softmax(outputs.logits, dim=1).cpu().numpy()

        if self.num_labels == 2:
            return proba[:, 1]
        return proba

    def get_embeddings(self, X: pd.DataFrame) -> np.ndarray:
        """Extract [CLS] token embeddings from the transformer.

        Used for embedding-based drift monitoring (cosine distance from centroid).

        Args:
            X: DataFrame with text_column.

        Returns:
            2-D array of shape (n_samples, hidden_dim).
        """
        import torch

        if self.model is None or self._tokenizer is None:
            raise RuntimeError("Model not trained.")

        texts = X[self.text_column].astype(str).tolist()
        encodings = self._tokenize(texts)
        device = torch.device(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(
                input_ids=encodings["input_ids"].to(device),
                attention_mask=encodings["attention_mask"].to(device),
                output_hidden_states=True,
            )
            # [CLS] token from the last hidden state
            cls_embeddings = outputs.hidden_states[-1][:, 0, :].cpu().numpy()

        return cls_embeddings

    def _compute_centroid(self, texts: list[str]) -> np.ndarray:
        """Compute the mean embedding centroid for a set of texts.

        Used as the baseline for embedding drift monitoring.

        Args:
            texts: Reference text strings.

        Returns:
            1-D centroid array.
        """
        import torch

        encodings = self._tokenize(texts)
        device = torch.device(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(
                input_ids=encodings["input_ids"].to(device),
                attention_mask=encodings["attention_mask"].to(device),
                output_hidden_states=True,
            )
            embeddings = outputs.hidden_states[-1][:, 0, :].cpu().numpy()

        return embeddings.mean(axis=0)

    def get_baseline_centroid(self) -> Optional[np.ndarray]:
        """Return the training-time embedding centroid.

        Returns:
            1-D centroid array, or None if not yet trained.
        """
        return self._baseline_centroid

    def get_feature_importance(self) -> dict[str, float]:
        """Return uniform importance (transformers don't have tree-based importance).

        Returns:
            Dict with text_column → 1.0.
        """
        return {self.text_column: 1.0}

    def get_default_param_space(self) -> dict[str, Any]:
        """Return Ray Tune search space for HuggingFace fine-tuning.

        Returns:
            Dict of param_name → ray.tune distribution.
        """
        try:
            from ray import tune
        except ImportError:
            return {}

        return {
            "learning_rate": tune.loguniform(1e-5, 5e-5),
            "epochs": tune.randint(2, 6),
            "batch_size": tune.choice([8, 16, 32]),
        }

    def get_model_type(self) -> str:
        return "huggingface"
