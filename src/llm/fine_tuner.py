"""Fine-tune LLM with CoT examples for improved reasoning."""

import json
import logging
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class LLMFineTuner:
    """Fine-tune language models with CoT examples."""
    
    def __init__(self, model_name: str = "distilbert-base-uncased", device: str = "cpu"):
        """Initialize fine-tuner.
        
        Args:
            model_name: Name of the base model
            device: Device to use (cpu or cuda)
        """
        self.model_name = model_name
        self.device = device
        self.model = None
        self.tokenizer = None
        self.training_history = []
        self.is_fine_tuned = False
        
        logger.info(f"Initializing LLM fine-tuner with model: {model_name}")
    
    def load_model(self):
        """Load pre-trained model and tokenizer."""
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, 
                num_labels=3  # yes, maybe, no
            )
            self.model.to(self.device)
            
            logger.info(f"Loaded model: {self.model_name}")
        except ImportError:
            logger.error("transformers library not installed. Install with: pip install transformers")
    
    def prepare_data(self, 
                     inputs: List[str], 
                     cot_texts: List[str],
                     labels: List[int],
                     max_length: int = 512) -> Dict:
        """Prepare training data.
        
        Args:
            inputs: List of input texts (question + context)
            cot_texts: List of CoT explanations
            labels: List of labels (0, 1, or 2)
            max_length: Maximum sequence length
        
        Returns:
            Prepared dataset
        """
        
        if not self.tokenizer:
            logger.error("Tokenizer not loaded. Call load_model() first.")
            return {}
        
        # Combine input and CoT
        combined_texts = [f"{inp} [SEP] {cot}" for inp, cot in zip(inputs, cot_texts)]
        
        # Tokenize
        encodings = self.tokenizer(
            combined_texts,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors=None
        )
        
        dataset = {
            "input_ids": encodings['input_ids'],
            "attention_mask": encodings['attention_mask'],
            "labels": labels
        }
        
        logger.info(f"Prepared dataset with {len(inputs)} examples")
        return dataset
    
    def fine_tune(self, 
                  train_dataset: Dict,
                  val_dataset: Dict = None,
                  epochs: int = 3,
                  batch_size: int = 32,
                  learning_rate: float = 2e-5) -> Dict:
        """Fine-tune the model.
        
        Args:
            train_dataset: Training dataset (dict with input_ids, attention_mask, labels)
            val_dataset: Validation dataset (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
        
        Returns:
            Training history
        """
        
        if not self.model:
            logger.error("Model not loaded. Call load_model() first.")
            return {}
        
        try:
            import torch
            from torch.utils.data import DataLoader, TensorDataset
            from transformers import AdamW, get_linear_schedule_with_warmup
            
            # Create datasets
            train_data = TensorDataset(
                torch.tensor(train_dataset['input_ids']),
                torch.tensor(train_dataset['attention_mask']),
                torch.tensor(train_dataset['labels'])
            )
            
            train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
            
            # Setup optimizer
            optimizer = AdamW(self.model.parameters(), lr=learning_rate)
            total_steps = len(train_loader) * epochs
            scheduler = get_linear_schedule_with_warmup(
                optimizer, 
                num_warmup_steps=int(0.1 * total_steps),
                num_training_steps=total_steps
            )
            
            # Training loop
            history = {"train_loss": [], "val_loss": []}
            
            for epoch in range(epochs):
                logger.info(f"Epoch {epoch + 1}/{epochs}")
                
                # Training
                self.model.train()
                total_loss = 0
                batch_count = 0
                
                for batch_idx, (input_ids, attention_mask, labels) in enumerate(train_loader):
                    input_ids = input_ids.to(self.device)
                    attention_mask = attention_mask.to(self.device)
                    labels = labels.to(self.device)
                    
                    optimizer.zero_grad()
                    
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    
                    loss = outputs.loss
                    total_loss += loss.item()
                    batch_count += 1
                    
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    
                    if (batch_idx + 1) % 10 == 0:
                        logger.info(f"  Batch {batch_idx + 1}, Loss: {loss.item():.4f}")
                
                avg_loss = total_loss / batch_count
                history["train_loss"].append(avg_loss)
                logger.info(f"  Epoch average loss: {avg_loss:.4f}")
                
                # Validation
                if val_dataset:
                    val_loss = self._evaluate(val_dataset, batch_size)
                    history["val_loss"].append(val_loss)
                    logger.info(f"  Validation loss: {val_loss:.4f}")
            
            self.is_fine_tuned = True
            self.training_history = history
            logger.info("Fine-tuning completed successfully")
            return history
            
        except ImportError:
            logger.error("Required libraries not installed. Install: pip install torch transformers")
            return {}
    
    def _evaluate(self, dataset: Dict, batch_size: int) -> float:
        """Evaluate model on dataset."""
        try:
            import torch
            from torch.utils.data import DataLoader, TensorDataset
            
            data = TensorDataset(
                torch.tensor(dataset['input_ids']),
                torch.tensor(dataset['attention_mask']),
                torch.tensor(dataset['labels'])
            )
            
            loader = DataLoader(data, batch_size=batch_size)
            
            self.model.eval()
            total_loss = 0
            batch_count = 0
            
            with torch.no_grad():
                for input_ids, attention_mask, labels in loader:
                    input_ids = input_ids.to(self.device)
                    attention_mask = attention_mask.to(self.device)
                    labels = labels.to(self.device)
                    
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    
                    total_loss += outputs.loss.item()
                    batch_count += 1
            
            return total_loss / batch_count
        except Exception as e:
            logger.error(f"Evaluation error: {e}")
            return 0.0
    
    def predict(self, texts: List[str]) -> List[Dict]:
        """Make predictions on new texts.
        
        Args:
            texts: List of input texts
        
        Returns:
            List of predictions with scores
        """
        
        if not self.model:
            logger.error("Model not loaded. Call load_model() first.")
            return []
        
        try:
            import torch
            
            predictions = []
            self.model.eval()
            
            with torch.no_grad():
                for text in texts:
                    encodings = self.tokenizer(
                        text,
                        max_length=512,
                        padding='max_length',
                        truncation=True,
                        return_tensors='pt'
                    )
                    
                    input_ids = encodings['input_ids'].to(self.device)
                    attention_mask = encodings['attention_mask'].to(self.device)
                    
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask
                    )
                    
                    logits = outputs.logits
                    scores = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                    
                    pred = {
                        'answer': self._label_to_answer(np.argmax(scores)),
                        'confidence': float(np.max(scores)),
                        'scores': {
                            'no': float(scores[0]),
                            'maybe': float(scores[1]),
                            'yes': float(scores[2])
                        }
                    }
                    predictions.append(pred)
            
            return predictions
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return []
    
    def _label_to_answer(self, label: int) -> str:
        """Convert label to answer."""
        return {0: "no", 1: "maybe", 2: "yes"}.get(label, "maybe")
    
    def save_model(self, output_path: str):
        """Save fine-tuned model."""
        if not self.model:
            logger.error("No model to save")
            return
        
        path = Path(output_path)
        path.mkdir(parents=True, exist_ok=True)
        
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        logger.info(f"Model saved to {output_path}")
    
    def load_model_checkpoint(self, checkpoint_path: str):
        """Load a saved model checkpoint."""
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            
            self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
            self.model.to(self.device)
            
            logger.info(f"Loaded model from {checkpoint_path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
