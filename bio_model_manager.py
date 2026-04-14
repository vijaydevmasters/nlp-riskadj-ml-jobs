"""
BIO Model Management Services - Simplified for T4 GPU

Streamlined for NVIDIA Tesla T4 inference only.
"""

import logging
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from config import CONFIG


class BIOModelManager:
    """BIO NER model manager for T4 GPU inference"""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.device = torch.device("cuda")  # Always use GPU on T4
        self.model = None
        self.tokenizer = None
        self.id2label = None
        self.logger = logging.getLogger(__name__)
    
    def load_model(self) -> bool:
        """Load model optimized for T4"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForTokenClassification.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16  # Use FP16 for T4
            ).to(self.device).eval()
            
            self.id2label = self.model.config.id2label
            self.logger.info(f"✅ Model loaded on {torch.cuda.get_device_name(0)}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False
    
    def tokenize_text(self, text: str) -> Dict:
        """Tokenize text for model input"""
        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=CONFIG.EMBEDDING_MAX_LENGTH,
            return_tensors="pt",
            return_offsets_mapping=True
        )
        
        offset_mapping = inputs.pop("offset_mapping")[0].tolist()
        model_inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        return {"inputs": model_inputs, "offset_mapping": offset_mapping}
    
    def predict(self, inputs: Dict) -> Tuple[List[str], np.ndarray]:
        """Predict BIO labels"""
        with torch.no_grad(), torch.cuda.amp.autocast():
            outputs = self.model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=-1)
            probabilities = torch.softmax(outputs.logits, dim=-1)
        
        labels = [self.id2label[pred.item()] for pred in predictions[0]]
        probs = probabilities[0].cpu().numpy()
        
        return labels, probs
    
    def get_label_info(self) -> Dict:
        """Get label mappings"""
        return {
            'id2label': self.id2label,
            'label2id': self.model.config.label2id,
            'num_labels': len(self.id2label)
        }
