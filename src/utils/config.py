"""Configuration management for the KG-LLM pipeline."""

import yaml
import json
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration handler for the pipeline."""
    
    def __init__(self, config_path: str = None):
        """Initialize configuration from file or defaults."""
        self.config = self._load_defaults()
        
        if config_path and Path(config_path).exists():
            self._load_from_file(config_path)
    
    def _load_defaults(self) -> Dict[str, Any]:
        """Load default configuration."""
        return {
            "data": {
                "wikidata_endpoint": "https://query.wikidata.org/sparql",
                "pubmedqa_dataset": "pubmedqa",
                "pubmedqa_split": "pqa_artificial",
                "max_kg_triples": 10000,
                "sample_size": 100
            },
            "symbolic_rules": {
                "min_support": 0.1,
                "min_confidence": 0.7,
                "max_rule_length": 3,
                "threshold": 0.8
            },
            "cot": {
                "temperature": 0.7,
                "max_tokens": 512,
                "num_samples": 5
            },
            "llm": {
                "model_name": "distilbert-base-uncased",
                "batch_size": 32,
                "learning_rate": 2e-5,
                "epochs": 3,
                "max_length": 512,
                "warmup_steps": 500
            },
            "evaluation": {
                "metrics": ["accuracy", "f1", "precision", "recall", "auroc"],
                "test_split": 0.2,
                "validation_split": 0.1
            },
            "interface": {
                "debug": True,
                "port": 8501
            }
        }
    
    def _load_from_file(self, config_path: str):
        """Load configuration from YAML or JSON file."""
        path = Path(config_path)
        
        if path.suffix == ".yaml" or path.suffix == ".yml":
            with open(path, 'r') as f:
                file_config = yaml.safe_load(f)
        elif path.suffix == ".json":
            with open(path, 'r') as f:
                file_config = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {path.suffix}")
        
        # Deep merge
        self._merge_dicts(self.config, file_config)
    
    def _merge_dicts(self, base: Dict, update: Dict):
        """Recursively merge update dict into base dict."""
        for key, value in update.items():
            if isinstance(value, dict) and key in base:
                self._merge_dicts(base[key], value)
            else:
                base[key] = value
    
    def get(self, path: str, default=None):
        """Get config value by dot notation path (e.g., 'llm.model_name')."""
        keys = path.split('.')
        value = self.config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def save(self, path: str, format: str = "yaml"):
        """Save configuration to file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "yaml":
            with open(path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False)
        elif format == "json":
            with open(path, 'w') as f:
                json.dump(self.config, f, indent=2)
        else:
            raise ValueError(f"Unsupported format: {format}")


# Global config instance
_config = None


def get_config(config_path: str = None) -> Config:
    """Get or initialize global config."""
    global _config
    if _config is None:
        _config = Config(config_path)
    return _config
