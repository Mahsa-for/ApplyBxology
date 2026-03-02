"""Evaluation metrics for the KG-LLM pipeline."""

import json
import logging
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, auc
)

logger = logging.getLogger(__name__)


class EvaluationMetrics:
    """Compute and store evaluation metrics."""
    
    def __init__(self):
        """Initialize metrics evaluator."""
        self.results = {}
        self.detailed_results = []
    
    def evaluate(self, 
                 y_true: List[int],
                 y_pred: List[int],
                 y_scores: List[float] = None,
                 sample_names: List[str] = None) -> Dict:
        """Compute comprehensive evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_scores: Prediction scores (for ROC-AUC)
            sample_names: Names/IDs of samples (for detailed results)
        
        Returns:
            Dictionary of metrics
        """
        
        # Standard metrics
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        
        # Per-class metrics
        unique_labels = sorted(set(y_true))
        for label in unique_labels:
            label_name = self._label_to_name(label)
            y_true_binary = [1 if y == label else 0 for y in y_true]
            y_pred_binary = [1 if y == label else 0 for y in y_pred]
            
            metrics[f'f1_{label_name}'] = f1_score(y_true_binary, y_pred_binary, zero_division=0)
            metrics[f'precision_{label_name}'] = precision_score(y_true_binary, y_pred_binary, zero_division=0)
            metrics[f'recall_{label_name}'] = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        
        # ROC-AUC if scores provided
        if y_scores is not None and len(unique_labels) == 2:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_scores)
            except:
                metrics['roc_auc'] = 0.0
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
        metrics['confusion_matrix'] = cm.tolist()
        
        self.results = metrics
        
        # Store detailed results
        if sample_names:
            self.detailed_results = [
                {
                    'sample': name,
                    'true_label': true,
                    'pred_label': pred,
                    'correct': true == pred
                }
                for name, true, pred in zip(sample_names, y_true, y_pred)
            ]
        
        logger.info(f"Evaluation completed. Accuracy: {metrics['accuracy']:.4f}")
        return metrics
    
    def evaluate_models_comparison(self, 
                                  results_dict: Dict[str, Dict]) -> Dict:
        """Compare metrics across multiple models.
        
        Args:
            results_dict: {model_name: metrics_dict}
        
        Returns:
            Comparison results
        """
        
        comparison = {
            'models': list(results_dict.keys()),
            'metric_comparison': {},
            'best_model_per_metric': {}
        }
        
        # Get all metrics
        all_metrics = set()
        for metrics in results_dict.values():
            all_metrics.update(metrics.keys())
        
        all_metrics = {m for m in all_metrics if isinstance(results_dict[list(results_dict.keys())[0]].get(m), (int, float))}
        
        # Compare across models
        for metric in all_metrics:
            metric_values = {}
            for model_name, metrics in results_dict.items():
                metric_values[model_name] = metrics.get(metric, 0)
            
            comparison['metric_comparison'][metric] = metric_values
            
            # Find best
            best_model = max(metric_values, key=metric_values.get)
            comparison['best_model_per_metric'][metric] = {
                'model': best_model,
                'value': metric_values[best_model]
            }
        
        return comparison
    
    def _label_to_name(self, label: int) -> str:
        """Convert label to name."""
        return {0: 'no', 1: 'maybe', 2: 'yes'}.get(label, f'label_{label}')
    
    def print_report(self):
        """Print evaluation report."""
        print("\n" + "="*70)
        print("EVALUATION REPORT")
        print("="*70)
        
        for metric, value in self.results.items():
            if isinstance(value, (int, float)):
                print(f"{metric:.<40} {value:.4f}")
            elif isinstance(value, list):
                print(f"{metric}:")
                print(json.dumps(value, indent=2))
        
        print("="*70 + "\n")
    
    def save_results(self, output_path: str):
        """Save evaluation results to file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        output = {
            'metrics': {},
            'detailed_results': self.detailed_results
        }
        
        # Convert numpy arrays to lists
        for key, value in self.results.items():
            if isinstance(value, np.ndarray):
                output['metrics'][key] = value.tolist()
            else:
                output['metrics'][key] = value
        
        with open(path, 'w') as f:
            json.dump(output, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")
    
    def get_metrics_summary(self) -> Dict:
        """Get concise summary of metrics."""
        return {
            'accuracy': self.results.get('accuracy', 0),
            'f1_macro': self.results.get('f1_macro', 0),
            'precision_weighted': self.results.get('precision_weighted', 0),
            'recall_weighted': self.results.get('recall_weighted', 0),
        }


class PipelineEvaluator:
    """Evaluate the entire KG-LLM pipeline."""
    
    def __init__(self):
        """Initialize pipeline evaluator."""
        self.kg_stats = {}
        self.rules_stats = {}
        self.cot_stats = {}
        self.model_metrics = {}
    
    def evaluate_kg(self, kg_stats: Dict) -> Dict:
        """Evaluate knowledge graph quality."""
        evaluation = {
            'total_triples': kg_stats.get('total_triples', 0),
            'coverage': kg_stats.get('unique_subjects', 0) / max(1, kg_stats.get('total_triples', 1)),
            'density': len(kg_stats.get('predicate_distribution', {})) / max(1, kg_stats.get('total_triples', 1))
        }
        self.kg_stats = evaluation
        return evaluation
    
    def evaluate_rules(self, rules_stats: Dict) -> Dict:
        """Evaluate symbolic rules quality."""
        evaluation = {
            'total_rules': rules_stats.get('total_rules', 0),
            'avg_confidence': rules_stats.get('avg_confidence', 0),
            'type_diversity': len(rules_stats.get('types', {}))
        }
        self.rules_stats = evaluation
        return evaluation
    
    def evaluate_cot(self, cot_examples: List[Dict]) -> Dict:
        """Evaluate CoT quality."""
        avg_steps = np.mean([len(ex.get('reasoning_steps', [])) for ex in cot_examples])
        avg_cot_length = np.mean([len(ex.get('cot', '')) for ex in cot_examples])
        
        evaluation = {
            'total_examples': len(cot_examples),
            'avg_reasoning_steps': avg_steps,
            'avg_cot_length': avg_cot_length
        }
        self.cot_stats = evaluation
        return evaluation
    
    def evaluate_model_predictions(self, 
                                   y_true: List[int],
                                   y_pred: List[int]) -> Dict:
        """Evaluate model predictions."""
        metrics = EvaluationMetrics()
        self.model_metrics = metrics.evaluate(y_true, y_pred)
        return self.model_metrics
    
    def get_pipeline_report(self) -> Dict:
        """Get comprehensive pipeline evaluation report."""
        return {
            'kg_evaluation': self.kg_stats,
            'rules_evaluation': self.rules_stats,
            'cot_evaluation': self.cot_stats,
            'model_evaluation': self.model_metrics,
            'overall_score': self._compute_overall_score()
        }
    
    def _compute_overall_score(self) -> float:
        """Compute overall pipeline score."""
        scores = []
        
        if self.kg_stats:
            scores.append(self.kg_stats.get('coverage', 0))
        if self.rules_stats:
            scores.append(self.rules_stats.get('avg_confidence', 0))
        if self.model_metrics:
            scores.append(self.model_metrics.get('accuracy', 0))
        
        return np.mean(scores) if scores else 0.0
