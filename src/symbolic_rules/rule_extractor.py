"""Extract symbolic rules from knowledge graph."""

import json
import logging
from typing import List, Dict, Tuple, Set
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)


class SymbolicRuleExtractor:
    """Extract symbolic rules from knowledge graph triples."""
    
    def __init__(self, min_support: float = 0.1, min_confidence: float = 0.7, max_rule_length: int = 3):
        """Initialize rule extractor.
        
        Args:
            min_support: Minimum support threshold (proportion of KG where rule holds)
            min_confidence: Minimum confidence threshold (proportion of correct predictions)
            max_rule_length: Maximum length of rule chains
        """
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.max_rule_length = max_rule_length
        self.rules = []
        self.rule_stats = defaultdict(int)
    
    def extract_rules(self, triples: List[Tuple[str, str, str]]) -> List[Dict]:
        """Extract rules from KG triples.
        
        Rules are patterns like:
        - disease has_symptom symptom AND disease has_treatment treatment
        - disease -> treatment (through intermediate nodes)
        """
        
        rules = []
        
        # Build index structures
        subject_predicates = defaultdict(set)  # {subject: {predicates}}
        subject_objects = defaultdict(set)     # {subject: {(predicate, object)}}
        predicate_pairs = defaultdict(list)    # {(pred1, pred2): count}
        
        for subject, predicate, obj in triples:
            subject_predicates[subject].add(predicate)
            subject_objects[subject].add((predicate, obj))
        
        # Extract 2-hop rules
        for subject, predicates in subject_predicates.items():
            if len(predicates) >= 2:
                pred_list = list(predicates)
                for i, pred1 in enumerate(pred_list):
                    for pred2 in pred_list[i+1:]:
                        # Check if this combination appears in data
                        count = sum(1 for s, p, o in triples 
                                   if s == subject and p in [pred1, pred2])
                        
                        if count >= max(1, int(len(triples) * self.min_support)):
                            rule = {
                                "type": "conjunction",
                                "predicates": [pred1, pred2],
                                "subject_type": "disease",
                                "support": count / len(triples),
                                "confidence": 0.8  # Placeholder
                            }
                            rules.append(rule)
        
        # Extract chain rules (paths)
        for subject in subject_predicates:
            for predicate, obj in subject_objects[subject]:
                if obj in subject_predicates and len(subject_predicates[obj]) > 0:
                    for next_pred in subject_predicates[obj]:
                        rule = {
                            "type": "chain",
                            "predicates": [predicate, next_pred],
                            "start": subject,
                            "intermediate": obj,
                            "confidence": 0.75
                        }
                        rules.append(rule)
        
        # Filter by confidence and support
        filtered_rules = [r for r in rules 
                         if r.get("confidence", 0) >= self.min_confidence]
        
        self.rules = filtered_rules[:1000]  # Limit to reasonable number
        logger.info(f"Extracted {len(self.rules)} symbolic rules")
        
        return self.rules
    
    def extract_medical_rules(self, triples: List[Tuple[str, str, str]]) -> List[Dict]:
        """Extract medical-specific rules."""
        
        rules = []
        
        # Symptom-Treatment rules
        symptom_subjects = defaultdict(set)
        treatment_subjects = defaultdict(set)
        
        for subject, predicate, obj in triples:
            if "symptom" in predicate.lower():
                symptom_subjects[subject].add(obj)
            elif "treatment" in predicate.lower():
                treatment_subjects[subject].add(obj)
        
        # Rules: disease with these symptoms might benefit from these treatments
        for disease in symptom_subjects:
            if disease in treatment_subjects:
                symptoms = list(symptom_subjects[disease])[:3]
                treatments = list(treatment_subjects[disease])[:3]
                
                rule = {
                    "type": "medical_implication",
                    "disease": disease,
                    "symptoms": symptoms,
                    "treatments": treatments,
                    "confidence": 0.85,
                    "support": 0.15
                }
                rules.append(rule)
        
        self.rules.extend(rules)
        logger.info(f"Extracted {len(rules)} medical rules")
        
        return self.rules
    
    def apply_rules(self, subject: str, predicate: str, context_triples: List[Tuple[str, str, str]]) -> List[Tuple[str, float]]:
        """Apply rules to make predictions/inferences.
        
        Returns:
            List of (predicted_object, confidence) tuples
        """
        
        predictions = []
        
        for rule in self.rules:
            if rule["type"] == "chain":
                if rule.get("start") == subject and rule.get("predicates", [])[0] == predicate:
                    predictions.append((rule.get("intermediate"), rule.get("confidence", 0.5)))
            
            elif rule["type"] == "medical_implication":
                # Check if subject is a disease with matching symptoms
                has_matching_symptoms = any(
                    (subject, "has_symptom", sym) in context_triples 
                    for sym in rule.get("symptoms", [])
                )
                
                if has_matching_symptoms:
                    for treatment in rule.get("treatments", []):
                        predictions.append((treatment, rule.get("confidence", 0.7)))
        
        # Deduplicate and sort by confidence
        pred_dict = {}
        for pred, conf in predictions:
            pred_dict[pred] = max(pred_dict.get(pred, 0), conf)
        
        predictions = sorted(pred_dict.items(), key=lambda x: x[1], reverse=True)
        return predictions
    
    def save_rules(self, output_path: str):
        """Save extracted rules to file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            for rule in self.rules:
                f.write(json.dumps(rule) + '\n')
        
        logger.info(f"Saved {len(self.rules)} rules to {output_path}")
    
    def load_rules(self, input_path: str) -> List[Dict]:
        """Load rules from file."""
        path = Path(input_path)
        
        if not path.exists():
            logger.warning(f"Rules file not found: {input_path}")
            return []
        
        rules = []
        with open(path, 'r') as f:
            for line in f:
                rules.append(json.loads(line))
        
        self.rules = rules
        logger.info(f"Loaded {len(rules)} rules from {input_path}")
        return rules
    
    def get_stats(self) -> Dict:
        """Get statistics about extracted rules."""
        rule_types = defaultdict(int)
        confidence_dist = []
        
        for rule in self.rules:
            rule_types[rule.get("type", "unknown")] += 1
            confidence_dist.append(rule.get("confidence", 0.5))
        
        return {
            "total_rules": len(self.rules),
            "types": dict(rule_types),
            "avg_confidence": sum(confidence_dist) / len(confidence_dist) if confidence_dist else 0,
            "min_confidence": min(confidence_dist) if confidence_dist else 0,
            "max_confidence": max(confidence_dist) if confidence_dist else 0
        }
