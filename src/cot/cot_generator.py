"""Generate Chain-of-Thought explanations from symbolic rules and KG."""

import json
import logging
from typing import List, Dict, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class CoTGenerator:
    """Generate Chain-of-Thought explanations."""
    
    def __init__(self, rules: List[Dict] = None):
        """Initialize CoT generator.
        
        Args:
            rules: List of symbolic rules to generate CoT from
        """
        self.rules = rules or []
        self.cot_examples = []
    
    def generate_cot_from_rules(self, 
                                question: str, 
                                context: str, 
                                answer: str,
                                relevant_rules: List[Dict] = None) -> Dict:
        """Generate CoT explanation for a question.
        
        Args:
            question: The question being answered
            context: Context/abstract containing relevant information
            answer: The answer (yes/no/maybe)
            relevant_rules: Rules applicable to this case
        
        Returns:
            CoT example with reasoning steps
        """
        
        relevant_rules = relevant_rules or []
        reasoning_steps = []
        
        # Step 1: Extract key entities/concepts from question
        reasoning_steps.append(f"Extract key entities from question: '{question}'")
        
        # Step 2: Find relevant information in context
        reasoning_steps.append(f"Search context for relevant information about these entities")
        
        # Step 3: Apply symbolic rules
        if relevant_rules:
            rule_summaries = [self._summarize_rule(r) for r in relevant_rules[:3]]
            reasoning_steps.extend([f"Apply rule: {rs}" for rs in rule_summaries])
        else:
            reasoning_steps.append("No applicable symbolic rules found")
        
        # Step 4: Make inference
        if answer == "yes":
            reasoning_steps.append("Evidence supports positive answer")
        elif answer == "no":
            reasoning_steps.append("Evidence supports negative answer")
        else:
            reasoning_steps.append("Evidence is insufficient or contradictory")
        
        # Step 5: Conclusion
        reasoning_steps.append(f"Conclusion: {answer}")
        
        cot_text = " → ".join(reasoning_steps)
        
        cot_example = {
            "question": question,
            "context": context,
            "answer": answer,
            "cot": cot_text,
            "reasoning_steps": reasoning_steps,
            "label": self._answer_to_label(answer)
        }
        
        self.cot_examples.append(cot_example)
        return cot_example
    
    def _summarize_rule(self, rule: Dict) -> str:
        """Create a human-readable summary of a rule."""
        if rule.get("type") == "chain":
            predicates = rule.get("predicates", [])
            if len(predicates) >= 2:
                return f"{predicates[0]} → {predicates[1]}"
        
        elif rule.get("type") == "medical_implication":
            disease = rule.get("disease", "entity")
            return f"Disease '{disease}' implication rule"
        
        elif rule.get("type") == "conjunction":
            preds = rule.get("predicates", [])
            return f"Both {' and '.join(preds)} apply"
        
        return "General rule"
    
    def _answer_to_label(self, answer: str) -> int:
        """Convert answer to label."""
        answer_lower = answer.lower().strip()
        if answer_lower == 'yes':
            return 2
        elif answer_lower == 'maybe' or answer_lower == 'uncertain':
            return 1
        else:
            return 0
    
    def infer_cot_from_multihop_path(self, 
                                     start_entity: str,
                                     path: List[Tuple[str, str]],
                                     end_entity: str) -> Dict:
        """Generate CoT from a multi-hop knowledge graph path.
        
        Args:
            start_entity: Starting entity
            path: List of (predicate, entity) tuples representing the path
            end_entity: Final entity reached
        
        Returns:
            CoT explanation of the path
        """
        
        reasoning_steps = [f"Start with entity: {start_entity}"]
        current = start_entity
        
        for predicate, next_entity in path:
            reasoning_steps.append(f"Follow relation '{predicate}' to {next_entity}")
            current = next_entity
        
        reasoning_steps.append(f"Reach conclusion: {end_entity}")
        
        cot_text = " → ".join(reasoning_steps)
        
        return {
            "type": "multihop_path",
            "start": start_entity,
            "path": path,
            "end": end_entity,
            "cot": cot_text,
            "reasoning_steps": reasoning_steps
        }
    
    def generate_batch_cot(self, 
                          questions: List[str],
                          contexts: List[str],
                          answers: List[str],
                          rules_list: List[List[Dict]] = None) -> List[Dict]:
        """Generate CoT for multiple examples.
        
        Args:
            questions: List of questions
            contexts: List of contexts
            answers: List of answers
            rules_list: List of rule lists for each example
        
        Returns:
            List of CoT examples
        """
        
        examples = []
        rules_list = rules_list or [[] for _ in questions]
        
        for q, c, a, rules in zip(questions, contexts, answers, rules_list):
            example = self.generate_cot_from_rules(q, c, a, rules)
            examples.append(example)
        
        logger.info(f"Generated CoT for {len(examples)} examples")
        return examples
    
    def save_cot_examples(self, output_path: str):
        """Save generated CoT examples."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            for example in self.cot_examples:
                f.write(json.dumps(example) + '\n')
        
        logger.info(f"Saved {len(self.cot_examples)} CoT examples to {output_path}")
    
    def get_formatted_examples(self) -> List[Tuple[str, str, int]]:
        """Get examples formatted as (input, cot, label)."""
        formatted = []
        
        for example in self.cot_examples:
            input_text = f"Question: {example['question']}\nContext: {example['context']}"
            cot_text = example['cot']
            label = example['label']
            formatted.append((input_text, cot_text, label))
        
        return formatted
