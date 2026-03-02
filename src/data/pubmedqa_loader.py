"""Module to load PubMedQA dataset for Chain-of-Thought examples."""

import json
import logging
from typing import List, Dict, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class PubMedQALoader:
    """Load PubMedQA dataset for CoT training."""
    
    def __init__(self):
        """Initialize PubMedQA loader."""
        self.data = []
        self.cot_examples = []
    
    def load_local_data(self, data_path: str) -> List[Dict]:
        """Load local PubMedQA data (for demo purposes)."""
        path = Path(data_path)
        
        if path.exists():
            with open(path, 'r') as f:
                self.data = [json.loads(line) for line in f if line.strip()]
            logger.info(f"Loaded {len(self.data)} examples from {data_path}")
            return self.data
        
        logger.warning(f"Data file not found: {data_path}. Using demo data.")
        return self._create_demo_data()
    
    def _create_demo_data(self) -> List[Dict]:
        """Create demo PubMedQA-like data for development."""
        demo_data = [
            # YES examples
            {
                "pmid": "1001",
                "title": "Metformin efficacy in type 2 diabetes",
                "abstract": "We conducted a randomized controlled trial with 500 patients. Metformin reduced HbA1c by 1.5% vs placebo. p<0.001.",
                "question": "Is metformin effective for type 2 diabetes?",
                "answer": "yes",
                "cot": "The study showed significant HbA1c reduction with metformin vs placebo (p<0.001). Therefore, metformin is effective.",
                "reasoning_steps": [
                    "Large RCT with 500 patients",
                    "1.5% HbA1c reduction with metformin",
                    "Statistically significant (p<0.001)",
                    "Conclusion: metformin is effective"
                ]
            },
            {
                "pmid": "1002",
                "title": "Statins for cardiovascular risk reduction",
                "abstract": "Meta-analysis of 25 trials shows statins reduce cardiovascular events by 25%. Clear dose-response relationship.",
                "question": "Do statins reduce cardiovascular events?",
                "answer": "yes",
                "cot": "Meta-analysis demonstrates 25% reduction in cardiovascular events. Strong evidence supports statin use.",
                "reasoning_steps": [
                    "Meta-analysis of 25 trials",
                    "25% reduction in cardiovascular events",
                    "Dose-response relationship observed",
                    "Conclusion: statins are effective"
                ]
            },
            {
                "pmid": "1003",
                "title": "ACE inhibitors in hypertension",
                "abstract": "ACE inhibitors reduced blood pressure by 15/10 mmHg in 1000 hypertensive patients. Well tolerated.",
                "question": "Are ACE inhibitors effective for hypertension?",
                "answer": "yes",
                "cot": "Significant blood pressure reduction observed. Clinical ly meaningful effect size. ACE inhibitors are effective.",
                "reasoning_steps": [
                    "15/10 mmHg blood pressure reduction",
                    "1000 patient study",
                    "Well tolerated safety profile",
                    "Conclusion: ACE inhibitors effective"
                ]
            },
            {
                "pmid": "1004",
                "title": "Inhaled corticosteroids for asthma",
                "abstract": "Patients using inhaled corticosteroids had 60% fewer asthma exacerbations. FEV1 improved by 12%.",
                "question": "Are inhaled corticosteroids effective for asthma?",
                "answer": "yes",
                "cot": "60% reduction in exacerbations and improved lung function demonstrate clear efficacy.",
                "reasoning_steps": [
                    "60% reduction in asthma exacerbations",
                    "12% improvement in FEV1",
                    "Both symptoms and function improved",
                    "Conclusion: effective treatment"
                ]
            },
            {
                "pmid": "1005",
                "title": "Antibiotics for bacterial pneumonia",
                "abstract": "Antibiotic treatment reduced mortality by 40% in bacterial pneumonia. Recovery time decreased from 14 to 7 days.",
                "question": "Are antibiotics effective for bacterial pneumonia?",
                "answer": "yes",
                "cot": "Significant mortality reduction and faster recovery clearly demonstrate antibiotic efficacy.",
                "reasoning_steps": [
                    "40% mortality reduction",
                    "Recovery time halved (14 to 7 days)",
                    "Clear clinical benefit",
                    "Conclusion: antibiotics highly effective"
                ]
            },
            
            # NO examples
            {
                "pmid": "2001",
                "title": "Vitamin C for common cold prevention",
                "abstract": "1000 participants took vitamin C daily. No difference in cold incidence vs placebo (p=0.89). Duration unchanged.",
                "question": "Does vitamin C prevent the common cold?",
                "answer": "no",
                "cot": "No significant difference in cold incidence or duration. Evidence does not support vitamin C for prevention.",
                "reasoning_steps": [
                    "Large study with 1000 participants",
                    "No difference vs placebo (p=0.89)",
                    "Duration also unchanged",
                    "Conclusion: vitamin C not effective for prevention"
                ]
            },
            {
                "pmid": "2002",
                "title": "Homeopathy for anxiety",
                "abstract": "Systematic review of 15 RCTs found no benefit of homeopathy over placebo for anxiety. Effect size: 0.01.",
                "question": "Is homeopathy effective for anxiety?",
                "answer": "no",
                "cot": "Systematic review shows no benefit over placebo. Homeopathy is not supported by evidence for anxiety treatment.",
                "reasoning_steps": [
                    "Systematic review of 15 RCTs",
                    "No benefit over placebo",
                    "Very small effect size (0.01)",
                    "Conclusion: homeopathy not effective"
                ]
            },
            {
                "pmid": "2003",
                "title": "Glucosamine for osteoarthritis pain",
                "abstract": "Meta-analysis: glucosamine no better than placebo for pain (p=0.45). Questionable clinical significance.",
                "question": "Is glucosamine effective for osteoarthritis pain?",
                "answer": "no",
                "cot": "Meta-analysis demonstrates no significant pain reduction vs placebo. Glucosamine lacks efficacy evidence.",
                "reasoning_steps": [
                    "Meta-analysis of multiple trials",
                    "No significant difference vs placebo (p=0.45)",
                    "No clinically meaningful benefit",
                    "Conclusion: not effective"
                ]
            },
            {
                "pmid": "2004",
                "title": "Alkaline diet for cancer prevention",
                "abstract": "Cohort study of 50,000 people shows no association between alkaline diet and cancer risk. RR=0.98 (0.89-1.08).",
                "question": "Does alkaline diet prevent cancer?",
                "answer": "no",
                "cot": "Large cohort study found no protective effect. Alkaline diet does not prevent cancer.",
                "reasoning_steps": [
                    "Large cohort: 50,000 participants",
                    "No association with cancer risk",
                    "Relative risk near 1.0",
                    "Conclusion: no cancer prevention effect"
                ]
            },
            
            # MAYBE examples
            {
                "pmid": "3001",
                "title": "Probiotics for IBS symptoms",
                "abstract": "Some studies show benefit, others don't. Meta-analysis: small effect (p=0.04) but high heterogeneity (I²=75%).",
                "question": "Are probiotics effective for IBS?",
                "answer": "maybe",
                "cot": "Evidence is mixed with high heterogeneity. Some benefit suggested but results inconsistent across studies.",
                "reasoning_steps": [
                    "Meta-analysis shows small effect",
                    "High heterogeneity (I²=75%)",
                    "Inconsistent results across studies",
                    "Conclusion: uncertain, more research needed"
                ]
            },
            {
                "pmid": "3002",
                "title": "Aspirin for primary prevention in low-risk patients",
                "abstract": "Benefits for cardiovascular events (RR=0.90) offset by bleeding risk (RR=1.30). Net benefit unclear.",
                "question": "Should aspirin be used for primary prevention in low-risk patients?",
                "answer": "maybe",
                "cot": "Cardiovascular benefits are offset by bleeding risk. Risk-benefit balance is unclear for low-risk patients.",
                "reasoning_steps": [
                    "Small cardiovascular benefit (RR=0.90)",
                    "Increased bleeding risk (RR=1.30)",
                    "Net benefit unclear",
                    "Conclusion: uncertain, individualize decision"
                ]
            },
            {
                "pmid": "3003",
                "title": "Omega-3 for depression",
                "abstract": "7 trials positive, 5 negative. Overall effect modest (d=0.25). May help some subtypes of depression.",
                "question": "Is omega-3 effective for depression?",
                "answer": "maybe",
                "cot": "Mixed evidence with modest overall effect. May benefit certain patient subtypes but more research needed.",
                "reasoning_steps": [
                    "7 positive trials, 5 negative",
                    "Small effect size (d=0.25)",
                    "Possible subtype differences",
                    "Conclusion: uncertain efficacy, context-dependent"
                ]
            },
            {
                "pmid": "3004",
                "title": "Mindfulness meditation for chronic pain",
                "abstract": "Meta-analysis: small to moderate effect on pain (d=0.33). High dropout rates and variable quality studies.",
                "question": "Is mindfulness meditation effective for chronic pain?",
                "answer": "maybe",
                "cot": "Shows small to moderate effect but methodological concerns. Promise but needs better quality studies.",
                "reasoning_steps": [
                    "Small to moderate effect size",
                    "High dropout rates in studies",
                    "Variable study quality",
                    "Conclusion: promising but uncertain, need better evidence"
                ]
            }
        ]
        
        self.data = demo_data
        return demo_data
    
    def extract_cot_examples(self, max_examples: int = None) -> List[Dict]:
        """Extract CoT examples from dataset."""
        cot_examples = []
        
        for item in self.data:
            if 'cot' in item or 'reasoning_steps' in item:
                cot_examples.append({
                    'question': item.get('question', ''),
                    'context': item.get('abstract', ''),
                    'answer': item.get('answer', ''),
                    'cot': item.get('cot', ''),
                    'steps': item.get('reasoning_steps', []),
                    'label': self._answer_to_label(item.get('answer', ''))
                })
        
        if max_examples:
            cot_examples = cot_examples[:max_examples]
        
        self.cot_examples = cot_examples
        logger.info(f"Extracted {len(cot_examples)} CoT examples")
        return cot_examples
    
    def _answer_to_label(self, answer: str) -> int:
        """Convert answer to label (0: no, 1: maybe/uncertain, 2: yes)."""
        answer_lower = answer.lower().strip()
        if answer_lower == 'yes':
            return 2
        elif answer_lower == 'maybe' or answer_lower == 'uncertain':
            return 1
        else:  # 'no'
            return 0
    
    def get_formatted_examples(self) -> List[Tuple[str, str, int]]:
        """Get examples formatted as (question+context, cot, label)."""
        formatted = []
        
        for example in self.cot_examples:
            combined_input = f"Question: {example['question']}\nContext: {example['context']}"
            cot_text = example['cot']
            label = example['label']
            formatted.append((combined_input, cot_text, label))
        
        return formatted
    
    def save_cot_examples(self, output_path: str):
        """Save extracted CoT examples to file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            for example in self.cot_examples:
                f.write(json.dumps(example) + '\n')
        
        logger.info(f"Saved {len(self.cot_examples)} CoT examples to {output_path}")
    
    def get_stats(self) -> Dict:
        """Get statistics about loaded data."""
        return {
            "total_examples": len(self.data),
            "cot_examples": len(self.cot_examples),
            "answers_distribution": self._get_answer_distribution()
        }
    
    def _get_answer_distribution(self) -> Dict:
        """Get distribution of answers in data."""
        dist = {"yes": 0, "no": 0, "maybe": 0}
        
        for item in self.data:
            answer = item.get('answer', '').lower()
            if answer in dist:
                dist[answer] += 1
        
        return dist
