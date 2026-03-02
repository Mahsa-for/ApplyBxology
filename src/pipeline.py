"""Main pipeline orchestrator."""

import logging
from pathlib import Path
from typing import Dict, List, Tuple

from src.utils.config import get_config
from src.utils.logger import setup_logger
from src.data.wikidata_loader import WikidataLoader
from src.data.pubmedqa_loader import PubMedQALoader
from src.symbolic_rules.rule_extractor import SymbolicRuleExtractor
from src.cot.cot_generator import CoTGenerator
from src.llm.fine_tuner import LLMFineTuner
from src.evaluation.metrics import EvaluationMetrics, PipelineEvaluator

logger = setup_logger(__name__, "logs/pipeline.log")


class KGLLMPipeline:
    """Complete KG-LLM pipeline orchestrator."""
    
    def __init__(self, config_path: str = None):
        """Initialize pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = get_config(config_path)
        self.kg_loader = None
        self.qa_loader = None
        self.rule_extractor = None
        self.cot_generator = None
        self.llm_finetuner = None
        self.evaluator = PipelineEvaluator()
        
        logger.info("KG-LLM Pipeline initialized")
    
    def stage_1_extract_kg(self, use_cached: bool = True) -> List[Tuple[str, str, str]]:
        """Stage 1: Extract knowledge graph from Wikidata.
        
        Args:
            use_cached: Use cached KG if available
        
        Returns:
            List of triples
        """
        logger.info("="*70)
        logger.info("STAGE 1: EXTRACTING KNOWLEDGE GRAPH")
        logger.info("="*70)
        
        kg_path = Path("data/kg.jsonl")
        
        # Check cache
        if use_cached and kg_path.exists():
            logger.info("Loading cached KG...")
            self.kg_loader = WikidataLoader(
                max_triples=self.config.get("data.max_kg_triples", 10000)
            )
            triples = self.kg_loader.load_kg(str(kg_path))
            
            # If cached KG is empty, try fetching fresh data
            if len(triples) == 0:
                logger.warning("Cached KG is empty, fetching fresh data...")
                triples = self.kg_loader.build_kg_from_diseases()
                if len(triples) == 0:
                    logger.warning("Unable to fetch from Wikidata, using demo data...")
                    triples = self.kg_loader.create_demo_kg()
                self.kg_loader.save_kg(str(kg_path))
        else:
            logger.info("Extracting KG from Wikidata...")
            self.kg_loader = WikidataLoader(
                max_triples=self.config.get("data.max_kg_triples", 10000)
            )
            triples = self.kg_loader.build_kg_from_diseases()
            if len(triples) == 0:
                logger.warning("Unable to fetch from Wikidata, using demo data...")
                triples = self.kg_loader.create_demo_kg()
            self.kg_loader.save_kg(str(kg_path))
        
        # Log statistics
        stats = self.kg_loader.get_stats()
        logger.info(f"KG Statistics:")
        for key, value in stats.items():
            logger.info(f"  {key}: {value}")
        
        self.evaluator.evaluate_kg(stats)
        
        return triples
    
    def stage_2_extract_rules(self, triples: List[Tuple[str, str, str]]) -> List[Dict]:
        """Stage 2: Extract symbolic rules from KG.
        
        Args:
            triples: Knowledge graph triples
        
        Returns:
            List of extracted rules
        """
        logger.info("="*70)
        logger.info("STAGE 2: EXTRACTING SYMBOLIC RULES")
        logger.info("="*70)
        
        rules_path = Path("data/rules.jsonl")
        
        if rules_path.exists():
            logger.info("Loading cached rules...")
            self.rule_extractor = SymbolicRuleExtractor(
                min_support=self.config.get("symbolic_rules.min_support", 0.1),
                min_confidence=self.config.get("symbolic_rules.min_confidence", 0.7),
                max_rule_length=self.config.get("symbolic_rules.max_rule_length", 3)
            )
            rules = self.rule_extractor.load_rules(str(rules_path))
        else:
            logger.info("Extracting rules from KG...")
            self.rule_extractor = SymbolicRuleExtractor(
                min_support=self.config.get("symbolic_rules.min_support", 0.1),
                min_confidence=self.config.get("symbolic_rules.min_confidence", 0.7),
                max_rule_length=self.config.get("symbolic_rules.max_rule_length", 3)
            )
            rules = self.rule_extractor.extract_rules(triples)
            self.rule_extractor.extract_medical_rules(triples)
            self.rule_extractor.save_rules(str(rules_path))
        
        # Log statistics
        stats = self.rule_extractor.get_stats()
        logger.info(f"Rules Statistics:")
        for key, value in stats.items():
            logger.info(f"  {key}: {value}")
        
        self.evaluator.evaluate_rules(stats)
        
        return rules
    
    def stage_3_generate_cot(self, rules: List[Dict]) -> List[Dict]:
        """Stage 3: Generate Chain-of-Thought examples.
        
        Args:
            rules: Extracted symbolic rules
        
        Returns:
            List of CoT examples
        """
        logger.info("="*70)
        logger.info("STAGE 3: GENERATING CHAIN-OF-THOUGHT")
        logger.info("="*70)
        
        cot_path = Path("data/cot_examples.jsonl")
        
        # Load PubMedQA data
        logger.info("Loading PubMedQA data...")
        self.qa_loader = PubMedQALoader()
        qa_data = self.qa_loader.load_local_data("data/pubmedqa.jsonl")
        
        # Extract basic CoT from PubMedQA
        cot_examples = self.qa_loader.extract_cot_examples(
            max_examples=self.config.get("data.sample_size", 100)
        )
        
        # Generate enhanced CoT
        logger.info("Generating enhanced CoT with symbolic rules...")
        self.cot_generator = CoTGenerator(rules=rules)
        
        for example in cot_examples[:10]:  # Enhance first 10
            self.cot_generator.generate_cot_from_rules(
                question=example.get('question', ''),
                context=example.get('context', ''),
                answer=example.get('answer', ''),
                relevant_rules=rules[:3]
            )
        
        self.cot_generator.save_cot_examples(str(cot_path))
        
        # Log statistics
        stats = {
            'total_examples': len(cot_examples),
            'examples': cot_examples
        }
        self.evaluator.evaluate_cot(cot_examples)
        
        logger.info(f"Generated {len(cot_examples)} CoT examples")
        
        return cot_examples
    
    def stage_4_finetune_llm(self, cot_examples: List[Dict], epochs: int = None, batch_size: int = None) -> bool:
        """Stage 4: Fine-tune LLM with CoT.
        
        Args:
            cot_examples: Generated CoT examples
            epochs: Number of training epochs (uses config if None)
            batch_size: Training batch size (uses config if None)
        
        Returns:
            Success flag
        """
        logger.info("="*70)
        logger.info("STAGE 4: FINE-TUNING LLM")
        logger.info("="*70)
        
        try:
            model_path = Path("models/finetuned_llm")
            
            if model_path.exists():
                logger.info("Loading cached fine-tuned model...")
                self.llm_finetuner = LLMFineTuner(
                    model_name=self.config.get("llm.model_name", "distilbert-base-uncased")
                )
                self.llm_finetuner.load_model()
                self.llm_finetuner.load_model_checkpoint(str(model_path))
                return True
            
            logger.info("Loading base model...")
            self.llm_finetuner = LLMFineTuner(
                model_name=self.config.get("llm.model_name", "distilbert-base-uncased")
            )
            self.llm_finetuner.load_model()
            
            # Prepare data
            logger.info("Preparing training data...")
            formatted_examples = []
            for example in cot_examples:
                formatted_examples.append((
                    f"Question: {example.get('question', '')}\nContext: {example.get('context', '')}",
                    example.get('cot', ''),
                    example.get('label', 1)
                ))
            
            if len(formatted_examples) > 0:
                inputs, cots, labels = zip(*formatted_examples)
                
                train_dataset = self.llm_finetuner.prepare_data(
                    list(inputs),
                    list(cots),
                    list(labels),
                    max_length=self.config.get("llm.max_length", 512)
                )
                
                # Fine-tune
                logger.info("Fine-tuning model...")
                history = self.llm_finetuner.fine_tune(
                    train_dataset=train_dataset,
                    epochs=epochs if epochs is not None else self.config.get("llm.epochs", 3),
                    batch_size=batch_size if batch_size is not None else self.config.get("llm.batch_size", 32),
                    learning_rate=self.config.get("llm.learning_rate", 2e-5)
                )
                
                # Save model
                self.llm_finetuner.save_model(str(model_path))
                logger.info(f"Model saved to {model_path}")
                
                return True
            else:
                logger.warning("No training data available")
                return False
                
        except Exception as e:
            logger.error(f"Fine-tuning error: {e}")
            return False
    
    def stage_5_evaluate(self, 
                        test_questions: List[str] = None,
                        test_contexts: List[str] = None,
                        test_answers: List[str] = None) -> Dict:
        """Stage 5: Evaluate pipeline.
        
        Args:
            test_questions: Test questions (uses loaded data if None)
            test_contexts: Test contexts (uses loaded data if None)
            test_answers: Ground truth answers (uses loaded data if None)
        
        Returns:
            Evaluation results
        """
        logger.info("="*70)
        logger.info("STAGE 5: EVALUATION")
        logger.info("="*70)
        
        # Use loaded QA data if test data not provided
        if test_questions is None or test_contexts is None or test_answers is None:
            logger.info("Using loaded QA data for evaluation...")
            if not self.qa_loader:
                self.qa_loader = PubMedQALoader()
                qa_data = self.qa_loader._create_demo_data()
            else:
                qa_data = self.qa_loader.data if hasattr(self.qa_loader, 'data') and self.qa_loader.data else self.qa_loader._create_demo_data()
            
            test_questions = [d.get('question', '') for d in qa_data]
            test_contexts = [d.get('abstract', d.get('context', '')) for d in qa_data]
            test_answers = [d.get('answer', 'maybe') for d in qa_data]
        
        logger.info(f"Evaluating on {len(test_questions)} test examples...")
        
        if not self.llm_finetuner or not self.llm_finetuner.model:
            logger.warning("Model not trained, using dummy predictions")
            predictions = [0] * len(test_answers)
        else:
            logger.info("Making predictions...")
            inputs = [f"Q: {q}\nContext: {c}" for q, c in zip(test_questions, test_contexts)]
            pred_results = self.llm_finetuner.predict(inputs)
            predictions = [self._answer_to_label(p['answer']) for p in pred_results]
        
        # Convert answers to labels
        true_labels = [self._answer_to_label(a) for a in test_answers]
        
        # Evaluate
        metrics = EvaluationMetrics()
        results = metrics.evaluate(true_labels, predictions)
        
        metrics.print_report()
        metrics.save_results("results/evaluation.json")
        
        # Get overall pipeline report
        pipeline_report = self.evaluator.get_pipeline_report()
        pipeline_report['model_evaluation'] = results
        
        self._save_pipeline_report(pipeline_report)
        
        return results
    
    def _answer_to_label(self, answer: str) -> int:
        """Convert answer to label."""
        answer_lower = str(answer).lower().strip()
        if answer_lower == 'yes':
            return 2
        elif answer_lower == 'maybe' or answer_lower == 'uncertain' or answer_lower == '1':
            return 1
        else:
            return 0
    
    def _save_pipeline_report(self, report: Dict):
        """Save pipeline evaluation report."""
        import json
        
        path = Path("results/pipeline_report.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Pipeline report saved to {path}")
    
    def run_full_pipeline(self, test_data: Tuple[List, List, List] = None) -> Dict:
        """Run the complete pipeline.
        
        Args:
            test_data: Tuple of (questions, contexts, answers) for evaluation
        
        Returns:
            Final evaluation results
        """
        logger.info("\n" + "="*70)
        logger.info("RUNNING FULL KG-LLM PIPELINE")
        logger.info("="*70)
        
        # Stage 1: Extract KG
        triples = self.stage_1_extract_kg()
        
        # Stage 2: Extract rules
        rules = self.stage_2_extract_rules(triples)
        
        # Stage 3: Generate CoT
        cot_examples = self.stage_3_generate_cot(rules)
        
        # Stage 4: Fine-tune LLM
        success = self.stage_4_finetune_llm(cot_examples)
        
        # Stage 5: Evaluate
        if test_data:
            results = self.stage_5_evaluate(*test_data)
        else:
            logger.info("No test data provided, skipping evaluation")
            results = {}
        
        logger.info("\n" + "="*70)
        logger.info("PIPELINE EXECUTION COMPLETED")
        logger.info("="*70)
        
        return results
