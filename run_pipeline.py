"""Simple script to run the complete KG-LLM pipeline."""

import sys
import os
from pathlib import Path

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.pipeline import KGLLMPipeline
from src.utils.logger import setup_logger
import json

# Setup logging
logger = setup_logger("run_pipeline", "logs/run_pipeline.log")


def main():
    """Run the complete pipeline."""
    print("="*70)
    print(" KG-LLM Pipeline - Complete Run")
    print("="*70)
    print()
    
    # Initialize pipeline
    logger.info("Initializing pipeline...")
    print(">> Initializing pipeline...")
    pipeline = KGLLMPipeline()
    print("OK - Pipeline initialized\n")
    
    # Stage 1: Extract KG
    print("="*70)
    print(" STAGE 1: Extracting Knowledge Graph")
    print("="*70)
    kg_triples = pipeline.stage_1_extract_kg(use_cached=True)
    print(f"OK - Extracted {len(kg_triples)} triples\n")
    
    # Stage 2: Extract Symbolic Rules
    print("="*70)
    print(" STAGE 2: Extracting Symbolic Rules")
    print("="*70)
    rules = pipeline.stage_2_extract_rules(kg_triples)
    print(f"OK - Extracted {len(rules)} rules\n")
    
    # Stage 3: Generate CoT
    print("="*70)
    print(" STAGE 3: Generating Chain-of-Thought")
    print("="*70)
    cot_examples = pipeline.stage_3_generate_cot(rules)
    print(f"OK - Generated {len(cot_examples)} CoT examples\n")
    
    # Stage 4: Fine-tune LLM
    print("="*70)
    print(" STAGE 4: Fine-tuning LLM")
    print("="*70)
    print(">> This may take 10-30 minutes...")
    success = pipeline.stage_4_finetune_llm(
        cot_examples,
        epochs=3,
        batch_size=8
    )
    if success:
        print("OK - Model fine-tuned successfully\n")
    else:
        print("WARNING - Model fine-tuning skipped or failed\n")
    
    # Stage 5: Evaluate
    print("="*70)
    print(" STAGE 5: Evaluating Model")
    print("="*70)
    evaluation_results = pipeline.stage_5_evaluate()
    print(f"OK - Evaluation complete\n")
    
    # Print summary
    print("="*70)
    print(" PIPELINE COMPLETE - SUMMARY")
    print("="*70)
    print(f"Knowledge Graph Triples: {len(kg_triples)}")
    print(f"Symbolic Rules: {len(rules)}")
    print(f"CoT Examples: {len(cot_examples)}")
    print()
    print("Performance Metrics:")
    print(f"  Accuracy:  {evaluation_results.get('accuracy', 0):.2%}")
    print(f"  F1 Score:  {evaluation_results.get('f1_macro', 0):.2%}")
    print(f"  Precision: {evaluation_results.get('precision_weighted', 0):.2%}")
    print(f"  Recall:    {evaluation_results.get('recall_weighted', 0):.2%}")
    print()
    
    # Save results
    results_path = Path("results/pipeline_results.json")
    results_path.parent.mkdir(exist_ok=True)
    
    results = {
        'num_triples': len(kg_triples),
        'num_rules': len(rules),
        'num_cot_examples': len(cot_examples),
        'evaluation': evaluation_results
    }
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f">> Results saved to: {results_path}")
    print()
    print("="*70)
    print(" To explore results interactively, run:")
    print(" streamlit run src/interface/app.py")
    print("="*70)
    
    logger.info("Pipeline completed successfully")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nWARNING - Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.exception("Pipeline failed")
        print(f"\n\nERROR - Pipeline failed with error: {str(e)}")
        print("Check logs/run_pipeline.log for details")
        sys.exit(1)
