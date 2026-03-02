"""Example demonstrating pipeline usage with small dataset."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.wikidata_loader import WikidataLoader
from src.data.pubmedqa_loader import PubMedQALoader
from src.symbolic_rules.rule_extractor import SymbolicRuleExtractor
from src.cot.cot_generator import CoTGenerator
from src.llm.fine_tuner import LLMFineTuner
from src.evaluation.metrics import EvaluationMetrics


def example_data_loading():
    """Example: Load data from Wikidata and PubMedQA."""
    print("\n" + "="*70)
    print(" Example 1: Data Loading")
    print("="*70 + "\n")
    
    # Load KG from Wikidata
    print("Loading Knowledge Graph from Wikidata...")
    kg_loader = WikidataLoader(max_triples=500)
    triples = kg_loader.load_medical_kg()
    print(f"✅ Loaded {len(triples)} triples")
    print(f"Sample triple: {triples[0] if triples else 'None'}")
    
    # Load PubMedQA data
    print("\nLoading PubMedQA dataset...")
    qa_loader = PubMedQALoader()
    qa_data = qa_loader._create_demo_data()
    print(f"✅ Loaded {len(qa_data)} QA examples")
    print(f"Sample question: {qa_data[0]['question'] if qa_data else 'None'}")
    
    return triples, qa_data


def example_rule_extraction(triples):
    """Example: Extract symbolic rules from KG."""
    print("\n" + "="*70)
    print(" Example 2: Symbolic Rule Extraction")
    print("="*70 + "\n")
    
    rule_extractor = SymbolicRuleExtractor(
        min_support=0.1,
        min_confidence=0.6,
        max_rule_length=3
    )
    
    print("Extracting rules from knowledge graph...")
    rules = rule_extractor.extract_rules(triples)
    print(f"✅ Extracted {len(rules)} rules")
    
    if rules:
        print("\nTop 3 rules:")
        for i, rule in enumerate(rules[:3], 1):
            print(f"{i}. {rule.get('description', 'N/A')}")
            print(f"   Confidence: {rule.get('confidence', 0):.2f}")
            print(f"   Support: {rule.get('support', 0):.2f}")
    
    return rules


def example_cot_generation(rules, qa_data):
    """Example: Generate Chain-of-Thought explanations."""
    print("\n" + "="*70)
    print(" Example 3: Chain-of-Thought Generation")
    print("="*70 + "\n")
    
    cot_generator = CoTGenerator(rules=rules)
    
    print("Generating CoT for first QA example...")
    if qa_data:
        example = qa_data[0]
        cot_example = cot_generator.generate_cot_from_rules(
            question=example['question'],
            context=example.get('abstract', ''),
            answer=example['answer']
        )
        
        print(f"\n✅ Generated CoT example:")
        print(f"Question: {cot_example['question']}")
        print(f"Answer: {cot_example['answer']}")
        print("\nReasoning steps:")
        for i, step in enumerate(cot_example['reasoning_steps'], 1):
            print(f"  {i}. {step}")
    
    # Generate for all examples
    print(f"\nGenerating CoT for all {len(qa_data)} examples...")
    cot_examples = cot_generator.generate_batch_cot(qa_data)
    print(f"✅ Generated {len(cot_examples)} CoT examples")
    
    return cot_examples


def example_llm_finetuning(cot_examples):
    """Example: Fine-tune LLM with CoT examples."""
    print("\n" + "="*70)
    print(" Example 4: LLM Fine-tuning")
    print("="*70 + "\n")
    
    print("Initializing LLM fine-tuner...")
    fine_tuner = LLMFineTuner(
        model_name="distilbert-base-uncased",
        device="cpu"
    )
    
    fine_tuner.load_model()
    print("✅ Model loaded")
    
    print("\nPreparing training data...")
    # Prepare data
    inputs = [f"{ex['question']} {ex.get('context', '')}" for ex in cot_examples[:10]]
    cot_texts = [" ".join(ex['reasoning_steps']) for ex in cot_examples[:10]]
    labels = [0 if ex['answer'] == 'no' else 1 if ex['answer'] == 'yes' else 2 
             for ex in cot_examples[:10]]
    
    train_dataset, val_dataset = fine_tuner.prepare_data(inputs, cot_texts, labels)
    print(f"✅ Prepared {len(train_dataset)} training examples")
    
    print("\n⚠️  Note: Actual fine-tuning skipped in demo (can take 10-30 min)")
    print("To run fine-tuning, use:")
    print("  fine_tuner.train(train_dataset, val_dataset, epochs=3)")
    
    return fine_tuner


def example_evaluation():
    """Example: Evaluate model performance."""
    print("\n" + "="*70)
    print(" Example 5: Model Evaluation")
    print("="*70 + "\n")
    
    # Simulate predictions
    import numpy as np
    np.random.seed(42)
    
    y_true = [0, 1, 2, 1, 0, 1, 2, 0, 1, 2] * 5
    y_pred = [0, 1, 2, 1, 0, 1, 1, 0, 1, 2] * 5  # Some errors
    
    evaluator = EvaluationMetrics()
    
    print("Computing evaluation metrics...")
    metrics = evaluator.evaluate(y_true, y_pred)
    
    print("\n✅ Evaluation Results:")
    print(f"  Accuracy:  {metrics['accuracy']:.2%}")
    print(f"  F1 Score (Macro):  {metrics['f1_macro']:.2%}")
    print(f"  Precision: {metrics['precision_weighted']:.2%}")
    print(f"  Recall:    {metrics['recall_weighted']:.2%}")
    
    # Print confusion matrix
    print("\n  Confusion Matrix:")
    cm = metrics.get('confusion_matrix')
    if cm is not None:
        print("             Pred: No  Maybe  Yes")
        for i, row in enumerate(cm):
            label = ['Actual: No', 'Actual: Maybe', 'Actual: Yes'][i]
            print(f"  {label:12} {row}")
    
    return metrics


def main():
    """Run all examples."""
    print("\n" + "="*70)
    print(" KG-LLM Pipeline - Example Demonstrations")
    print("="*70)
    print("\nThis script demonstrates individual components of the pipeline.")
    print("For the complete pipeline, run: python run_pipeline.py")
    print()
    
    # Run examples
    triples, qa_data = example_data_loading()
    rules = example_rule_extraction(triples)
    cot_examples = example_cot_generation(rules, qa_data)
    fine_tuner = example_llm_finetuning(cot_examples)
    metrics = example_evaluation()
    
    # Summary
    print("\n" + "="*70)
    print(" Examples Complete!")
    print("="*70)
    print("\nNext steps:")
    print("1. Run the complete pipeline: python run_pipeline.py")
    print("2. Launch the web interface: streamlit run src/interface/app.py")
    print("3. Explore the codebase and customize for your needs")
    print()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Example failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
