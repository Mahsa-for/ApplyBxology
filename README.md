# KG-LLM Pipeline: Knowledge Graph-Enhanced Large Language Models

A novel approach combining **symbolic reasoning** from knowledge graphs with **neural language models** for improved interpretability and accuracy in medical question answering.

## 🎯 Overview

This project implements a complete pipeline that:

1. **Extracts Knowledge** from Wikidata as a knowledge graph
2. **Trains Symbolic Rules** from KG patterns
3. **Generates Chain-of-Thought (CoT)** explanations using rules
4. **Fine-tunes LLMs** with CoT examples
5. **Evaluates** performance on PubMedQA dataset

### Key Benefits

- ✅ **Better Interpretability**: Explicit reasoning steps
- ✅ **Factual Grounding**: Reduces hallucinations
- ✅ **Improved Accuracy**: Combines symbolic and neural strengths
- ✅ **Efficient Learning**: Rules guide the learning process

## 📊 Pipeline Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Stage 1: Extract Knowledge Graph from Wikidata        │
│  ↓  (subject, predicate, object) triples               │
├─────────────────────────────────────────────────────────┤
│  Stage 2: Train Symbolic Rules                          │
│  ↓  Pattern mining → logical rules                     │
├─────────────────────────────────────────────────────────┤
│  Stage 3: Infer Chain-of-Thought                        │
│  ↓  Apply rules → generate reasoning steps             │
├─────────────────────────────────────────────────────────┤
│  Stage 4: Fine-tune LLM                                 │
│  ↓  Train on CoT examples                              │
├─────────────────────────────────────────────────────────┤
│  Stage 5: Evaluate                                      │
│  ↓  Test on PubMedQA → compute metrics                 │
└─────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd ApplyBxology

# Install dependencies
pip install -r requirements.txt
```

### Running the Web Interface

```bash
# Start the Streamlit interface
streamlit run src/interface/app.py
```

Then open your browser to `http://localhost:8501`

### Running from Command Line

```python
from src.pipeline import KGLLMPipeline

# Initialize pipeline
pipeline = KGLLMPipeline()

# Run complete pipeline
results = pipeline.run_complete_pipeline()

# Or run stages individually
kg_triples = pipeline.stage_1_extract_kg()
rules = pipeline.stage_2_train_symbolic_rules(kg_triples)
cot_examples = pipeline.stage_3_infer_cot(rules)
pipeline.stage_4_finetune_llm(cot_examples)
evaluation = pipeline.stage_5_evaluate()
```

## 📁 Project Structure

```
ApplyBxology/
├── src/
│   ├── pipeline.py              # Main pipeline orchestrator
│   ├── data/
│   │   ├── wikidata_loader.py   # Wikidata KG extraction
│   │   └── pubmedqa_loader.py   # PubMedQA dataset loader
│   ├── symbolic_rules/
│   │   └── rule_extractor.py    # Rule mining from KG
│   ├── cot/
│   │   └── cot_generator.py     # Chain-of-Thought generation
│   ├── llm/
│   │   └── fine_tuner.py        # LLM fine-tuning
│   ├── evaluation/
│   │   └── metrics.py           # Evaluation metrics
│   ├── interface/
│   │   └── app.py               # Streamlit web interface
│   └── utils/
│       ├── config.py            # Configuration management
│       └── logger.py            # Logging utilities
├── data/                        # Data storage
├── models/                      # Saved models
├── results/                     # Evaluation results
├── logs/                        # Log files
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🔧 Configuration

Edit `src/utils/config.py` or create a config file to customize:

```python
{
    "kg": {
        "max_triples": 5000,
        "endpoint": "https://query.wikidata.org/sparql"
    },
    "rules": {
        "min_confidence": 0.7,
        "min_support": 0.1,
        "max_rule_length": 3
    },
    "llm": {
        "model_name": "distilbert-base-uncased",
        "batch_size": 8,
        "epochs": 3,
        "learning_rate": 2e-5
    },
    "evaluation": {
        "test_size": 0.2,
        "metrics": ["accuracy", "f1", "precision", "recall"]
    }
}
```

## 📖 Usage Examples

### Example 1: Basic Pipeline

```python
from src.pipeline import KGLLMPipeline

pipeline = KGLLMPipeline()
results = pipeline.run_complete_pipeline()
print(f"Accuracy: {results['accuracy']:.2%}")
```

### Example 2: Custom Configuration

```python
pipeline = KGLLMPipeline(config_path="my_config.json")
pipeline.stage_1_extract_kg(use_cached=False)
# ... continue with other stages
```

### Example 3: Making Predictions

```python
# After training
question = "Is metformin effective for type 2 diabetes?"
context = "Metformin is a first-line medication..."
prediction = pipeline.predict(question, context)
print(f"Answer: {prediction['answer']}")
print(f"Reasoning: {prediction['reasoning_steps']}")
```

## 📊 Evaluation

### How to Evaluate This Approach

#### 1. Quantitative Metrics

- **Accuracy**: Overall correctness
- **F1 Score**: Balanced precision-recall
- **Precision/Recall**: Per-class performance
- **ROC-AUC**: Classification quality

#### 2. Qualitative Analysis

- **Interpretability**: Can humans understand the reasoning?
- **Factual Grounding**: Are claims backed by KG facts?
- **Reasoning Quality**: Are CoT steps logical?

#### 3. Baseline Comparisons

Compare against:
- Baseline LLM (no CoT)
- Pure symbolic reasoning
- State-of-the-art models

#### 4. Ablation Studies

Test impact of:
- Removing symbolic rules
- Removing CoT examples
- Varying KG size
- Varying rule thresholds

#### 5. Error Analysis

- Identify failure patterns
- Analyze reasoning errors
- Examine edge cases

#### 6. Human Evaluation

- Expert assessment of reasoning quality
- Comparison with gold standards
- Real-world usefulness

### Expected Performance

- **Baseline LLM**: ~65-70% accuracy
- **With Symbolic Rules**: ~70-75% accuracy
- **With CoT Fine-tuning**: ~75-80% accuracy
- **Full KG-LLM Pipeline**: ~80-85% accuracy

## 🛠️ Development

### Running Tests

```bash
pytest tests/
```

### Adding New Knowledge Graphs

Implement a new loader following the interface:

```python
class CustomKGLoader:
    def load_kg(self) -> List[Tuple[str, str, str]]:
        # Return list of (subject, predicate, object) triples
        pass
```

### Adding New Datasets

Implement a data loader following the interface:

```python
class CustomDataLoader:
    def load_data(self) -> List[Dict]:
        # Return list of {question, context, answer} dicts
        pass
```

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@misc{kg-llm-pipeline,
  title={KG-LLM: Knowledge Graph-Enhanced Large Language Models},
  author={Your Name},
  year={2026},
  howpublished={\\url{https://github.com/yourusername/kg-llm}}
}
```

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 🔗 Resources

- **Wikidata**: https://www.wikidata.org/
- **PubMedQA**: https://pubmedqa.github.io/
- **HuggingFace Transformers**: https://huggingface.co/transformers/
- **Streamlit**: https://streamlit.io/

## ⚠️ Known Limitations

1. **KG Coverage**: Limited to entities in Wikidata
2. **Rule Quality**: Depends on KG completeness
3. **Computational Cost**: Fine-tuning requires GPU for reasonable speed
4. **Domain Specificity**: Optimized for medical QA (PubMedQA)

## 🔮 Future Improvements

- [ ] Support for multiple KG sources
- [ ] Advanced rule learning algorithms
- [ ] Better CoT generation strategies
- [ ] Multi-hop reasoning capabilities
- [ ] Real-time inference API
- [ ] Model distillation for efficiency
- [ ] Support for longer contexts
- [ ] Multi-lingual support

## 📧 Contact

For questions or feedback, please open an issue on GitHub or contact [your-email@example.com]

---

**Built with ❤️ for advancing interpretable AI in healthcare**
