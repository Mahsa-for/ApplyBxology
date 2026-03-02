# Quick Setup Guide

## Installation (5 minutes)

### 1. Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Internet connection (for downloading models and accessing Wikidata)

### 2. Install Dependencies

```bash
# Navigate to project directory
cd ApplyBxology

# Install required packages
pip install -r requirements.txt
```

**Note:** Installation may take 5-10 minutes depending on your internet speed.

### 3. Verify Installation

```bash
# Run example script to test
python examples/demo.py
```

## Quick Start (Choose one)

### Option A: Web Interface (Recommended for Beginners)

**Windows:**
```bash
# Double-click this file:
start_interface.bat

# Or run in command prompt:
streamlit run src\interface\app.py
```

**Mac/Linux:**
```bash
streamlit run src/interface/app.py
```

Then open your browser to: `http://localhost:8501`

### Option B: Command Line

```bash
# Run complete pipeline
python run_pipeline.py

# Or run interactively in Python
python
>>> from src.pipeline import KGLLMPipeline
>>> pipeline = KGLLMPipeline()
>>> results = pipeline.run_complete_pipeline()
```

## Expected Running Time

- **First run**: 30-60 minutes (downloads models, extracts KG, trains)
- **Subsequent runs**: 5-10 minutes (uses cached data)

To speed up:
- Edit `config.yaml`: reduce `max_kg_triples` to 1000
- Edit `config.yaml`: reduce `epochs` to 1
- Use cached data when available

## Common Issues

### Issue: "Module not found"
**Solution:** Install dependencies: `pip install -r requirements.txt`

### Issue: "Out of memory" during training
**Solution:** 
- Edit `config.yaml`: reduce `batch_size` to 4
- Use CPU instead of GPU: set `device: "cpu"` in config

### Issue: "SPARQL query timeout"
**Solution:**
- Enable caching in the interface
- Reduce `max_kg_triples` in config.yaml

### Issue: Slow training
**Solution:**
- Normal for CPU training
- Use GPU if available: set `device: "cuda"` in config
- Reduce `epochs` in config

## Directory Structure After Setup

```
ApplyBxology/
├── data/
│   └── cache/          # Cached KG and data
├── models/
│   └── finetuned/      # Trained models
├── results/
│   └── pipeline_results.json  # Evaluation results
├── logs/
│   └── pipeline.log    # Execution logs
└── [source files...]
```

## Next Steps

1. ✅ Run the example: `python examples/demo.py`
2. ✅ Launch interface: `streamlit run src/interface/app.py`
3. ✅ Run full pipeline: `python run_pipeline.py`
4. 📖 Read README.md for detailed documentation
5. 🔧 Customize config.yaml for your needs
6. 📊 Explore evaluation results in the interface

## Getting Help

- Check logs in `logs/pipeline.log`
- Read FAQ in README.md
- Review examples in `examples/demo.py`
- Open an issue on GitHub

## Performance Tips

### For Development/Testing
```yaml
# config.yaml
data:
  max_kg_triples: 1000  # Smaller dataset
  sample_size: 50
llm:
  epochs: 1  # Quick training
  batch_size: 4
```

### For Production/Research
```yaml
# config.yaml
data:
  max_kg_triples: 10000  # Full dataset
  sample_size: 1000
llm:
  epochs: 5  # Better convergence
  batch_size: 16  # if GPU available
  device: "cuda"
```

---

**Ready to start? Run:**
```bash
streamlit run src/interface/app.py
```
