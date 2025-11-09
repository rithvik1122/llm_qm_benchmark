# LLM Quantum Mechanics Benchmark

A systematic benchmark for evaluating large language models on quantum mechanics problem-solving across 20 undergraduate-to-graduate-level tasks.

## Paper

**Evaluating Large Language Models on Quantum Mechanics: A Comparative Study Across Diverse Models and Tasks**

This benchmark accompanies the paper evaluating 15 frontier models from 5 providers (OpenAI, Anthropic, Google, Alibaba, DeepSeek) across three capability tiers.

## Dataset

### Tasks (20 total)
- **D1-D5**: Derivation tasks - Symbolic operator manipulation and quantum mechanical derivations
- **C1-C5**: Creative tasks - Design optimization and quantum advantages
- **N1-N5**: Non-standard concepts - Advanced topics from modern quantum research
- **T1-T5**: Numerical tasks - Computational quantum mechanics problems

All tasks use consistent multiple-choice format (A/B/C/D) with automatic verification.

### Results
- **Baseline**: 900 evaluations (15 models × 20 tasks × 3 runs) in `results/v_final1_comprehensive_3runs_20251106_152758.csv`
- **Tool-augmented**: 75 evaluations (15 models × 5 T tasks) in `results/v6_tool_augmented/unified_results_live.csv`

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Running Baseline Evaluation

Set your OpenRouter API key:
```bash
export OPENROUTER_API_KEY="your-key-here"
```

Run baseline evaluation (reasoning only, no tools):
```bash
python run_comprehensive_evaluation.py
```

By default, this evaluates all 15 models on all 20 tasks. Results are saved to `results/v_final1_YYYYMMDD_HHMMSS/`.

### Running Tool-Augmented Evaluation

Run tool-enabled evaluation (Python code execution via function calling):
```bash
python run_tool_enabled_evaluation.py
```

This evaluates models with access to the `execute_python` tool for numerical computations on T1-T5 tasks. Results saved to `results/tool_enabled/`.

**Note**: 3 models (DeepSeek R1 Distill 32B, Qwen 2.5 Coder 32B, Qwen3 235B) don't support function calling on OpenRouter and will be skipped in tool-augmented evaluation.

### Testing on Subset

Edit `run_comprehensive_evaluation.py`:
```python
RUN_ALL_MODELS = False  # Line 72
```

This will test on 4 models and 4 tasks (one from each category).

## Structure

```
llm-quantum-mechanics-benchmark/
├── run_comprehensive_evaluation.py      # Baseline evaluation (reasoning only)
├── run_tool_enabled_evaluation.py       # Tool-augmented evaluation (with code execution)
├── requirements.txt                     # Python dependencies
├── src/
│   ├── Tasks_Finalised/                # 20 task JSON files (D, C, N, T)
│   └── verifier/                       # Automatic verification system
│       ├── dispatcher.py               # Routes tasks to verifiers
│       ├── verify_cd_mcq_tasks.py      # C and D task verifiers
│       ├── verify_novel_tasks.py       # N task verifiers
│       └── verify_numerical_tasks.py   # T task verifiers
└── results/
    ├── v_final1_comprehensive_3runs_20251106_152758.csv  # Baseline results (900 evals)
    └── v6_tool_augmented/
        └── unified_results_live.csv                       # Tool results (75 evals)
```

## Model Lineup

### Fast Tier (~30B parameters)
- Claude 3.5 Haiku
- GPT-3.5 Turbo
- Gemini 2.0 Flash
- Qwen 2.5 Coder 32B
- DeepSeek R1 Distill 32B

### Mid-Tier (~200B parameters)
- Claude Sonnet 4
- GPT-4o
- Gemini 2.5 Flash
- Qwen3 235B
- DeepSeek V3

### Flagship Tier
- Claude Sonnet 4.5
- GPT-5
- Gemini 2.5 Pro
- Qwen3 Max
- DeepSeek R1

## Key Findings

- **Tier stratification**: Flagship 81% | Mid-tier 77% | Fast 67%
- **Task difficulty**: Derivations 92% | Creative 88% | Novel 79% | Numerical 42%
- **Top models**: Claude Sonnet 4 and Qwen3-Max (85%)
- **Tool augmentation**: +4.4pp on numerical tasks (task-dependent: +29pp to -16pp)
- **Reproducibility**: 6.3pp average variance across 3 runs

## CSV Format

Results CSV columns:
- `run_id`: Timestamp identifier
- `model_name`: Full model identifier (e.g., "anthropic/claude-sonnet-4")
- `llm_provider`: Provider name
- `task_id`: Task identifier (D1-D5, C1-C5, N1-N5, T1-T5)
- `validity`: Boolean - correct answer
- `tokens_used`: Total tokens (prompt + completion)
- `elapsed_time`: Evaluation time in seconds
- `estimated_cost`: Actual cost from OpenRouter API (in USD)

## Citation

```bibtex
@article{rithvik2025quantum,
  title={Evaluating Large Language Models on Quantum Mechanics: A Comparative Study Across Diverse Models and Tasks},
  author={Rithvik, S. K.},
  year={2025}
}
```

## License

Tasks and code are released for research purposes. Please cite the paper if you use this benchmark.

## Contact

For questions or issues, please open a GitHub issue or contact: rithvik_ks@iitgn.ac.in
