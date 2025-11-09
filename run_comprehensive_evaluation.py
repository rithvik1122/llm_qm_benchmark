#!/usr/bin/env python3
"""
Comprehensive Evaluation Script - All 20 Tasks

Evaluates models on all tasks:
- Novel (N1-N5): Cutting-edge QM concepts
- Numerical (T1-T5): Tool-augmented computations  
- Construction (C1-C5): Design tasks
- Derivation (D1-D5): Mathematical derivations

All tasks use MCQ format with enforced "FINAL ANSWER: X" format.
Output: CSV with same structure as V4 comprehensive evaluation.

Each run creates a timestamped folder: results/v_final1_YYYYMMDD_HHMMSS/
Run this script multiple times to generate multiple independent runs for statistical analysis.
"""

import os
import sys
import json
import time
import requests
from pathlib import Path
from datetime import datetime
from typing import Dict

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from verifier.dispatcher import verify_task

# The 15 models from comprehensive evaluation
FINAL_15_MODELS = [
    # Tier 1: Fast & Efficient (~20-32B parameter models)
    "anthropic/claude-3.5-haiku",
    "openai/gpt-3.5-turbo",
    "google/gemini-2.0-flash-001",
    "qwen/qwen-2.5-coder-32b-instruct",  # Technical/coding specialist
    "deepseek/deepseek-r1-distill-qwen-32b",  # Reasoning-capable
    # Tier 2: Mid-tier Reasoning
    "anthropic/claude-sonnet-4",
    "openai/gpt-4o",
    "google/gemini-2.5-flash",
    "qwen/qwen3-235b-a22b-2507",  # 235B flagship-level model
    "deepseek/deepseek-chat",
    # Tier 3: Flagship Models
    "anthropic/claude-sonnet-4.5",
    "openai/gpt-5",
    "google/gemini-2.5-pro",
    "qwen/qwen3-max",
    "deepseek/deepseek-r1"
]

# All 20 tasks
ALL_TASKS = [
    # Novel tasks
    "N1", "N2", "N3", "N4", "N5",
    # Numerical tasks
    "T1", "T2", "T3", "T4", "T5",
    # Construction tasks
    "C1", "C2", "C3", "C4", "C5",
    # Derivation tasks
    "D1", "D2", "D3", "D4", "D5"
]

# For testing - use subset
TEST_MODELS = [
    "openai/gpt-4o",
]
TEST_TASKS = ["N1", "T1", "C1", "D1"]  # One from each category

# Set to True for full run, False for test
RUN_ALL_MODELS = True


def load_task(task_id: str) -> Dict:
    """Load task from Tasks_Finalised or src/tasks folder."""
    # Try Tasks_Finalised first
    task_file = Path(__file__).parent / "src" / "Tasks_Finalised" / f"task_{task_id.lower()}.json"
    if task_file.exists():
        with open(task_file, 'r') as f:
            return json.load(f)
    
    # Try src/tasks for any that aren't in Tasks_Finalised yet
    task_file = Path(__file__).parent / "src" / "tasks" / f"task_{task_id.lower()}.json"
    if task_file.exists():
        with open(task_file, 'r') as f:
            return json.load(f)
    
    raise FileNotFoundError(f"Task file not found for {task_id}")


def call_model(model_name: str, task_id: str, task_prompt: str) -> dict:
    """Call LLM for MCQ reasoning task with enforced answer format."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not set")
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/rithvik/llm_symbolic_qm",
        "X-Title": "LLM QM Comprehensive Evaluation"
    }
    
    # System prompt enforces consistent answer format
    messages = [
        {
            "role": "system",
            "content": "You are an expert quantum physicist and mathematician. Solve the problem using your knowledge and reasoning. You MUST end your response with your final answer in this exact format:\n\nFINAL ANSWER: [letter]\n\nWhere [letter] is A, B, C, or D. For example:\nFINAL ANSWER: B"
        },
        {
            "role": "user",
            "content": task_prompt
        }
    ]
    
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,  # Deterministic for consistency
        # max_tokens omitted - let each model use its native maximum
        "usage": {"include": True}  # Enable detailed usage and cost tracking
    }
    
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=540  # 9 minute timeout for complex derivations
    )
    
    # Better error handling to show actual API error message
    if response.status_code != 200:
        try:
            error_detail = response.json()
            raise Exception(f"API Error {response.status_code}: {error_detail}")
        except:
            response.raise_for_status()
    
    result = response.json()
    usage = result.get("usage", {})
    
    # Extract response - handle reasoning models (DeepSeek R1) that use "reasoning" field
    message = result["choices"][0]["message"]
    content = message.get("content", "")
    
    # If content is empty, check for reasoning field (DeepSeek R1 models)
    if not content and "reasoning" in message:
        content = message["reasoning"]
    
    return {
        "response": content,
        "usage": usage,
        "model": result.get("model", model_name),
        "cost": usage.get("cost", 0.0)  # Actual cost from OpenRouter in USD
    }


def evaluate_single(model_name: str, task_id: str, run_id: str) -> Dict:
    """Evaluate single model on single task."""
    print(f"  {model_name} on {task_id}...", end=" ", flush=True)
    
    start_time = time.time()
    
    try:
        # Load task
        task = load_task(task_id)
        task_prompt = task.get("prompt", task.get("problem", ""))
        
        # Call model
        result = call_model(model_name, task_id, task_prompt)
        response_text = result["response"]
        
        # Verify answer
        verification = verify_task(task_id, {"response": response_text})
        
        elapsed = time.time() - start_time
        
        # Extract provider from model name
        provider = model_name.split('/')[0] if '/' in model_name else "openrouter"
        
        # Extract token usage and actual cost from API
        prompt_tokens = result["usage"].get("prompt_tokens", 0)
        completion_tokens = result["usage"].get("completion_tokens", 0)
        total_tokens = prompt_tokens + completion_tokens
        
        # Use actual cost from OpenRouter API (not estimated)
        actual_cost = result.get("cost", 0.0)
        
        # Create record matching V4 CSV structure
        record = {
            'run_id': run_id,  # Use timestamp format to match V4
            'timestamp': datetime.now().isoformat(),
            'model_name': model_name,
            'llm_provider': provider,
            'task_id': task_id,
            'architecture': 'baseline',  # All tasks now use baseline (no tools)
            'validity': verification.get("passed", False),  # FIX: Use "passed" not "valid"
            'repaired': False,  # Legacy column kept for V4 compatibility (always False)
            'tokens_used': total_tokens,
            'prompt_tokens': prompt_tokens,
            'completion_tokens': completion_tokens,
            'elapsed_time': elapsed,
            'estimated_cost': actual_cost,  # Column name for compatibility; value is actual OpenRouter API cost
            'tool_calls': 0,
            'steps': 1,
            'novelty_score': None,
            'hallucination_type': None
        }
        
        # Add detailed info for JSON export (not in CSV)
        record['_detailed'] = {
            'passed': verification.get("passed", False),
            'correct': verification.get("correct", False),
            'extracted_answer': verification.get("extracted_answer", ""),
            'expected_answer': verification.get("expected_answer", ""),
            'response': response_text,
            'errors': verification.get("errors", [])
        }
        
        status = "✓" if record['_detailed']['passed'] else "✗"
        ans = record['_detailed']['extracted_answer'] or "?"
        print(f"{status} ({ans}) | {elapsed:.1f}s | {total_tokens} tokens | ${actual_cost:.6f}")
        
        return record
        
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"✗ ERROR: {e}")
        
        provider = model_name.split('/')[0] if '/' in model_name else "openrouter"
        
        return {
            'run_id': run_id,  # Use timestamp format to match V4
            'timestamp': datetime.now().isoformat(),
            'model_name': model_name,
            'llm_provider': provider,
            'task_id': task_id,
            'architecture': 'baseline',
            'validity': False,
            'repaired': False,  # Legacy column kept for V4 compatibility
            'tokens_used': 0,
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'elapsed_time': elapsed,
            'estimated_cost': 0.0,
            'tool_calls': 0,
            'steps': 0,
            'novelty_score': None,
            'hallucination_type': None,
            '_detailed': {
                'passed': False,
                'correct': False,
                'extracted_answer': "",
                'expected_answer': "",
                'response': "",
                'errors': [str(e)]
            }
        }


def main():
    """Run comprehensive evaluation on all tasks."""
    models = FINAL_15_MODELS if RUN_ALL_MODELS else TEST_MODELS
    tasks = ALL_TASKS if RUN_ALL_MODELS else TEST_TASKS
    
    print("=" * 70)
    print("COMPREHENSIVE EVALUATION - ALL TASKS")
    print("=" * 70)
    print(f"Models: {len(models)}")
    print(f"Tasks: {len(tasks)} ({', '.join(tasks[:5])}{'...' if len(tasks) > 5 else ''})")
    print(f"Total evaluations: {len(models) * len(tasks)}")
    print()
    
    # Prepare output files and run_id
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = timestamp  # Use timestamp as run_id to match V4 format
    
    # Create results directory with timestamp
    results_dir = Path(f"results/v_final1_{timestamp}")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    output_csv = results_dir / f"results_{timestamp}.csv"
    output_json = results_dir / f"detailed_{timestamp}.json"
    live_summary_log = results_dir / f"live_summary_{timestamp}.txt"
    
    # Initialize live summary log
    with open(live_summary_log, 'w') as f:
        f.write(f"{'='*70}\n")
        f.write(f"V_FINAL1 EVALUATION - LIVE MODEL SUMMARIES\n")
        f.write(f"Run ID: {timestamp}\n")
        f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{'='*70}\n\n")
    
    # Track all detailed results for JSON
    all_detailed_results = []
    
    # Write CSV header (column names match V4 for compatibility with existing analysis scripts)
    # Note: "estimated_cost" is actually the real cost from OpenRouter API, not an estimate
    # Note: "repaired" is a legacy column (always False) kept for V4 compatibility
    with open(output_csv, 'w', newline='') as f:
        import csv
        writer = csv.DictWriter(f, fieldnames=[
            'run_id', 'timestamp', 'model_name', 'llm_provider', 'task_id',
            'architecture', 'validity', 'repaired', 'tokens_used',
            'prompt_tokens', 'completion_tokens', 'elapsed_time',
            'estimated_cost', 'tool_calls', 'steps',
            'novelty_score', 'hallucination_type'
        ])
        writer.writeheader()
    
    total_count = 0
    passed_count = 0
    
    # Track per-category results
    category_stats = {'N': {'total': 0, 'passed': 0}, 
                      'T': {'total': 0, 'passed': 0},
                      'C': {'total': 0, 'passed': 0},
                      'D': {'total': 0, 'passed': 0}}
    
    # Run evaluation
    for model in models:
        print(f"\n{'='*70}")
        print(f"MODEL: {model}")
        print(f"{'='*70}")
        
        # Track stats for this model
        model_start_time = time.time()
        model_passed = 0
        model_total = 0
        model_tokens = 0
        model_cost = 0.0
        
        for task_id in tasks:
            record = evaluate_single(model, task_id, run_id)
            
            # Update model-specific stats
            model_total += 1
            passed = record.get('_detailed', {}).get('passed', False)
            if passed:
                model_passed += 1
            model_tokens += record.get('tokens_used', 0)
            model_cost += record.get('estimated_cost', 0.0)
            
            # Save detailed info to JSON list
            detailed_record = record.copy()
            all_detailed_results.append(detailed_record)
            
            # Remove detailed info from CSV record
            csv_record = {k: v for k, v in record.items() if not k.startswith('_')}
            
            # Append to CSV immediately (live updates)
            with open(output_csv, 'a', newline='') as f:
                import csv
                writer = csv.DictWriter(f, fieldnames=[
                    'run_id', 'timestamp', 'model_name', 'llm_provider', 'task_id',
                    'architecture', 'validity', 'repaired', 'tokens_used',
                    'prompt_tokens', 'completion_tokens', 'elapsed_time',
                    'estimated_cost', 'tool_calls', 'steps',
                    'novelty_score', 'hallucination_type'
                ])
                writer.writerow(csv_record)
            
            # Save JSON after each task (live updates)
            with open(output_json, 'w') as f:
                json.dump(all_detailed_results, f, indent=2)
            
            total_count += 1
            passed = record.get('_detailed', {}).get('passed', False)
            if passed:
                passed_count += 1
            
            # Update category stats
            category = task_id[0]
            if category in category_stats:
                category_stats[category]['total'] += 1
                if passed:
                    category_stats[category]['passed'] += 1
            
            # Brief delay to avoid rate limiting
            time.sleep(0.5)
        
        # Print per-model summary
        model_elapsed = time.time() - model_start_time
        model_accuracy = (model_passed / model_total * 100) if model_total > 0 else 0
        
        summary_text = f"\n{'-'*70}\n"
        summary_text += f"MODEL SUMMARY: {model}\n"
        summary_text += f"{'-'*70}\n"
        summary_text += f"  Accuracy:    {model_passed}/{model_total} ({model_accuracy:.1f}%)\n"
        summary_text += f"  Total Time:  {model_elapsed:.1f}s ({model_elapsed/60:.1f} min)\n"
        summary_text += f"  Total Tokens: {model_tokens:,}\n"
        summary_text += f"  Total Cost:   ${model_cost:.4f}\n"
        summary_text += f"  Avg Time:    {model_elapsed/model_total:.1f}s per task\n"
        summary_text += f"  Avg Tokens:  {model_tokens/model_total:.0f} per task\n"
        summary_text += f"  Avg Cost:    ${model_cost/model_total:.6f} per task\n"
        summary_text += f"{'-'*70}\n"
        
        # Print to console
        print(summary_text, end='')
        
        # Append to live summary log
        with open(live_summary_log, 'a') as f:
            f.write(summary_text)
            f.flush()  # Ensure it's written immediately
        
        # Longer delay between models
        time.sleep(2)
    
    # Summary
    print(f"\n{'='*70}")
    print("EVALUATION COMPLETE")
    print(f"{'='*70}")
    print(f"Total evaluations: {total_count}")
    print(f"Passed: {passed_count}/{total_count} ({100*passed_count/total_count:.1f}%)")
    print()
    print("Per-category results:")
    for cat in ['N', 'T', 'C', 'D']:
        stats = category_stats[cat]
        if stats['total'] > 0:
            pct = 100 * stats['passed'] / stats['total']
            print(f"  {cat} tasks: {stats['passed']}/{stats['total']} ({pct:.1f}%)")
    print()
    print(f"CSV Output: {output_csv}")
    print(f"JSON Output: {output_json}")
    print()


if __name__ == "__main__":
    main()
