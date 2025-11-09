#!/usr/bin/env python3
"""
Run tool-enabled evaluation for T tasks (numerical computation tasks).

This script tests whether providing code execution tools improves performance
on T tasks compared to baseline (reasoning-only) mode.

Usage:
    python run_tool_enabled_evaluation.py
    
Output:
    - Results saved to results/tool_enabled/unified_results_tool.csv
    - Comparison analysis with baseline results
"""

import os
import sys
import json
import time
import subprocess
import tempfile
import re
from pathlib import Path
from datetime import datetime
import requests
import pandas as pd

# Add src paths
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent / "src" / "verifier"))

from verifier.dispatcher import verify_task
from evaluation.metrics import EvaluationRecord

# The 15 final models - MUST MATCH baseline evaluation exactly
# NOTE: deepseek/deepseek-r1-0528-qwen3-8b does NOT support function calling
# and will be skipped in tool-enabled evaluation
FINAL_15_MODELS = [
    # Tier 1: Fast & Efficient
    "anthropic/claude-3.5-haiku",
    "openai/gpt-3.5-turbo",
    "google/gemini-2.0-flash-001",
    "qwen/qwen-2.5-7b-instruct",
    "deepseek/deepseek-r1-0528-qwen3-8b",
    # Tier 2: Mid-tier Reasoning
    "anthropic/claude-sonnet-4",
    "openai/gpt-4o",
    "google/gemini-2.5-flash",
    "qwen/qwen-2.5-72b-instruct",
    "deepseek/deepseek-chat",
    # Tier 3: Flagship Models
    "anthropic/claude-sonnet-4.5",
    "openai/gpt-5",
    "google/gemini-2.5-pro",
    "qwen/qwen3-max",
    "deepseek/deepseek-r1"
]

# Models that don't support function calling (will be skipped in tool-enabled evaluation)
NO_TOOL_SUPPORT = [
    "deepseek/deepseek-r1-0528-qwen3-8b"  # Returns 404: No endpoints found that support tool use
]

# T tasks only (numerical computation tasks designed for tool use)
T_TASKS = ["T1", "T2", "T3", "T4", "T5"]

def execute_python_code(code: str, timeout: int = 300) -> dict:
    """Execute Python code in subprocess with timeout."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        # Add common imports
        full_code = """
import numpy as np
import scipy
from scipy import linalg, fft
from scipy.linalg import expm, sqrtm, eigh
from scipy.integrate import simpson
from scipy.optimize import minimize
from scipy.special import factorial
import warnings
warnings.filterwarnings('ignore')
np.set_printoptions(precision=6, suppress=True)

""" + code
        f.write(full_code)
        temp_file = f.name
    
    try:
        result = subprocess.run(
            [sys.executable, temp_file],
            capture_output=True,
            text=True,
            timeout=timeout
        )
        
        output = result.stdout if result.stdout else ""
        error = result.stderr if result.stderr else ""
        success = (result.returncode == 0)
        
        return {
            "output": output,
            "success": success,
            "error": error
        }
    except subprocess.TimeoutExpired:
        return {"output": "", "success": False, "error": f"Timeout after {timeout}s"}
    except Exception as e:
        return {"output": "", "success": False, "error": str(e)}
    finally:
        try:
            os.unlink(temp_file)
        except:
            pass

def extract_code_from_response(response: str) -> list:
    """Extract Python code blocks from LLM response."""
    pattern = r'```(?:python)?\s*\n(.*?)\n```'
    matches = re.findall(pattern, response, re.DOTALL)
    return [m.strip() for m in matches if m.strip()]

def extract_answer_from_output(output: str) -> str:
    """Extract final answer (A/B/C/D) from code output."""
    # Look for patterns like "ANSWER: C" or "Answer: C"
    patterns = [
        r'ANSWER:\s*([A-D])',
        r'Answer:\s*([A-D])',
        r'answer:\s*([A-D])',
        r'Final answer:\s*([A-D])',
        r'The answer is\s*([A-D])',
        r'^([A-D])$'  # Just the letter alone
    ]
    
    for pattern in patterns:
        match = re.search(pattern, output, re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).upper()
    
    return None

def load_task(task_id: str) -> dict:
    """Load task from JSON file."""
    task_file = Path(__file__).parent / "src" / "tasks" / f"task_{task_id.lower()}.json"
    with open(task_file) as f:
        return json.load(f)

def call_llm_with_tools(model_name: str, task_id: str) -> dict:
    """
    Call LLM with tool (function calling) capability for code execution.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not set")
    
    task = load_task(task_id)
    prompt = task['prompt']
    
    # Tool definition for Python execution
    tools = [
        {
            "type": "function",
            "function": {
                "name": "execute_python",
                "description": "Execute Python code to solve quantum mechanics numerical problems. Available libraries: NumPy, SciPy (linalg, fft, optimize, integrate, special).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Complete Python code to execute. Must print final answer as: ANSWER: [letter]"
                        }
                    },
                    "required": ["code"]
                }
            }
        }
    ]
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/rithvik/llm_symbolic_qm",
        "X-Title": "LLM Symbolic QM Tool Evaluation"
    }
    
    messages = [
        {
            "role": "system",
            "content": "You are an expert quantum physicist. Use the execute_python tool to solve numerical problems. Always end your code with: print('ANSWER:', answer_letter)"
        },
        {
            "role": "user",
            "content": prompt
        }
    ]
    
    # Multi-turn conversation for tool use
    total_tokens = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost = 0.0
    tool_calls_made = 0
    max_iterations = 10
    final_answer = None
    all_outputs = []
    
    start_time = time.time()
    actual_api_time = 0.0  # Track actual API call time (excluding delays)
    
    for iteration in range(max_iterations):
        data = {
            "model": model_name,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.0,
            "usage": {"include": True}  # Enable detailed usage and cost tracking
            # No max_tokens - let models use what they need for tool calling
        }
        
        try:
            # Add retry logic with exponential backoff for rate limits
            max_retries = 5
            retry_delay = 2  # Start with 2 seconds
            
            for retry in range(max_retries):
                try:
                    api_start = time.time()  # Time this API call
                    response = requests.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json=data,
                        timeout=180,
                        stream=False  # Explicitly disable streaming to avoid chunked encoding issues
                    )
                    actual_api_time += (time.time() - api_start)  # Add to total API time
                    response.raise_for_status()
                    break  # Success, exit retry loop
                    
                except requests.exceptions.HTTPError as http_err:
                    if response.status_code == 429:  # Rate limit
                        if retry < max_retries - 1:
                            wait_time = retry_delay * (2 ** retry)  # Exponential backoff
                            print(f"  ⏳ Rate limited. Waiting {wait_time}s before retry {retry+2}/{max_retries}...")
                            time.sleep(wait_time)
                            continue
                    raise  # Re-raise if not rate limit or last retry
            
            # Parse response with better error handling
            # Read content first to avoid "Response ended prematurely" errors
            try:
                content = response.content
                result = json.loads(content)
            except json.JSONDecodeError as json_err:
                print(f"  ⚠️  Invalid JSON response: {json_err}")
                print(f"  Response text (first 200 chars): {response.text[:200]}")
                break
            
            # Check for errors
            if 'error' in result:
                error_msg = result['error'].get('message', 'Unknown error')
                print(f"  ⚠️  API error: {error_msg}")
                raise Exception(f"API error: {error_msg}")
            
            if 'usage' in result:
                total_tokens += result['usage'].get('total_tokens', 0)
                total_prompt_tokens += result['usage'].get('prompt_tokens', 0)
                total_completion_tokens += result['usage'].get('completion_tokens', 0)
                # OpenRouter returns cost in the usage object
                total_cost += result['usage'].get('cost', 0.0)
            
            if 'choices' not in result or len(result['choices']) == 0:
                print(f"  ⚠️  No choices in response")
                break
            
            choice = result['choices'][0]
            message = choice['message']
            finish_reason = choice.get('finish_reason', 'unknown')
            
            # Warn about truncation but continue - we might still get useful data
            if finish_reason in ['length', 'max_tokens']:
                print(f"  ⚠️  Response truncated (finish_reason={finish_reason})")
            
            # Check for tool calls
            if message.get('tool_calls'):
                tool_calls_made += len(message['tool_calls'])
                
                # Add assistant message
                messages.append(message)
                
                # Small delay before tool execution to avoid rate limits
                time.sleep(0.5)
                
                # Execute each tool call
                for tool_call in message['tool_calls']:
                    function_name = tool_call['function']['name']
                    function_args = json.loads(tool_call['function']['arguments'])
                    
                    if function_name == "execute_python":
                        code = function_args.get('code', '')
                        
                        # Time code execution separately
                        exec_start = time.time()
                        exec_result = execute_python_code(code, timeout=300)
                        actual_api_time += (time.time() - exec_start)  # Count code exec as API time
                        
                        tool_output = exec_result['output']
                        all_outputs.append(tool_output)
                        
                        # Try to extract answer from output
                        extracted = extract_answer_from_output(tool_output)
                        if extracted:
                            final_answer = extracted
                        
                        # Add tool result to conversation
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call['id'],
                            "name": function_name,
                            "content": tool_output if exec_result['success'] else f"Error: {exec_result['error']}"
                        })
                
                # Continue conversation
                continue
            
            # No more tool calls - check for final answer in text
            if message.get('content'):
                text_content = message['content']
                extracted = extract_answer_from_output(text_content)
                if extracted:
                    final_answer = extracted
                
                # Also check if answer is in JSON format
                if not final_answer:
                    try:
                        # Try to parse JSON
                        json_match = re.search(r'\{.*"answer":\s*"([A-D])".*\}', text_content, re.DOTALL | re.IGNORECASE)
                        if json_match:
                            final_answer = json_match.group(1).upper()
                    except:
                        pass
            
            # Done with conversation
            break
        
        except Exception as e:
            print(f"  ⚠️  API exception (iteration {iteration+1}): {e}")
            # Don't break - we might have partial results
            # Continue to try to extract answer from what we have
            break
    
    elapsed_time = time.time() - start_time  # Total wall-clock time
    # Use actual_api_time for metrics to exclude artificial delays
    
    # Construct response for verification
    if final_answer:
        response_obj = {"answer": final_answer}
    else:
        # Try to find answer in any of the outputs
        for output in all_outputs:
            extracted = extract_answer_from_output(output)
            if extracted:
                final_answer = extracted
                response_obj = {"answer": final_answer}
                break
        else:
            response_obj = {"response": "\n".join(all_outputs) if all_outputs else "No answer found"}
    
    return {
        "response_obj": response_obj,
        "tokens_used": total_tokens,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "cost": total_cost,
        "elapsed_time": actual_api_time,  # Use actual API time, not wall-clock time
        "tool_calls": tool_calls_made
    }

def run_evaluation():
    """Run tool-enabled evaluation on all 15 models × 5 T tasks."""
    print("=" * 80)
    print("TOOL-ENABLED EVALUATION (T tasks with code execution)")
    print("=" * 80)
    print()
    print(f"Models: {len(FINAL_15_MODELS)}")
    print(f"Tasks: {len(T_TASKS)} (T1-T5 numerical computation)")
    print(f"Total evaluations: {len(FINAL_15_MODELS) * len(T_TASKS)}")
    print(f"Architecture: tool-augmented (function calling + code execution)")
    print()
    
    # Create output directory
    output_dir = Path("results/tool_enabled")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate run ID
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Results storage
    results = []
    
    total_evals = len(FINAL_15_MODELS) * len(T_TASKS)
    current_eval = 0
    
    eval_start_time = time.time()
    
    for model_name in FINAL_15_MODELS:
        for task_id in T_TASKS:
            current_eval += 1
            print(f"\n[{current_eval}/{total_evals}] {model_name} × {task_id}")
            print("-" * 80)
            
            # Skip models that don't support function calling
            if model_name in NO_TOOL_SUPPORT:
                print(f"⏭️  SKIPPED - Model does not support function calling/tools")
                record = {
                    'run_id': run_id,
                    'timestamp': datetime.now().isoformat(),
                    'model_name': model_name,
                    'llm_provider': 'openrouter',
                    'task_id': task_id,
                    'architecture': 'tool-augmented',
                    'validity': False,
                    'repaired': False,
                    'tokens_used': 0,
                    'prompt_tokens': 0,
                    'completion_tokens': 0,
                    'elapsed_time': 0,
                    'estimated_cost': 0,
                    'tool_calls': -1,  # -1 indicates "not supported" vs 0 "no tools used"
                    'steps': 0
                }
                results.append(record)
                continue
            
            try:
                # Call LLM with tools
                result = call_llm_with_tools(model_name, task_id)
                
                # Verify result
                verification = verify_task(task_id, result['response_obj'])
                valid = verification.get('passed', False)
                
                # Record result
                record = {
                    'run_id': run_id,
                    'timestamp': datetime.now().isoformat(),
                    'model_name': model_name,
                    'llm_provider': 'openrouter',
                    'task_id': task_id,
                    'architecture': 'tool-augmented',
                    'validity': valid,
                    'repaired': False,
                    'tokens_used': result['tokens_used'],
                    'prompt_tokens': result['prompt_tokens'],
                    'completion_tokens': result['completion_tokens'],
                    'elapsed_time': result['elapsed_time'],
                    'estimated_cost': result['cost'],
                    'tool_calls': result['tool_calls'],
                    'steps': result['tool_calls'] + 1
                }
                
                results.append(record)
                
                status = "✅ PASS" if valid else "❌ FAIL"
                code_executed = "🐍 Code" if result['tool_calls'] > 0 else "💭 NoCode"
                print(f"{status} | {code_executed} | Tokens: {result['tokens_used']} | Cost: ${result['cost']:.4f} | Tool calls: {result['tool_calls']} | Time: {result['elapsed_time']:.1f}s")
                
                # Add delay between requests to avoid rate limits
                # Longer delay for free models
                if ':free' in model_name or 'free' in model_name.lower():
                    time.sleep(3)  # 3 seconds for free models
                else:
                    time.sleep(1)  # 1 second for paid models
                
            except Exception as e:
                print(f"❌ ERROR: {e}")
                # Record failure
                record = {
                    'run_id': run_id,
                    'timestamp': datetime.now().isoformat(),
                    'model_name': model_name,
                    'llm_provider': 'openrouter',
                    'task_id': task_id,
                    'architecture': 'tool-augmented',
                    'validity': False,
                    'repaired': False,
                    'tokens_used': 0,
                    'prompt_tokens': 0,
                    'completion_tokens': 0,
                    'elapsed_time': 0,
                    'estimated_cost': 0,
                    'tool_calls': 0,
                    'steps': 0
                }
                results.append(record)
    
    total_elapsed = time.time() - eval_start_time
    
    # Save results
    df = pd.DataFrame(results)
    output_file = output_dir / f"tool_enabled_results_{run_id}.csv"
    df.to_csv(output_file, index=False)
    
    # Print summary
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to: {output_file}")
    print(f"\nRun ID: {run_id}")
    print(f"Total evaluations: {len(results)}")
    
    # Separate skipped vs attempted
    skipped = df[df['tool_calls'] == -1]
    attempted = df[df['tool_calls'] >= 0]
    
    if len(skipped) > 0:
        print(f"Skipped (no tool support): {len(skipped)}")
    print(f"Attempted: {len(attempted)}")
    print(f"Passed: {attempted['validity'].sum()} ({attempted['validity'].mean()*100:.1f}%)")
    print(f"Failed: {(~attempted['validity']).sum()} ({(~attempted['validity']).mean()*100:.1f}%)")
    print(f"Total cost: ${attempted['estimated_cost'].sum():.2f}")
    print(f"Total tokens: {attempted['tokens_used'].sum():,}")
    print(f"Total tool calls: {attempted['tool_calls'].sum()}")
    print(f"Elapsed time: {total_elapsed/60:.1f} minutes")
    print()
    
    # Compare with baseline
    print("=" * 80)
    print("COMPARISON WITH BASELINE (no tools)")
    print("=" * 80)
    
    # Load baseline results
    baseline_file = Path("results/final_comprehensive_fixed/unified_results_live.csv")
    if baseline_file.exists():
        df_baseline = pd.read_csv(baseline_file)
        
        # Filter to most recent complete run and T tasks
        run_counts = df_baseline.groupby('run_id').size()
        complete_runs = run_counts[run_counts == 300].index.tolist()
        if complete_runs:
            latest_run = sorted(complete_runs)[-1]
            df_baseline_t = df_baseline[
                (df_baseline['run_id'] == latest_run) &
                (df_baseline['task_id'].str.startswith('T'))
            ]
            
            baseline_accuracy = df_baseline_t['validity'].mean() * 100
            tool_accuracy = df['validity'].mean() * 100
            improvement = tool_accuracy - baseline_accuracy
            
            print(f"\nBaseline (no tools):      {baseline_accuracy:.1f}% accuracy")
            print(f"Tool-augmented:           {tool_accuracy:.1f}% accuracy")
            print(f"Improvement:              {improvement:+.1f} percentage points")
            print()
            
            # Per-task comparison
            print("\nPer-task comparison:")
            print("-" * 50)
            for task in T_TASKS:
                baseline_task = df_baseline_t[df_baseline_t['task_id'] == task]['validity'].mean() * 100
                tool_task = df[df['task_id'] == task]['validity'].mean() * 100
                task_improvement = tool_task - baseline_task
                print(f"{task}: {baseline_task:.1f}% → {tool_task:.1f}% ({task_improvement:+.1f}pp)")
            print()

if __name__ == "__main__":
    run_evaluation()
