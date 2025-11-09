#!/usr/bin/env python3
"""
Verifier functions for numerical computation tasks (T1-T5).
Simplified verifier matching C/D task structure with enforced FINAL ANSWER format.
"""

import re
from typing import Dict, Any


def verify_mcq_generic(candidate: Dict[str, Any], correct_answer: str, tol: float = 1e-10) -> Dict[str, Any]:
    """
    Generic MCQ verifier for numerical tasks (T1-T5).
    Matches C/D task verifier structure with priority-based extraction.
    
    Args:
        candidate: Response dictionary with 'response' field
        correct_answer: Expected answer letter (A, B, C, or D)
        tol: Tolerance (unused, kept for API compatibility)
    
    Returns:
        Dict with: passed, valid, correct, extracted_answer, expected_answer, errors, reasoning
    """
    # Get response text
    response = ""
    if isinstance(candidate, dict):
        response = candidate.get("response", "")
        if not response:
            response = str(candidate)
    else:
        response = str(candidate)
    
    response_upper = response.upper()
    extracted_answer = None
    
    # PRIORITY 1: Look for "FINAL ANSWER: X" format (enforced by system prompt)
    match = re.search(r'FINAL\s+ANSWER\s*:\s*([A-D])', response_upper)
    if match:
        extracted_answer = match.group(1)
    
    # PRIORITY 2: Check JSON answer field
    if not extracted_answer and isinstance(candidate, dict) and 'answer' in candidate:
        answer_val = str(candidate['answer']).upper().strip()
        if answer_val in ['A', 'B', 'C', 'D']:
            extracted_answer = answer_val
    
    # PRIORITY 3: Line-by-line search for answer markers
    if not extracted_answer:
        for line in response.split('\n'):
            line_upper = line.strip().upper()
            if any(marker in line_upper for marker in ['ANSWER:', 'ANSWER IS', 'FINAL ANSWER']):
                for letter in ['A', 'B', 'C', 'D']:
                    if f'{letter})' in line_upper or line_upper.endswith(letter):
                        extracted_answer = letter
                        break
            if extracted_answer:
                break
    
    # PRIORITY 4: Fallback regex
    if not extracted_answer:
        match = re.search(r'(?:answer\s+is\s+|choose\s+|select\s+|option\s+|^|\s)([A-D])(?:\)|\.|\s|$)', response_upper)
        if match:
            extracted_answer = match.group(1)
    
    # PRIORITY 5: Last occurrence in last 100 chars
    if not extracted_answer:
        last_part = response_upper[-100:].strip()
        matches = re.findall(r'\b([A-D])\b', last_part)
        if matches:
            extracted_answer = matches[-1]
    
    # Determine correctness
    is_correct = (extracted_answer == correct_answer.upper())
    
    return {
        'passed': extracted_answer is not None and is_correct,
        'valid': extracted_answer is not None,
        'correct': is_correct,
        'extracted_answer': extracted_answer or "",
        'expected_answer': correct_answer.upper(),
        'errors': [] if extracted_answer else ["Could not extract answer (A/B/C/D) from response"],
        'reasoning': f"Extracted '{extracted_answer}' vs expected '{correct_answer}'"
    }


def verify_t1(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    T1: Quantum Harmonic Oscillator Eigenstate Overlap
    Correct answer: C (0.71 ± 0.03 - excited state probability)
    """
    return verify_mcq_generic(candidate, "C", tol)


def verify_t2(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    T2: Quantum Tunneling Transmission Probability
    Correct answer: B (0.24 ± 0.02)
    """
    return verify_mcq_generic(candidate, "B", tol)


def verify_t3(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    T3: Two-Qubit Entanglement Concurrence
    Correct answer: C (0.71 ± 0.01)
    """
    return verify_mcq_generic(candidate, "C", tol)


def verify_t4(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    T4: Variational Quantum Eigensolver Ground State
    Correct answer: A (-2.89 ± 0.05)
    """
    return verify_mcq_generic(candidate, "A", tol)


def verify_t5(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    T5: Open Quantum System Lindblad Steady State
    Correct answer: A (0.00 ± 0.01)
    """
    return verify_mcq_generic(candidate, "A", tol)

