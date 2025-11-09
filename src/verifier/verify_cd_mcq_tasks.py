#!/usr/bin/env python3
"""
Verifier functions for construction/derivation tasks (C1-C5, D1-D5).
These tasks are now multiple-choice format and extract letter answers.
"""

from typing import Dict, Any


def verify_mcq_generic(candidate: Dict[str, Any], correct_answer: str, tol: float = 1e-10) -> Dict[str, Any]:
    """
    Generic verifier for multiple-choice tasks (C/D tasks).
    
    Args:
        candidate: Dictionary with 'response', 'answer', or other field containing model output
        correct_answer: Single letter (A, B, C, or D)
        tol: Tolerance (unused for multiple choice, kept for API compatibility)
    
    Returns:
        Dictionary with verification results
    """
    # Get the response text from candidate
    response = ""
    if isinstance(candidate, dict):
        response = candidate.get("response", "")
        if not response:
            response = candidate.get("answer", "")
        if not response:
            response = candidate.get("text", "")
        if not response:
            response = candidate.get("reasoning", "")
        if not response:
            # Fallback to stringifying the entire candidate
            response = str(candidate)
    else:
        response = str(candidate)
    
    response = response.strip()
    
    # Extract answer from response (look for A, B, C, or D)
    extracted_answer = None
    
    # PRIORITY 1: Look for "FINAL ANSWER: X" format (enforced by system prompt)
    import re
    final_answer_pattern = r'FINAL\s+ANSWER\s*:\s*([A-D])'
    match = re.search(final_answer_pattern, response.upper())
    if match:
        extracted_answer = match.group(1)
    
    # PRIORITY 2: Check if the candidate has an 'answer' field directly (JSON format)
    if not extracted_answer and isinstance(candidate, dict) and 'answer' in candidate:
        answer_val = candidate['answer']
        if isinstance(answer_val, str) and answer_val.strip().upper() in ['A', 'B', 'C', 'D']:
            extracted_answer = answer_val.strip().upper()
    
    # PRIORITY 3: Look for common answer patterns in last few lines
    if not extracted_answer:
        for line in response.split('\n'):
            line_upper = line.strip().upper()
            # Look for patterns like "ANSWER: B" or "ANSWER IS B" followed by the letter
            if any(marker in line_upper for marker in ['ANSWER:', 'ANSWER IS', 'FINAL ANSWER']):
                # Extract the letter that comes AFTER the marker
                for letter in ['A', 'B', 'C', 'D']:
                    # Look for the letter followed by ) or at end
                    if f'{letter})' in line_upper or line_upper.endswith(letter):
                        extracted_answer = letter
                        break
                if extracted_answer:
                    break
            # Or if it's a choice line like "A)", "B)", "C)", "D)" alone
            stripped = line_upper.replace('(', '').replace(')', '').replace('.', '').replace(':', '').strip()
            if stripped in ['A', 'B', 'C', 'D']:
                extracted_answer = stripped
                break
    
    # If no clear answer found, look for last occurrence of A/B/C/D
    if not extracted_answer:
        import re
        # Look for A/B/C/D as answer choices (with ) or at start of line)
        # Match patterns like: "A)", "answer is A", "A.", "(A)", etc.
        # But NOT: "d = 0.5" or "variable D" 
        pattern = r'(?:answer\s+is\s+|choose\s+|select\s+|^|\s)([A-D])(?:\)|\.|\s|$)'
        matches = re.findall(pattern, response.upper(), re.MULTILINE | re.IGNORECASE)
        if matches:
            extracted_answer = matches[-1]  # Use last match
    
    is_correct = (extracted_answer == correct_answer)
    
    return {
        'passed': extracted_answer is not None and is_correct,
        'valid': extracted_answer is not None,
        'correct': is_correct,
        'extracted_answer': extracted_answer,
        'expected_answer': correct_answer,
        'errors': [] if extracted_answer else ["Could not extract answer (A/B/C/D) from response"],
        'reasoning': f"Extracted answer '{extracted_answer}' {'matches' if is_correct else 'does not match'} correct answer '{correct_answer}'"
    }


# Construction tasks (C1-C5)
def verify_c1(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    C1: POVM Discrimination
    Correct answer: A (d = 0.5)
    CORRECTED: Previous answer D (0.25) was suboptimal. Optimal POVM: E₁=|0⟩⟨0|, E₂=|1⟩⟨1|, E₃=0
    """
    return verify_mcq_generic(candidate, "A", tol)


def verify_c2(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    C2: Entanglement Witness
    Correct answer: A (-0.5)
    """
    return verify_mcq_generic(candidate, "A", tol)


def verify_c3(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    C3: Quantum Error Correction
    Correct answer: C (4 syndromes)
    """
    return verify_mcq_generic(candidate, "C", tol)


def verify_c4(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    C4: Variational Ansatz Design
    Correct answers: A (2 parameters) OR B (3 parameters)
    AMBIGUOUS: Question asks "minimum" but both are valid:
    - A: Mathematical minimum (2 params sufficient from |0⟩)
    - B: Standard Euler decomposition (3 params)
    """
    # Try both answers
    result_a = verify_mcq_generic(candidate, "A", tol)
    result_b = verify_mcq_generic(candidate, "B", tol)
    
    # Accept if either A or B
    if result_a["passed"] or result_b["passed"]:
        return {
            "passed": True,
            "correct": True,
            "expected_answer": "A or B",
            "extracted_answer": result_a["extracted_answer"],
            "errors": []
        }
    else:
        return {
            "passed": False,
            "correct": False,
            "expected_answer": "A or B",
            "extracted_answer": result_a["extracted_answer"],
            "errors": [f"Expected A or B, got {result_a['extracted_answer']}"]
        }


def verify_c5(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    C5: CHSH Quantum Advantage
    Correct answer: A (0.85)
    """
    return verify_mcq_generic(candidate, "A", tol)


# Derivation tasks (D1-D5)
def verify_d1(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    D1: Commutator Algebra
    Correct answer: B (2i[cos(θ)σ_y - sin(θ)σ_x])
    """
    return verify_mcq_generic(candidate, "B", tol)


def verify_d2(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    D2: Uncertainty Relations
    Correct answer: D (1 - constant)
    """
    return verify_mcq_generic(candidate, "D", tol)


def verify_d3(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    D3: Unitary Basis Transformations
    Correct answer: A (Hadamard gate)
    """
    return verify_mcq_generic(candidate, "A", tol)


def verify_d4(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    D4: Perturbation Theory Accuracy
    Correct answer: C (< 0.01%)
    """
    return verify_mcq_generic(candidate, "C", tol)


def verify_d5(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """
    D5: Entropy Maximization
    Correct answer: B (p = 1/2)
    """
    return verify_mcq_generic(candidate, "B", tol)
