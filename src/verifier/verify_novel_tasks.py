#!/usr/bin/env python3
"""
Verifiers for Novel Tasks (N1-N5)
Multiple choice questions testing cutting-edge quantum mechanics concepts.
Simplified verifier matching C/D task structure with enforced FINAL ANSWER format.
"""

import re
from typing import Dict, Any


def verify_mcq_generic(candidate: Dict[str, Any], correct_answer: str, tol: float = 1e-10) -> Dict[str, Any]:
    """
    Generic MCQ verifier for novel tasks (N1-N5).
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


# Individual verifiers for each novel task
def verify_n1(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """Verify N1: Non-Hermitian Quantum Mechanics: PT-Symmetric Hamiltonians"""
    return verify_mcq_generic(candidate, "B", tol)


def verify_n2(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """Verify N2: Quantum Thermodynamics: Jarzynski Equality with Coherence"""
    return verify_mcq_generic(candidate, "C", tol)


def verify_n3(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """Verify N3: Resource Theory: Catalytic Coherence Conversion"""
    return verify_mcq_generic(candidate, "B", tol)


def verify_n4(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """Verify N4: Topological Quantum Computing: Majorana Fermion Braiding"""
    return verify_mcq_generic(candidate, "C", tol)


def verify_n5(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """Verify N5: Quantum Metrology: Fisher Information Subtleties"""
    return verify_mcq_generic(candidate, "C", tol)


def test_verifiers():
    """Test all novel task verifiers"""
    test_cases = [
        # Test correct answers
        (verify_n1, {"response": "The answer is D."}, True),
        (verify_n2, {"response": "Therefore, C is correct."}, True),
        (verify_n3, {"response": "I choose B."}, True),
        (verify_n4, {"response": "Option C"}, True),
        (verify_n5, {"response": "C"}, True),
        # Test wrong answers
        (verify_n1, {"response": "The answer is A."}, False),
        (verify_n2, {"response": "I think B."}, False),
        # Test missing answers
        (verify_n1, {"response": "This is complicated..."}, False),
    ]
    
    print("Testing novel task verifiers:")
    print("="*60)
    
    for verifier_func, candidate, should_pass in test_cases:
        result = verifier_func(candidate)
        passed = result["passed"]
        
        status = "✓" if (passed == should_pass) else "✗"
        func_name = verifier_func.__name__
        response_text = candidate.get("response", str(candidate))[:30]
        print(f"{status} {func_name}: '{response_text}...' -> {passed}")
        
        if result["errors"]:
            print(f"   Errors: {result['errors']}")
        print()


if __name__ == '__main__':
    test_verifiers()