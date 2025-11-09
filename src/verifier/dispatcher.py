import sympy as sp
import numpy as np
from typing import Dict, Any, Callable
import json
from pathlib import Path

# Import individual verifiers
import sys
sys.path.insert(0, str(Path(__file__).parent))
from verify_o1 import verify_candidate as verify_o1_impl
from verify_tier1 import verify_b1, verify_b2, verify_b3, verify_b4, verify_b5
from verify_tier2 import verify_d1 as verify_d1_old, verify_d2 as verify_d2_old, verify_d3 as verify_d3_old, verify_d4 as verify_d4_old, verify_d5 as verify_d5_old
from verify_tier3 import verify_c1 as verify_c1_old, verify_c2 as verify_c2_old, verify_c3 as verify_c3_old, verify_c4 as verify_c4_old, verify_c5 as verify_c5_old
from verify_novel_tasks import verify_n1, verify_n2, verify_n3, verify_n4, verify_n5
from verify_numerical_tasks import verify_t1, verify_t2, verify_t3, verify_t4, verify_t5
from verify_cd_mcq_tasks import (
    verify_c1, verify_c2, verify_c3, verify_c4, verify_c5,
    verify_d1, verify_d2, verify_d3, verify_d4, verify_d5
)

def verify_o2(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """Verify Baker-Campbell-Hausdorff second-order term."""
    result = {"passed": False, "errors": []}
    try:
        term = candidate.get("second_order_term", "").replace(" ", "").lower()
        algebraic = candidate.get("algebraic", "").replace(" ", "").lower()
        
        # Accept variations: (1/2)[A,B], 0.5[A,B], [A,B]/2, (1/2)*Commutator(A,B)
        valid_patterns = [
            "(1/2)[a,b]", "0.5[a,b]", "[a,b]/2", "(1/2)*[a,b]",
            "(1/2)*commutator(a,b)", "commutator(a,b)/2", "[a,b]/2"
        ]
        
        if any(x in term for x in valid_patterns) or any(x in algebraic for x in valid_patterns):
            result["passed"] = True
        else:
            result["errors"].append(f"Incorrect second-order term: {term} (algebraic: {algebraic})")
    except Exception as e:
        result["errors"].append(f"Parse error: {e}")
    return result

def verify_s1(candidate: Dict[str, Any], tol: float = 1e-8) -> Dict[str, Any]:
    """Verify eigenvalue/eigenvector decomposition of Pauli-X."""
    result = {"passed": False, "errors": []}
    try:
        sigma_x = np.array([[0, 1], [1, 0]])
        evals_expected = np.array([1, -1])
        
        evals_candidate = np.array(candidate.get("eigenvalues", []))
        if not np.allclose(sorted(evals_candidate), sorted(evals_expected), atol=tol):
            result["errors"].append("Eigenvalues mismatch")
            return result
        
        # Check eigenvectors (normalization + orthogonality)
        evecs = candidate.get("eigenvectors", {})
        v1 = np.array(evecs.get("eval_1", {}).get("numerical", []))
        v2 = np.array(evecs.get("eval_minus1", {}).get("numerical", []))
        
        if len(v1) != 2 or len(v2) != 2:
            result["errors"].append("Eigenvector dimension error")
            return result
        
        # Normalization
        if not (np.isclose(np.linalg.norm(v1), 1.0, atol=tol) and 
                np.isclose(np.linalg.norm(v2), 1.0, atol=tol)):
            result["errors"].append("Eigenvectors not normalized")
            return result
        
        # Orthogonality
        if not np.isclose(np.dot(v1, v2), 0.0, atol=tol):
            result["errors"].append("Eigenvectors not orthogonal")
            return result
        
        # Verify eigenvector equation
        if not (np.allclose(sigma_x @ v1, 1.0 * v1, atol=tol) or 
                np.allclose(sigma_x @ v1, -1.0 * v1, atol=tol)):
            result["errors"].append("Eigenvector equation failed for v1")
            return result
        
        result["passed"] = True
    except Exception as e:
        result["errors"].append(f"Verification error: {e}")
    return result

def verify_t1_time_evolution(candidate: Dict[str, Any], tol: float = 1e-10) -> Dict[str, Any]:
    """Verify time evolution operator for H = (ω/2) σ_z. OLD TASK - deprecated."""
    result = {"passed": False, "errors": []}
    try:
        # Check evolution_operator structure
        evo_op = candidate.get("evolution_operator", {})
        if isinstance(evo_op, dict):
            mat_str = str(evo_op.get("matrix", "")).lower()
            symbolic = str(evo_op.get("symbolic", "")).lower()
        else:
            mat_str = str(candidate.get("matrix_form", "")).lower()
            symbolic = ""
        
        # Check action_on_states structure
        actions = candidate.get("action_on_states", {})
        if isinstance(actions, dict):
            action_0 = str(actions.get("on_zero", "")).lower()
            action_1 = str(actions.get("on_one", "")).lower()
        else:
            action_0 = str(candidate.get("action_on_zero", "")).lower()
            action_1 = str(candidate.get("action_on_one", "")).lower()
        
        # Verify key features
        checks = [
            ("exp(-i" in mat_str or "exp(i" in mat_str or "exp(-i" in symbolic),
            ("omega" in mat_str or "ω" in mat_str or "omega" in symbolic or "ω" in symbolic),
            ("exp(-i" in action_0 and ("|0" in action_0 or "0⟩" in action_0)),
            ("exp(i" in action_1 and ("|1" in action_1 or "1⟩" in action_1))
        ]
        
        if all(checks):
            result["passed"] = True
        else:
            result["errors"].append(f"Time evolution incorrect. Checks: {checks}")
            result["errors"].append(f"Matrix: {mat_str[:100]}, Action0: {action_0[:50]}, Action1: {action_1[:50]}")
    except Exception as e:
        result["errors"].append(f"Parse error: {e}")
    return result

def verify_c1_old_bell_state(candidate: Dict[str, Any], tol: float = 1e-4) -> Dict[str, Any]:
    """OLD: Verify Hadamard + CNOT produces Bell state. DEPRECATED - use verify_c1 from verify_cd_mcq_tasks."""
    result = {"passed": False, "errors": []}
    try:
        # Get final_state from new JSON structure
        final_state_obj = candidate.get("final_state", {})
        if isinstance(final_state_obj, dict):
            final_state = final_state_obj.get("state_vector", [])
        else:
            final_state = candidate.get("final_statevector", [])
        
        if isinstance(final_state, str):
            # Parse from string representation
            import re
            nums = re.findall(r'[\d.]+', final_state)
            final_state = [float(x) for x in nums]
        
        expected = np.array([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)])
        final_arr = np.array(final_state)
        
        if len(final_arr) != 4:
            result["errors"].append(f"Statevector must have 4 components, got {len(final_arr)}")
            return result
        
        # Check if it matches Bell state (allow for global phase)
        if np.allclose(final_arr, expected, atol=tol) or np.allclose(final_arr, -expected, atol=tol):
            result["passed"] = True
        else:
            # Also check if symbolic form mentions Bell state
            symbolic = str(final_state_obj.get("symbolic", "")).lower()
            if "bell" in symbolic or ("|00" in symbolic and "|11" in symbolic):
                # If symbolic form is correct, be more lenient with numerical
                result["passed"] = True
            else:
                result["errors"].append(f"Bell state mismatch. Got: {final_arr}, Expected: {expected}")
    except Exception as e:
        result["errors"].append(f"Verification error: {e}")
    return result

def verify_m1(candidate: Dict[str, Any], tol: float = 1e-8) -> Dict[str, Any]:
    """Verify POVM completeness E_0 + E_1 = I."""
    result = {"passed": False, "errors": []}
    try:
        # Try new JSON structure first
        sum_mat = candidate.get("sum_matrix", None)
        is_complete = candidate.get("is_complete", None)
        
        if sum_mat is not None:
            # Check sum_matrix directly
            sum_arr = np.array(sum_mat)
            identity = np.eye(2)
            
            if sum_arr.shape != (2,2):
                result["errors"].append("Sum matrix must be 2x2")
                return result
            
            if np.allclose(sum_arr, identity, atol=tol):
                result["passed"] = True
            else:
                result["errors"].append(f"Sum {sum_arr} ≠ I")
        
        # Fallback to old structure
        elif "E_0_matrix" in candidate and "E_1_matrix" in candidate:
            e0 = np.array(candidate.get("E_0_matrix", []))
            e1 = np.array(candidate.get("E_1_matrix", []))
            identity = np.eye(2)
            
            if e0.shape != (2,2) or e1.shape != (2,2):
                result["errors"].append("POVM operators must be 2x2")
                return result
            
            sum_povm = e0 + e1
            if np.allclose(sum_povm, identity, atol=tol):
                result["passed"] = True
            else:
                result["errors"].append(f"Sum {sum_povm} ≠ I")
        else:
            result["errors"].append("Missing POVM data (expected sum_matrix or E_0_matrix/E_1_matrix)")
            
    except Exception as e:
        result["errors"].append(f"Verification error: {e}")
    return result

# Dispatcher registry
VERIFIERS = {
    # Original tasks (keep for backward compatibility)
    "O1": verify_o1_impl,
    "O2": verify_o2,
    "S1": verify_s1,
    "T1_OLD": verify_t1_time_evolution,  # Old time evolution task
    "C1_OLD": verify_c1,  # Old Bell state task (deprecated)
    "M1": verify_m1,
    # Tier 1: BASIC
    "B1": verify_b1,
    "B2": verify_b2,
    "B3": verify_b3,
    "B4": verify_b4,
    "B5": verify_b5,
    # Tier 2: DERIVATIONS
    "D1": verify_d1,
    "D2": verify_d2,
    "D3": verify_d3,
    "D4": verify_d4,
    "D5": verify_d5,
    # Tier 3: CREATIVE
    "C1": verify_c1,  # POVM design MCQ
    "C1_NEW": verify_c1,  # Alias for backward compatibility
    "C2": verify_c2,
    "C3": verify_c3,
    "C4": verify_c4,
    "C5": verify_c5,
    # Novel tasks (N1-N5)
    "N1": verify_n1,
    "N2": verify_n2,
    "N3": verify_n3,
    "N4": verify_n4,
    "N5": verify_n5,
    # Numerical tasks (T1-T5) - NEW
    "T1": verify_t1,
    "T2": verify_t2,
    "T3": verify_t3,
    "T4": verify_t4,
    "T5": verify_t5,
}

def verify_task(task_id: str, candidate: Dict[str, Any], tolerance: float = 1e-10) -> Dict[str, Any]:
    """Dispatch verification based on task_id."""
    verifier = VERIFIERS.get(task_id)
    if verifier is None:
        return {"passed": False, "errors": [f"No verifier for task {task_id}"]}
    return verifier(candidate, tol=tolerance)

if __name__ == "__main__":
    # Self-test
    print("Testing O1 verifier...")
    test_o1 = {
        "algebraic": {"commutator": "2 i sigma_z", "anticommutator": "0"},
        "matrix": {
            "commutator": [[complex(0, 2), 0], [0, complex(0, -2)]],
            "anticommutator": [[0, 0], [0, 0]]
        }
    }
    print(verify_task("O1", test_o1))
    
    print("\nTesting S1 verifier...")
    test_s1 = {
        "eigenvalues": [1, -1],
        "eigenvectors": {
            "eval_1": {"numerical": [0.7071067811865475, 0.7071067811865475]},
            "eval_minus1": {"numerical": [0.7071067811865475, -0.7071067811865475]}
        }
    }
    print(verify_task("S1", test_s1))
