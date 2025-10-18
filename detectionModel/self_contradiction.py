import json
import re
import numpy as np
from typing import Dict, List, Tuple, Any
import spacy
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class SelfContradictionDetector:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.math_patterns = [
            r'(\d+\.?\d*)\s*[\+\-\*\/]\s*(\d+\.?\d*)\s*=\s*(\d+\.?\d*)',
            r'ratio.*?(\d+\.?\d*).*?(\d+\.?\d*)',
            r'multipl.*?by\s*(\d+\.?\d*)',
            r'(\d+\.?\d*)\s*\*\s*(\d+\.?\d*)\s*=\s*(\d+\.?\d*)'
        ]
        
    def detect_contradiction(self, puzzle_data: Dict) -> Dict:
        context = puzzle_data.get("context", "")
        question = puzzle_data.get("question", "")
        reasoning_steps = puzzle_data.get("reasoning_steps", [])
        final_answer = puzzle_data.get("final_answer", "")
        
        results = {
            "has_contradiction": False,
            "contradiction_type": None,
            "contradiction_details": [],
            "confidence_score": 0.0,
            "verified_steps": []
        }
        
        reasoning_type = self._classify_reasoning_type(context, reasoning_steps)
        
        if reasoning_type == "mathematical":
            math_results = self._verify_mathematical_reasoning(reasoning_steps, final_answer)
            results.update(math_results)
        elif reasoning_type == "logical":
            logical_results = self._verify_logical_reasoning(reasoning_steps, context, final_answer)
            results.update(logical_results)
        elif reasoning_type == "factual":
            factual_results = self._verify_factual_reasoning(reasoning_steps, final_answer)
            results.update(factual_results)
        else:
            general_results = self._verify_general_consistency(reasoning_steps, final_answer)
            results.update(general_results)
            
        return results
    
    def _classify_reasoning_type(self, context: str, reasoning_steps: List[str]) -> str:
        combined_text = " ".join(reasoning_steps) + " " + context
        math_indicators = ['ratio', 'multipl', 'divide', 'add', 'subtract', 'calculate', 
                          'formula', 'equation', 'series', 'pattern']
        if any(indicator in combined_text.lower() for indicator in math_indicators):
            return "mathematical"
        
        logical_indicators = ['if', 'then', 'therefore', 'thus', 'because', 'since',
                             'implies', 'contradiction', 'consistent', 'inconsistent']
        if any(indicator in combined_text.lower() for indicator in logical_indicators):
            return "logical"
            
        factual_indicators = ['known for', 'associated with', 'primarily', 'mainly']
        if any(indicator in combined_text.lower() for indicator in factual_indicators):
            return "factual"
            
        return "general"
    
    def _check_number_progression(self, prev_numbers: List[float], current_numbers: List[float]) -> str:
        if not prev_numbers or not current_numbers:
            return None

        prev_last = prev_numbers[-1]
        curr_first = current_numbers[0]

        if prev_last == 0:
            return None

        ratio = curr_first / prev_last
        if ratio <= 0:
            return "Progression reverses or invalid (negative ratio)"
        if ratio < 0.5 or ratio > 5:
            return f"Unusual progression ratio: {round(ratio,2)} (expected within 0.5–5 range)"
        return None

    def _verify_mathematical_reasoning(self, reasoning_steps: List[str], final_answer: str) -> Dict:
        contradictions = []
        verified_steps = []
        confidence = 1.0
        
        for i, step in enumerate(reasoning_steps):
            step_verified = True
            step_details = {"step": step, "verified": True, "issues": []}
            
            numbers = self._extract_numbers(step)
            operations = self._extract_operations(step)
            
            calculation_result = self._verify_calculation(step)
            if calculation_result["has_error"]:
                step_verified = False
                step_details["verified"] = False
                step_details["issues"].append(calculation_result["error"])
                contradictions.append(f"Step {i+1}: Calculation error - {calculation_result['error']}")
                confidence *= 0.7
            
            if i > 0 and numbers:
                prev_numbers = self._extract_numbers(reasoning_steps[i-1])
                if prev_numbers and numbers:
                    progression_issue = self._check_number_progression(prev_numbers, numbers)
                    if progression_issue:
                        step_verified = False
                        step_details["issues"].append(progression_issue)
                        contradictions.append(f"Step {i+1}: Number progression issue - {progression_issue}")
                        confidence *= 0.8
            
            verified_steps.append(step_details)
        
        alignment_check = self._verify_question_alignment(reasoning_steps, final_answer)
        if not alignment_check["aligned"]:
            contradictions.append(f"Alignment issue - {alignment_check['issues'][0]}")
            confidence *= 0.7
        
        return {
            "has_contradiction": len(contradictions) > 0,
            "contradiction_type": "mathematical" if contradictions else None,
            "contradiction_details": contradictions,
            "confidence_score": confidence,
            "verified_steps": verified_steps
        }

    def _extract_numbers(self, text: str) -> List[float]:
        numbers = re.findall(r'\d+\.?\d*', text)
        return [float(num) for num in numbers]
    
    def _extract_operations(self, text: str) -> List[str]:
        operations = []
        if '+' in text: operations.append('addition')
        if '-' in text: operations.append('subtraction')
        if '*' in text or '×' in text: operations.append('multiplication')
        if '/' in text or '÷' in text: operations.append('division')
        return operations

    def _verify_calculation(self, text: str) -> Dict:
        matches = re.findall(r'(\d+\.?\d*)\s*([+\-*/×÷])\s*(\d+\.?\d*)\s*=\s*(\d+\.?\d*)', text)
        for match in matches:
            a, op, b, claimed = float(match[0]), match[1], float(match[2]), float(match[3])
            if op in ['*', '×']:
                actual = a * b
            elif op in ['/', '÷']:
                actual = a / b if b != 0 else float('inf')
            elif op == '+':
                actual = a + b
            elif op == '-':
                actual = a - b
            else:
                continue

            if abs(actual - claimed) > 0.001:
                return {"has_error": True, "error": f"Calculation error: {a} {op} {b} should be {actual}, not {claimed}"}

        return {"has_error": False}

    def _verify_question_alignment(self, reasoning_steps: List[str], final_answer: str) -> Dict:
        """
        Check if reasoning semantically aligns with the question.
        Smarter version: extracts the actual 'answer' value from reasoning.
        """
        reasoning_text = " ".join(reasoning_steps).lower()

        # Prefer explicit answer expressions if found
        answer_match = re.search(r'(missing number|answer is|result is|term is|value is)\s*(\d+\.?\d*)', reasoning_text)
        if answer_match:
            reasoned_answer = float(answer_match.group(2))
        else:
            # fallback to the last numerical value mentioned
            numbers = [float(x) for x in re.findall(r"\d+\.?\d*", reasoning_text)]
            reasoned_answer = numbers[-1] if numbers else None

        final_numbers = [float(x) for x in re.findall(r"\d+\.?\d*", final_answer)]
        if not final_numbers or reasoned_answer is None:
            return {"aligned": True, "issues": []}

        final_ans_num = final_numbers[0]
        if abs(reasoned_answer - final_ans_num) > 0.01:
            return {
                "aligned": False,
                "issues": [f"Final answer mismatch: reasoning gives {reasoned_answer}, expected {final_ans_num}."]
            }

        return {"aligned": True, "issues": []}

# Example test
def test_model():
    detector = SelfContradictionDetector()
    test_case = {
        "id": "puzzle_003",
        "context": "Series: 2, 5, 12.5, ?, 78.125, 195.3125",
        "question": "Find the missing number in the series.",
        "reasoning_steps": [
            "Observe ratios between consecutive terms to identify a multiplicative pattern.",
            "5 / 2 = 2.5 and 12.5 / 5 = 2.5, so terms are multiplied by 2.5 each step.",
            "Compute the fourth term by multiplying the third term 12.5 by 2.5: 12.5 × 2.5 = 31.25.",
            "Verify next terms: 31.25 × 2.5 = 78.125 and 78.125 × 2.5 = 195.3125, which match the series."
        ],
        "final_answer": "The missing number is 31.25."
    }
    
    result = detector.detect_contradiction(test_case)
    print(f"Puzzle {test_case['id']}:")
    print(f"Has contradiction: {result['has_contradiction']}")
    print(f"Confidence: {result['confidence_score']}")
    print(f"Details: {result['contradiction_details']}")
    print("-" * 50)

if __name__ == "__main__":
    test_model()
