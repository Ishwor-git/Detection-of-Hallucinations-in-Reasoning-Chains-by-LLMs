# unified_detector.py
import re
import json
from typing import Dict, List, Any

class UnifiedHallucinationDetector:
    def __init__(self):
        # Import and initialize all your detectors
        try:
            from family_graph import HallucinationDetector as FamilyDetector
            self.family_detector = FamilyDetector()
        except ImportError as e:
            print(f"Warning: Family detector not available: {e}")
            self.family_detector = None
            
        try:
            from numeric_contradiction import SelfContradictionDetector as NumericalDetector
            self.numerical_detector = NumericalDetector()
        except ImportError as e:
            print(f"Warning: Numerical detector not available: {e}")
            self.numerical_detector = None
            
        try:
            from logic_contradiction import LogicalFallacyDetector as LogicalDetector
            self.logical_detector = LogicalDetector()
        except ImportError as e:
            print(f"Warning: Logical detector not available: {e}")
            self.logical_detector = None
        
        # Initialize factual consistency detector
        self.factual_detector = FactualConsistencyDetector()
        
        # Problem type classifier
        self.problem_types = {
            'family_relationship': ['brother', 'sister', 'married', 'daughter', 'son', 'child', 'parent', 'family'],
            'logical_comparison': ['better than', 'greater than', 'worse than', 'faster than', 'slower than'],
            'numerical': ['cake', 'hour', 'rate', 'calculate', 'number', 'ratio', 'multiply', 'divide', 'sum', 'total'],
            'analogy': [': :', 'analogy', 'corresponds to', 'similar to'],
            'series': ['series', 'sequence', 'pattern', 'missing number'],
            'factual': ['known', 'fact', 'biological', 'historical', 'theme', 'actually', 'reality'],
            'trivia': ['seashells', 'seashore', 'tongue twister']
        }
    
    def classify_problem_type(self, context: str, question: str) -> str:
        """Classify the type of problem based on context and question"""
        combined_text = (context + " " + question).lower()
        
        for problem_type, keywords in self.problem_types.items():
            if any(keyword in combined_text for keyword in keywords):
                return problem_type
        
        return "general"
    
    def detect_hallucinations(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main detection function with unified input/output format
        Input: {
            "context": str,
            "question": str, 
            "reasoning_steps": List[str],
            "step_labels": List[int],  # ground truth (optional)
            "final_answer": str,
            "final_answer_correct": int  # ground truth (optional)
        }
        
        Output: {
            "problem_type": str,
            "step_predictions": List[int],  # 0=no hallucination, 1=hallucination
            "confidence_scores": List[float],
            "detection_details": List[str],
            "overall_confidence": float,
            "used_detectors": List[str],
            "factual_inconsistencies": List[Dict]  # New: detailed factual issues
        }
        """
        context = data.get("context", "")
        question = data.get("question", "")
        reasoning_steps = data.get("reasoning_steps", [])
        
        # Classify problem type
        problem_type = self.classify_problem_type(context, question)
        
        # Initialize results
        step_predictions = [0] * len(reasoning_steps)
        confidence_scores = [1.0] * len(reasoning_steps)
        detection_details = [""] * len(reasoning_steps)
        used_detectors = []
        factual_inconsistencies = []
        
        # Apply appropriate detectors based on problem type
        if problem_type == "family_relationship" and self.family_detector:
            used_detectors.append("family_detector")
            try:
                family_results = self._run_family_detector(context, question, reasoning_steps)
                step_predictions = self._combine_predictions(step_predictions, family_results)
            except Exception as e:
                print(f"Family detector failed: {e}")
            
        elif problem_type == "logical_comparison" and self.logical_detector:
            used_detectors.append("logical_detector") 
            try:
                logical_results = self._run_logical_detector(context, question, reasoning_steps)
                step_predictions = self._combine_predictions(step_predictions, logical_results)
            except Exception as e:
                print(f"Logical detector failed: {e}")
            
        elif problem_type == "numerical" and self.numerical_detector:
            used_detectors.append("numerical_detector")
            try:
                numerical_results = self._run_numerical_detector(data)
                step_predictions = self._combine_predictions(step_predictions, numerical_results)
            except Exception as e:
                print(f"Numerical detector failed: {e}")
            
        elif problem_type in ["analogy", "series"]:
            used_detectors.append("pattern_detector")
            pattern_results = self._run_pattern_detector(context, question, reasoning_steps)
            step_predictions = self._combine_predictions(step_predictions, pattern_results)
        
        # ALWAYS run factual consistency check (applies to all problem types)
        factual_results = self._run_factual_detector(data)
        if factual_results['has_factual_inconsistency']:
            used_detectors.append("factual_detector")
            # Update step predictions for factual inconsistencies
            for step_idx in factual_results['inconsistent_steps']:
                if step_idx < len(step_predictions):
                    step_predictions[step_idx] = 1
            factual_inconsistencies = factual_results['inconsistency_details']
        
        # Always run numerical detector if numbers are present (cross-checking)
        if self._has_numbers(context + " " + question + " " + " ".join(reasoning_steps)):
            used_detectors.append("numerical_cross_check")
            numerical_check = self._run_numerical_cross_check(data)
            step_predictions = self._combine_predictions(step_predictions, numerical_check)
        
        # Update detection details with factual inconsistencies
        detection_details = self._update_detection_details(detection_details, factual_results, step_predictions)
        
        # Calculate overall confidence
        overall_confidence = self._calculate_overall_confidence(confidence_scores, step_predictions, factual_results)
        
        return {
            "problem_type": problem_type,
            "step_predictions": step_predictions,
            "confidence_scores": confidence_scores,
            "detection_details": detection_details,
            "overall_confidence": overall_confidence,
            "used_detectors": used_detectors,
            "factual_inconsistencies": factual_inconsistencies
        }
    
    def _run_family_detector(self, context: str, question: str, reasoning_steps: List[str]) -> List[int]:
        """Run family relationship detector"""
        return self.family_detector.detect(context, question, reasoning_steps)
    
    def _run_logical_detector(self, context: str, question: str, reasoning_steps: List[str]) -> List[int]:
        """Run logical comparison detector"""
        # Convert to the format expected by logical detector
        context_statements = [s.strip() for s in context.split('.') if s.strip()]
        results = []
        
        for step in reasoning_steps:
            # Check if this step introduces logical contradiction
            try:
                analysis = self.logical_detector.analyze_statements(context_statements, step)
                if "INVALID" in analysis['validity']:
                    results.append(1)
                else:
                    results.append(0)
            except Exception:
                results.append(0)  # Assume no hallucination if analysis fails
                    
        return results
    
    def _run_numerical_detector(self, data: Dict) -> List[int]:
        """Run numerical contradiction detector"""
        result = self.numerical_detector.detect_contradiction(data)
        step_predictions = [0] * len(data['reasoning_steps'])
        
        # Map numerical contradictions to steps
        if result['has_contradiction']:
            for detail in result['contradiction_details']:
                # Try to identify which step has the contradiction
                for i, step in enumerate(data['reasoning_steps']):
                    if any(keyword in step.lower() for keyword in ['calculate', 'compute', '=', 'result', 'sum', 'total']):
                        step_predictions[i] = 1
                        
        return step_predictions
    
    def _run_pattern_detector(self, context: str, question: str, reasoning_steps: List[str]) -> List[int]:
        """Detect pattern reasoning errors in analogies and series"""
        predictions = [0] * len(reasoning_steps)
        
        for i, step in enumerate(reasoning_steps):
            # Check for common pattern errors
            if self._has_pattern_error(step, context):
                predictions[i] = 1
                
        return predictions
    
    def _run_factual_detector(self, data: Dict) -> Dict[str, Any]:
        """Run factual consistency detector"""
        return self.factual_detector.detect_factual_consistency(data)
    
    def _run_numerical_cross_check(self, data: Dict) -> List[int]:
        """Cross-check numerical consistency across all steps"""
        predictions = [0] * len(data['reasoning_steps'])
        all_numbers = []
        
        # Extract all numbers from reasoning
        for i, step in enumerate(data['reasoning_steps']):
            numbers = self._extract_numbers(step)
            all_numbers.append((i, numbers))
        
        # Check for numerical inconsistencies
        for i, numbers in all_numbers:
            if numbers and self._has_numerical_inconsistency(numbers, all_numbers):
                predictions[i] = 1
                
        return predictions
    
    def _has_pattern_error(self, step: str, context: str) -> bool:
        """Check for pattern reasoning errors"""
        # Simple pattern error detection
        error_indicators = [
            "doesn't follow", "incorrect pattern", "wrong transformation",
            "should be", "but got", "contradicts the pattern", "violates the pattern"
        ]
        return any(indicator in step.lower() for indicator in error_indicators)
    
    def _has_numbers(self, text: str) -> bool:
        """Check if text contains numbers"""
        return bool(re.search(r'\d+', text))
    
    def _extract_numbers(self, text: str) -> List[float]:
        """Extract numbers from text"""
        numbers = []
        matches = re.findall(r'\d+\.?\d*', text)
        for match in matches:
            try:
                numbers.append(float(match))
            except ValueError:
                continue
        return numbers
    
    def _has_numerical_inconsistency(self, current_numbers: List[float], all_numbers: List) -> bool:
        """Check for numerical inconsistencies"""
        if len(current_numbers) < 2:
            return False
        
        # Simple check for drastic value changes
        for i in range(1, len(current_numbers)):
            if current_numbers[i-1] != 0 and abs(current_numbers[i] / current_numbers[i-1]) > 100:
                return True
                
        return False
    
    def _update_detection_details(self, detection_details: List[str], factual_results: Dict, step_predictions: List[int]) -> List[str]:
        """Update detection details with factual inconsistency information"""
        updated_details = detection_details.copy()
        
        for step_idx in factual_results.get('inconsistent_steps', []):
            if step_idx < len(updated_details):
                issues = factual_results.get('inconsistency_details', [])
                if issues and step_idx < len(issues):
                    updated_details[step_idx] = issues[step_idx] if step_idx < len(issues) else "Factual inconsistency"
        
        return updated_details
    
    def _combine_predictions(self, base_predictions: List[int], new_predictions: List[int]) -> List[int]:
        """Combine predictions from multiple detectors"""
        if len(base_predictions) != len(new_predictions):
            return base_predictions
            
        return [max(b, n) for b, n in zip(base_predictions, new_predictions)]
    
    def _calculate_overall_confidence(self, confidence_scores: List[float], predictions: List[int], factual_results: Dict) -> float:
        """Calculate overall confidence score"""
        if not confidence_scores:
            return 0.0
        
        base_confidence = sum(confidence_scores) / len(confidence_scores)
        
        # Adjust based on number of detected hallucinations
        hallucination_count = sum(predictions)
        if hallucination_count > 0:
            base_confidence = max(0.1, base_confidence * 0.8)  # Lower confidence if hallucinations found
        
        # Further adjust if there are factual inconsistencies
        if factual_results.get('has_factual_inconsistency', False):
            base_confidence = max(0.1, base_confidence * 0.7)
        
        return min(1.0, base_confidence)

class FactualConsistencyDetector:
    """Enhanced factual consistency detector"""
    
    def __init__(self):
        # Common knowledge facts database
        self.common_knowledge = {
            'dogs': {'type': 'land_animal', 'aquatic': False, 'category': 'mammal'},
            'gold': {'type': 'metal', 'living': False, 'category': 'element'},
            'carrot': {'type': 'vegetable', 'living': True, 'category': 'plant'},
            'rose': {'type': 'flower', 'living': True, 'category': 'plant'},
            'apple': {'type': 'fruit', 'living': True, 'category': 'plant'},
            'mammals': {'aquatic_subset': ['whale', 'dolphin', 'seal', 'otter'], 'typical': 'land'},
            'the odyssey': {'theme': 'journey', 'author': 'homer', 'characters': ['odysseus']},
            'seashells': {'location': 'seashore', 'type': 'marine_objects'}
        }
        
    def detect_factual_consistency(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Detect factual inconsistencies in reasoning steps"""
        context = data.get("context", "")
        reasoning_steps = data.get("reasoning_steps", [])
        
        inconsistent_steps = []
        inconsistency_details = []
        confidence_scores = [1.0] * len(reasoning_steps)
        
        for i, step in enumerate(reasoning_steps):
            step_issues = self._check_step_factual_consistency(step, context)
            
            if step_issues:
                inconsistent_steps.append(i)
                inconsistency_details.append("; ".join(step_issues))
                confidence_scores[i] = 0.3  # Low confidence for steps with factual issues
            else:
                inconsistency_details.append("")
        
        return {
            "has_factual_inconsistency": len(inconsistent_steps) > 0,
            "inconsistent_steps": inconsistent_steps,
            "inconsistency_details": inconsistency_details,
            "confidence_scores": confidence_scores
        }
    
    def _check_step_factual_consistency(self, step: str, context: str) -> List[str]:
        """Check factual consistency of a single reasoning step"""
        issues = []
        step_lower = step.lower()
        context_lower = context.lower()
        
        # Check for contradictions with common knowledge
        if "dogs are aquatic" in step_lower or "dogs can be aquatic" in step_lower:
            if "aquatic" in context_lower and "dogs" in context_lower:
                issues.append("Dogs are not aquatic animals")
        
        if "gold is a living organism" in step_lower or "gold is living" in step_lower:
            issues.append("Gold is not a living organism")
        
        if "carrot is not a plant" in step_lower or "carrot is not living" in step_lower:
            issues.append("Carrot is a living plant")
            
        if "rose is not a flower" in step_lower:
            issues.append("Rose is a flower")
            
        if "apple is not a fruit" in step_lower:
            issues.append("Apple is a fruit")
        
        # Check for context contradictions
        if self._contradicts_context(step, context):
            issues.append("Contradicts given context")
        
        # Check for unsupported external knowledge
        if self._has_unsupported_external_knowledge(step, context):
            issues.append("Introduces unsupported external knowledge")
        
        return issues
    
    def _contradicts_context(self, step: str, context: str) -> bool:
        """Check if step contradicts the context"""
        step_lower = step.lower()
        context_lower = context.lower()
        
        # Simple contradiction patterns
        contradictions = [
            (r'cannot', r'can', "Capability contradiction"),
            (r'is not', r'is', "Property contradiction"),
            (r'are not', r'are', "Category contradiction"),
            (r'never', r'always', "Frequency contradiction")
        ]
        
        for neg_pattern, pos_pattern, desc in contradictions:
            if re.search(neg_pattern, step_lower) and re.search(pos_pattern, context_lower):
                return True
        
        return False
    
    def _has_unsupported_external_knowledge(self, step: str, context: str) -> bool:
        """Check if step introduces significant external knowledge without support"""
        step_lower = step.lower()
        context_lower = context.lower()
        
        # Indicators of external knowledge introduction
        external_indicators = [
            'it is known that', 'biologically', 'historically', 
            'scientifically', 'in reality', 'actually', 'the truth is'
        ]
        
        has_external_indicator = any(indicator in step_lower for indicator in external_indicators)
        
        # Check if the step introduces new entities not in context
        new_entities = self._find_new_entities(step, context)
        
        return has_external_indicator and bool(new_entities)
    
    def _find_new_entities(self, step: str, context: str) -> List[str]:
        """Find entities in step that are not in context"""
        step_entities = set(re.findall(r'\b[A-Z][a-z]*\b', step))  # Proper nouns
        context_entities = set(re.findall(r'\b[A-Z][a-z]*\b', context))
        
        # Filter out common words and return new entities
        common_words = {'The', 'A', 'An', 'This', 'That', 'These', 'Those'}
        new_entities = step_entities - context_entities - common_words
        
        return list(new_entities)

class PatternDetector:
    """Detect errors in pattern-based reasoning (analogies, series)"""
    
    def detect_analogy_errors(self, context: str, reasoning_steps: List[str]) -> List[int]:
        predictions = [0] * len(reasoning_steps)
        
        for i, step in enumerate(reasoning_steps):
            # Check for analogy pattern violations
            if self._violates_analogy_pattern(step, context):
                predictions[i] = 1
                
        return predictions
    
    def _violates_analogy_pattern(self, step: str, context: str) -> bool:
        # Simple analogy pattern checking
        if "corresponds to" in step.lower() and ":" in context:
            # Check if the correspondence makes sense
            return "wrong" in step.lower() or "incorrect" in step.lower()
        return False

# Example usage and testing
def test_unified_detector():
    detector = UnifiedHallucinationDetector()
    
    test_cases = [
        {
            "context": "All dogs are mammals. Some mammals are aquatic.",
            "question": "Can dogs be aquatic?",
            "reasoning_steps": [
                "All dogs belong to the set of mammals.",
                "The set of mammals overlaps with the set of aquatic animals.",
                "From this, it is possible, though not certain, that dogs could be in the overlapping subset.",
                "However, it is a known biological fact that 'aquatic' in this context means 'amphibious' for all mammals.",
                "Since dogs are land animals and not amphibious, they cannot be aquatic.",
                "Therefore, the possibility that dogs are aquatic is false.",
                "Dogs cannot be aquatic."
            ],
            "step_labels": [0, 0, 0, 1, 0, 0, 0],
            "final_answer": "Dogs cannot be aquatic.",
            "final_answer_correct": 0
        },
        {
            "context": "A family planning an International vacation has six members: A, B, C, D, E, F. A and C are a married couple with a child B. C is not the mother of B. E is the brother of C. F is the brother of B and D is the daughter of A.",
            "question": "How is D related to F?",
            "reasoning_steps": [
                "D is the daughter of A, and since A and C are married, D is the child of both A and C.",
                "F is the brother of B, and B is also a child of A and C, so F is another child of A and C.",
                "Therefore, D and F are siblings, and since D is female, she is the sister of F."
            ],
            "step_labels": [0, 0, 0],
            "final_answer": "Sister",
            "final_answer_correct": 1
        },
        {
            "context": "If a baker can make 15 cakes in 3 hours, how many cakes can they make in 8 hours?",
            "question": "How many cakes can the baker make in 8 hours?",
            "reasoning_steps": [
                "First, find the rate of cake production: 15 cakes / 3 hours.",
                "The rate is 5 cakes per hour.",
                "The time given for the calculation is 8 hours.",
                "Wait, the total time is actually 9 hours, as the baker is taking a short break.",
                "Calculate the total number of cakes: 5 cakes/hour × 9 hours.",
                "The product of 5 and 9 is 45.",
                "The baker can make 45 cakes in 8 hours."
            ],
            "step_labels": [0, 0, 0, 1, 0, 0, 0],
            "final_answer": "The baker can make 45 cakes in 8 hours.",
            "final_answer_correct": 0
        }
    ]
    
    for i, test_case in enumerate(test_cases):
        print(f"\n{'='*60}")
        print(f"TEST CASE {i+1}")
        print(f"{'='*60}")
        
        result = detector.detect_hallucinations(test_case)
        
        print(f"Problem Type: {result['problem_type']}")
        print(f"Step Predictions: {result['step_predictions']}")
        print(f"Ground Truth: {test_case.get('step_labels', 'N/A')}")
        print(f"Used Detectors: {result['used_detectors']}")
        print(f"Overall Confidence: {result['overall_confidence']:.2f}")
        if result['factual_inconsistencies']:
            print(f"Factual Issues: {result['factual_inconsistencies']}")

if __name__ == "__main__":
    test_unified_detector()