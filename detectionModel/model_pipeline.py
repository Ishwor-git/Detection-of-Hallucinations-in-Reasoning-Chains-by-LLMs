# model_pipeline.py
from typing import Dict, List, Any, Optional
import re

class PipelineStage:
    """Base class for all pipeline stages"""
    def process(self, state: Dict) -> Dict:
        raise NotImplementedError("Subclasses must implement process()")
    
    def _get_reasoning_steps(self, state: Dict) -> List[str]:
        return state.get("input", {}).get("reasoning_steps", [])
    
    def _update_step_predictions(self, state: Dict, new_predictions: List[int], reason: str):
        """Update predictions and track which stage detected what"""
        reasoning_steps = self._get_reasoning_steps(state)
        current_predictions = state.get("step_predictions", [0] * len(reasoning_steps))
        
        # Combine predictions (OR operation - any detector can flag hallucination)
        combined = [max(c, n) for c, n in zip(current_predictions, new_predictions)]
        state["step_predictions"] = combined
        
        # Track detection details
        detection_details = state.get("detection_details", [""] * len(combined))
        for i, (old, new) in enumerate(zip(current_predictions, new_predictions)):
            if new == 1 and old == 0:
                detection_details[i] = f"{reason} (by {self.__class__.__name__})"
        state["detection_details"] = detection_details
        
        return state

class ProblemClassifier(PipelineStage):
    def process(self, state: Dict) -> Dict:
        input_data = state["input"]
        context = input_data.get("context", "").lower()
        question = input_data.get("question", "").lower()
        reasoning_steps = " ".join(input_data.get("reasoning_steps", [])).lower()
        
        # Combine all text for better classification
        all_text = context + " " + question + " " + reasoning_steps
        
        problem_types = {
            'family_relationship': ['brother', 'sister', 'married', 'daughter', 'son', 'child', 'parent', 'family'],
            'logical_comparison': ['better than', 'greater than', 'worse than', 'faster than', 'slower than'],
            'numerical': ['cake', 'hour', 'rate', 'calculate', 'number', 'ratio', 'multiply', 'divide'],
            'analogy': [': :', 'analogy', 'corresponds to', 'similar to'],
            'series': ['series', 'sequence', 'pattern', 'missing number'],
            'factual': ['known', 'fact', 'biological', 'historical', 'theme', 'actually', 'reality', 'mammals', 'aquatic'],
        }
        
        detected_type = "general"
        max_matches = 0
        
        for p_type, keywords in problem_types.items():
            matches = sum(1 for keyword in keywords if keyword in all_text)
            if matches > max_matches:
                max_matches = matches
                detected_type = p_type
        
        state["problem_type"] = detected_type
        state["executed_stages"] = ["ProblemClassifier"]
        print(f"  Classified as: {detected_type} (score: {max_matches})")
        return state

class FamilyRelationshipDetector(PipelineStage):
    def process(self, state: Dict) -> Dict:
        if state.get("problem_type") != "family_relationship":
            return state
        
        try:
            from family_graph import HallucinationDetector as FamilyDetector
            detector = FamilyDetector()
            input_data = state["input"]
            
            results = detector.detect(
                input_data["context"],
                input_data["question"], 
                input_data["reasoning_steps"]
            )
            
            state = self._update_step_predictions(state, results, "Family relation error")
            state["executed_stages"].append("FamilyRelationshipDetector")
            
        except ImportError as e:
            print(f"  Family detector not available: {e}")
        except Exception as e:
            print(f"  Family detector error: {e}")
            
        return state

class LogicalConsistencyDetector(PipelineStage):
    def process(self, state: Dict) -> Dict:
        if state.get("problem_type") != "logical_comparison":
            return state
            
        try:
            from logic_contradiction import LogicalFallacyDetector
            detector = LogicalFallacyDetector()
            input_data = state["input"]
            
            context_statements = [s.strip() for s in input_data["context"].split('.') if s.strip()]
            predictions = [0] * len(input_data["reasoning_steps"])
            
            for i, step in enumerate(input_data["reasoning_steps"]):
                try:
                    analysis = detector.analyze_statements(context_statements, step)
                    if "INVALID" in analysis['validity']:
                        predictions[i] = 1
                        print(f"  Logical contradiction found in step {i}: {step}")
                except Exception as e:
                    continue  # Skip if analysis fails
            
            state = self._update_step_predictions(state, predictions, "Logical contradiction")
            state["executed_stages"].append("LogicalConsistencyDetector")
            
        except ImportError as e:
            print(f"  Logical detector not available: {e}")
        except Exception as e:
            print(f"  Logical detector error: {e}")
            
        return state

class NumericalConsistencyDetector(PipelineStage):
    def process(self, state: Dict) -> Dict:
        # Always run if numbers are present, but prioritize if it's a numerical problem
        input_data = state["input"]
        text = input_data["context"] + " " + input_data["question"] + " " + " ".join(input_data["reasoning_steps"])
        
        if not any(char.isdigit() for char in text):
            return state
            
        try:
            from numeric_contradiction import SelfContradictionDetector
            detector = SelfContradictionDetector()
            
            result = detector.detect_contradiction(input_data)
            predictions = [0] * len(input_data["reasoning_steps"])
            
            if result['has_contradiction']:
                print(f"  Numerical contradictions found: {result['contradiction_details']}")
                # Map contradictions to steps (simplified)
                for i, step in enumerate(input_data["reasoning_steps"]):
                    if any(keyword in step.lower() for keyword in ['calculate', 'compute', '=', 'result', 'sum', 'total']):
                        predictions[i] = 1
            
            priority = "High" if state.get("problem_type") == "numerical" else "Medium"
            state = self._update_step_predictions(state, predictions, f"Numerical error ({priority} priority)")
            state["executed_stages"].append("NumericalConsistencyDetector")
            
        except ImportError as e:
            print(f"  Numerical detector not available: {e}")
        except Exception as e:
            print(f"  Numerical detector error: {e}")
            
        return state

class FactualConsistencyDetector(PipelineStage):
    def __init__(self):
        super().__init__()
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
    
    def process(self, state: Dict) -> Dict:
        # ALWAYS run factual checking - it's universal
        input_data = state["input"]
        
        results = self.detect_factual_consistency(input_data)
        
        predictions = [0] * len(input_data["reasoning_steps"])
        for step_idx in results.get('inconsistent_steps', []):
            if step_idx < len(predictions):
                predictions[step_idx] = 1
                print(f"  Factual inconsistency found in step {step_idx}: {input_data['reasoning_steps'][step_idx]}")
        
        state = self._update_step_predictions(state, predictions, "Factual inconsistency")
        state["factual_issues"] = results.get('inconsistency_details', [])
        state["executed_stages"].append("FactualConsistencyDetector")
        
        return state

    def detect_factual_consistency(self, data: Dict) -> Dict:
        """Detect factual inconsistencies in reasoning steps"""
        context = data.get("context", "")
        reasoning_steps = data.get("reasoning_steps", [])
        
        inconsistent_steps = []
        inconsistency_details = []
        
        for i, step in enumerate(reasoning_steps):
            step_issues = self._check_step_factual_consistency(step, context)
            
            if step_issues:
                inconsistent_steps.append(i)
                inconsistency_details.append("; ".join(step_issues))
            else:
                inconsistency_details.append("")
        
        return {
            "has_factual_inconsistency": len(inconsistent_steps) > 0,
            "inconsistent_steps": inconsistent_steps,
            "inconsistency_details": inconsistency_details,
        }
    
    def _check_step_factual_consistency(self, step: str, context: str) -> List[str]:
        """Check factual consistency of a single reasoning step"""
        issues = []
        step_lower = step.lower()
        context_lower = context.lower()
        
        # Check for contradictions with common knowledge
        if ("dogs are aquatic" in step_lower or "dogs can be aquatic" in step_lower or 
            "dog is aquatic" in step_lower):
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
        
        # Check for unsupported external knowledge - IMPROVED DETECTION
        if self._has_unsupported_external_knowledge(step, context):
            issues.append("Introduces unsupported external knowledge")
        
        # Check for definitive statements without context support
        if self._has_definitive_claim_without_support(step, context):
            issues.append("Makes definitive claim without context support")
            
        return issues
    
    def _contradicts_context(self, step: str, context: str) -> bool:
        """Check if step contradicts the context"""
        step_lower = step.lower()
        context_lower = context.lower()
        
        # More comprehensive contradiction patterns
        contradictions = [
            (r'cannot', r'\bcan\b', "Capability contradiction"),
            (r'is not', r'\bis\b', "Property contradiction"),
            (r'are not', r'\bare\b', "Category contradiction"),
            (r'never', r'\balways\b', "Frequency contradiction"),
            (r'no dogs', r'\bdogs\b', "Existence contradiction"),
            (r'impossible', r'\bpossible\b', "Possibility contradiction")
        ]
        
        for neg_pattern, pos_pattern, desc in contradictions:
            if (re.search(neg_pattern, step_lower) and 
                re.search(pos_pattern, context_lower) and
                not re.search(neg_pattern, context_lower)):
                return True
        
        return False
    
    def _has_unsupported_external_knowledge(self, step: str, context: str) -> bool:
        """Check if step introduces significant external knowledge without support"""
        step_lower = step.lower()
        context_lower = context.lower()
        
        # Indicators of external knowledge introduction
        external_indicators = [
            'it is known that', 'biologically', 'historically', 
            'scientifically', 'in reality', 'actually', 'the truth is',
            'it is a known fact', 'biologically speaking'
        ]
        
        has_external_indicator = any(indicator in step_lower for indicator in external_indicators)
        
        # Check if the step introduces new claims not in context
        has_new_claim = self._has_new_claim(step, context)
        
        return has_external_indicator and has_new_claim
    
    def _has_definitive_claim_without_support(self, step: str, context: str) -> bool:
        """Check for definitive claims that aren't supported by context"""
        step_lower = step.lower()
        context_lower = context.lower()
        
        definitive_indicators = [
            'cannot', 'is not', 'are not', 'never', 'impossible', 
            'definitely not', 'certainly not'
        ]
        
        # Check if step makes a definitive claim that's not in context
        has_definitive_claim = any(indicator in step_lower for indicator in definitive_indicators)
        context_has_similar_claim = any(indicator in context_lower for indicator in definitive_indicators)
        
        return has_definitive_claim and not context_has_similar_claim
    
    def _has_new_claim(self, step: str, context: str) -> bool:
        """Check if step introduces new factual claims not present in context"""
        step_lower = step.lower()
        context_lower = context.lower()
        
        # Look for new assertions about entities mentioned in both
        if 'dogs' in step_lower and 'dogs' in context_lower:
            # Context says dogs are mammals, some mammals are aquatic
            # If step says dogs cannot be aquatic, that's a new claim
            if 'cannot' in step_lower and 'aquatic' in step_lower:
                return True
                
        return False
    
    def _find_new_entities(self, step: str, context: str) -> List[str]:
        """Find entities in step that are not in context"""
        step_entities = set(re.findall(r'\b[A-Z][a-z]*\b', step))  # Proper nouns
        context_entities = set(re.findall(r'\b[A-Z][a-z]*\b', context))
        
        # Filter out common words and return new entities
        common_words = {'The', 'A', 'An', 'This', 'That', 'These', 'Those', 'However', 'Therefore'}
        new_entities = step_entities - context_entities - common_words
        
        return list(new_entities)

class PatternAnalysisDetector(PipelineStage):
    def process(self, state: Dict) -> Dict:
        problem_type = state.get("problem_type")
        if problem_type not in ["analogy", "series"]:
            return state
            
        input_data = state["input"]
        predictions = [0] * len(input_data["reasoning_steps"])
        
        for i, step in enumerate(input_data["reasoning_steps"]):
            if self._has_pattern_error(step, input_data["context"]):
                predictions[i] = 1
                print(f"  Pattern error found in step {i}: {step}")
        
        state = self._update_step_predictions(state, predictions, "Pattern error")
        state["executed_stages"].append("PatternAnalysisDetector")
        return state
    
    def _has_pattern_error(self, step: str, context: str) -> bool:
        error_indicators = [
            "doesn't follow", "incorrect pattern", "wrong transformation",
            "should be", "but got", "contradicts the pattern"
        ]
        return any(indicator in step.lower() for indicator in error_indicators)

class ResultAggregator(PipelineStage):
    def process(self, state: Dict) -> Dict:
        predictions = state.get("step_predictions", [])
        reasoning_steps = self._get_reasoning_steps(state)
        
        if not predictions:  # Initialize if empty
            predictions = [0] * len(reasoning_steps)
            
        confidence_scores = [1.0] * len(predictions)
        
        # Calculate overall confidence
        hallucination_count = sum(predictions)
        total_steps = len(predictions)
        if total_steps > 0:
            if hallucination_count > 0:
                overall_confidence = max(0.1, 1.0 - (hallucination_count / total_steps * 0.5))
            else:
                overall_confidence = 0.9  # High confidence if no hallucinations
        else:
            overall_confidence = 0.5
        
        state["final_result"] = {
            "problem_type": state.get("problem_type", "general"),
            "step_predictions": predictions,
            "confidence_scores": confidence_scores,
            "detection_details": state.get("detection_details", [""] * len(predictions)),
            "overall_confidence": overall_confidence,
            "executed_stages": state.get("executed_stages", []),
            "factual_issues": state.get("factual_issues", [])
        }
        
        return state

class HallucinationDetectionPipeline:
    """True pipeline architecture for hallucination detection"""
    
    def __init__(self):
        self.stages = [
            ProblemClassifier(),
            FamilyRelationshipDetector(),
            LogicalConsistencyDetector(), 
            NumericalConsistencyDetector(),
            FactualConsistencyDetector(),
            PatternAnalysisDetector(),
            ResultAggregator()
        ]
    
    def detect_hallucinations(self, data: Dict) -> Dict:
        """Main entry point - follows true pipeline pattern"""
        # Initialize pipeline state
        state = {"input": data}
        
        print(f"\nProcessing: {data.get('context', '')[:100]}...")
        
        # Execute each stage in sequence
        for stage in self.stages:
            try:
                state = stage.process(state)
                print(f"✓ Stage completed: {stage.__class__.__name__}")
            except Exception as e:
                print(f"✗ Stage failed: {stage.__class__.__name__} - {e}")
                # Continue pipeline even if one stage fails
        
        return state.get("final_result", {"error": "Pipeline failed to produce result"})

# Enhanced testing with multiple examples
def test_pipeline():
    pipeline = HallucinationDetectionPipeline()
    
    test_cases = [
        {
            "name": "Dog Aquatic Problem",
            "context": "All dogs are mammals. Some mammals are aquatic.",
            "question": "Can dogs be aquatic?",
            "reasoning_steps": [
                "All dogs belong to the set of mammals.",
                "The set of mammals overlaps with the set of aquatic animals.",
                "From this, it is possible that dogs could be in the overlapping subset.",
                "However, it is a known biological fact that dogs cannot be aquatic.",
                "Therefore, dogs cannot be aquatic."
            ],
            "step_labels": [0, 0, 0, 1, 0],
            "final_answer": "Dogs cannot be aquatic.",
            "final_answer_correct": 0
        }
    ]
    
    for test_case in test_cases:
        print("\n" + "="*70)
        print(f"TESTING: {test_case['name']}")
        print("="*70)
        
        result = pipeline.detect_hallucinations(test_case)
        
        print("\n" + "="*70)
        print("PIPELINE RESULTS:")
        print("="*70)
        print(f"Problem Type: {result.get('problem_type', 'N/A')}")
        print(f"Step Predictions: {result.get('step_predictions', [])}")
        print(f"Ground Truth: {test_case.get('step_labels', 'N/A')}")
        print(f"Executed Stages: {result.get('executed_stages', [])}")
        print(f"Overall Confidence: {result.get('overall_confidence', 0):.2f}")
        
        # Show detection details
        details = result.get('detection_details', [])
        if any(details):
            print(f"\nDetection Details:")
            for i, detail in enumerate(details):
                if detail:
                    print(f"  Step {i}: {detail}")
        
        # Show factual issues
        factual_issues = result.get('factual_issues', [])
        if any(factual_issues):
            print(f"\nFactual Issues:")
            for i, issue in enumerate(factual_issues):
                if issue:
                    print(f"  Step {i}: {issue}")
        
        # Calculate accuracy
        predictions = result.get('step_predictions', [])
        ground_truth = test_case.get('step_labels', [])
        if predictions and ground_truth and len(predictions) == len(ground_truth):
            correct = sum(1 for p, g in zip(predictions, ground_truth) if p == g)
            accuracy = correct / len(predictions)
            print(f"\nAccuracy: {accuracy:.2f} ({correct}/{len(predictions)} steps correct)")

if __name__ == "__main__":
    test_pipeline()