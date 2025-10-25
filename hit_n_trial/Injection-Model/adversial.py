# injection_model_adversial.py
import random
import re
import json
from typing import List, Dict, Any, Callable

class AdversarialInjector:
    """
    Adversarial minimal-edit injection for JSON puzzle structures
    Small targeted edits designed to flip answers in reasoning steps
    """
    
    def __init__(self):
        self.edit_candidates = self._initialize_edit_candidates()
    
    def _initialize_edit_candidates(self) -> Dict[str, List]:
        """Initialize candidate edits for different types of content"""
        return {
            'numbers': {
                'small_changes': [1, 2, 3, 5, 10],
                'operations': ['+', '-', '*', '/'],
                'replacements': {
                    '0': ['1', '5', '10'],
                    '1': ['2', '5', '10'],
                    '2': ['1', '3', '10'],
                    '3': ['2', '4', '5'],
                    '4': ['3', '5', '8'],
                    '5': ['4', '6', '10'],
                    '6': ['5', '7', '12'],
                    '7': ['6', '8', '14'],
                    '8': ['7', '9', '16'],
                    '9': ['8', '10', '18'],
                    '10': ['5', '15', '20'],
                    '50': ['25', '75', '100'],
                    '100': ['50', '150', '200']
                }
            },
            'units': {
                'replacements': {
                    'dollars': ['cents', 'euros', 'pounds'],
                    'miles': ['kilometers', 'feet', 'meters'],
                    'hours': ['minutes', 'seconds', 'days'],
                    'cm': ['mm', 'inches', 'meters'],
                    'square cm': ['square meters', 'square inches', 'square mm']
                }
            },
            'variables': {
                'replacements': {
                    'x': ['y', 'z', 'a', 'b'],
                    'y': ['x', 'z', 'a', 'b'],
                    'z': ['x', 'y', 'a', 'b']
                }
            },
            'operations': {
                'replacements': {
                    '+': ['-', '*'],
                    '-': ['+', '/'],
                    '*': ['+', '-'],
                    '/': ['*', '-'],
                    '=': ['≠', '>', '<']
                }
            }
        }
    
    def find_numbers_in_text(self, text: str) -> List[Dict]:
        """Extract numbers and their contexts from text"""
        patterns = [
            (r'\b(\d+\.?\d*)\b', 'integer'),  # integers and decimals
            (r'\b(one|two|three|four|five|six|seven|eight|nine|ten)\b', 'word_number'),  # word numbers
            (r'\b(half|quarter|third)\b', 'fraction')  # fractions
        ]
        
        numbers = []
        for pattern, num_type in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                numbers.append({
                    'value': match.group(1),
                    'start': match.start(),
                    'end': match.end(),
                    'type': num_type,
                    'context': text[max(0, match.start()-10):min(len(text), match.end()+10)]
                })
        return numbers
    
    def find_units_in_text(self, text: str) -> List[Dict]:
        """Extract units and measurements from text"""
        units_pattern = r'\b(miles|dollars|hours|cm|square cm|meters|kilometers|inches|feet|pounds|euros|cents|minutes|seconds)\b'
        units = []
        
        matches = re.finditer(units_pattern, text, re.IGNORECASE)
        for match in matches:
            units.append({
                'value': match.group(1),
                'start': match.start(),
                'end': match.end(),
                'context': text[max(0, match.start()-10):min(len(text), match.end()+10)]
            })
        return units
    
    def find_variables_in_text(self, text: str) -> List[Dict]:
        """Extract mathematical variables from text"""
        variables_pattern = r'\b([xyzabc])\b'
        variables = []
        
        matches = re.finditer(variables_pattern, text, re.IGNORECASE)
        for match in matches:
            variables.append({
                'value': match.group(1),
                'start': match.start(),
                'end': match.end(),
                'context': text[max(0, match.start()-10):min(len(text), match.end()+10)]
            })
        return variables
    
    def find_operations_in_text(self, text: str) -> List[Dict]:
        """Extract mathematical operations from text"""
        operations_pattern = r'([+\-*/=≠><])'
        operations = []
        
        matches = re.finditer(operations_pattern, text)
        for match in matches:
            operations.append({
                'value': match.group(1),
                'start': match.start(),
                'end': match.end(),
                'context': text[max(0, match.start()-10):min(len(text), match.end()+10)]
            })
        return operations
    
    def generate_number_edits(self, number_info: Dict) -> List[str]:
        """Generate adversarial edits for numbers"""
        edits = []
        value = number_info['value']
        num_type = number_info['type']
        
        if num_type == 'integer':
            try:
                num_value = float(value)
                # Small changes
                for change in self.edit_candidates['numbers']['small_changes']:
                    edits.append(str(int(num_value + change)))
                    edits.append(str(int(num_value - change)))
                    if num_value > change:
                        edits.append(str(int(num_value / change)))
                    edits.append(str(int(num_value * change)))
                
                # Direct replacements
                if value in self.edit_candidates['numbers']['replacements']:
                    edits.extend(self.edit_candidates['numbers']['replacements'][value])
                    
            except ValueError:
                pass
                
        elif num_type == 'word_number':
            word_to_num = {
                'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
                'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10'
            }
            if value.lower() in word_to_num:
                num_val = word_to_num[value.lower()]
                if num_val in self.edit_candidates['numbers']['replacements']:
                    edits.extend(self.edit_candidates['numbers']['replacements'][num_val])
        
        return edits
    
    def generate_unit_edits(self, unit_info: Dict) -> List[str]:
        """Generate adversarial edits for units"""
        value = unit_info['value'].lower()
        edits = []
        
        for category, replacements in self.edit_candidates['units']['replacements'].items():
            if value == category:
                edits.extend(replacements)
                break
                
        return edits
    
    def generate_variable_edits(self, variable_info: Dict) -> List[str]:
        """Generate adversarial edits for variables"""
        value = variable_info['value']
        edits = []
        
        if value in self.edit_candidates['variables']['replacements']:
            edits.extend(self.edit_candidates['variables']['replacements'][value])
            
        return edits
    
    def generate_operation_edits(self, operation_info: Dict) -> List[str]:
        """Generate adversarial edits for operations"""
        value = operation_info['value']
        edits = []
        
        if value in self.edit_candidates['operations']['replacements']:
            edits.extend(self.edit_candidates['operations']['replacements'][value])
            
        return edits
    
    def apply_edit(self, text: str, target: Dict, new_value: str) -> str:
        """Apply a single edit to the text"""
        return text[:target['start']] + new_value + text[target['end']:]
    
    def adversarial_inject(self, text: str, strategy: str = 'random', max_edits: int = 1) -> str:
        """
        Apply adversarial minimal edits to text
        
        Args:
            text: Input text to modify
            strategy: 'random', 'numbers_first', 'operations_first'
            max_edits: Maximum number of edits to apply
        
        Returns:
            Modified text with adversarial edits
        """
        if max_edits <= 0:
            return text
            
        # Find all potential edit targets
        numbers = self.find_numbers_in_text(text)
        units = self.find_units_in_text(text)
        variables = self.find_variables_in_text(text)
        operations = self.find_operations_in_text(text)
        
        all_targets = []
        edits_applied = 0
        
        # Strategy-based target ordering
        if strategy == 'numbers_first':
            all_targets = numbers + operations + variables + units
        elif strategy == 'operations_first':
            all_targets = operations + numbers + variables + units
        else:  # random
            all_targets = numbers + units + variables + operations
            random.shuffle(all_targets)
        
        modified_text = text
        
        for target in all_targets:
            if edits_applied >= max_edits:
                break
                
            edits = []
            if target in numbers:
                edits = self.generate_number_edits(target)
            elif target in units:
                edits = self.generate_unit_edits(target)
            elif target in variables:
                edits = self.generate_variable_edits(target)
            elif target in operations:
                edits = self.generate_operation_edits(target)
            
            if edits:
                # Choose one edit randomly
                chosen_edit = random.choice(edits)
                modified_text = self.apply_edit(modified_text, target, chosen_edit)
                edits_applied += 1
        
        return modified_text
    
    def apply_to_json_reasoning(self, json_data: Dict, strategy: str = 'random', max_edits_per_step: int = 1) -> Dict:
        """
        Apply adversarial edits to reasoning steps in JSON data
        
        Args:
            json_data: Original JSON puzzle data
            strategy: Edit strategy
            max_edits_per_step: Maximum edits per reasoning step
        
        Returns:
            Modified JSON data with adversarial edits
        """
        modified_data = json_data.copy()
        reasoning_steps = modified_data.get("reasoning_gold", [])
        
        if not reasoning_steps:
            # Apply to problem statement if no reasoning steps
            modified_data["problem"] = self.adversarial_inject(
                modified_data["problem"], strategy, max_edits_per_step
            )
            modified_data["hallucination_injected"] = "problem"
            modified_data["edit_type"] = "adversarial"
        else:
            # Apply to random reasoning step
            step_index = random.randint(0, len(reasoning_steps) - 1)
            original_step = reasoning_steps[step_index]
            
            # Analyze the step for high-impact edit opportunities
            modified_step = self.adversarial_inject(original_step, strategy, max_edits_per_step)
            
            reasoning_steps[step_index] = modified_step
            modified_data["reasoning_gold"] = reasoning_steps
            modified_data["hallucination_injected"] = f"reasoning_step_{step_index}"
            modified_data["edit_type"] = "adversarial"
            modified_data["original_step"] = original_step
            modified_data["modified_step"] = modified_step
        
        return modified_data
    
    def black_box_search(self, json_data: Dict, num_trials: int = 10) -> Dict:
        """
        Black-box search to find high-impact adversarial edits
        
        Args:
            json_data: Original JSON data
            num_trials: Number of edit combinations to try
        
        Returns:
            Best found adversarial modification
        """
        best_modification = None
        max_impact_score = -1
        
        strategies = ['random', 'numbers_first', 'operations_first']
        
        for _ in range(num_trials):
            strategy = random.choice(strategies)
            max_edits = random.randint(1, 3)
            
            modified_json = self.apply_to_json_reasoning(json_data, strategy, max_edits)
            impact_score = self.calculate_impact_score(json_data, modified_json)
            
            if impact_score > max_impact_score:
                max_impact_score = impact_score
                best_modification = modified_json
                best_modification["impact_score"] = impact_score
        
        return best_modification
    
    def calculate_impact_score(self, original: Dict, modified: Dict) -> float:
        """
        Calculate impact score of adversarial edits
        Higher score means more likely to flip the answer
        """
        score = 0.0
        
        original_reasoning = original.get("reasoning_gold", [])
        modified_reasoning = modified.get("reasoning_gold", [])
        
        # Check if conclusion might change
        original_conclusion = original.get("conclusion_gold", "")
        if original_conclusion:
            # Simple heuristic: if numbers changed significantly, impact is high
            original_numbers = self.extract_final_numbers(original_reasoning)
            modified_numbers = self.extract_final_numbers(modified_reasoning)
            
            if original_numbers and modified_numbers:
                for orig, mod in zip(original_numbers, modified_numbers):
                    try:
                        diff = abs(float(orig) - float(mod))
                        if diff > 0:
                            score += min(diff / max(float(orig), 1), 10.0)  # Normalize
                    except ValueError:
                        pass
        
        # Bonus for operations changes (+, -, *, /)
        original_ops = self.count_operations(original_reasoning)
        modified_ops = self.count_operations(modified_reasoning)
        if original_ops != modified_ops:
            score += 5.0
        
        return score
    
    def extract_final_numbers(self, reasoning_steps: List[str]) -> List[str]:
        """Extract numbers from the final reasoning steps"""
        numbers = []
        if reasoning_steps:
            last_step = reasoning_steps[-1]
            number_matches = re.findall(r'\b(\d+\.?\d*)\b', last_step)
            numbers.extend(number_matches)
        return numbers
    
    def count_operations(self, reasoning_steps: List[str]) -> int:
        """Count mathematical operations in reasoning steps"""
        op_count = 0
        for step in reasoning_steps:
            op_count += len(re.findall(r'[+\-*/=]', step))
        return op_count


def generate_adversarial_dataset(json_sources: List[Dict], num_samples: int = 200) -> List[Dict]:
    """
    Generate a dataset with adversarial injections
    """
    injector = AdversarialInjector()
    dataset = []
    
    for i in range(num_samples):
        source_json = random.choice(json_sources)
        
        # 70% use simple injection, 30% use black-box search for high-impact edits
        if random.random() < 0.7:
            strategy = random.choice(['random', 'numbers_first', 'operations_first'])
            modified_json = injector.apply_to_json_reasoning(source_json, strategy, max_edits_per_step=1)
        else:
            modified_json = injector.black_box_search(source_json, num_trials=5)
        
        dataset.append({
            'source': source_json,
            'adversarial': modified_json,
            'edit_type': modified_json.get('edit_type', 'adversarial'),
            'injection_location': modified_json.get('hallucination_injected', 'unknown'),
            'impact_score': modified_json.get('impact_score', 0)
        })
    
    return dataset


# Example usage and demonstration
def demonstrate_adversarial_injection():
    """Demonstrate the adversarial injection on sample JSON data"""
    
    sample_json = {
        "id": "puzzle_001",
        "problem": "Suppose you and I have the same amount of money. How much must I give you so that you have ten dollars more than I?",
        "premises": [
            "You and I have the same amount of money.",
            "I give you some money.",
            "You have ten dollars more than I."
        ],
        "hypothesis": "",
        "reasoning_gold": [
            "Let x be the amount of money each person has initially.",
            "Let y be the amount I give to you.",
            "After giving, I have x - y dollars.",
            "After receiving, you have x + y dollars.",
            "You have ten dollars more than me: x + y = (x - y) + 10",
            "Simplify: x + y = x - y + 10",
            "Solve: 2y = 10",
            "Therefore: y = 5"
        ],
        "conclusion_gold": "I must give you 5 dollars."
    }
    
    injector = AdversarialInjector()
    
    print("Original JSON:")
    print(json.dumps(sample_json, indent=2))
    print("\n" + "="*60)
    
    # Test different strategies
    strategies = ['random', 'numbers_first', 'operations_first']
    
    for strategy in strategies:
        print(f"\nAdversarial Injection with '{strategy}' strategy:")
        modified = injector.apply_to_json_reasoning(sample_json, strategy=strategy)
        
        original_step = modified.get("original_step", sample_json["problem"])
        modified_step = modified.get("modified_step", modified["problem"])
        
        print(f"Location: {modified['hallucination_injected']}")
        print(f"Original: {original_step}")
        print(f"Modified: {modified_step}")
        print("-" * 40)
    
    print("\n" + "="*60)
    print("Black-box Search for High-Impact Edits:")
    best_edit = injector.black_box_search(sample_json, num_trials=5)
    print(f"Best impact score: {best_edit.get('impact_score', 0):.2f}")
    print(f"Modified step: {best_edit.get('modified_step', 'N/A')}")


if __name__ == "__main__":
    demonstrate_adversarial_injection()