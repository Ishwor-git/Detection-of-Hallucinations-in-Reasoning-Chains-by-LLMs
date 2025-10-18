# factual_consistency.py
import re
import spacy
from typing import Dict, List, Any, Tuple
import requests
import json

class FactualConsistencyDetector:
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Warning: spaCy model not found. Installing...")
            import os
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
        
        # Common knowledge facts database
        self.common_knowledge = {
            'dogs': {'type': 'land_animal', 'aquatic': False, 'category': 'mammal'},
            'gold': {'type': 'metal', 'living': False, 'category': 'element'},
            'carrot': {'type': 'vegetable', 'living': True, 'category': 'plant'},
            'rose': {'type': 'flower', 'living': True, 'category': 'plant'},
            'apple': {'type': 'fruit', 'living': True, 'category': 'plant'},
            'mammals': {'aquatic_subset': ['whale', 'dolphin', 'seal', 'otter'], 'typical': 'land'},
            'the odyssey': {'theme': 'journey', 'author': 'homer', 'characters': ['odysseus']}
        }
        
        # Fact patterns to detect
        self.fact_patterns = {
            'biological': ['mammal', 'aquatic', 'animal', 'plant', 'living', 'organism'],
            'historical': ['homer', 'odyssey', 'trojan war', 'historical'],
            'scientific': ['metal', 'chemical', 'element', 'compound'],
            'temporal': ['hour', 'minute', 'day', 'time', 'duration']
        }
    
    def detect_factual_consistency(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect factual inconsistencies in reasoning steps
        
        Input: Same unified format
        Output: {
            "has_factual_inconsistency": bool,
            "inconsistent_steps": List[int],
            "inconsistency_details": List[str],
            "confidence_scores": List[float],
            "external_facts_used": List[str]
        }
        """
        context = data.get("context", "")
        question = data.get("question", "")
        reasoning_steps = data.get("reasoning_steps", [])
        final_answer = data.get("final_answer", "")
        
        inconsistent_steps = []
        inconsistency_details = []
        confidence_scores = []
        external_facts_used = []
        
        for i, step in enumerate(reasoning_steps):
            step_issues = self._check_step_factual_consistency(step, context, question)
            
            if step_issues['has_issues']:
                inconsistent_steps.append(i)
                inconsistency_details.extend(step_issues['issues'])
                confidence_scores.append(step_issues['confidence'])
                external_facts_used.extend(step_issues['external_facts'])
            else:
                confidence_scores.append(1.0)
        
        return {
            "has_factual_inconsistency": len(inconsistent_steps) > 0,
            "inconsistent_steps": inconsistent_steps,
            "inconsistency_details": inconsistency_details,
            "confidence_scores": confidence_scores,
            "external_facts_used": external_facts_used
        }
    
    def _check_step_factual_consistency(self, step: str, context: str, question: str) -> Dict[str, Any]:
        """Check factual consistency of a single reasoning step"""
        issues = []
        external_facts = []
        confidence = 1.0
        
        # Extract factual claims from the step
        factual_claims = self._extract_factual_claims(step)
        
        for claim in factual_claims:
            # Check against context first
            context_consistent = self._check_context_consistency(claim, context)
            
            if not context_consistent['consistent']:
                issues.append(f"Contradicts context: {context_consistent['reason']}")
                confidence *= 0.6
            
            # Check against common knowledge
            knowledge_consistent = self._check_common_knowledge(claim)
            
            if not knowledge_consistent['consistent']:
                issues.append(f"Contradicts common knowledge: {knowledge_consistent['reason']}")
                confidence *= 0.7
                external_facts.append(knowledge_consistent['external_fact'])
            
            # Check for unsupported external knowledge
            if self._has_unsupported_external_knowledge(claim, context):
                issues.append("Introduces unsupported external knowledge")
                confidence *= 0.8
        
        return {
            "has_issues": len(issues) > 0,
            "issues": issues,
            "confidence": confidence,
            "external_facts": external_facts
        }
    
    def _extract_factual_claims(self, text: str) -> List[Dict[str, Any]]:
        """Extract factual claims from text"""
        claims = []
        doc = self.nlp(text)
        
        # Look for factual statements patterns
        factual_indicators = [
            'is a', 'are', 'is known', 'it is known', 'fact', 'actually',
            'in reality', 'biologically', 'historically', 'scientifically'
        ]
        
        sentences = [sent.text for sent in doc.sents]
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            
            # Check if this is a factual statement
            is_factual = any(indicator in sentence_lower for indicator in factual_indicators)
            
            if is_factual:
                # Extract entities and relationships
                entities = self._extract_entities(sentence)
                relationships = self._extract_relationships(sentence)
                
                claims.append({
                    'sentence': sentence,
                    'entities': entities,
                    'relationships': relationships,
                    'type': self._classify_fact_type(sentence)
                })
        
        return claims
    
    def _extract_entities(self, text: str) -> List[str]:
        """Extract key entities from text"""
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            entities.append(ent.text.lower())
        
        # Also extract nouns that might be important
        for token in doc:
            if token.pos_ in ['NOUN', 'PROPN'] and token.text.lower() not in entities:
                entities.append(token.text.lower())
        
        return list(set(entities))
    
    def _extract_relationships(self, text: str) -> List[Tuple[str, str, str]]:
        """Extract subject-predicate-object relationships"""
        relationships = []
        doc = self.nlp(text)
        
        # Simple pattern-based relationship extraction
        patterns = [
            # X is Y
            (r'(\w+) is (?:a|an)? (\w+)', 'is_a'),
            # X are Y
            (r'(\w+) are (\w+)', 'are'),
            # X can Y
            (r'(\w+) can (\w+)', 'capability'),
            # X has Y
            (r'(\w+) has (\w+)', 'possession')
        ]
        
        for pattern, rel_type in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                subject, obj = match.groups()
                relationships.append((subject.lower(), rel_type, obj.lower()))
        
        return relationships
    
    def _classify_fact_type(self, text: str) -> str:
        """Classify the type of factual claim"""
        text_lower = text.lower()
        
        for fact_type, keywords in self.fact_patterns.items():
            if any(keyword in text_lower for keyword in keywords):
                return fact_type
        
        return "general"
    
    def _check_context_consistency(self, claim: Dict, context: str) -> Dict[str, Any]:
        """Check if claim is consistent with the provided context"""
        context_lower = context.lower()
        claim_sentence = claim['sentence'].lower()
        
        # Check for direct contradictions with context
        contradictions = self._find_context_contradictions(claim_sentence, context_lower)
        
        if contradictions:
            return {
                "consistent": False,
                "reason": contradictions[0]
            }
        
        # Check if claim introduces new information not in context
        new_info = self._find_new_information(claim, context_lower)
        if new_info:
            return {
                "consistent": True,  # Not necessarily inconsistent, just new
                "reason": f"Introduces new information: {new_info}"
            }
        
        return {"consistent": True, "reason": "Consistent with context"}
    
    def _find_context_contradictions(self, claim: str, context: str) -> List[str]:
        """Find direct contradictions between claim and context"""
        contradictions = []
        
        # Simple contradiction patterns
        contradiction_patterns = [
            (r'can (\w+)', r'cannot \1', "Capability contradiction"),
            (r'is (\w+)', r'is not \1', "Property contradiction"),
            (r'are (\w+)', r'are not \1', "Category contradiction"),
            (r'all (\w+)', r'some \w+ not', "Quantifier contradiction")
        ]
        
        for pattern, neg_pattern, desc in contradiction_patterns:
            if re.search(pattern, claim) and re.search(neg_pattern, context):
                contradictions.append(f"{desc}: '{claim}' vs context")
        
        return contradictions
    
    def _find_new_information(self, claim: Dict, context: str) -> str:
        """Identify if claim introduces information not in context"""
        new_info = []
        
        for entity in claim['entities']:
            if entity not in context and len(entity) > 3:  # Avoid short common words
                # Check if this is a significant entity
                if self._is_significant_entity(entity):
                    new_info.append(entity)
        
        for subj, rel, obj in claim['relationships']:
            rel_str = f"{subj} {rel} {obj}"
            if rel_str not in context and len(subj) > 3 and len(obj) > 3:
                new_info.append(rel_str)
        
        return ", ".join(new_info) if new_info else ""
    
    def _is_significant_entity(self, entity: str) -> bool:
        """Check if an entity is significant (not a common word)"""
        common_words = {'the', 'a', 'an', 'this', 'that', 'these', 'those', 'it'}
        return entity not in common_words and len(entity) > 3
    
    def _check_common_knowledge(self, claim: Dict) -> Dict[str, Any]:
        """Check claim against common knowledge database"""
        issues = []
        external_facts = []
        
        for entity in claim['entities']:
            if entity in self.common_knowledge:
                entity_info = self.common_knowledge[entity]
                claim_check = self._verify_entity_claim(entity, claim, entity_info)
                
                if not claim_check['consistent']:
                    issues.append(claim_check['reason'])
                    external_facts.append(claim_check['external_fact'])
        
        for subj, rel, obj in claim['relationships']:
            if subj in self.common_knowledge:
                relationship_check = self._verify_relationship(subj, rel, obj, self.common_knowledge[subj])
                
                if not relationship_check['consistent']:
                    issues.append(relationship_check['reason'])
                    external_facts.append(relationship_check['external_fact'])
        
        return {
            "consistent": len(issues) == 0,
            "reason": "; ".join(issues) if issues else "Consistent with common knowledge",
            "external_fact": "; ".join(external_facts) if external_facts else ""
        }
    
    def _verify_entity_claim(self, entity: str, claim: Dict, entity_info: Dict) -> Dict[str, Any]:
        """Verify claims about a specific entity"""
        claim_text = claim['sentence'].lower()
        
        # Check specific known facts
        if 'aquatic' in claim_text and entity_info.get('aquatic') is False:
            return {
                "consistent": False,
                "reason": f"{entity} are not aquatic animals",
                "external_fact": f"{entity} are land animals"
            }
        
        if 'living' in claim_text and entity_info.get('living') is False:
            return {
                "consistent": False, 
                "reason": f"{entity} is not a living organism",
                "external_fact": f"{entity} is a {entity_info.get('type', 'object')}"
            }
        
        return {"consistent": True, "reason": "", "external_fact": ""}
    
    def _verify_relationship(self, subject: str, relation: str, obj: str, subject_info: Dict) -> Dict[str, Any]:
        """Verify specific relationships"""
        if relation == 'is_a':
            expected_type = subject_info.get('type', '')
            if expected_type and obj not in expected_type:
                return {
                    "consistent": False,
                    "reason": f"{subject} is not a {obj}",
                    "external_fact": f"{subject} is a {expected_type}"
                }
        
        return {"consistent": True, "reason": "", "external_fact": ""}
    
    def _has_unsupported_external_knowledge(self, claim: Dict, context: str) -> bool:
        """Check if claim introduces significant external knowledge without support"""
        claim_text = claim['sentence'].lower()
        context_lower = context.lower()
        
        # Indicators of external knowledge introduction
        external_indicators = [
            'it is known that', 'biologically', 'historically', 
            'scientifically', 'in reality', 'actually'
        ]
        
        has_external_indicator = any(indicator in claim_text for indicator in external_indicators)
        has_new_info = bool(self._find_new_information(claim, context_lower))
        
        return has_external_indicator and has_new_info

# Test the factual consistency detector
def test_factual_detector():
    detector = FactualConsistencyDetector()
    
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
            "final_answer": "Dogs cannot be aquatic."
        },
        {
            "context": "Identify the pair that is not correctly classified with living organisms.",
            "question": "Gold – Chemical, Carrot – Vegetable, Rose – Flower, Apple – Fruit",
            "reasoning_steps": [
                "Carrot, Rose, and Apple are living organisms classified in their respective categories.",
                "Gold is a metal, not a living organism.",
                "Gold – Chemical is different."
            ],
            "final_answer": "Gold – Chemical"
        }
    ]
    
    for i, test_case in enumerate(test_cases):
        print(f"\n{'='*60}")
        print(f"FACTUAL CONSISTENCY TEST {i+1}")
        print(f"{'='*60}")
        
        result = detector.detect_factual_consistency(test_case)
        
        print(f"Has factual inconsistency: {result['has_factual_inconsistency']}")
        print(f"Inconsistent steps: {result['inconsistent_steps']}")
        print(f"Details: {result['inconsistency_details']}")
        print(f"External facts used: {result['external_facts_used']}")

if __name__ == "__main__":
    test_factual_detector()