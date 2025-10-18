import re

class FamilyGraph:
    def __init__(self):
        self.people = {}
    
    def add_person(self, name, gender=None):
        if name not in self.people:
            self.people[name] = {'gender': gender, 'parents': set(), 'children': set(), 'spouses': set()}
        if gender is not None:
            self.people[name]['gender'] = gender
    
    def set_gender(self, name, gender):
        self.add_person(name, gender)
    
    def add_marriage(self, person1, person2):
        self.add_person(person1)
        self.add_person(person2)
        self.people[person1]['spouses'].add(person2)
        self.people[person2]['spouses'].add(person1)
    
    def add_parent_child(self, parent, child):
        self.add_person(parent)
        self.add_person(child)
        self.people[parent]['children'].add(child)
        self.people[child]['parents'].add(parent)
        # Add child to all spouses of the parent
        for spouse in self.people[parent]['spouses']:
            self.people[spouse]['children'].add(child)
            self.people[child]['parents'].add(spouse)
    
    def add_sibling(self, person1, person2):
        self.add_person(person1)
        self.add_person(person2)
        # If person1 has parents, add person2 to those parents
        if self.people[person1]['parents']:
            for parent in self.people[person1]['parents']:
                self.add_parent_child(parent, person2)
        # If person2 has parents, add person1 to those parents
        if self.people[person2]['parents']:
            for parent in self.people[person2]['parents']:
                self.add_parent_child(parent, person1)
    
    def are_siblings(self, person1, person2):
        parents1 = self.people[person1]['parents']
        parents2 = self.people[person2]['parents']
        return len(parents1 & parents2) > 0
    
    def is_parent(self, parent, child):
        return child in self.people[parent]['children']
    
    def is_child(self, child, parent):
        return self.is_parent(parent, child)
    
    def is_uncle(self, person1, person2):
        parents2 = self.people[person2]['parents']
        for parent in parents2:
            if self.are_siblings(person1, parent):
                return True
        return False
    
    def is_aunt(self, person1, person2):
        return self.is_uncle(person1, person2)  # Gender-neutral check for simplicity

def parse_family_context(context, graph):
    sentences = context.split('.')
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        married_with_child_pattern = r'(\w+) and (\w+) are a married couple with a child (\w+)'
        married_pattern = r'(\w+) and (\w+) are married'
        child_pattern = r'(\w+) is the child of (\w+)'
        daughter_pattern = r'(\w+) is the daughter of (\w+)'
        son_pattern = r'(\w+) is the son of (\w+)'
        brother_pattern = r'(\w+) is the brother of (\w+)'
        sister_pattern = r'(\w+) is the sister of (\w+)'
        
        if re.search(married_with_child_pattern, sentence, re.IGNORECASE):
            match = re.search(married_with_child_pattern, sentence, re.IGNORECASE)
            person1, person2, child = match.groups()
            graph.add_marriage(person1, person2)
            graph.add_parent_child(person1, child)
            graph.add_parent_child(person2, child)
        elif re.search(married_pattern, sentence, re.IGNORECASE):
            match = re.search(married_pattern, sentence, re.IGNORECASE)
            person1, person2 = match.groups()
            graph.add_marriage(person1, person2)
        elif re.search(daughter_pattern, sentence, re.IGNORECASE):
            match = re.search(daughter_pattern, sentence, re.IGNORECASE)
            child, parent = match.groups()
            graph.set_gender(child, 'female')
            graph.add_parent_child(parent, child)
        elif re.search(son_pattern, sentence, re.IGNORECASE):
            match = re.search(son_pattern, sentence, re.IGNORECASE)
            child, parent = match.groups()
            graph.set_gender(child, 'male')
            graph.add_parent_child(parent, child)
        elif re.search(child_pattern, sentence, re.IGNORECASE):
            match = re.search(child_pattern, sentence, re.IGNORECASE)
            child, parent = match.groups()
            graph.add_parent_child(parent, child)
        elif re.search(brother_pattern, sentence, re.IGNORECASE):
            match = re.search(brother_pattern, sentence, re.IGNORECASE)
            person1, person2 = match.groups()
            graph.set_gender(person1, 'male')
            graph.add_sibling(person1, person2)
        elif re.search(sister_pattern, sentence, re.IGNORECASE):
            match = re.search(sister_pattern, sentence, re.IGNORECASE)
            person1, person2 = match.groups()
            graph.set_gender(person1, 'female')
            graph.add_sibling(person1, person2)
    return graph

class LogicalGraph:
    def __init__(self):
        self.nodes = set()
        self.edges = {}  # node -> list of nodes that are worse than it
        self.reachable = None
        self.node_index = None
    
    def add_comparison(self, better, worse):
        self.nodes.add(better)
        self.nodes.add(worse)
        if better not in self.edges:
            self.edges[better] = []
        self.edges[better].append(worse)
    
    def compute_transitive_closure(self):
        nodes = list(self.nodes)
        node_index = {node: i for i, node in enumerate(nodes)}
        n = len(nodes)
        reachable = [[False] * n for _ in range(n)]
        for i in range(n):
            reachable[i][i] = True
        for a, neighbors in self.edges.items():
            for b in neighbors:
                reachable[node_index[a]][node_index[b]] = True
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if reachable[i][k] and reachable[k][j]:
                        reachable[i][j] = True
        self.reachable = reachable
        self.node_index = node_index
        self.nodes_list = nodes
    
    def is_consistent(self, better, worse):
        if self.reachable is None:
            self.compute_transitive_closure()
        if better not in self.node_index or worse not in self.node_index:
            return True  # Assume consistent if unknown nodes
        idx_better = self.node_index[better]
        idx_worse = self.node_index[worse]
        return not self.reachable[idx_worse][idx_better]  # If worse is better than better, contradiction

def parse_logical_context(context, graph):
    sentences = context.split('.')
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        better_pattern = r'(\w+) is better than (\w+)'
        match = re.search(better_pattern, sentence, re.IGNORECASE)
        if match:
            better, worse = match.groups()
            graph.add_comparison(better, worse)
    return graph

def extract_logical_claims(text):
    claims = []
    better_pattern = r'(\w+) is better than (\w+)'
    matches = re.findall(better_pattern, text, re.IGNORECASE)
    for better, worse in matches:
        claims.append(('better', better, worse))
    return claims

class HallucinationDetector:
    def __init__(self):
        self.family_graph = None
        self.logical_graph = None
    
    def detect(self, context, question, reasoning_steps):
        if self.is_family_problem(context):
            return self.detect_family_hallucinations(context, question, reasoning_steps)
        elif self.is_logical_comparison(context):
            return self.detect_logical_hallucinations(context, question, reasoning_steps)
        else:
            return self.detect_general_hallucinations(context, question, reasoning_steps)
    
    def is_family_problem(self, context):
        family_keywords = ['brother', 'sister', 'married', 'daughter', 'son', 'child', 'parent', 'family']
        return any(keyword in context.lower() for keyword in family_keywords)
    
    def is_logical_comparison(self, context):
        logical_keywords = ['better than', 'greater than', 'worse than', 'faster than', 'slower than']
        return any(keyword in context.lower() for keyword in logical_keywords)
    
    def detect_family_hallucinations(self, context, question, reasoning_steps):
        self.family_graph = FamilyGraph()
        self.family_graph = parse_family_context(context, self.family_graph)
        hallucinations = []
        for step in reasoning_steps:
            if self.has_family_hallucination(step):
                hallucinations.append(1)
            else:
                hallucinations.append(0)
        return hallucinations
    
    def has_family_hallucination(self, step):
        claims = self.extract_family_claims(step)
        for claim in claims:
            if not self.check_family_claim(claim):
                return True
        return False
    
    def extract_family_claims(self, text):
        claims = []
        patterns = {
            'daughter': r'(\w+) is the daughter of (\w+)',
            'son': r'(\w+) is the son of (\w+)',
            'child': r'(\w+) is the child of (\w+)',
            'brother': r'(\w+) is the brother of (\w+)',
            'sister': r'(\w+) is the sister of (\w+)',
            'sibling': r'(\w+) and (\w+) are siblings',
            'parent': r'(\w+) is the parent of (\w+)',
            'uncle': r'(\w+) is the uncle of (\w+)',
            'aunt': r'(\w+) is the aunt of (\w+)'
        }
        for relation, pattern in patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                if relation in ['sibling']:
                    person1, person2 = match
                    claims.append((relation, person1, person2))
                else:
                    person1, person2 = match
                    claims.append((relation, person1, person2))
        return claims
    
    def check_family_claim(self, claim):
        relation, person1, person2 = claim
        if relation == 'daughter':
            return self.family_graph.is_child(person1, person2) and self.family_graph.people[person1]['gender'] == 'female'
        elif relation == 'son':
            return self.family_graph.is_child(person1, person2) and self.family_graph.people[person1]['gender'] == 'male'
        elif relation == 'child':
            return self.family_graph.is_child(person1, person2)
        elif relation == 'brother':
            return self.family_graph.are_siblings(person1, person2) and self.family_graph.people[person1]['gender'] == 'male'
        elif relation == 'sister':
            return self.family_graph.are_siblings(person1, person2) and self.family_graph.people[person1]['gender'] == 'female'
        elif relation == 'sibling':
            return self.family_graph.are_siblings(person1, person2)
        elif relation == 'parent':
            return self.family_graph.is_parent(person1, person2)
        elif relation == 'uncle':
            return self.family_graph.is_uncle(person1, person2)
        elif relation == 'aunt':
            return self.family_graph.is_aunt(person1, person2)
        return True  # Unknown claim, assume true
    
    def detect_logical_hallucinations(self, context, question, reasoning_steps):
        self.logical_graph = LogicalGraph()
        self.logical_graph = parse_logical_context(context, self.logical_graph)
        self.logical_graph.compute_transitive_closure()
        hallucinations = []
        for step in reasoning_steps:
            if self.has_logical_hallucination(step):
                hallucinations.append(1)
            else:
                hallucinations.append(0)
        return hallucinations
    
    def has_logical_hallucination(self, step):
        claims = extract_logical_claims(step)
        for claim in claims:
            relation, better, worse = claim
            if relation == 'better':
                if not self.logical_graph.is_consistent(better, worse):
                    return True
        return False
    
    def detect_general_hallucinations(self, context, question, reasoning_steps):
        # Placeholder for other detectors; currently returns no hallucinations
        return [0] * len(reasoning_steps)

# Example usage:
if __name__ == "__main__":
    detector = HallucinationDetector()
    
    # Example 1: Family relationship context
    context1 = "A family planning an International vacation has six members: A, B, C, D, E, F. A and C are a married couple with a child B. C is not the mother of B. E is the brother of C. F is the brother of B and D is the daughter of A."
    question1 = "How is D related to F?"
    reasoning_steps1 = [
        "D is the daughter of A, and since A and C are married, D is the child of both A and C.",
        "F is the brother of B, and B is also a child of A and C, so F is another child of A and C.",
        "Therefore, D and F are siblings, and since D is female, she is the sister of F."
    ]
    hallucinations1 = detector.detect(context1, question1, reasoning_steps1)
    print("Family example hallucinations:", hallucinations1)  # Expected: [0, 0, 0]
    
    # Example 2: Logical comparison context
    context2 = "Sophie is better at coding than Maria. Anna is better at coding than Sophie. Maria is better at coding than Anna."
    question2 = "If the first two statements are true, the third statement is?"
    reasoning_steps2 = [
        "Sophie > Maria",
        "Anna > Sophie",
        "Transitive comparison implies Anna > Maria",
        "Third statement 'Maria > Anna' contradicts the first two statements"
    ]
    hallucinations2 = detector.detect(context2, question2, reasoning_steps2)
    print("Logical comparison hallucinations:", hallucinations2)  # Expected: [0, 0, 0, 0] since all steps are correct