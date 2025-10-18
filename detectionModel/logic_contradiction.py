class LogicalFallacyDetector:
    def __init__(self):
        self.fallacies = {
            'contradiction': 'Statement contradicts established relationships',
            'circular_reasoning': 'Statements form an impossible cycle',
            'transitivity_violation': 'Violates transitive property of comparisons',
            'incomplete_information': 'Cannot determine truth value with given information'
        }
    
    def parse_comparative_statement(self, statement):
        """Extract comparative relationships from natural language statements"""
        patterns = [
            r'(\w+) is better than (\w+)',
            r'(\w+) is (?:better|greater|more) (?:at|than) (\w+)',
            r'(\w+) (?:exceeds|surpasses) (\w+)',
            r'(\w+) > (\w+)'
        ]
        
        import re
        for pattern in patterns:
            match = re.search(pattern, statement, re.IGNORECASE)
            if match:
                return (match.group(1), match.group(2))
        return None
    
    def build_relationship_graph(self, statements):
        """Build directed graph of relationships"""
        graph = {}
        relationships = []
        
        for statement in statements:
            relationship = self.parse_comparative_statement(statement)
            if relationship:
                a, b = relationship
                relationships.append((a, b))
                
                if a not in graph:
                    graph[a] = []
                graph[a].append(b)
        
        return graph, relationships
    
    def compute_transitive_closure(self, graph):
        """Compute all transitive relationships using Floyd-Warshall algorithm"""
        nodes = set(graph.keys())
        for neighbors in graph.values():
            nodes.update(neighbors)
        
        nodes = list(nodes)
        node_index = {node: i for i, node in enumerate(nodes)}
        n = len(nodes)
        
        # Initialize reachability matrix
        reachable = [[False] * n for _ in range(n)]
        
        # Set direct relationships
        for a, neighbors in graph.items():
            for b in neighbors:
                reachable[node_index[a]][node_index[b]] = True
        
        # Floyd-Warshall algorithm for transitive closure
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if reachable[i][k] and reachable[k][j]:
                        reachable[i][j] = True
        
        return reachable, node_index, nodes
    
    def check_contradiction(self, statement, reachable, node_index, nodes):
        """Check if a statement contradicts existing relationships"""
        relationship = self.parse_comparative_statement(statement)
        if not relationship:
            return False, "Cannot parse statement"
        
        a, b = relationship
        if a not in node_index or b not in node_index:
            return False, "Unknown entities in statement"
        
        idx_a = node_index[a]
        idx_b = node_index[b]
        
        # If we already know b > a, then a > b is a contradiction
        if reachable[idx_b][idx_a]:
            return True, f"Contradiction: {b} > {a} is already established"
        
        return False, "No contradiction found"
    
    def check_circular_reasoning(self, reachable, node_index, nodes):
        """Check for circular relationships (impossible cycles)"""
        n = len(nodes)
        for i in range(n):
            for j in range(n):
                if i != j and reachable[i][j] and reachable[j][i]:
                    return True, f"Circular reasoning: {nodes[i]} > {nodes[j]} and {nodes[j]} > {nodes[i]}"
        return False, "No circular reasoning detected"
    
    def analyze_statements(self, context_statements, test_statement):
        """Main analysis function"""
        print("=== LOGICAL FALLACY DETECTION ANALYSIS ===\n")
        
        # Parse all statements
        all_statements = context_statements + [test_statement]
        graph, relationships = self.build_relationship_graph(all_statements)
        
        print("Parsed Relationships:")
        for a, b in relationships:
            print(f"  {a} > {b}")
        print()
        
        # Compute transitive closure for context statements only
        context_graph, context_relationships = self.build_relationship_graph(context_statements)
        reachable, node_index, nodes = self.compute_transitive_closure(context_graph)
        
        print("Entities:", nodes)
        print("Transitive Relationships from Context:")
        n = len(nodes)
        for i in range(n):
            for j in range(n):
                if i != j and reachable[i][j]:
                    print(f"  {nodes[i]} > {nodes[j]}")
        print()
        
        # Check for fallacies
        results = {}
        
        # 1. Check contradiction
        is_contradiction, contradiction_msg = self.check_contradiction(
            test_statement, reachable, node_index, nodes
        )
        results['contradiction'] = (is_contradiction, contradiction_msg)
        
        # 2. Check circular reasoning with new statement
        temp_graph = context_graph.copy()
        test_relationship = self.parse_comparative_statement(test_statement)
        if test_relationship:
            a, b = test_relationship
            if a not in temp_graph:
                temp_graph[a] = []
            temp_graph[a].append(b)
        
        temp_reachable, _, _ = self.compute_transitive_closure(temp_graph)
        is_circular, circular_msg = self.check_circular_reasoning(temp_reachable, node_index, nodes)
        results['circular_reasoning'] = (is_circular, circular_msg)
        
        # 3. Determine overall validity
        if is_contradiction or is_circular:
            validity = "INVALID (Logical Fallacy Detected)"
            reasoning = "The statement creates a logical inconsistency"
        else:
            # Check if statement is already implied
            if test_relationship:
                a, b = test_relationship
                if (a in node_index and b in node_index and 
                    reachable[node_index[a]][node_index[b]]):
                    validity = "REDUNDANT (Already implied)"
                    reasoning = "The statement is already established through transitivity"
                else:
                    validity = "POSSIBLY VALID"
                    reasoning = "No logical fallacies detected with given information"
        
        return {
            'validity': validity,
            'reasoning': reasoning,
            'detailed_results': results,
            'relationships': relationships
        }

# Example usage and test cases
def run_examples():
    detector = LogicalFallacyDetector()
    
    examples = [
        {
            'name': 'Puzzle 081 - Clear Contradiction',
            'context': [
                "Sophie is better than Maria",
                "Anna is better than Sophie"
            ],
            'test': "Maria is better than Anna"
        },
        {
            'name': 'Valid Transitive Chain',
            'context': [
                "A is better than B",
                "B is better than C"
            ],
            'test': "A is better than C"
        },
        {
            'name': 'Circular Reasoning',
            'context': [
                "A is better than B",
                "B is better than C"
            ],
            'test': "C is better than A"
        },
        {
            'name': 'Incomplete Information',
            'context': [
                "A is better than B"
            ],
            'test': "C is better than D"
        }
    ]
    
    for example in examples:
        print(f"\n{'='*50}")
        print(f"EXAMPLE: {example['name']}")
        print(f"{'='*50}")
        
        result = detector.analyze_statements(example['context'], example['test'])
        
        print(f"RESULT: {result['validity']}")
        print(f"REASONING: {result['reasoning']}")
        
        print("\nDetailed Analysis:")
        for fallacy_type, (detected, message) in result['detailed_results'].items():
            status = "DETECTED" if detected else "Not detected"
            print(f"  {fallacy_type.upper()}: {status} - {message}")

# Advanced analysis with multiple entities
def advanced_analysis():
    detector = LogicalFallacyDetector()
    
    print(f"\n{'='*60}")
    print("ADVANCED ANALYSIS: Multiple Entities with Complex Relationships")
    print(f"{'='*60}")
    
    complex_context = [
        "Alice is better than Bob",
        "Bob is better than Charlie",
        "David is better than Alice",
        "Eve is better than David"
    ]
    
    test_statements = [
        "Eve is better than Charlie",  # Valid through transitivity
        "Charlie is better than Eve",  # Contradiction
        "Frank is better than Alice",  # New entity
        "Bob is better than Alice"     # Direct contradiction
    ]
    
    for i, test in enumerate(test_statements, 1):
        print(f"\n--- Test Statement {i}: '{test}' ---")
        result = detector.analyze_statements(complex_context, test)
        print(f"Conclusion: {result['validity']}")

if __name__ == "__main__":
    run_examples()
    advanced_analysis()