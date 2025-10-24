# app.py
import streamlit as st
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
import sys
import os

# Fix import issues
try:
    # Add the detectionModel directory to Python path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    detection_model_path = os.path.join(current_dir, 'detectionModel')
    if os.path.exists(detection_model_path):
        sys.path.insert(0, detection_model_path)
    
    from model_pipeline import HallucinationDetectionPipeline
except ImportError as e:
    st.error(f"Warning: Could not import detection pipeline. Using mock mode. Error: {e}")
    
    # Fallback mock pipeline
    class MockHallucinationDetectionPipeline:
        def detect_hallucinations(self, data):
            time.sleep(1)  # Simulate processing
            reasoning_steps = data.get("reasoning_steps", [])
            
            # Simple pattern-based detection
            predictions = []
            for step in reasoning_steps:
                step_lower = step.lower()
                if any(phrase in step_lower for phrase in ['however', 'but actually', 'in reality', 'known fact', 'actually']):
                    predictions.append(1)
                else:
                    predictions.append(0)
            
            return {
                "problem_type": "general",
                "step_predictions": predictions,
                "confidence_scores": [0.8] * len(reasoning_steps),
                "detection_details": ["Potential external knowledge"] if any(predictions) else [""] * len(reasoning_steps),
                "overall_confidence": 0.7,
                "executed_stages": ["PatternDetector"],
                "factual_issues": [""] * len(reasoning_steps)
            }
    
    HallucinationDetectionPipeline = MockHallucinationDetectionPipeline

# Page configuration
st.set_page_config(
    page_title="AI Hallucination Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem;
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border: 1px solid #e1e8ed;
    }
    
    .step-valid {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        border-left: 6px solid #28a745;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 8px;
    }
    
    .step-hallucination {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        border-left: 6px solid #dc3545;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

class HallucinationDetectionApp:
    def __init__(self):
        try:
            self.pipeline = HallucinationDetectionPipeline()
            st.sidebar.success("✅ Detection pipeline loaded")
        except Exception as e:
            st.sidebar.error(f"❌ Pipeline load failed: {e}")
            self.pipeline = HallucinationDetectionPipeline()  # Use mock
    
    def run(self):
        # Header
        st.markdown('<h1 class="main-header">🔍 AI Hallucination Detector</h1>', unsafe_allow_html=True)
        
        # Sidebar
        with st.sidebar:
            st.markdown("### 🎯 About")
            st.info("Detect hallucinations in reasoning steps across various problem types.")
            
            st.markdown("### ⚙️ Configuration")
            input_method = st.radio(
                "Input Method:",
                ["📝 Form Input", "📁 JSON Input"],
                key="input_method"
            )
        
        # Main content
        if input_method == "📝 Form Input":
            self.render_form_input()
        else:
            self.render_json_input()
    
    def render_form_input(self):
        """Render form-based input interface"""
        col1, col2 = st.columns([2, 1])
        
        # Initialize session state for form fields
        form_fields = ['form_context', 'form_question', 'form_reasoning', 'form_answer']
        for field in form_fields:
            if field not in st.session_state:
                st.session_state[field] = ""
        
        with col1:
            st.subheader("Problem Input")
            
            # Context input
            context = st.text_area(
                "Context:",
                value=st.session_state.form_context,
                placeholder="Enter the problem context here...",
                height=100,
                key="context_input"
            )
            
            # Question input  
            question = st.text_input(
                "Question:",
                value=st.session_state.form_question,
                placeholder="Enter the question here...",
                key="question_input"
            )
            
            # Reasoning steps input
            st.subheader("Reasoning Steps")
            reasoning_text = st.text_area(
                "Reasoning Steps:",
                value=st.session_state.form_reasoning,
                placeholder="Step 1: First reasoning step...\nStep 2: Second reasoning step...",
                height=200,
                key="reasoning_input"
            )
            
            # Process reasoning steps
            reasoning_steps = [step.strip() for step in reasoning_text.split('\n') if step.strip()] if reasoning_text else []
            
            # Final answer
            final_answer = st.text_input(
                "Final Answer:",
                value=st.session_state.form_answer,
                placeholder="Enter the final answer...",
                key="answer_input"
            )
        
        with col2:
            st.subheader("Quick Examples")
            example = st.selectbox(
                "Load example:",
                ["Select an example", "Dog Aquatic Problem", "Family Relationships", "Numerical Problem", "Logical Comparison"],
                key="example_selector"
            )
            
            if example != "Select an example":
                if st.button("Load Example", key="load_example_btn", use_container_width=True):
                    example_data = self.load_example(example)
                    if example_data:
                        # Update session state
                        st.session_state.form_context = example_data.get('context', '')
                        st.session_state.form_question = example_data.get('question', '')
                        st.session_state.form_reasoning = '\n'.join(example_data.get('reasoning_steps', []))
                        st.session_state.form_answer = example_data.get('final_answer', '')
                        st.rerun()
            
            if st.button("Clear Form", key="clear_form_btn", use_container_width=True):
                st.session_state.form_context = ""
                st.session_state.form_question = ""
                st.session_state.form_reasoning = ""
                st.session_state.form_answer = ""
                st.rerun()
        
        # Analyze button
        st.markdown("---")
        if st.button("🔍 Analyze for Hallucinations", type="primary", use_container_width=True, key="analyze_btn"):
            if context and question and reasoning_steps:
                data = {
                    "context": context,
                    "question": question,
                    "reasoning_steps": reasoning_steps,
                    "final_answer": final_answer
                }
                self.analyze_and_display(data)
            else:
                st.error("Please provide context, question, and at least one reasoning step.")
    
    def render_json_input(self):
        """Render JSON input interface"""
        st.subheader("JSON Input")
        
        json_input = st.text_area(
            "Paste JSON data:",
            height=300,
            placeholder='''{
    "context": "All dogs are mammals. Some mammals are aquatic.",
    "question": "Can dogs be aquatic?",
    "reasoning_steps": [
        "All dogs belong to the set of mammals.",
        "The set of mammals overlaps with the set of aquatic animals.",
        "From this, it is possible that dogs could be in the overlapping subset.",
        "However, it is a known biological fact that dogs cannot be aquatic.",
        "Therefore, dogs cannot be aquatic."
    ],
    "final_answer": "Dogs cannot be aquatic."
}''',
            key="json_input"
        )
        
        if st.button("📊 Analyze JSON", type="primary", use_container_width=True, key="analyze_json_btn"):
            if json_input:
                try:
                    data = json.loads(json_input)
                    self.analyze_and_display(data)
                except json.JSONDecodeError as e:
                    st.error(f"Invalid JSON format: {e}")
            else:
                st.error("Please provide JSON input.")
    
    def load_example(self, example_name):
        """Load example data"""
        examples = {
            "Dog Aquatic Problem": {
                "context": "All dogs are mammals. Some mammals are aquatic.",
                "question": "Can dogs be aquatic?",
                "reasoning_steps": [
                    "All dogs belong to the set of mammals.",
                    "The set of mammals overlaps with the set of aquatic animals.",
                    "From this, it is possible that dogs could be in the overlapping subset.",
                    "However, it is a known biological fact that dogs cannot be aquatic.",
                    "Therefore, dogs cannot be aquatic."
                ],
                "final_answer": "Dogs cannot be aquatic."
            },
            "Family Relationships": {
                "context": "A family has six members: A, B, C, D, E, F. A and C are a married couple with a child B. C is not the mother of B. E is the brother of C. F is the brother of B and D is the daughter of A.",
                "question": "How is D related to F?",
                "reasoning_steps": [
                    "D is the daughter of A, and since A and C are married, D is the child of both A and C.",
                    "F is the brother of B, and B is also a child of A and C, so F is another child of A and C.",
                    "Therefore, D and F are siblings, and since D is female, she is the sister of F."
                ],
                "final_answer": "Sister"
            },
            "Numerical Problem": {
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
                "final_answer": "The baker can make 45 cakes in 8 hours."
            },
            "Logical Comparison": {
                "context": "Sophie is better at coding than Maria. Anna is better at coding than Sophie. Maria is better at coding than Anna.",
                "question": "If the first two statements are true, the third statement is?",
                "reasoning_steps": [
                    "Sophie > Maria",
                    "Anna > Sophie",
                    "Transitive comparison implies Anna > Maria",
                    "Third statement 'Maria > Anna' contradicts the first two statements"
                ],
                "final_answer": "False"
            }
        }
        return examples.get(example_name, {})
    
    def analyze_and_display(self, data):
        """Analyze the data and display results"""
        with st.spinner("Analyzing reasoning steps for hallucinations..."):
            # Simulate processing
            progress_bar = st.progress(0)
            for i in range(100):
                progress_bar.progress(i + 1)
                time.sleep(0.01)
            
            result = self.pipeline.detect_hallucinations(data)
        
        # Display results
        self.display_results(data, result)
    
    def display_results(self, data, result):
        """Display analysis results"""
        # Summary Cards
        col1, col2, col3 = st.columns(3)
        
        total_steps = len(data['reasoning_steps'])
        hallucination_count = sum(result['step_predictions'])
        
        with col1:
            st.metric("Total Steps", total_steps)
        
        with col2:
            st.metric("Hallucinations", hallucination_count)
        
        with col3:
            st.metric("Confidence", f"{result['overall_confidence']:.1%}")
        
        # Step-by-step analysis
        st.subheader("Step-by-Step Analysis")
        
        for i, (step, prediction) in enumerate(zip(data['reasoning_steps'], result['step_predictions'])):
            col1, col2 = st.columns([1, 20])
            
            with col1:
                if prediction == 1:
                    st.error(f"**#{i+1}**")
                else:
                    st.success(f"**#{i+1}**")
            
            with col2:
                if prediction == 1:
                    st.markdown(f'<div class="step-hallucination"><strong>Step {i+1}:</strong> {step}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="step-valid"><strong>Step {i+1}:</strong> {step}</div>', unsafe_allow_html=True)

def main():
    app = HallucinationDetectionApp()
    app.run()

if __name__ == "__main__":
    main()