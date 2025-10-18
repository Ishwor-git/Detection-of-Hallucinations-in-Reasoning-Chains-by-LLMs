# app.py
import streamlit as st
import json
import pandas as pd
from detectionModel.model_pipeline import HallucinationDetectionPipeline
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Hallucination Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .hallucination-detected {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
    }
    .no-hallucination {
        background-color: #e8f5e8;
        border-left: 4px solid #4caf50;
    }
    .step-hallucination {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
    }
</style>
""", unsafe_allow_html=True)

class HallucinationDetectionApp:
    def __init__(self):
        self.pipeline = HallucinationDetectionPipeline()
    
    def run(self):
        # Header
        st.markdown('<h1 class="main-header">🔍 Hallucination Detection System</h1>', unsafe_allow_html=True)
        
        # Sidebar
        st.sidebar.title("About")
        st.sidebar.info(
            "This system detects hallucinations in reasoning steps across various problem types:\n\n"
            "• Family Relationships\n"
            "• Logical Comparisons\n" 
            "• Numerical Problems\n"
            "• Analogies & Patterns\n"
            "• Factual Consistency\n"
        )
        
        st.sidebar.title("Input Options")
        input_method = st.sidebar.radio("Choose input method:", ["Form Input", "JSON Input"])
        
        # Main content
        if input_method == "Form Input":
            self.render_form_input()
        else:
            self.render_json_input()
    
    def render_form_input(self):
        """Render form-based input interface"""
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Problem Input")
            
            # Context input
            context = st.text_area(
                "Context:",
                placeholder="Enter the problem context here...",
                height=100,
                help="The background information or problem statement"
            )
            
            # Question input  
            question = st.text_input(
                "Question:",
                placeholder="Enter the question here...",
                help="The specific question being asked"
            )
            
            # Reasoning steps input
            st.subheader("Reasoning Steps")
            st.write("Enter each reasoning step (one per line):")
            reasoning_text = st.text_area(
                "Reasoning Steps:",
                placeholder="Step 1: First reasoning step...\nStep 2: Second reasoning step...\nStep 3: Third reasoning step...",
                height=200,
                help="Enter each reasoning step on a new line"
            )
            
            # Process reasoning steps
            reasoning_steps = [step.strip() for step in reasoning_text.split('\n') if step.strip()] if reasoning_text else []
            
            # Final answer
            final_answer = st.text_input(
                "Final Answer:",
                placeholder="Enter the final answer...",
                help="The conclusion or final answer"
            )
        
        with col2:
            st.subheader("Quick Examples")
            example = st.selectbox(
                "Load example:",
                ["Select an example", "Dog Aquatic Problem", "Family Relationships", "Numerical Problem", "Logical Comparison"]
            )
            
            if example != "Select an example":
                example_data = self.load_example(example)
                if example_data:
                    st.session_state.example_data = example_data
        
        # Load example data if selected
        if 'example_data' in st.session_state:
            example_data = st.session_state.example_data
            context = example_data.get('context', context)
            question = example_data.get('question', question)
            reasoning_steps = example_data.get('reasoning_steps', reasoning_steps)
            final_answer = example_data.get('final_answer', final_answer)
        
        # Analyze button
        if st.button("🔍 Analyze for Hallucinations", type="primary", use_container_width=True):
            if context and question and reasoning_steps:
                self.analyze_and_display({
                    "context": context,
                    "question": question,
                    "reasoning_steps": reasoning_steps,
                    "final_answer": final_answer
                })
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
            help="Paste JSON data in the specified format"
        )
        
        if st.button("📊 Analyze JSON", type="primary", use_container_width=True):
            if json_input:
                try:
                    data = json.loads(json_input)
                    self.analyze_and_display(data)
                except json.JSONDecodeError:
                    st.error("Invalid JSON format. Please check your input.")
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
            result = self.pipeline.detect_hallucinations(data)
        
        # Display results
        self.display_results(data, result)
    
    def display_results(self, data, result):
        """Display analysis results in an organized way"""
        
        # Summary Card
        col1, col2, col3 = st.columns(3)
        
        with col1:
            total_steps = len(data['reasoning_steps'])
            hallucination_count = sum(result['step_predictions'])
            
            st.metric(
                "Total Steps", 
                total_steps,
                delta=f"{hallucination_count} hallucinations" if hallucination_count > 0 else "No hallucinations"
            )
        
        with col2:
            confidence = result['overall_confidence']
            st.metric(
                "Confidence Score", 
                f"{confidence:.2f}",
                delta="High" if confidence > 0.7 else "Medium" if confidence > 0.5 else "Low",
                delta_color="normal" if confidence > 0.7 else "off"
            )
        
        with col3:
            problem_type = result['problem_type']
            st.metric(
                "Problem Type", 
                problem_type.title(),
                delta=f"{len(result['executed_stages'])} detectors used"
            )
        
        # Results Tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📋 Step-by-Step Analysis", "📊 Visualizations", "🔍 Detection Details", "📈 Performance Metrics"])
        
        with tab1:
            self.display_step_analysis(data, result)
        
        with tab2:
            self.display_visualizations(data, result)
        
        with tab3:
            self.display_detection_details(result)
        
        with tab4:
            self.display_performance_metrics(result)
    
    def display_step_analysis(self, data, result):
        """Display step-by-step analysis"""
        st.subheader("Step-by-Step Analysis")
        
        reasoning_steps = data['reasoning_steps']
        predictions = result['step_predictions']
        details = result['detection_details']
        
        for i, (step, prediction, detail) in enumerate(zip(reasoning_steps, predictions, details)):
            col1, col2 = st.columns([1, 20])
            
            with col1:
                if prediction == 1:
                    st.error(f"**Step {i+1}**")
                else:
                    st.success(f"**Step {i+1}**")
            
            with col2:
                if prediction == 1:
                    st.markdown(f'<div class="step-hallucination">{step}</div>', unsafe_allow_html=True)
                    if detail:
                        st.warning(f"**Issue:** {detail}")
                else:
                    st.write(step)
            
            st.divider()
    
    def display_visualizations(self, data, result):
        """Display visualizations"""
        col1, col2 = st.columns(2)
        
        with col1:
            # Hallucination distribution pie chart
            predictions = result['step_predictions']
            labels = ['Valid Steps', 'Hallucinations']
            values = [len(predictions) - sum(predictions), sum(predictions)]
            
            fig = px.pie(
                values=values, 
                names=labels,
                title="Hallucination Distribution",
                color=labels,
                color_discrete_map={'Valid Steps':'green', 'Hallucinations':'red'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Confidence score gauge
            confidence = result['overall_confidence']
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = confidence,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Overall Confidence"},
                gauge = {
                    'axis': {'range': [0, 1]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 0.5], 'color': "lightcoral"},
                        {'range': [0.5, 0.8], 'color': "yellow"},
                        {'range': [0.8, 1], 'color': "lightgreen"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 0.9
                    }
                }
            ))
            st.plotly_chart(fig, use_container_width=True)
        
        # Detector usage bar chart
        executed_stages = result['executed_stages']
        stage_counts = {}
        for stage in executed_stages:
            stage_counts[stage] = stage_counts.get(stage, 0) + 1
        
        if stage_counts:
            fig = px.bar(
                x=list(stage_counts.keys()),
                y=list(stage_counts.values()),
                title="Detectors Used",
                labels={'x': 'Detector', 'y': 'Usage Count'},
                color=list(stage_counts.values()),
                color_continuous_scale='Blues'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def display_detection_details(self, result):
        """Display detailed detection information"""
        st.subheader("Detection Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Executed Detectors:**")
            for stage in result['executed_stages']:
                st.write(f"• {stage}")
        
        with col2:
            st.write("**Problem Analysis:**")
            st.write(f"**Type:** {result['problem_type'].title()}")
            st.write(f"**Confidence:** {result['overall_confidence']:.2f}")
            st.write(f"**Steps Analyzed:** {len(result['step_predictions'])}")
        
        # Factual issues
        factual_issues = result.get('factual_issues', [])
        if any(factual_issues):
            st.subheader("Factual Issues Found")
            for i, issue in enumerate(factual_issues):
                if issue:
                    st.error(f"**Step {i+1}:** {issue}")
    
    def display_performance_metrics(self, result):
        """Display performance metrics"""
        st.subheader("Performance Metrics")
        
        predictions = result['step_predictions']
        total_steps = len(predictions)
        hallucination_count = sum(predictions)
        valid_count = total_steps - hallucination_count
        
        metrics_df = pd.DataFrame({
            'Metric': ['Total Steps', 'Hallucinations Detected', 'Valid Steps', 'Hallucination Rate'],
            'Value': [total_steps, hallucination_count, valid_count, f"{(hallucination_count/total_steps)*100:.1f}%"]
        })
        
        st.table(metrics_df)
        
        # Additional metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Detection Confidence", f"{result['overall_confidence']:.2f}")
        
        with col2:
            st.metric("Detectors Used", len(result['executed_stages']))
        
        with col3:
            efficiency = (len(result['executed_stages']) / 7) * 100  # 7 total possible detectors
            st.metric("Pipeline Efficiency", f"{efficiency:.1f}%")

def main():
    app = HallucinationDetectionApp()
    app.run()

if __name__ == "__main__":
    main()