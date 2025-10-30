import streamlit as st
import json
import requests
import plotly.express as px

st.set_page_config(
    page_title="Hallucination Detection & Injection System",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
DETECTION_API = "http://127.0.0.1:8000/api/detection"
INJECTION_API = "http://127.0.0.1:8000"
INJECTION_ENDPOINTS = {
    "Heuristic": f"{INJECTION_API}/inject/heuristic",
    "Adversarial": f"{INJECTION_API}/inject/adversarial",
    "Prompting": f"{INJECTION_API}/inject/prompting",
    "Sentiment-based": f"{INJECTION_API}/inject/sentiment"
}

# Session state for page navigation
if "page" not in st.session_state:
    st.session_state.page = "Detection"

def go_to_injection():
    st.session_state.page = "Injection"

def go_to_detection():
    st.session_state.page = "Detection"

def detection_page():
    st.markdown('<h1 style="text-align:center;color:#1f77b4;">Hallucination Detection System</h1>', unsafe_allow_html=True)

    st.sidebar.header("Model Selection")
    model_choice = st.sidebar.radio(
        "Choose detection model:",
        ["LSTM with Embedding", "LSTM with Attention"]
    )

    st.sidebar.info(
        f"Backend URL: {DETECTION_API}\n\nMake sure FastAPI is running."
    )

    # Input section
    st.subheader("Input Data")
    context = st.text_area("Context:", placeholder="Enter the problem context...", height=100)
    question = st.text_input("Question:", placeholder="Enter the question...")
    reasoning_text = st.text_area("Reasoning Steps:", placeholder="Step 1...\nStep 2...\nStep 3...", height=200)
    reasoning_steps = [s.strip() for s in reasoning_text.split('\n') if s.strip()]

    # Analyze button
    if st.button("🔍 Analyze for Hallucinations", type="primary", use_container_width=True):
        if not context or not question or not reasoning_steps:
            st.error("Please provide context, question, and reasoning steps.")
            return
        
        payload = {
            "context": context, 
            "question": question, 
            "reasoning_steps": reasoning_steps
        }
        
        endpoint = (
            f"{DETECTION_API}/lstm_emb/predict"
            if model_choice == "LSTM with Embedding"
            else f"{DETECTION_API}/lstm_att/predict"
        )

        try:
            with st.spinner(f"Running {model_choice}..."):
                response = requests.post(endpoint, json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                display_detection_results(result)
            else:
                st.error(f"API Error {response.status_code}: {response.text}")
        except Exception as e:
            st.error(f"Error connecting to API: {e}")

    # Navigation to injection page
    st.markdown("---")
    st.info("Want to inject hallucinations instead?")
    if st.button("💉 Go to Injection System"):
        go_to_injection()

def display_detection_results(result):
    st.success("Analysis Complete!")
    st.subheader("Results Summary")

    context = result.get("context")
    question = result.get("question")
    results = result.get("results", [])

    st.write(f"**Context:** {context}")
    st.write(f"**Question:** {question}")
    st.write("### Step Analysis:")

    hallucinated_steps = 0
    for idx, step_data in enumerate(results, start=1):
        step = step_data["step"]
        prediction = step_data["prediction"]
        confidence = step_data["confidence"]

        if prediction == "inconsistent":
            hallucinated_steps += 1
            st.markdown(f"""
            <div style="background-color:#fff3cd;border-left:4px solid #ffc107;padding:8px;border-radius:5px;color:black;margin:4px 0;">
                <b>Step {idx} (⚠️ Inconsistent)</b><br>{step}<br>
                <i>Confidence: {confidence}</i>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background-color:#d4edda;border-left:4px solid #28a745;padding:8px;border-radius:5px;color:black;margin:4px 0;">
                <b>Step {idx} (Consistent)</b><br>{step}<br>
                <i>Confidence: {confidence}</i>
            </div>
            """, unsafe_allow_html=True)

    total_steps = len(results)
    if hallucinated_steps == 0:
        st.success("All reasoning steps are consistent — no hallucinations detected!")
    else:
        st.warning(f"{hallucinated_steps} out of {total_steps} steps are hallucinated.")

    # Pie chart
    if total_steps > 0:
        labels = ["Consistent", "Inconsistent"]
        values = [total_steps - hallucinated_steps, hallucinated_steps]
        colors = ['#28a745', '#ffc107']
        fig = px.pie(
            values=values, 
            names=labels, 
            title="Consistency Distribution", 
            color=labels,
            color_discrete_map={"Consistent": "#28a745", "Inconsistent": "#ffc107"}
        )
        st.plotly_chart(fig, use_container_width=True)

def injection_page():
    st.markdown("<h1 style='text-align:center;'>Hallucination Injection System</h1>", unsafe_allow_html=True)

    st.sidebar.header("Select Injection Model")
    model_type = st.sidebar.selectbox("Choose model type", list(INJECTION_ENDPOINTS.keys()))
    mode = st.sidebar.selectbox("Injection Mode", ["single", "comprehensive"], index=0)
    pure = st.sidebar.checkbox("Return pure output (remove metadata)", value=False)

    if model_type == "Adversarial":
        strategy = st.sidebar.selectbox("Adversarial Strategy", ["random", "numbers_first", "operations_first"])
        max_edits = st.sidebar.slider("Max edits per step", 1, 5, 1)
        num_variants = st.sidebar.slider("Comprehensive variants", 1, 10, 5)
    else:
        strategy, max_edits, num_variants = None, None, None

    st.write("### Input Data")
    context = st.text_area("Context", placeholder="Enter the problem context...", height=100)
    question = st.text_input("Question", placeholder="Enter the question...")
    reasoning_text = st.text_area("Reasoning Steps (one per line)", placeholder="Step 1...\nStep 2...\nStep 3...", height=200)
    reasoning_steps = [s.strip() for s in reasoning_text.split("\n") if s.strip()]

    if st.button("Run Injection", use_container_width=True):
        if not context or not question or not reasoning_steps:
            st.error("Please provide context, question, and reasoning steps.")
            return

        data = {"context": context, "question": question, "reasoning_steps": reasoning_steps}
        payload = {"data": data, "mode": mode, "pure": pure}

        if model_type == "Adversarial":
            payload.update({
                "strategy": strategy,
                "max_edits": max_edits,
                "num_variants": num_variants
            })

        try:
            with st.spinner(f"Running {model_type} Injection..."):
                response = requests.post(INJECTION_ENDPOINTS[model_type], json=payload, timeout=90)

            if response.status_code == 200:
                res_json = response.json()
                if res_json.get("status") == "success":
                    display_injection_results(res_json, model_type)
                else:
                    st.error(res_json.get("message", "Unknown error occurred"))
            else:
                st.error(f"API Error {response.status_code}")
        except Exception as e:
            st.error(f"Connection Error: {e}")

    st.markdown("---")
    if st.button("Go to Detection System"):
        go_to_detection()


import streamlit as st
import requests
import copy

# Use your existing INJECTION_ENDPOINTS and DETECTION API variables above in the file.

def injection_page():
    st.markdown("<h1 style='text-align:center;'>Hallucination Injection System</h1>", unsafe_allow_html=True)

    st.sidebar.header("Select Injection Model")
    model_type = st.sidebar.selectbox("Choose model type", list(INJECTION_ENDPOINTS.keys()))
    mode = st.sidebar.selectbox("Injection Mode", ["single", "comprehensive"], index=0)
    pure = st.sidebar.checkbox("Return pure output (remove metadata)", value=False)

    # Adversarial-only options
    if model_type == "Adversarial":
        strategy = st.sidebar.selectbox("Adversarial Strategy", ["random", "numbers_first", "operations_first"])
        max_edits = st.sidebar.slider("Max edits per step", 1, 5, 1)
        num_variants = st.sidebar.slider("Comprehensive variants", 1, 10, 5)
    else:
        strategy = None; max_edits = None; num_variants = None

    st.write("### Input Data")
    context = st.text_area("Context", placeholder="Enter the problem context...", height=100)
    question = st.text_input("Question", placeholder="Enter the question...")
    reasoning_text = st.text_area("Reasoning Steps (one per line)", placeholder="Step 1...\nStep 2...\nStep 3...", height=200)
    reasoning_steps = [s.strip() for s in reasoning_text.split("\n") if s.strip()]

    if st.button("Run Injection", use_container_width=True):
        if not context or not question or not reasoning_steps:
            st.error("Please provide context, question, and reasoning steps.")
            return

        data = {"context": context, "question": question, "reasoning_steps": reasoning_steps}
        payload = {"data": data, "mode": mode, "pure": pure}

        if model_type == "Adversarial":
            payload.update({
                "strategy": strategy,
                "max_edits": max_edits,
                "num_variants": num_variants
            })

        try:
            with st.spinner(f"Running {model_type} injection..."):
                response = requests.post(INJECTION_ENDPOINTS[model_type], json=payload, timeout=90)

            if response.status_code == 200:
                res_json = response.json()
                # Pass the whole response JSON to the display helper
                display_injection_results(res_json, model_type)
            else:
                st.error(f"API Error {response.status_code}")
                st.code(response.text)
        except Exception as e:
            st.error(f"Connection Error: {e}")

    st.markdown("---")
    if st.button("Go to Detection System"):
        go_to_detection()


# -------------------------
# Unified display functions
# -------------------------
def display_injection_results(response_json, model_type: str):
    """
    Unified result display for all injection models and modes (single/comprehensive).
    Attempts to normalize response shapes and show only modified-step info.
    """

    # Normalize top-level wrapper: many endpoints use {"status":"success", "result": ...} or {"status":..., "output":...}
    data = None
    if isinstance(response_json, dict) and response_json.get("status") == "success":
        # prefer 'result', then 'output', then 'data', then raw response
        data = response_json.get("result") or response_json.get("output") or response_json.get("data") or response_json
    else:
        data = response_json

    # If a wrapper like {"input":..., "output": ...} exists, try to get output
    if isinstance(data, dict) and "output" in data and isinstance(data["output"], (dict, list)):
        data = data["output"]

    # If data is list => comprehensive variants
    if isinstance(data, list):
        st.subheader(f"{model_type} Injection — {len(data)} Variants")
        tabs = st.tabs([f"Variant {i+1}" for i in range(len(data))])
        for i, (tab, variant) in enumerate(zip(tabs, data)):
            with tab:
                show_variant(variant, variant_index=i+1, model_type=model_type)
        return

    # Single variant (dict)
    if isinstance(data, dict):
        st.subheader(f"{model_type} Injection Result")
        show_variant(data, variant_index=1, model_type=model_type)
        return

    # Unknown shape — show something helpful
    st.warning("Unexpected response format from API — showing available top-level keys.")
    if isinstance(response_json, dict):
        for k in response_json.keys():
            st.write("-", k)
    else:
        st.write(response_json)


def show_variant(variant, variant_index=1, model_type=""):
    import streamlit as st
    
    st.markdown("""
        <style>
        .step-box {
            border: 1px solid #ddd;
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 14px;
        }
        .step-title {
            font-weight: 600;
            color: #333;
            margin-bottom: 4px;
        }
        .step-text {
            margin: 4px 0 8px 0;
            color: #222;
        }
        .divider {
            border-top: 1px solid #ccc;
            margin: 10px 0;
        }
        .original-step {
            background-color: #f8f9fa;
            border-left: 4px solid #28a745;
        }
        .modified-step {
            background-color: #fff3cd;
            border-left: 4px solid #ffc107;
        }
        .injected-step {
            background-color: #ffe6e6;
            border-left: 4px solid #dc3545;
        }
        </style>
    """, unsafe_allow_html=True)

    # Extract original steps
    original_steps = (
        variant.get("original_reasoning_steps") or 
        variant.get("input", {}).get("reasoning_steps") or
        variant.get("data", {}).get("reasoning_steps") or
        variant.get("reasoning_steps") or 
        []
    )
    
    # Extract modified/injected steps
    injected_steps = (
        variant.get("injected_reasoning_steps") or
        variant.get("output", {}).get("reasoning_steps") or
        variant.get("modified_steps") or
        variant.get("reasoning_steps_modified") or
        variant.get("result", {}).get("reasoning_steps") or
        original_steps  # fallback to original if no modified found
    )
    
    # Extract step labels - this is the key field
    step_labels = variant.get("step_labels") or variant.get("labels") or []
    
    # If step_labels is not provided, try to infer from other fields
    if not step_labels:
        modified_indices = variant.get("modified_steps_indices") or variant.get("modified_indices") or []
        step_labels = [1 if i in modified_indices else 0 for i in range(len(original_steps))]
    
    # Ensure step_labels has the same length as original_steps
    if len(step_labels) < len(original_steps):
        step_labels = step_labels + [0] * (len(original_steps) - len(step_labels))
    
    # Get injection details
    injection_details = variant.get("injection_details") or variant.get("details") or {}
    injection_rules = variant.get("injection_rules") or variant.get("rules_applied") or {}

    # Display variant header
    if variant_index:
        st.subheader(f"Variant {variant_index}")
    
    # Count modified steps based on step_labels
    modified_count = sum(step_labels)
    
    if modified_count > 0:
        st.success(f"✅ {modified_count} step(s) were modified (step_label = 1)")
    else:
        st.info("ℹ️ No modifications were made to the reasoning steps")
        return

    # Display modified steps with comparison using step_labels
    for idx, label in enumerate(step_labels):
        if idx >= len(original_steps):
            continue
            
        if label == 1:  # This step was modified
            original_step = original_steps[idx]
            
            # Get the modified step - use injected_steps if available, otherwise show label only
            if idx < len(injected_steps):
                injected_step = injected_steps[idx]
            else:
                injected_step = "[Modified - details not available]"
            
            # Skip if they're actually the same (shouldn't happen with step_label=1)
            if original_step.strip() == injected_step.strip():
                st.warning(f"Step {idx + 1} has step_label=1 but content is identical")
                continue
                
            # Get injection details for this step
            step_details = injection_details.get(str(idx)) or injection_details.get(idx) or {}
            rule_used = step_details.get('rule_used') or step_details.get('rule') or "Unknown rule"
            modification_type = step_details.get('modification_type') or step_details.get('type') or "Unknown type"
            
            # Create comparison card
            st.markdown(f"""
            <div class="step-box injected-step">
                <div class="step-title">Step {idx + 1} - {rule_used}</div>
                <div class="step-text"><b>Modification Type:</b> {modification_type}</div>
                <div class="step-text"><b>Step Label:</b> {label} (Modified)</div>
                
                <div class="step-box original-step" style="margin: 8px 0; padding: 8px 12px;">
                    <div class="step-text"><b>Original:</b> {original_step}</div>
                </div>
                
                <div class="step-box modified-step" style="margin: 8px 0; padding: 8px 12px;">
                    <div class="step-text"><b>Modified:</b> {injected_step}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Show unchanged steps (step_label = 0) in expander
    unchanged_indices = [i for i, label in enumerate(step_labels) if label == 0 and i < len(original_steps)]
    if unchanged_indices:
        with st.expander(f"📋 Show {len(unchanged_indices)} unchanged steps (step_label = 0)"):
            for idx in unchanged_indices:
                st.markdown(f"""
                <div class="step-box original-step">
                    <div class="step-title">Step {idx + 1} (Unchanged)</div>
                    <div class="step-text">{original_steps[idx]}</div>
                    <div class="step-text"><small><b>Step Label:</b> {step_labels[idx]}</small></div>
                </div>
                """, unsafe_allow_html=True)

    # Show injection rules summary
    if injection_rules:
        with st.expander("📖 Applied Injection Rules"):
            for rule_name, rule_desc in injection_rules.items():
                st.markdown(f"""
                <div class="step-box" style="background-color: #f0f8ff; border-left: 4px solid #007bff;">
                    <div class="step-title">{rule_name}</div>
                    <div class="step-text">{rule_desc}</div>
                </div>
                """, unsafe_allow_html=True)

    # Debug information in expander (useful for development)
    with st.expander("🔧 Debug Info"):
        st.write("Step Labels:", step_labels)
        st.write("Original steps count:", len(original_steps))
        st.write("Injected steps count:", len(injected_steps))
        st.write("Modified count (step_label=1):", modified_count)

def display_injection_results(response_json, model_type: str):
    """
    Unified result display for all injection models and modes (single/comprehensive).
    """
    
    # Extract the main data
    if isinstance(response_json, dict) and response_json.get("status") == "success":
        data = response_json.get("result") or response_json.get("output") or response_json
    else:
        data = response_json

    # Handle comprehensive mode (list of variants)
    if isinstance(data, list):
        st.subheader(f"🔄 {model_type} Injection - {len(data)} Variants Generated")
        
        # Show overall summary based on step_labels
        total_modified_steps = 0
        for variant in data:
            step_labels = variant.get("step_labels") or []
            total_modified_steps += sum(step_labels)
        
        st.info(f"Total modified steps across all variants: {total_modified_steps}")
        
        # Create tabs for each variant
        tabs = st.tabs([f"Variant {i+1}" for i in range(len(data))])
        for i, (tab, variant) in enumerate(zip(tabs, data)):
            with tab:
                show_variant(variant, variant_index=i+1, model_type=model_type)
        return

    # Single variant (dict)
    if isinstance(data, dict):
        st.subheader(f"{model_type} Injection Result")
        show_variant(data, variant_index=None, model_type=model_type)
        return

    # Fallback for unknown format
    st.warning("Could not parse the response format. Showing raw data:")
    st.json(response_json)
# Main app router
if st.session_state.page == "Detection":
    detection_page()
else:
    injection_page()