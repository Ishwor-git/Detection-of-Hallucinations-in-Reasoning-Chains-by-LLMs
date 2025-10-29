# main_app.py
import streamlit as st
import json
import requests
import plotly.express as px


st.set_page_config(
    page_title="Hallucination Detection & Injection System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


DETECTION_API = "http://127.0.0.1:8000/api/detection"
INJECTION_API = "http://127.0.0.1:8000"
INJECTION_ENDPOINTS = {
    "Heuristic": f"{INJECTION_API}/inject/heuristic",
    "Adversarial": f"{INJECTION_API}/inject/adversarial",
    "Prompting": f"{INJECTION_API}/inject/prompting",
    "Sentiment-based": f"{INJECTION_API}/inject/sentiment"
}


if "page" not in st.session_state:
    st.session_state.page = "Detection"  # Default page

def go_to_injection():
    st.session_state.page = "Injection"

def go_to_detection():
    st.session_state.page = "Detection"



def detection_page():
    st.markdown('<h1 style="text-align:center;color:#1f77b4;">🔍 Hallucination Detection System</h1>', unsafe_allow_html=True)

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
    if st.button(" Analyze for Hallucinations", type="primary", use_container_width=True):
        if not context or not question or not reasoning_steps:
            st.error("Please provide context, question, and reasoning steps.")
            return
        
        payload = {"context": context, "question": question, "reasoning_steps": reasoning_steps}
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
    if st.button(" Go to Injection System"):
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
            st.markdown(f"**Step {idx}:** {step}  (Confidence: {confidence})")

    total_steps = len(results)
    if hallucinated_steps == 0:
        st.success("All reasoning steps are consistent — no hallucinations detected!")
    else:
        st.warning(f"{hallucinated_steps} out of {total_steps} steps are hallucinated.")

    # Pie chart
    labels = ["Consistent", "Inconsistent"]
    values = [total_steps - hallucinated_steps, hallucinated_steps]
    fig = px.pie(values=values, names=labels, title="Consistency Distribution", color=labels)
    st.plotly_chart(fig, use_container_width=True)



def injection_page():
    st.markdown('<h1 style="text-align:center;color:#e83e8c;">Hallucination Injection System</h1>', unsafe_allow_html=True)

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

    st.markdown("""
    Use this interface to inject hallucinations into reasoning steps:
    - **Heuristic**: Rule-based modification  
    - **Adversarial**: Text-level adversarial edits  
    - **Prompting**: LLM-style hallucination generation  
    - **Sentiment-based**: Flip reasoning tone or sentiment  
    """)

    input_json = st.text_area("Paste JSON input here:", height=300, placeholder="Enter JSON data...")

    if st.button("Run Injection"):
        try:
            data = json.loads(input_json)
            payload = {"data": data, "mode": mode, "pure": pure}

            if model_type == "Adversarial":
                payload.update({
                    "strategy": strategy,
                    "max_edits": max_edits,
                    "num_variants": num_variants
                })

            with st.spinner(f"Running {model_type} injection..."):
                response = requests.post(INJECTION_ENDPOINTS[model_type], json=payload)

            if response.status_code == 200:
                res_json = response.json()
                if res_json.get("status") == "success":
                    st.success(f"{model_type} Injection Completed")
                    st.subheader("🔹 Output JSON")
                    st.json(res_json["result"])
                else:
                    st.error(f"Error: {res_json.get('message', 'Unknown error')}")
            else:
                st.error(f"API Error {response.status_code}")
                st.code(response.text)

        except json.JSONDecodeError:
            st.error("Invalid JSON input.")
        except Exception as e:
            st.error(f"Error: {str(e)}")

    st.markdown("---")
    st.info("Want to return to the Detection system?")
    if st.button(" Go to Detection System"):
        go_to_detection()



if st.session_state.page == "Detection":
    detection_page()
else:
    injection_page()
