import streamlit as st
import os
from agent import query_platform

st.set_page_config(page_title="AI Retail Demand Agent", page_icon="📈", layout="centered")

st.title("📈 Autonomous Retail Demand Agent")
st.caption("Powered by Gemini-3.1-Flash-Lite, LangChain, and an Enterprise XGBoost Predictive Engine.")

with st.sidebar:
    st.header("🔑 Authentication")
    st.markdown("This platform requires you to bring your own credentials to prevent resource abuse.")
    
    user_api_key = st.text_input(
        "Enter your Gemini API Key:", 
        type="password", 
        placeholder="AIzaSy...",
        help="Get a free API key from Google AI Studio to unlock execution."
    )
    
    st.divider()
    
    if user_api_key:
        os.environ["GOOGLE_API_KEY"] = user_api_key
        st.success("Your API Key has been applied successfully!")
    else:
        if "GOOGLE_API_KEY" in os.environ:
            del os.environ["GOOGLE_API_KEY"]
        st.warning("🔒 Execution is locked. Please provide your personal API key above.")

    st.divider()
    st.header("🔬 Engineering R&D Insights")
    st.markdown("""
    **Architectural Choices:**
    * **XGBoost (In Production):** Chosen for tabular data efficiency, microsecond latency, and near-zero CPU footprint.
    * **LSTM Network (Isolated in R&D):** Evaluated parallelly but rejected for production due to high compute overhead and similar error rates.
    """)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your AI Demand Forecasting Analyst. Please provide your Gemini API Key in the sidebar, then ask me about store sales, historical anomalies, or economic correlations."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("e.g., Check store 1 for anomalies and forecast the next 3 weeks."):
    
    if not os.environ.get("GOOGLE_API_KEY"):
        st.error("⛔ Execution Blocked: You must enter your personal Gemini API Key in the sidebar to process queries.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
            
        with st.chat_message("assistant"):
            with st.spinner("Agent is analyzing data structures and invoking predictive tools..."):
                response = query_platform(user_input)
                
                ai_response = "Error executing query. Please check server logs."
                if "messages" in response:
                    for msg in reversed(response["messages"]):
                        if msg.type == "ai" and msg.content:
                            if isinstance(msg.content, list):
                                text_blocks = [block['text'] for block in msg.content if isinstance(block, dict) and 'text' in block]
                                ai_response = "\n".join(text_blocks)
                            elif isinstance(msg.content, str):
                                ai_response = msg.content
                            break
                
                st.markdown(ai_response)
                
        st.session_state.messages.append({"role": "assistant", "content": ai_response})
