import streamlit as st
import requests

# --- CONFIGURATION ---
st.set_page_config(
    page_title="STSW Safety Assistant", 
    page_icon="🏗️", 
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .stChatMessage { border-radius: 15px; margin-bottom: 10px; }
    .citation-box { 
        font-size: 0.85rem; 
        color: #6c757d; 
        border-top: 1px solid #ddd; 
        padding-top: 10px; 
        margin-top: 10px; 
    }
    </style>
    """, unsafe_allow_html=True)

# --- SESSION STATE INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = []
    
    # Initial load of last 5 conversations from Backend
    try:
        res = requests.get(f"{API_URL}/history/load")
        if res.status_code == 200:
            past_data = res.json()
            for turn in past_data:
                # Sync local session state with saved JSON history
                st.session_state.messages.append({"role": "user", "content": turn["question"]})
                st.session_state.messages.append({"role": "assistant", "content": turn["answer"]})
    except Exception as e:
        st.sidebar.error("Could not connect to Safety Brain. Is the backend running?")

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.title("🏗️ Control Panel")
    st.info("This AI observes the Safety Manual. Greetings are handled locally; technical queries trigger the RAG engine.")
    
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        try:
            res = requests.delete(f"{API_URL}/history/clear")
            if res.status_code == 200:
                st.session_state.messages = []
                st.success("History wiped!")
                st.rerun()
            else:
                st.error(f"Backend failed to clear: {res.text}")
        except Exception as e:
            st.error(f"Connection Error: {e}")

    st.divider()
    st.write("**Recent Context:** The assistant remembers the last 5 exchanges to maintain continuity.")

# --- MAIN CHAT INTERFACE ---
st.title("🏗️ STSW Safety Manual AI")
st.caption("Agentic Compliance Assistant | Powered by Grok & LangGraph")

# Display existing messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- CHAT INPUT ---
if prompt := st.chat_input("Ask about safety protocols..."):
    # 1. Immediate UI update for User message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Call FastAPI Agentic Backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Prepare payload with history for the Agent to "reason" over
                payload = {
                    "question": prompt,
                    "history": st.session_state.messages[:-1] 
                }
                
                response = requests.post(f"{API_URL}/chat", json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    ans = data.get("answer", "")
                    pages = data.get("page_numbers", [])
                    
                    # Construct display text
                    display_text = ans
                    
                    # Logic: If the Agentic Engine found pages and hasn't already 
                    # typed them out, we append a citation footer.
                    citation_footer = ""
                    if pages:
                        citation_footer = f"\n\n<div class='citation-box'><b>Citations:</b> Manual Page(s) {', '.join(map(str, pages))}</div>"
                    
                    # Render response
                    st.markdown(display_text, unsafe_allow_html=True)
                    if citation_footer:
                        st.markdown(citation_footer, unsafe_allow_html=True)
                    
                    # Save to session state (without the HTML footer for the next LLM turn)
                    st.session_state.messages.append({"role": "assistant", "content": ans})
                
                else:
                    st.error(f"Error {response.status_code}: The Safety Brain is offline.")

            except Exception as e:
                st.error(f"Connection Error: Ensure FastAPI is running on port 8000.")