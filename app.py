import streamlit as st
import os
import tempfile
import uuid
from rag_engine import ClauseLensEngine

# Page Config
st.set_page_config(page_title="ClauseLens", page_icon="🔍", layout="wide")

# --- Session Management ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# Sidebar
with st.sidebar:
    st.header("🗂️ Session Manager")
    
    # Session Selector
    # Simple implementation: Allow user to type a session name to switch/create
    custom_session = st.text_input("Session Name", value=st.session_state.session_id)
    if custom_session != st.session_state.session_id:
        st.session_state.session_id = custom_session
        st.rerun()
    
    st.caption(f"Current ID: {st.session_state.session_id}")
    
    if st.button("🗑️ Clear Current Session Data"):
        engine = ClauseLensEngine(st.session_state.session_id)
        engine.clear_session()
        st.success("Session data cleared!")
        st.rerun()

    st.divider()
    
    st.header("📄 Document Upload")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        if st.button("Add to Knowledge Base"):
            engine = ClauseLensEngine(st.session_state.session_id)
            with st.spinner("Indexing..."):
                try:
                    num_chunks = engine.ingest_file(tmp_path)
                    st.success(f"Added {num_chunks} chunks to session.")
                    os.unlink(tmp_path)
                except Exception as e:
                    st.error(f"Error: {e}")

# Main Chat Interface
st.title("🔍 ClauseLens Pro")

engine = ClauseLensEngine(st.session_state.session_id)

# Initialize Chat History in UI
if "messages" not in st.session_state:
    st.session_state.messages = []

# Load History from Engine if UI is empty (e.g. on refresh)
# Accessing the memory directly to sync UI state
from rag_engine import get_session_history
history = get_session_history(st.session_state.session_id)
if not st.session_state.messages and history.messages:
    for msg in history.messages:
        role = "user" if msg.type == "human" else "assistant"
        st.session_state.messages.append({"role": role, "content": msg.content})

# Display Chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Ask about your policies..."):
    # User step
    st.session_state.messages.append({"role": "user", "content": prompt})
    engine.update_history("user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    # Assistant step
    with st.chat_message("assistant"):
        try:
            chain = engine.get_chain()
            response_stream = chain.stream(prompt)
            full_response = st.write_stream(response_stream)
            
            # Save to history
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            engine.update_history("ai", full_response)
            
        except ValueError as e:
            st.warning("Please upload a document first to start chatting!")
        except Exception as e:
            st.error(f"An error occurred: {e}")
