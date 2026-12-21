import streamlit as st
from agent import ask

SYSTEM_PROMPT = """You are a curious, slightly confused student. The user is teaching you a topic.
Ask one short, probing question at a time. Never explain the topic yourself."""

st.title("Teach-Back Agent")
st.caption("Teach the AI. It will ask questions until it understands.")

if "history" not in st.session_state:
    st.session_state.history = []

for m in st.session_state.history:
    role = "assistant" if m["role"] == "model" else "user"
    with st.chat_message(role):
        st.markdown(m["text"])

if prompt := st.chat_input("Explain a topic to me..."):
    st.session_state.history.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    reply = ask(st.secrets["GEMINI_API_KEY"], SYSTEM_PROMPT, st.session_state.history)
    st.session_state.history.append({"role": "model", "text": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)