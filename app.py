import streamlit as st
from agent import next_turn, new_state

st.set_page_config(page_title="Teach-Back Agent", page_icon="🎓")
st.title("🎓 Teach-Back Agent")
st.caption("Teach Pip a topic. Pip will ask questions until it understands.")

if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.state = new_state()

for m in st.session_state.history:
    role = "assistant" if m["role"] == "model" else "user"
    with st.chat_message(role):
        st.markdown(m["text"])

if prompt := st.chat_input("Explain a topic to Pip..."):
    st.session_state.history.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.spinner("Pip is thinking..."):
        try:
            question, state = next_turn(
                st.secrets["GEMINI_API_KEY"],
                st.session_state.history,
                st.session_state.state,
            )
            st.session_state.state = state
            st.session_state.history.append({"role": "model", "text": question})
            with st.chat_message("assistant"):
                st.markdown(question)
        except Exception as e:
            st.session_state.history.pop()  # remove the unanswered message
            st.error("Google's AI is busy right now. Please send your message again in a few seconds.")
            st.caption(f"Details: {e}")

# Sidebar: Pip's live understanding state
state = st.session_state.state
with st.sidebar:
    st.header("🧠 Pip's understanding")
    st.write(f"**Topic:** {state['topic'] or '-'}")
    st.write(f"**Questions asked:** {state['questions_asked']}")
    st.subheader("✅ Understood")
    for item in state["understood"] or ["(nothing yet)"]:
        st.write(f"- {item}")
    st.subheader("❓ Gaps")
    for item in state["gaps"] or ["(none found yet)"]:
        st.write(f"- {item}")
    st.subheader("⚠️ Misconceptions")
    for item in state["misconceptions"] or ["(none found yet)"]:
        st.write(f"- {item}")
    if st.button("Start over"):
        st.session_state.history = []
        st.session_state.state = new_state()
        st.rerun()