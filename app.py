import streamlit as st
from agent import next_turn, new_state, score_explanation, MAX_QUESTIONS
from rubric import RUBRIC, MAX_PER_CRITERION

st.set_page_config(page_title="Teach-Back Agent", page_icon="🎓")
st.title("🎓 Teach-Back Agent")
st.caption("Teach Pip a topic. Pip will ask questions until it understands.")

if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.state = new_state()
    st.session_state.report = None

for m in st.session_state.history:
    role = "assistant" if m["role"] == "model" else "user"
    with st.chat_message(role):
        st.markdown(m["text"])

prompt = st.chat_input(
    "Explain a topic to Pip...", disabled=st.session_state.state["done"]
)
if prompt:
    st.session_state.history.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.spinner("Pip is thinking..."):
        try:
            message, state = next_turn(
                st.secrets["GEMINI_API_KEY"],
                st.session_state.history,
                st.session_state.state,
            )
            st.session_state.state = state
            st.session_state.history.append({"role": "model", "text": message})
            st.rerun()
        except Exception as e:
            st.session_state.history.pop()  # remove the unanswered message
            st.error("Google's AI is busy right now. Please send your message again in a few seconds.")
            st.caption(f"Details: {e}")

# Score card: appears once Pip has finished learning
if st.session_state.state["done"]:
    if st.session_state.report is None:
        with st.spinner("Scoring your explanation..."):
            try:
                st.session_state.report = score_explanation(
                    st.secrets["GEMINI_API_KEY"],
                    st.session_state.history,
                    st.session_state.state,
                )
            except Exception as e:
                st.error("Scoring failed. Click the button to try again.")
                st.caption(f"Details: {e}")
                if st.button("Retry scoring"):
                    st.rerun()

    report = st.session_state.report
    if report:
        st.divider()
        st.header("📊 Your score card")
        st.metric("Total score", f"{report['total']} / {report['max']}")
        st.write(report["summary"])

        for c in report["criteria"]:
            st.markdown(f"**{c['name']}: {c['score']} / {MAX_PER_CRITERION}**")
            st.progress(c["score"] / MAX_PER_CRITERION)
            st.write(c["feedback"])
            st.caption(f"Evidence: \"{c['evidence']}\"")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("✅ Strengths")
            for s in report["strengths"]:
                st.write(f"- {s}")
        with col2:
            st.subheader("🔧 To improve")
            for s in report["improvements"]:
                st.write(f"- {s}")

        st.caption(
            "This is formative feedback to help you learn. It is not a replacement for exams."
        )

with st.expander("How is the score calculated? (rubric)"):
    for name, r in RUBRIC.items():
        st.markdown(f"**{name}**: {r['meaning']}")
        st.write(f"0 = {r['0']}")
        st.write(f"1 = {r['1']}")
        st.write(f"2 = {r['2']}")

# Sidebar: Pip's live understanding state
state = st.session_state.state
with st.sidebar:
    st.header("🧠 Pip's understanding")
    st.write(f"**Topic:** {state['topic'] or '-'}")
    st.write(f"**Questions asked:** {state['questions_asked']} / {MAX_QUESTIONS}")
    if state["answer_quality"]:
        st.write(f"**Your last answer:** {state['answer_quality']}")
    if state["focus"]:
        st.info(f"Pip is confused about: {state['focus']}")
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
        st.session_state.report = None
        st.rerun()