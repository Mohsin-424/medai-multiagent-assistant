import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from agents import medical_graph

st.set_page_config(page_title="MedAI Multi-Agent Assistant", page_icon="🩺", layout="wide")

with st.sidebar:
    st.title("🩺 MedAI Settings")
    mode = st.radio("Select User Mode:", ["Layman / Patient", "Doctor / Clinician"])
    st.divider()
    st.markdown("**Active Free Tools:**")
    st.markdown("- 📚 Gale Encyclopedia RAG (ChromaDB)")
    st.markdown("- 💊 OpenFDA Drug Labeling API")
    st.markdown("- 🔬 PubMed E-Utilities API")
    st.divider()
    st.warning(
        "**Medical Disclaimer:** Educational AI prototype based on the 3rd Edition "
        "Gale Encyclopedia of Medicine and public APIs. Not a substitute for professional medical diagnosis."
    )

st.title("MedAI: Multi-Agent Diagnostic Assistant")
st.caption(f"Current Mode: **{mode}** | Powered by LangGraph, Groq (openai/gpt-oss-120b) & Gale RAG")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Describe symptoms, a disease, or a medication..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Agents are consulting Gale Encyclopedia, OpenFDA & PubMed..."):
            result = medical_graph.invoke(
                {"messages": [HumanMessage(content=prompt)], "mode": mode}
            )
            final_msg = result["messages"][-1]
            answer = final_msg.content if isinstance(final_msg, AIMessage) else str(final_msg)
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
