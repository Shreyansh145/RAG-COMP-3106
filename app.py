import streamlit as st

st.set_page_config(
    page_title="AskMyDocs",
    page_icon="📚",
    layout="wide"
)

st.title("AskMyDocs")

st.caption(
    "An AI-powered document question-answering system"
)

with st.sidebar:
    st.header("Documents")

    st.selectbox(
        "Select document",
        ["Library Policy"]
    )

st.info("Ask a question about your selected document.")

question = st.chat_input("Enter your question")

if question:
    with st.chat_message("user"):
        st.write(question)