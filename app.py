
import streamlit as st
import httpx
import time

# Backend configuration
API_URL = "http://127.0.0.1:8000/ask"

# Page configuration
st.set_page_config(
    page_title="AskMyDocs",
    page_icon="📚",
    layout="wide"
)

# Initialize conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Send a question to the backend
def ask_backend(question, document_id):
    response = httpx.post(
        API_URL,
        json={
            "question": question,
            "document_id": document_id
        },
        timeout=60.0
    )

    response.raise_for_status()
    return response.json()


# Display assistant answer and citations
def display_answer(message):
    if message.get("error"):
        st.error(message["content"])
        return

    if message.get("sources"):
        st.markdown(message["content"])

        with st.expander("View source citations"):
            for source in message["sources"]:
                st.markdown(f"**Citation [{source['id']}]**")
                st.write(f"Document: {source['source']}")

                if "page" in source:
                    st.write(f"Page: {source['page']}")

                st.divider()

    else:
        st.warning("Insufficient evidence")
        st.write(message["content"])

    if "response_time" in message:
        st.caption(
            f"Response time: {message['response_time']:.2f} seconds"
        )


# Sidebar
with st.sidebar:
    st.title("📚 AskMyDocs")
    st.caption("AI Document Assistant")

    st.divider()
    st.header("Documents")

    documents = {
        "Library Policy (Demo)": "library-policy"
    }

    selected_document = st.selectbox(
        "Select a document",
        list(documents.keys())
    )

    document_id = documents[selected_document]

    st.info("Currently connected to the backend demo document.")

    st.divider()

    st.subheader("Example Questions")

    st.write("What is the late fee?")
    st.write("What is the university tuition fee?")

    st.divider()

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []

    st.divider()
    st.caption("COMP 3106 | Group 69")


# Main interface
st.title("AskMyDocs")

st.caption(
    "Retrieval-Augmented Question Answering System"
)

st.markdown(
    "Ask questions about your documents and receive "
    "answers supported by source citations."
)

st.divider()

# Display existing conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            display_answer(message)
        else:
            st.write(message["content"])


# Question input
question = st.chat_input("Ask a question about your document...")

if question and question.strip():

    question = question.strip()

    # Save user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Analyzing your question..."):

            start_time = time.perf_counter()

            try:
                result = ask_backend(question, document_id)

                elapsed_time = time.perf_counter() - start_time

                message = {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "response_time": elapsed_time
                }

            except httpx.TimeoutException:
                message = {
                    "role": "assistant",
                    "content": "The request timed out. Please try again.",
                    "error": True
                }

            except httpx.ConnectError:
                message = {
                    "role": "assistant",
                    "content": "Cannot connect to the backend. "
                               "Make sure FastAPI is running.",
                    "error": True
                }

            except httpx.HTTPStatusError as error:

                try:
                    detail = error.response.json().get(
                        "detail", "Request failed."
                    )
                except ValueError:
                    detail = "Request failed."

                message = {
                    "role": "assistant",
                    "content": f"Backend error: {detail}",
                    "error": True
                }

            except Exception:
                message = {
                    "role": "assistant",
                    "content": "An unexpected error occurred.",
                    "error": True
                }

        display_answer(message)

        st.session_state.messages.append(message)
