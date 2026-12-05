
import streamlit as st
import httpx
import time
from pathlib import Path
from uuid import uuid4

if __package__:
    from .chat_history import ChatHistory
else:
    from chat_history import ChatHistory

# Backend configuration
API_URL = "http://127.0.0.1:8000"

# Page configuration
st.set_page_config(
    page_title="AskMyDocs",
    page_icon="📚",
    layout="wide"
)

# Store only a random profile ID in the browser. Tabs share history while
# each tab's URL identifies the conversation currently open in that tab.
browser_profile = st.components.v2.component("askmydocs_browser_profile", isolate_styles=False, js="""
export default function({parentElement, setStateValue}) {
    if (parentElement.dataset.ready) return;
    parentElement.dataset.ready = "true";
    try {
        const key = "askmydocs.browser";
        const id = localStorage.getItem(key) || crypto.randomUUID();
        localStorage.setItem(key, id);
        setStateValue("id", id);
    } catch {
        setStateValue("id", "unavailable");
    }
}
""")
profile = browser_profile(key="browser_profile", on_id_change=lambda: None, height=0)
if not profile.id:
    st.stop()
browser_id = profile.id
if browser_id == "unavailable":
    if "temporary_profile" not in st.session_state:
        st.session_state.temporary_profile = str(uuid4())
    browser_id = st.session_state.temporary_profile
    st.info("Browser storage is unavailable. You can switch chats within this session.")

history = ChatHistory(Path(__file__).resolve().parents[1] / ".chat_history", browser_id)
chats = history.chats()
if st.session_state.get("messages"):
    migrated_id = history.create(st.session_state.get("document_id"))
    history.append(migrated_id, st.session_state.pop("messages"))
    st.query_params["chat"] = str(migrated_id)
    chats = history.chats()
if not chats:
    history.create()
    chats = history.chats()
chat_id = next((key for key in chats if str(key) == st.query_params.get("chat")), next(iter(chats)))
if st.query_params.get("chat") != str(chat_id):
    st.query_params["chat"] = str(chat_id)
chat = chats[chat_id]
messages = history.messages(chat_id)
document_key = f"document_{chat_id}"


def open_chat(selected_id):
    st.query_params["chat"] = str(selected_id)
    st.rerun()


# Send a question to the backend
def ask_backend(question, document_id):
    response = httpx.post(
        f"{API_URL}/ask",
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

    st.header("Chat history")
    if st.button("New chat"):
        open_chat(history.create(chat["document_id"]))
    for saved in chats.values():
        title = saved["title"] or "New chat"
        if st.button(f"{saved['id']} · {title}", key=f"chat_{saved['id']}",
                     type="primary" if saved["id"] == chat_id else "secondary"):
            open_chat(saved["id"])
    if profile.id != "unavailable":
        st.link_button("Open chat in new tab", f"?chat={chat_id}")

    st.divider()
    st.header("Documents")

    with st.form("upload_pdf"):
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
        add_pdf = st.form_submit_button("Add PDF")

    if add_pdf and uploaded is None:
        st.warning("Choose a PDF first.")
    elif add_pdf:
        try:
            with st.spinner("Indexing your PDF…"):
                result = httpx.post(
                    f"{API_URL}/documents",
                    files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                    timeout=180.0,
                )
                result.raise_for_status()
            st.session_state[document_key] = result.json()["doc_id"]
            st.success(f"{uploaded.name} is ready for questions.")
        except httpx.HTTPStatusError as exc:
            try:
                detail = exc.response.json().get("detail")
            except ValueError:
                detail = None
            st.error(detail or "The backend could not index this PDF.")
        except httpx.RequestError:
            st.error("Could not confirm the upload. Check the document list and try again if needed.")

    try:
        response = httpx.get(f"{API_URL}/documents", timeout=15.0)
        response.raise_for_status()
        documents = response.json()
    except httpx.HTTPError:
        documents = []
        st.error("Could not load documents. Check that the FastAPI server is running.")
        if st.button("Retry"):
            st.rerun()
    else:
        if not documents:
            st.info("Add a PDF above to start asking questions.")

    labels = {doc["doc_id"]: doc["source"] for doc in documents}
    document_id = chat["document_id"]
    if labels:
        options = list(labels)
        if document_id and document_id not in labels:
            options.insert(0, document_id)
            labels[document_id] = f"{document_id} (unavailable)"
        selected = st.selectbox("Select a document", options, format_func=labels.get,
                                index=options.index(document_id) if document_id else 0, key=document_key)
        if selected != document_id:
            if messages:
                open_chat(history.create(selected))
            history.set_document(chat_id, selected)
            document_id = selected

    st.divider()

    st.subheader("Example Questions")

    st.write("What is the late fee?")
    st.write("What is the university tuition fee?")

    st.divider()

    if st.button("Clear Conversation", use_container_width=True):
        history.clear(chat_id)
        st.rerun()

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
for message in messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            display_answer(message)
        else:
            st.write(message["content"])


# Question input
question = st.chat_input("Ask a question about your document...", key=f"question_{chat_id}",
                         disabled=document_id not in {doc["doc_id"] for doc in documents})

if question and question.strip():

    question = question.strip()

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

        history.append(chat_id, [{"role": "user", "content": question}, message])
        st.rerun()
