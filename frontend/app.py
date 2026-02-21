import requests
import streamlit as st

BACKEND_URL = st.sidebar.text_input("Backend URL", "http://localhost:8000")

st.title("Unified RAG Knowledge Assistant")
st.caption("Query documents, JSON/XML, CSV, and SQLite from one chat interface.")

uploaded_files = st.file_uploader(
    "Upload knowledge sources",
    type=["pdf", "docx", "pptx", "txt", "md", "json", "xml", "csv", "db", "sqlite", "sqlite3"],
    accept_multiple_files=True,
)

if st.button("Ingest files", type="primary"):
    if not uploaded_files:
        st.warning("Please upload at least one file.")
    else:
        files_payload = [
            ("files", (f.name, f.getvalue(), "application/octet-stream")) for f in uploaded_files
        ]
        try:
            r = requests.post(f"{BACKEND_URL}/ingest", files=files_payload, timeout=120)
            r.raise_for_status()
            st.success(f"Ingested: {', '.join(r.json().get('ingested', []))}")
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask anything across your data"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                r = requests.post(f"{BACKEND_URL}/query", json={"question": prompt}, timeout=180)
                r.raise_for_status()
                payload = r.json()
                answer = payload.get("answer", "No answer generated")
                sources = payload.get("sources", [])
                sql_query = payload.get("sql_query")
                sql_rows = payload.get("sql_rows", [])

                st.markdown(answer)
                if sources:
                    st.caption("Sources: " + ", ".join(sources))
                if sql_query:
                    st.code(sql_query, language="sql")
                if sql_rows:
                    st.dataframe(sql_rows)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                })
            except Exception as exc:
                error_msg = f"Query failed: {exc}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
