
import streamlit as st
import requests

BASE_URL = "http://127.0.0.1:8000"

st.title("Document Retrieval & Evaluation")
st.caption("Agent automatically chooses the best retrieval strategy: Keyword / Semantic / Hybrid")

uploaded_file = st.file_uploader("Upload a PDF, DOCX, or TXT file", type=["pdf", "docx", "txt"])
if uploaded_file:
    if st.button("Upload"):
        uploaded_file.seek(0)
        files = {"file": (uploaded_file.name, uploaded_file.read())}
        response = requests.post(f"{BASE_URL}/upload", files=files)
        data = response.json()
        st.success(data.get("message"))
        st.write(f"Chunks created: {data.get('chunks')}")
        st.write(f"Total in DB: {data.get('total_in_db')}")

st.divider()

query = st.text_input("Enter your query")
if st.button("Search"):
    if query:
        try:
            response = requests.post(f"{BASE_URL}/query", params={"query": query}, timeout=10)
            data = response.json()
            
            st.info(f"Strategy: **{data.get('strategy').upper()}**")
            
            chunks = data.get("retrieved_chunks", [])
            sentences = data.get("relevant_sentences", [])

            if sentences:
                st.write("### 🎯 Most Relevant Results")
                for i, sent in enumerate(sentences, 1):
                    st.success(f"{i}. {sent}")
            
            if chunks:
                st.write("**Retrieved Chunks:**")
                for i, chunk in enumerate(chunks, 1):
                    with st.expander(f"Chunk {i}"):
                        st.write(chunk)
            else:
                st.warning("⚠️ No results found. Please upload documents first or try a different query.")
                    
        except Exception as e:
            st.error(f"Error: {e}")

st.divider()

if st.button("Calculate Evaluation Metrics"):
    try:
        response = requests.get(f"{BASE_URL}/calculate")
        metrics = response.json()
        st.json(metrics)
    except Exception as e:
        st.error(f"Error: {e}")