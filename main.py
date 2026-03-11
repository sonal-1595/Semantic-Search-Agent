from fastapi import FastAPI, UploadFile, File
import fitz  
import camelot 
import docx  
import easyocr 
from openai import OpenAI
import chromadb
import os
import json
from io import BytesIO
import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from rouge_score import rouge_scorer
import nltk
nltk.download('punkt', quiet=True)
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="chroma_db")

app = FastAPI()
retrieved_texts_all_strategies = {}  
ground_truth = {}
documents_text = {}
reader = None

def get_reader():
    global reader
    if reader is None:
        reader = easyocr.Reader(['en'], gpu=False)
    return reader

def extract_pdf_content(file_bytes):
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    full_text = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            full_text.append(text)
        images = page.get_images(full=True)
        if images:
            ocr_reader = get_reader()
            for img in images:
                xref = img[0]
                pix = fitz.Pixmap(doc, xref)
                img_pil = pix.get_pil_image()
                ocr_text = ocr_reader.readtext(np.array(img_pil), detail=0)
                if ocr_text:
                    full_text.append(" ".join(ocr_text))
    return full_text

# def extract_pdf_complex_tables(file_bytes):
#     temp_pdf_path = "temp.pdf"
#     with open(temp_pdf_path, "wb") as f:
#         f.write(file_bytes)
#     tables_text = []
#     tables = camelot.read_pdf(temp_pdf_path, pages="all")
#     for table in tables:
#         tables_text.append(table.df.to_string(index=False, header=True))
#     os.remove(temp_pdf_path)
#     return tables_text

def extract_pdf_complex_tables(file_bytes):
    temp_pdf_path = "temp.pdf"
    with open(temp_pdf_path, "wb") as f:
        f.write(file_bytes)

    tables_text = []
    tables = camelot.read_pdf(temp_pdf_path, pages="all")

    for table in tables:
        df = table.df

        headers = df.iloc[0]          # first row as headers
        df = df[1:]                   # remaining rows as data

        for _, row in df.iterrows():
            row_text = ", ".join(
                f"{headers[i]}: {row[i]}"
                for i in range(len(headers))
                if str(row[i]).strip()
            )
            tables_text.append(row_text)

    os.remove(temp_pdf_path)
    return tables_text

def extract_docx_content(file_bytes):
    doc = docx.Document(BytesIO(file_bytes))
    full_text = []
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text)
    for table in doc.tables:
        table_text = ""
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            table_text += row_text + "\n"
        if table_text.strip():
            full_text.append(table_text)
    
    if doc.part._rels:
        ocr_reader = get_reader()
        for rel in doc.part._rels:
            rel = doc.part._rels[rel]
            if "image" in rel.target_ref:
                img = rel.target_part.blob
                img_array = np.frombuffer(img, np.uint8)
                ocr_text = ocr_reader.readtext(img_array, detail=0)
                if ocr_text:
                    full_text.append(" ".join(ocr_text))
    return full_text

def clean_preprocess(data):
    return [line.lower().strip() for line in data if line.strip()]

def get_sentence_embedding(sentence):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=sentence
    )
    return np.array(response.data[0].embedding)

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2) if norm1 and norm2 else 0

def topic_based_chunking(cleaned_data, similarity_threshold=0.90, max_chunk_size=150):
    full_text = " ".join(cleaned_data)
    
    sentences = []
    for sent in full_text.split('.'):
        sent = sent.strip()
        if sent and len(sent.split()) > 3:
            sentences.append(sent + '.')
    
    if not sentences:
        return [full_text]
    
    print(f"Getting embeddings for {len(sentences)} sentences...")
    embeddings = []
    for i, sent in enumerate(sentences):
        emb = get_sentence_embedding(sent)
        embeddings.append(emb)
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(sentences)} sentences")
    
    chunks = []
    current_chunk = [sentences[0]]
    current_words = len(sentences[0].split())
    
    for i in range(1, len(sentences)):
        similarity = cosine_similarity(embeddings[i-1], embeddings[i])
        sentence_words = len(sentences[i].split())
        
        if similarity < similarity_threshold or (current_words + sentence_words) > max_chunk_size:
            chunk_text = " ".join(current_chunk)
            chunks.append(chunk_text)
            current_chunk = [sentences[i]]
            current_words = sentence_words
        else:
            current_chunk.append(sentences[i])
            current_words += sentence_words
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    print(f"Created {len(chunks)} topic-based chunks")
    return chunks

def save_chunks(chunked_data, file_name):
    os.makedirs("chunks", exist_ok=True)
    fileName = file_name.split(".")[0] + "_chunk.txt"
    file_path = os.path.join("chunks", fileName)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(chunked_data, f, ensure_ascii=False, indent=2)
    return True

def embedding(chunked_data, file_name):
    embeddings = []
    fileName = file_name.split(".")[0] + "_chunk.txt"
    for i, chunk in enumerate(chunked_data):
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=chunk
        )
        vector = response.data[0].embedding
        embeddings.append(vector)
        collection.add(
            ids=[f"{fileName}_chunk_{i}"],
            embeddings=[vector],
            metadatas=[{"document": fileName, "chunk_index": i}],
            documents=[chunk]
        )
    return embeddings

def heuristic_strategy(query):
    query_lower = query.lower()
    words = query_lower.split()
    length = len(words)
    
    if any(phrase in query_lower for phrase in ["what is", "define", "definition of", "meaning of"]):
        return "hybrid"
    
    if '"' in query or "'" in query:
        return "keyword"
    
    if length <= 3:
        return "keyword"
    
    if any(word in query_lower for word in ["how does", "why does", "explain how", "explain why"]):
        return "semantic"
    
    if length > 10:
        return "semantic"
    
    return "hybrid"

def llm_strategy(query):
#     prompt = f"""Analyze this query and choose the best search strategy.

# Query: "{query}"

# Strategy definitions:
# - keyword: Use for specific terms, definitions, exact phrases, names, technical lookups, "what is X" questions
# - semantic: Use for conceptual questions, explanations needing context, "how does X work", "why does X happen"  
# - hybrid: Use for queries mixing specific entities with conceptual questions, comparisons, or analysis

# Examples:
# "what is prompt engineering" → hybrid
# "explain how transformers work" → semantic
# "Tesla's impact on EV market" → hybrid
# "machine learning" → keyword
# "how can I improve my prompts" → semantic

# Choose: keyword, semantic, or hybrid
# Respond with ONLY the strategy name."""
    prompt = f"""
        Classify the search query into one category.
        
        Query: {query}
        
        keyword → exact terms, names, short lookups
        semantic → explanations, how/why questions
        hybrid → mix of both
        
        Answer with only:
        keyword
        semantic
        hybrid
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        # messages=[{"role": "user", "content": prompt}],
        messages=[
            {"role": "system", "content": "You classify search queries."},
            {"role": "user", "content": prompt}],
        max_tokens=10,
        temperature=0
    )
    
    strategy = response.choices[0].message.content.strip().lower()
    return strategy if strategy in ["keyword", "semantic", "hybrid"] else "hybrid"

def extract_relevant_sentences(query, chunks):
    query_terms = set(query.lower().split())
    results = []

    for chunk in chunks:
        # sentences = chunk.split(".")
        import re
        sentences = re.split(r"[.\n]", chunk)
        for sent in sentences:
            sent_words = set(sent.lower().split())
            overlap = len(query_terms & sent_words)

            if overlap > 0:
                results.append((sent.strip(), overlap))

    results = sorted(results, key=lambda x: x[1], reverse=True)

    return [r[0] for r in results[:5]]

def hybrid_search_rrf(query, top_k=5):
    rrf_scores = {}
    k = 60
    
    if documents_text:
        corpus = [chunk for chunks in documents_text.values() for chunk in chunks]
        tokenized_corpus = [doc.split() for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = bm25.get_scores(query.split())
        top_indices = np.argsort(bm25_scores)[::-1][:top_k]
        
        for rank, idx in enumerate(top_indices, 1):
            doc = corpus[idx]
            rrf_scores[doc] = rrf_scores.get(doc, 0) + 1/(k + rank)
    
    if collection.count() > 0:
        query_embedding = client.embeddings.create(
            model="text-embedding-3-small",
            input=query
        ).data[0].embedding
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        for rank, doc in enumerate(results['documents'][0], 1):
            rrf_scores[doc] = rrf_scores.get(doc, 0) + 1/(k + rank)
    
    sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [doc for doc, score in sorted_results[:top_k]]

def calculate_chunk_relevance(query, chunk):
    query_words = set(query.lower().split())
    chunk_words = set(chunk.lower().split())
    
    if not query_words:
        return 0
    
    overlap = len(query_words & chunk_words)
    relevance = overlap / len(query_words)
    
    chunk_lower = chunk.lower()
    early_bonus = 0
    for word in query_words:
        if word in chunk_lower[:100]:
            early_bonus += 0.1
    
    return min(1.0, relevance + early_bonus)

@app.post("/upload")
async def upload_detect(file: UploadFile = File(...)):
    file_name = file.filename
    file_type = file_name.split(".")[-1].lower()
    content = await file.read()
    extracted_text = []

    if file_type == "pdf":
        extracted_text += extract_pdf_content(content)
        extracted_text += extract_pdf_complex_tables(content)
    elif file_type == "docx":
        extracted_text += extract_docx_content(content)
    else:
        extracted_text += [line for line in content.decode("utf-8").split("\n") if line.strip()]

    cleaned_data = clean_preprocess(extracted_text)
    chunked_data = sliding_window_chunking(cleaned_data)
    # chunked_data = topic_based_chunking(cleaned_data, similarity_threshold=0.75, max_chunk_size=150)
    saved_chunk = save_chunks(chunked_data, file_name)
    embeddings = embedding(chunked_data, file_name)
    documents_text[file_name] = chunked_data
    ground_truth[file_name] = chunked_data
    
    return {
        "message": "File Uploaded Successfully",
        "chunks": len(chunked_data),
        "total_in_db": collection.count()
    }

@app.post("/query")
async def query_user(query: str, min_relevance: float = 0.3):
    retrieved_texts = []
    
    # strategy = heuristic_strategy(query)
    strategy = llm_strategy(query)
    
    if strategy == "keyword":
        if documents_text:
            corpus = [chunk for chunks in documents_text.values() for chunk in chunks]
            tokenized_corpus = [doc.split() for doc in corpus]
            bm25 = BM25Okapi(tokenized_corpus)
            bm25_scores = bm25.get_scores(query.split())
            top_indices = np.argsort(bm25_scores)[::-1][:5]
            retrieved_texts = [corpus[i] for i in top_indices]
    
    elif strategy == "semantic":
        if collection.count() > 0:
            query_embedding = client.embeddings.create(
                model="text-embedding-3-small",
                input=query
            ).data[0].embedding
            
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=5
            )
            retrieved_texts = results['documents'][0]
    
    elif strategy == "hybrid":
        retrieved_texts = hybrid_search_rrf(query, top_k=5)
    
    filtered_chunks = []
    chunk_scores = []
    
    for chunk in retrieved_texts:
        relevance = calculate_chunk_relevance(query, chunk)
        filtered_chunks.append(chunk)
        chunk_scores.append(relevance)
    
    sorted_pairs = sorted(zip(filtered_chunks, chunk_scores), key=lambda x: x[1], reverse=True)
    
    high_quality = [(c, s) for c, s in sorted_pairs if s >= min_relevance]
    
    if not high_quality and sorted_pairs:
        high_quality = [sorted_pairs[0]]
    
    filtered_chunks = [chunk for chunk, score in high_quality]
    chunk_scores = [score for chunk, score in high_quality]
    relevant_sentences = extract_relevant_sentences(query, filtered_chunks)
    print("Relevant sentences retrived are : ", relevant_sentences)
    
    if query not in retrieved_texts_all_strategies:
        retrieved_texts_all_strategies[query] = {}
    retrieved_texts_all_strategies[query][strategy] = filtered_chunks
    
    return {
        "query": query,
        "strategy": strategy,
        "retrieved_chunks": filtered_chunks,
        "relevant_sentences": relevant_sentences,
        "relevance_scores": [round(s, 3) for s in chunk_scores],
        "total_fetched": len(retrieved_texts),
        "after_filtering": len(filtered_chunks)
    }

def interpret_score(score):
    if score >= 0.8:
        return "Excellent - Very high similarity"
    elif score >= 0.6:
        return "Good - Strong match"
    elif score >= 0.4:
        return "Fair - Moderate match"
    elif score >= 0.2:
        return "Poor - Weak match"
    else:
        return "Very Poor - Almost no match"

@app.get("/calculate")
def calculate_metrics(top_k_refs: int = 20):
    if not retrieved_texts_all_strategies:
        return {"error": "No queries made yet. Please search first."}
    
    if not ground_truth:
        return {"error": "No uploaded documents. Please upload documents first."}

    smoothing = SmoothingFunction().method1
    rouge = rouge_scorer.RougeScorer(['rouge1','rouge2','rougeL'], use_stemmer=True)
    results = {}

    for query, strategy_chunks in retrieved_texts_all_strategies.items():
        results[query] = {}

        for strategy, chunks in strategy_chunks.items():
            if not chunks:
                continue
            
            bleu_scores, rouge1, rouge2, rougeL = [], [], [], []

            for pred in chunks[:5]:  # Limit predictions per query
                best_bleu = 0
                best_rouge = {"rouge1":0, "rouge2":0, "rougeL":0}

                # Compare against ground_truth chunks only
                refs = []
                for doc_chunks in ground_truth.values():
                    refs.extend(doc_chunks[:top_k_refs])  # Limit to top-k per document

                for ref in refs:
                    bleu = sentence_bleu([ref.split()], pred.split(), smoothing_function=smoothing)
                    best_bleu = max(best_bleu, bleu)

                    rouge_scores = rouge.score(ref, pred)
                    best_rouge["rouge1"] = max(best_rouge["rouge1"], rouge_scores['rouge1'].fmeasure)
                    best_rouge["rouge2"] = max(best_rouge["rouge2"], rouge_scores['rouge2'].fmeasure)
                    best_rouge["rougeL"] = max(best_rouge["rougeL"], rouge_scores['rougeL'].fmeasure)

                bleu_scores.append(best_bleu)
                rouge1.append(best_rouge["rouge1"])
                rouge2.append(best_rouge["rouge2"])
                rougeL.append(best_rouge["rougeL"])

            # Averages
            bleu_avg = sum(bleu_scores)/len(bleu_scores) if bleu_scores else 0
            rouge1_avg = sum(rouge1)/len(rouge1) if rouge1 else 0
            rouge2_avg = sum(rouge2)/len(rouge2) if rouge2 else 0
            rougeL_avg = sum(rougeL)/len(rougeL) if rougeL else 0

            # Store results
            results[query][strategy] = {
                "BLEU": {
                    "score": round(bleu_avg,4),
                    "interpretation": interpret_score(bleu_avg),
                    "meaning": "Word overlap similarity"
                },
                "ROUGE": {
                    "rouge1": {
                        "score": round(rouge1_avg,4),
                        "interpretation": interpret_score(rouge1_avg),
                        "meaning": "Single word overlap"
                    },
                    "rouge2": {
                        "score": round(rouge2_avg,4),
                        "interpretation": interpret_score(rouge2_avg),
                        "meaning": "Two-word phrase overlap"
                    },
                    "rougeL": {
                        "score": round(rougeL_avg,4),
                        "interpretation": interpret_score(rougeL_avg),
                        "meaning": "Longest common sequence"
                    }
                }
            }

    return results

def sliding_window_chunking(data, chunk_size=150, overlap=40):
    text = " ".join(data)
    words = text.split()

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks