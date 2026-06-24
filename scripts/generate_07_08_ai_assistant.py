from pathlib import Path
import csv
import html
import json
import textwrap
import zipfile

import pandas as pd


ROOT = Path(".").resolve()
REPORTS = ROOT / "reports"
NOTEBOOKS = ROOT / "notebooks"
REPORTS.mkdir(exist_ok=True)
NOTEBOOKS.mkdir(exist_ok=True)

NOTEBOOK_PATH = NOTEBOOKS / "07_08_ai_analyst_assistant_rag.ipynb.ipynb"
KB_PATH = REPORTS / "7_8_rag_knowledge_base.csv"
DEMO_PATH = REPORTS / "7_8_ai_assistant_demo_questions.csv"
DOCX_PATH = REPORTS / "section_7_8_ai_analyst_assistant_addendum.docx"


REPORT_FILES = [
    "final_report_amsterdam_airbnb_analysis.md",
    "4_1_price_summary.csv",
    "4_1_descriptive_statistics.csv",
    "4_1_host_concentration_summary.csv",
    "4_4_host_segment_summary.csv",
    "4_4_superhost_summary.csv",
    "4_5_high_review_low_score_summary.csv",
    "4_5_score_dimension_summary.csv",
    "5_1_hypothesis_test_summary.csv",
    "5_2_effect_size_interpretation.csv",
    "5_3_price_driver_correlations.csv",
    "5_3_regression_coefficients.csv",
    "5_3_regression_metrics.csv",
    "5_4_model_comparison_extended.csv",
    "6_1_price_prediction_model_comparison.csv",
    "6_1_best_model_error_by_price_segment.csv",
    "6_1_best_model_error_by_room_type.csv",
    "6_2_monthly_availability_base.csv",
    "6_3_clustering_silhouette_scores.csv",
    "6_3_listing_cluster_profile.csv",
]


DEMO_QUESTIONS = [
    "What are the main price drivers in Amsterdam Airbnb listings?",
    "Which neighbourhood or room type should a host use for price benchmarking?",
    "Can we forecast demand from the calendar data?",
    "How reliable is the price prediction model?",
    "What should hosts improve based on reviews and ratings?",
    "What are the biggest limitations in this analysis?",
    "Give three business recommendations for a new Amsterdam host.",
]


def chunk_text(text, max_chars=1400):
    clean = " ".join(str(text).split())
    if not clean:
        return []
    chunks = []
    start = 0
    while start < len(clean):
        end = min(start + max_chars, len(clean))
        chunks.append(clean[start:end])
        start = end
    return chunks


def make_knowledge_base():
    rows = []
    chunk_id = 1
    for filename in REPORT_FILES:
        path = REPORTS / filename
        if not path.exists():
            continue
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            text = f"CSV file {filename}. Columns: {', '.join(map(str, df.columns))}. Preview rows: "
            text += df.head(12).to_string(index=False)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")

        for i, chunk in enumerate(chunk_text(text), start=1):
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "source_file": filename,
                    "chunk_number": i,
                    "content": chunk,
                }
            )
            chunk_id += 1

    with KB_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["chunk_id", "source_file", "chunk_number", "content"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def make_demo_questions():
    with DEMO_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["test_id", "question", "expected_focus"])
        writer.writeheader()
        for i, question in enumerate(DEMO_QUESTIONS, start=1):
            writer.writerow(
                {
                    "test_id": f"Q{i}",
                    "question": question,
                    "expected_focus": "Retrieve relevant project evidence and answer with sources and limitations.",
                }
            )


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def make_notebook():
    cells = []
    cells.append(
        md(
            """# 7 + 8 AI Analyst Assistant: RAG + GPT API Prototype

This notebook combines Section 7 and Section 8 into one innovation prototype:

**AI Analyst Assistant for Amsterdam Airbnb Market Insights**

The assistant uses a small RAG workflow:

1. Read trusted project outputs from `reports/`
2. Convert those outputs into searchable text chunks
3. Retrieve the most relevant chunks for a business question
4. Build a prompt with context, source files, and guardrails
5. Call GPT through the OpenAI API if an API key is provided
6. Return an answer with evidence, business meaning, limitations, and recommended action

This is a notebook prototype, not a deployed production chatbot."""
        )
    )
    cells.append(
        md(
            """## 7.1 / 8.1 Problem Framing and Scope

**Problem:** Business users may not want to read every notebook, CSV, and figure to understand the Amsterdam Airbnb market.

**Innovation idea:** Build an AI Analyst Assistant that answers natural-language questions using the project's trusted analysis outputs.

**Scope for this assessment:**

- Use existing project outputs as the knowledge base.
- Use TF-IDF retrieval as a simple local retrieval layer.
- Use GPT API only for answer generation.
- Require the assistant to cite source files and mention limitations.
- Test with a small set of business questions.

**Not included:** frontend UI, vector database deployment, user authentication, production monitoring, or automated retraining."""
        )
    )
    cells.append(
        md(
            """## 7.2 / 8.2 RAG Architecture

```text
User question
   ↓
TF-IDF retriever searches project report chunks
   ↓
Top source chunks are selected
   ↓
Prompt builder adds instructions, context, and conversation history
   ↓
GPT API generates answer
   ↓
Answer is saved with sources and limitations
```

The key design rule is: **GPT should answer from project evidence, not from general guessing.**"""
        )
    )
    cells.append(
        md(
            """## 7.3 Setup: API Key and Model

Paste your real API key into the blank variable below only while testing locally.

Important:

- Do **not** upload/share the notebook with your real key inside.
- Before final submission, clear the key and keep it blank.
- A safer option is to set `OPENAI_API_KEY` as an environment variable.

This notebook uses the OpenAI Responses API through Python's built-in `urllib`, so the `openai` package is not required."""
        )
    )
    cells.append(
        code(
            """from pathlib import Path
import os
import json
import urllib.request
import urllib.error
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path("..").resolve() if Path.cwd().name == "notebooks" else Path(".").resolve()
REPORTS_DIR = PROJECT_ROOT / "reports"

# Paste your real API key here for local testing only.
# IMPORTANT: clear this value before sharing/submitting the notebook.
OPENAI_API_KEY = ""

# Safer fallback: if the variable above is blank, use the environment variable.
if not OPENAI_API_KEY:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Model choice can be changed based on available access in your OpenAI account.
MODEL_NAME = "gpt-5.2"

print("API key loaded:", bool(OPENAI_API_KEY))
print("Model:", MODEL_NAME)"""
        )
    )
    cells.append(
        md(
            """## 7.4 Knowledge Base Creation

The knowledge base uses report outputs from earlier sections:

- EDA summaries and findings
- hypothesis test outputs
- price driver/correlation outputs
- predictive model results
- final report markdown summary

Each file is converted into text chunks with a source filename attached."""
        )
    )
    cells.append(
        code(
            """REPORT_FILES = [
    "final_report_amsterdam_airbnb_analysis.md",
    "4_1_price_summary.csv",
    "4_1_descriptive_statistics.csv",
    "4_1_host_concentration_summary.csv",
    "4_4_host_segment_summary.csv",
    "4_4_superhost_summary.csv",
    "4_5_high_review_low_score_summary.csv",
    "4_5_score_dimension_summary.csv",
    "5_1_hypothesis_test_summary.csv",
    "5_2_effect_size_interpretation.csv",
    "5_3_price_driver_correlations.csv",
    "5_3_regression_coefficients.csv",
    "5_3_regression_metrics.csv",
    "5_4_model_comparison_extended.csv",
    "6_1_price_prediction_model_comparison.csv",
    "6_1_best_model_error_by_price_segment.csv",
    "6_1_best_model_error_by_room_type.csv",
    "6_2_monthly_availability_base.csv",
    "6_3_clustering_silhouette_scores.csv",
    "6_3_listing_cluster_profile.csv",
]

def chunk_text(text, max_chars=1400):
    clean = " ".join(str(text).split())
    chunks = []
    start = 0
    while start < len(clean):
        chunks.append(clean[start:start + max_chars])
        start += max_chars
    return chunks

knowledge_rows = []
chunk_id = 1

for filename in REPORT_FILES:
    path = REPORTS_DIR / filename
    if not path.exists():
        continue
    
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        text = f"CSV file {filename}. Columns: {', '.join(map(str, df.columns))}. Preview rows: "
        text += df.head(12).to_string(index=False)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
    
    for chunk_number, chunk in enumerate(chunk_text(text), start=1):
        knowledge_rows.append({
            "chunk_id": chunk_id,
            "source_file": filename,
            "chunk_number": chunk_number,
            "content": chunk
        })
        chunk_id += 1

knowledge_base = pd.DataFrame(knowledge_rows)
knowledge_base.to_csv(REPORTS_DIR / "7_8_rag_knowledge_base.csv", index=False)
knowledge_base.head()"""
        )
    )
    cells.append(
        md(
            """## 7.5 Retrieval Layer

This prototype uses TF-IDF retrieval.

Simple meaning:

- convert each knowledge chunk into word-weight vectors
- convert the user question into the same format
- find chunks with the highest similarity to the question

This is simpler than a vector database, but it is enough to prove the RAG workflow."""
        )
    )
    cells.append(
        code(
            """vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
chunk_matrix = vectorizer.fit_transform(knowledge_base["content"])

def retrieve_context(question, top_k=5):
    question_vec = vectorizer.transform([question])
    similarities = cosine_similarity(question_vec, chunk_matrix).flatten()
    top_indices = similarities.argsort()[::-1][:top_k]
    
    retrieved = knowledge_base.iloc[top_indices].copy()
    retrieved["similarity_score"] = similarities[top_indices]
    return retrieved[["chunk_id", "source_file", "chunk_number", "similarity_score", "content"]]

test_question = "What are the main price drivers in Amsterdam Airbnb listings?"
retrieve_context(test_question, top_k=5)[["source_file", "similarity_score", "content"]]"""
        )
    )
    cells.append(
        md(
            """## 7.6 Prompt Engineering

The prompt forces the assistant to:

- answer only from retrieved project context
- cite source files
- mention limitations
- avoid claiming availability equals demand
- avoid pretending calendar price exists
- keep the answer business-friendly"""
        )
    )
    cells.append(
        code(
            """SYSTEM_INSTRUCTIONS = \"\"\"You are an AI Analyst Assistant for an Amsterdam Airbnb data engineering assessment.

Rules:
1. Answer only using the provided project context.
2. If the context is not enough, say what is missing.
3. Cite the source file names used.
4. Mention data limitations when relevant.
5. Do not claim calendar prices exist; they are missing in this project.
6. Do not treat availability as confirmed demand or bookings.
7. Keep the answer concise, business-friendly, and practical.

Required answer format:
- Short answer
- Evidence used
- Business meaning
- Limitations
- Recommended action
\"\"\"

conversation_history = []

def build_prompt(question, retrieved_context, conversation_history=None):
    context_blocks = []
    for _, row in retrieved_context.iterrows():
        context_blocks.append(
            f\"Source: {row['source_file']} | Chunk: {row['chunk_number']}\\n{row['content']}\"
        )
    context_text = \"\\n\\n---\\n\\n\".join(context_blocks)
    
    history_text = \"\"
    if conversation_history:
        recent_history = conversation_history[-4:]
        history_text = \"\\n\".join([f\"{m['role']}: {m['content']}\" for m in recent_history])
    
    return f\"\"\"{SYSTEM_INSTRUCTIONS}

Conversation history:
{history_text}

Project context:
{context_text}

User question:
{question}
\"\"\"

retrieved = retrieve_context(test_question)
prompt_preview = build_prompt(test_question, retrieved)
print(prompt_preview[:2500])"""
        )
    )
    cells.append(
        md(
            """## 7.7 GPT API Call

This cell calls GPT only if `OPENAI_API_KEY` is available.

If there is no API key, it returns a safe message and still shows the retrieved context/prompt, so the workflow is testable without making an API call."""
        )
    )
    cells.append(
        code(
            """def extract_response_text(response_json):
    if "output_text" in response_json:
        return response_json["output_text"]
    
    texts = []
    for item in response_json.get("output", []):
        for content in item.get("content", []):
            if "text" in content:
                texts.append(content["text"])
            elif content.get("type") == "output_text" and "text" in content:
                texts.append(content["text"])
    return "\\n".join(texts).strip()

def call_gpt_api(prompt, model=MODEL_NAME):
    if not OPENAI_API_KEY:
        return "[API key not provided] Paste your key into OPENAI_API_KEY or set the OPENAI_API_KEY environment variable."
    
    payload = {
        "model": model,
        "input": prompt,
        "max_output_tokens": 900
    }
    
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json"
        },
        method="POST"
    )
    
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            response_json = json.loads(response.read().decode("utf-8"))
        return extract_response_text(response_json)
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="ignore")
        return f"[HTTP error {e.code}] {error_body}"
    except Exception as e:
        return f"[API call failed] {type(e).__name__}: {e}"

def ask_ai_analyst(question, top_k=5):
    retrieved = retrieve_context(question, top_k=top_k)
    prompt = build_prompt(question, retrieved, conversation_history)
    answer = call_gpt_api(prompt)
    
    conversation_history.append({"role": "user", "content": question})
    conversation_history.append({"role": "assistant", "content": answer})
    
    return {
        "question": question,
        "answer": answer,
        "sources": retrieved["source_file"].drop_duplicates().tolist(),
        "retrieved_context": retrieved
    }

result = ask_ai_analyst("What are the main price drivers in Amsterdam Airbnb listings?")
print(result["answer"])
print("\\nSources:", result["sources"])"""
        )
    )
    cells.append(
        md(
            """## 7.8 Test Questions

These questions test whether the assistant can answer market, modeling, limitation, and recommendation questions using project evidence."""
        )
    )
    cells.append(
        code(
            """demo_questions = [
    "What are the main price drivers in Amsterdam Airbnb listings?",
    "Which neighbourhood or room type should a host use for price benchmarking?",
    "Can we forecast demand from the calendar data?",
    "How reliable is the price prediction model?",
    "What should hosts improve based on reviews and ratings?",
    "What are the biggest limitations in this analysis?",
    "Give three business recommendations for a new Amsterdam host."
]

demo_rows = []

for i, question in enumerate(demo_questions, start=1):
    retrieved = retrieve_context(question, top_k=5)
    demo_rows.append({
        "test_id": f"Q{i}",
        "question": question,
        "retrieved_sources": "; ".join(retrieved["source_file"].drop_duplicates().tolist()),
        "top_similarity_score": retrieved["similarity_score"].max()
    })

demo_results = pd.DataFrame(demo_rows)
demo_results.to_csv(REPORTS_DIR / "7_8_ai_assistant_retrieval_tests.csv", index=False)
demo_results"""
        )
    )
    cells.append(
        md(
            """## 7.9 Conversation Memory

Conversation memory is maintained as a Python list called `conversation_history`.

For each question:

- user question is appended
- assistant answer is appended
- only recent history is inserted into the next prompt

This keeps follow-up questions possible without sending the whole chat every time."""
        )
    )
    cells.append(code("conversation_history[-4:]"))
    cells.append(
        md(
            """## 7.10 Responsible AI and Guardrails

Main risks:

1. **Hallucination:** GPT may invent findings if not constrained.
2. **Data limitations:** calendar price is missing and availability is not confirmed demand.
3. **Overconfidence:** model outputs are rough benchmarks, not exact decisions.
4. **Privacy:** host/listing data should be treated carefully.
5. **Bias:** recommendations may be weaker for premium listings or underrepresented room types.

Guardrails used:

- retrieve only from project files
- require source file citations
- force limitations in every answer
- avoid unsupported demand/revenue claims
- keep API key outside submitted files"""
        )
    )
    cells.append(
        md(
            """## 7 + 8 Summary: AI Analyst Assistant Findings

1. A RAG + GPT API workflow was designed to answer business questions from trusted project outputs.
2. The knowledge base uses cleaned reports, statistical outputs, model results, and final report notes.
3. TF-IDF retrieval connects user questions to relevant source files before GPT generates an answer.
4. GPT API is optional and uses a manually supplied key; the key should not be stored in the final submission.
5. The assistant is tested with business questions about pricing, demand, model reliability, host improvements, limitations, and recommendations.
6. The prototype is notebook-based; a frontend/dashboard is future work, not required for this assessment."""
        )
    )

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")


def p_xml(text, style=None):
    style_xml = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f'<w:p>{style_xml}<w:r><w:t xml:space="preserve">{html.escape(str(text))}</w:t></w:r></w:p>'


def create_docx_addendum():
    sections = [
        ("Heading1", "Sections 7 + 8: AI Analyst Assistant RAG Prototype"),
        (
            None,
            "This section combines AI and ML opportunities with the open innovation challenge. The proposed innovation is an AI Analyst Assistant that answers Amsterdam Airbnb market questions using project evidence.",
        ),
        ("Heading2", "Scope"),
        (
            None,
            "The prototype uses a RAG workflow in Python. It retrieves relevant chunks from project report files and passes them to GPT through the OpenAI Responses API. The assistant is notebook-based and does not require a frontend for assessment validation.",
        ),
        ("Heading2", "How It Works"),
        (
            None,
            "The workflow is: user question -> TF-IDF retrieval -> prompt engineering -> GPT API response -> answer with sources and limitations. The API key is entered manually in the notebook or loaded from an environment variable.",
        ),
        ("Heading2", "Testing Strategy"),
        (
            None,
            "The assistant is tested using seven business questions covering price drivers, neighbourhood benchmarking, demand forecasting limitations, model reliability, review-based improvements, data limitations, and host recommendations.",
        ),
        ("Heading2", "Responsible AI"),
        (
            None,
            "The assistant is instructed to answer only from project context, cite source files, avoid unsupported claims, and mention limitations. This reduces hallucination risk and keeps responses connected to the analysis.",
        ),
        ("Heading2", "Future Work"),
        (
            None,
            "Future improvements include a Streamlit or React frontend, vector embeddings, stronger evaluation, source-linked answers, dashboard integration, and role-based access control.",
        ),
    ]

    body = []
    for style, text in sections:
        body.append(p_xml(text, style))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body)}"
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/>'
        "</w:sectPr></w:body></w:document>"
    )
    styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/><w:rPr><w:sz w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:before="260" w:after="120"/></w:pPr><w:rPr><w:b/><w:sz w:val="30"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:before="180" w:after="80"/></w:pPr><w:rPr><w:b/><w:sz w:val="24"/></w:rPr></w:style>
</w:styles>"""
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>"""
    doc_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>"""

    with zipfile.ZipFile(DOCX_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/styles.xml", styles)


def main():
    rows = make_knowledge_base()
    make_demo_questions()
    make_notebook()
    create_docx_addendum()
    print("7+8 AI assistant files generated")
    print("Notebook:", NOTEBOOK_PATH)
    print("Knowledge base:", KB_PATH, "chunks:", len(rows))
    print("Demo questions:", DEMO_PATH)
    print("DOCX addendum:", DOCX_PATH)


if __name__ == "__main__":
    main()
