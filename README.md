# Research Intelligence Platform

> CLI-Based AI Research Discovery and Intelligence System

An AI-powered research discovery platform that collects research papers from ArXiv, enriches them with structured metadata using LLMs, performs semantic retrieval using FAISS, and generates intelligent research insights through natural language queries.

Unlike traditional keyword-based search systems, this project combines semantic search, metadata extraction, metadata filtering, and LLM-powered synthesis to provide a more intelligent research exploration experience.

---

## Features

### Research Paper Collection

* Fetches research papers directly from the ArXiv API
* Stores raw paper information locally in JSON format
* Supports building custom research corpora for specific domains

### Automated Metadata Extraction

The system analyzes each paper's title and abstract using an LLM and extracts structured metadata.

Extracted metadata includes:

* Task
* Domain
* Method Family
* Research Area
* Models Mentioned
* Datasets Mentioned

Example:

```json
{
  "task": "Question Answering",
  "domain": "NLP",
  "method_family": "RAG",
  "research_area": "Knowledge Retrieval",
  "models": ["Llama 3"],
  "datasets": ["MMLU"]
}
```

### Semantic Research Search

* Vector-based semantic retrieval using FAISS
* Searches based on meaning rather than exact keywords
* Supports natural language research queries

### Metadata-Aware Retrieval

Filter papers using extracted metadata:

* Domain
* Task
* Method Family
* Research Area
* Models
* Datasets
* Authors
* Categories
* Publication Year

### Research Intelligence

Supports multiple research workflows:

* Paper Search
* Literature Review
* Timeline Generation
* Trend Analysis
* Research Roadmaps
* Topic Summaries
* Research Comparisons

---

## Example Queries

```text
Show me recent RAG papers

RAG papers in NLP domain

Papers using BERT on MMLU

Information extraction papers in cybersecurity

How has Retrieval-Augmented Generation evolved?

Give me a literature review of GraphRAG

Create a roadmap for learning diffusion models

Compare GraphRAG and traditional RAG
```

---

## System Architecture

```text
                    ArXiv API
                         │
                         ▼
                Research Papers
                         │
                         ▼
                  papers.json
                         │
                         ▼
            Metadata Extraction (LLM)
                         │
                         ▼
             papers_enriched.json
                         │
                         ▼
                  FAISS Index
────────────────────────────────────────

                    User Query
                         │
                         ▼
               Query Parser (LLM)
                         │
                         ▼
          Intent + Metadata Filters
                         │
                         ▼
               Semantic Retrieval
                         │
                         ▼
               Metadata Filtering
                         │
                         ▼
                Relevant Papers
                         │
                         ▼
             Research Synthesis
                         │
                         ▼
                  Final Answer
```

---

## Data Flow

### Ingestion Pipeline

```text
ArXiv API
    │
    ▼
Fetch Research Papers
    │
    ▼
Store Raw Papers
(papers.json)
    │
    ▼
Extract Metadata using LLM
    │
    ▼
Store Enriched Papers
(papers_enriched.json)
    │
    ▼
Generate Embeddings
    │
    ▼
Create FAISS Index
```

### Query Pipeline

```text
User Query
    │
    ▼
Query Understanding
(Intent + Filters)
    │
    ▼
Semantic Retrieval
(FAISS)
    │
    ▼
Metadata Filtering
    │
    ▼
Research Synthesis
(LLM)
    │
    ▼
Final Response
```

---

## Project Structure

```text
research-intelligence-platform/
│
├── api.py
├── ingest.py
├── query.py
├── utils.py
│
├── faiss_index/
│
├── papers.json
├── papers_enriched.json
│
├── .env
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## Tech Stack

### AI & LLM

* Groq
* Llama 3.3 70B

### Retrieval

* FAISS
* Sentence Transformers

### Frameworks

* LangChain
* Pydantic

### Data Source

* ArXiv API

### Language

* Python

### Environment Management

* uv

---

## Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/research-intelligence-platform.git

cd research-intelligence-platform
```

### Create Virtual Environment

```bash
uv venv
```

### Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
uv sync
```

---

## Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

---

## Step 1: Collect Papers

Run:

```bash
python ingest.py
```

The ingestion process:

1. Fetches papers from ArXiv
2. Stores raw papers in `papers.json`
3. Extracts metadata using Groq
4. Stores enriched papers in `papers_enriched.json`
5. Generates embeddings
6. Creates a FAISS vector index

---

## Step 2: Query the Platform

Run:

```bash
python query.py
```

Example:

```text
Ask: How has RAG evolved?
```

Output:

```text
Retrieved Papers
↓

Metadata Filtering
↓

Timeline Generation
↓

Final Research Summary
```

---

## Repository Notes

The following files are excluded from Git tracking:

```text
papers.json
papers_enriched.json
.venv/
```

Each user generates their own research corpus by running the ingestion pipeline.

Because of this, the repository only contains the source code and configuration files, while research papers and vector indexes are created locally.

---

## Current Status

### Completed

* ArXiv Paper Collection
* Metadata Extraction
* Query Understanding
* Intent Detection
* Semantic Retrieval
* Metadata Filtering
* Research Synthesis
* CLI Interface

### Future Improvements

* Cross-Encoder Re-ranking
* Metadata Normalization
* Research Gap Detection
* Related Paper Recommendation
* Citation Recommendation
* Knowledge Graph Generation
* Web Interface

---

## Motivation

Most research assistants stop at semantic retrieval.

This project focuses on combining:

* Research Metadata Extraction
* Metadata-Aware Search
* Semantic Retrieval
* Intent Understanding
* Research Synthesis

to create a more intelligent research discovery workflow.

---
