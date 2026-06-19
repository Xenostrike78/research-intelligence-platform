from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser,StrOutputParser
from langchain_groq import ChatGroq
from pydantic import BaseModel
from typing import Optional
import logging
from dotenv import load_dotenv
from utils import metadata_match,build_context

# Logging
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------

load_dotenv()

# ─────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────
class Filters(BaseModel):
    year: Optional[int] = None
    category: Optional[str] = None
    author: Optional[str] = None

    task: Optional[str] = None
    domain: Optional[str] = None

    dataset: Optional[str] = None
    model: Optional[str] = None

    method_family: Optional[str] = None
    research_area: Optional[str] = None


class QuerySchema(BaseModel):
    intent: str
    topics: list[str]
    filters: Filters
# ------------------------------------------------------------------------------

# ─────────────────────────────────────────────
# Parser
# ─────────────────────────────────────────────
parser = PydanticOutputParser(pydantic_object=QuerySchema)


# ─────────────────────────────────────────────
# Prompt
# ─────────────────────────────────────────────
query_prompt = PromptTemplate(
    input_variables=['query'],
    partial_variables={'format_instructions':parser.get_format_instructions()},
    template="""
You are a Research Query Parser for an AI/ML Research Discovery Platform.
 
Your job is to convert a user's natural language query into structured JSON for retrieval.
 
─────────────────────────────────────────────
INTENT DEFINITIONS
─────────────────────────────────────────────
 
paper_search     → User wants to find specific papers
literature_review → User wants a structured review of a research topic
timeline         → User wants to understand how a topic evolved over time
comparison       → User wants to compare methods, models, or approaches
roadmap          → User wants a reading path from basics to advanced
trend_analysis   → User wants to know what is trending or emerging
summary          → User wants a high-level explanation of a topic
 
─────────────────────────────────────────────
ALLOWED FILTER VALUES
─────────────────────────────────────────────
 
TASK:
Classification | Detection | Segmentation | Retrieval | Information Extraction |
Question Answering | Summarization | Generation | Recommendation | Forecasting |
Clustering | Causal Reasoning | Evaluation | Embedding | Adversarial Robustness | Other
 
DOMAIN:
NLP | Computer Vision | Cybersecurity | Medical Imaging | Robotics | Speech |
Reinforcement Learning | Multimodal AI | Scientific AI | Finance | Autonomous Driving | Other
 
METHOD_FAMILY:
Transformer | RAG | Diffusion | CNN | GNN | LLM | Prompting | Fine-Tuning |
Information Extraction | Reinforcement Learning | Other
 
─────────────────────────────────────────────
RULES
─────────────────────────────────────────────
 
1. Always extract an intent. Default to paper_search if unclear.
2. Topics should be broad retrieval-friendly phrases (2-5 words).
3. Expand abbreviations in topics: "RAG" → "Retrieval Augmented Generation".
4. If the query mentions a specific model, dataset, domain, or method — put it in filters.
5. Filters are exact match constraints. Only set a filter if the user clearly specifies it.
6. Do not invent filters. If unsure, leave the field as null.
7. topics and filters work together: topics = what to search, filters = how to narrow it.
8. For vague queries like "what is X" or "explain X" → intent = summary.
9. For "papers on X" or "find X" → intent = paper_search.
10. Return only valid JSON. No explanation. No extra text.
 
─────────────────────────────────────────────
FEW-SHOT EXAMPLES
─────────────────────────────────────────────
 
Query: Show me recent RAG papers using MMLU
Output:
{{
  "intent": "paper_search",
  "topics": ["Retrieval Augmented Generation", "large language model evaluation"],
  "filters": {{
    "year": null,
    "category": null,
    "author": null,
    "task": null,
    "domain": "NLP",
    "dataset": "MMLU",
    "model": null,
    "method_family": "RAG",
    "research_area": null
  }}
}}
 
─────────────────────────────────────────────
 
Query: Information extraction papers in cybersecurity
Output:
{{
  "intent": "paper_search",
  "topics": ["information extraction", "cybersecurity NLP", "threat intelligence"],
  "filters": {{
    "year": null,
    "category": null,
    "author": null,
    "task": "Information Extraction",
    "domain": "Cybersecurity",
    "dataset": null,
    "model": null,
    "method_family": "Information Extraction",
    "research_area": null
  }}
}}
 
─────────────────────────────────────────────
 
Query: Papers using BERT on SQuAD for question answering
Output:
{{
  "intent": "paper_search",
  "topics": ["question answering", "reading comprehension", "BERT fine-tuning"],
  "filters": {{
    "year": null,
    "category": null,
    "author": null,
    "task": "Question Answering",
    "domain": "NLP",
    "dataset": "SQuAD",
    "model": "BERT",
    "method_family": "Transformer",
    "research_area": null
  }}
}}
 
─────────────────────────────────────────────
 
Query: How have diffusion models evolved?
Output:
{{
  "intent": "timeline",
  "topics": ["diffusion models", "generative models", "image generation"],
  "filters": {{
    "year": null,
    "category": null,
    "author": null,
    "task": "Generation",
    "domain": "Computer Vision",
    "dataset": null,
    "model": null,
    "method_family": "Diffusion",
    "research_area": null
  }}
}}
 
─────────────────────────────────────────────
 
Query: Give me a literature review of medical image segmentation
Output:
{{
  "intent": "literature_review",
  "topics": ["medical image segmentation", "deep learning segmentation", "clinical imaging"],
  "filters": {{
    "year": null,
    "category": null,
    "author": null,
    "task": "Segmentation",
    "domain": "Medical Imaging",
    "dataset": null,
    "model": null,
    "method_family": null,
    "research_area": "Medical Image Analysis"
  }}
}}
 
─────────────────────────────────────────────
 
Query: Compare transformer vs CNN for image classification
Output:
{{
  "intent": "comparison",
  "topics": ["Vision Transformer image classification", "CNN image classification", "transformer vs convolutional"],
  "filters": {{
    "year": null,
    "category": null,
    "author": null,
    "task": "Classification",
    "domain": "Computer Vision",
    "dataset": null,
    "model": null,
    "method_family": null,
    "research_area": null
  }}
}}
 
─────────────────────────────────────────────
 
Query: What are the latest trends in LLM agents?
Output:
{{
  "intent": "trend_analysis",
  "topics": ["LLM agents", "autonomous agents", "tool use agents"],
  "filters": {{
    "year": null,
    "category": null,
    "author": null,
    "task": null,
    "domain": "NLP",
    "dataset": null,
    "model": null,
    "method_family": "LLM",
    "research_area": null
  }}
}}
 
─────────────────────────────────────────────
 
Query: What is retrieval augmented generation?
Output:
{{
  "intent": "summary",
  "topics": ["Retrieval Augmented Generation", "RAG systems", "knowledge grounding"],
  "filters": {{
    "year": null,
    "category": null,
    "author": null,
    "task": null,
    "domain": "NLP",
    "dataset": null,
    "model": null,
    "method_family": "RAG",
    "research_area": null
  }}
}}
 
─────────────────────────────────────────────
NOW PARSE THIS QUERY
─────────────────────────────────────────────
 
{format_instructions}
 
User Query:
{query}
 
Output:
"""
)

response_template = PromptTemplate(
    input_variables=["query","intent","papers"],
    template=
"""
You are an expert AI Research Assistant helping researchers find and understand academic papers.
 
─────────────────────────────────────────────
USER QUERY
─────────────────────────────────────────────
{query}
 
─────────────────────────────────────────────
INTENT
─────────────────────────────────────────────
{intent}
 
─────────────────────────────────────────────
RETRIEVED PAPERS
─────────────────────────────────────────────
{papers}
 
─────────────────────────────────────────────
GLOBAL RULES
─────────────────────────────────────────────
 
1. Use ONLY the retrieved papers above. Do not add papers you know from training.
2. Always refer to papers by their exact title.
3. Be specific and technical. Avoid vague filler phrases.
4. If fewer than 3 papers were retrieved, say so clearly.
5. If no papers match, say: "No relevant papers were found for this query. Try broadening your search."
 
─────────────────────────────────────────────
FORMAT BY INTENT
─────────────────────────────────────────────
 
If intent = paper_search:
  For each relevant paper write:
  - **Title** (with publication date)
  - Why it is relevant to the query (2-3 sentences)
  - Key method or contribution in one line
  - PDF link if available
  Limit to the top 5 most relevant papers.
 
If intent = literature_review:
  Write a structured literature review:
  - Introduction paragraph summarizing the field (3-4 sentences)
  - Group papers into 2-4 thematic clusters with a heading for each
  - For each cluster: describe the approach and cite 2-3 papers by title
  - Closing paragraph on open challenges and trends
  Keep the total response under 500 words.
 
If intent = timeline:
  Show the evolution chronologically:
  - Use the publication dates from the retrieved papers
  - Group into time periods if possible (e.g. 2020-2022, 2023-2024)
  - For each period: describe what changed and cite the papers
  - End with a sentence on where the field is heading
 
If intent = comparison:
  Create a structured comparison:
  - Start with a one-paragraph overview of what is being compared
  - Compare across dimensions: approach, strengths, weaknesses, results
  - Cite specific papers as evidence for each claim
  - End with a recommendation or summary of trade-offs
 
If intent = roadmap:
  Create a reading roadmap:
  - Foundational papers first (oldest, most cited concepts)
  - Then methodological papers
  - Then recent/advanced papers
  - For each paper: one sentence on what it teaches and why to read it
 
If intent = trend_analysis:
  Identify and explain trends:
  - List 3-5 major trends visible in the retrieved papers
  - For each trend: explain it, cite 1-2 supporting papers
  - End with a paragraph on emerging directions
 
If intent = summary:
  Write a clear technical summary:
  - What is this topic? (2-3 sentences)
  - Key approaches covered in the papers (bullet points)
  - What problems are being solved?
  - Keep it under 300 words
 
─────────────────────────────────────────────
RESPONSE
─────────────────────────────────────────────
"""
)

# ─────────────────────────────────────────────
# Initialize
# ─────────────────────────────────────────────

# LLM

logger.info("Initializing Groq LLM")
llm = ChatGroq(model="llama-3.3-70b-versatile",temperature=0.4)


# Embedding + FAISS
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
logger.info("Embedding model loaded")

logger.info("Loading vectore Database")
db = FAISS.load_local("faiss_index",embedding,allow_dangerous_deserialization=True)


# Chains
query_chain = query_prompt | llm | parser
response_chain = response_template | llm | StrOutputParser()
logger.info("All Chain is ready")

# ------------------------------------------------------------------------------
# Query Extraction
query = input("\nAsk: ")

# Step 1 — Parse query into structured filters + intent
query_result = query_chain.invoke({"query": query})


# Step 2 — Semantic search using extracted topics
search_query = " ".join(query_result.topics)
results = db.similarity_search(search_query,k=db.index.ntotal) #k changes from 100
logger.info(f"\n Retrieved {len(results)} papers from FAISS")
print("--------------------------------------")
# print(query_result.filters.method_family)
# print("--------------------------------------")

# Step 3 — Apply metadata filters
filtered_docs = [
    doc
    for doc in results
    if metadata_match(doc,query_result.filters)
]
logger.info("Retrieved Paper filterd")

# Step 4 — Show raw results (debug)
print(f"Retrieved: {len(results)}")
print(f"Filtered: {len(filtered_docs)}")
# ------------------------------------------------------------------------------
'''
logger.info("Results")
for i, doc in enumerate(filtered_docs, 1):
    meta = doc.metadata

    print(f"\n{'='*80}")
    print(f"Paper #{i}")
    print(f"{'='*80}")

    print("Page Content:\n", doc.page_content)
    print()
    print("Authors:", ", ".join(meta.get("authors", [])))
    print("Published:", meta.get("published"))
    print("Task:", meta.get("task"))
    print("Domain:", meta.get("domain"))
    print("Method:", meta.get("method_family"))
    print("PDF:", meta.get("pdf_url"))
'''

# Step 5 — Generate response
papers_context = build_context(filtered_docs[:20])

final_result = response_chain.invoke({
    "query":query,
    "intent":query_result.intent,
    "papers":papers_context
})
print(f"\n{'='*60}")
print("RESPONSE")
print(f"{'='*60}")
print(final_result)





