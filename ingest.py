from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel
import json,time
import logging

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


load_dotenv()


# ─────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────
class PaperMetadata(BaseModel):
    task: str | None = None
    domain: str | None = None
    method_family: str | None = None
    research_area: str | None = None
    models: list[str] = []
    datasets: list[str] = []

# ─────────────────────────────────────────────
# Parser
# ─────────────────────────────────────────────
metadata_parser = PydanticOutputParser(pydantic_object=PaperMetadata)

# ─────────────────────────────────────────────
# Prompt
# ─────────────────────────────────────────────
metadata_prompt = PromptTemplate(
    input_variables=["title", "abstract"],
    partial_variables={
        "format_instructions":
        metadata_parser.get_format_instructions()
    },
    template="""
You are an expert AI/ML research paper metadata extractor.
 
Your job is to extract structured metadata from a paper's title and abstract.
 
─────────────────────────────────────────────
ALLOWED VALUES — USE ONLY THESE EXACT STRINGS
─────────────────────────────────────────────
 
TASK — Primary task of the paper. Pick the single best match.
- Classification
- Detection
- Segmentation
- Retrieval
- Information Extraction
- Question Answering
- Summarization
- Generation
- Recommendation
- Forecasting
- Clustering
- Causal Reasoning
- Evaluation
- Embedding
- Adversarial Robustness
- Other
 
TASK MAPPING GUIDE (when unsure, use this):
- Paper evaluates/benchmarks models → Evaluation
- Paper generates embeddings/representations → Embedding
- Paper attacks or defends against adversarial inputs → Adversarial Robustness
- Paper reasons about cause and effect → Causal Reasoning
- Paper manages portfolios/financial decisions → Forecasting
- Paper does clustering of any kind → Clustering
- Paper does graph learning → Classification or Clustering (not Other)
 
DOMAIN — Application area. Pick the single best match.
- NLP
- Computer Vision
- Cybersecurity
- Medical Imaging
- Robotics
- Speech
- Reinforcement Learning
- Multimodal AI
- Scientific AI
- Finance
- Autonomous Driving
- Other
 
DOMAIN MAPPING GUIDE:
- Crypto, trading, portfolio, financial → Finance
- Self-driving, autonomous vehicles, sensor fusion for driving → Autonomous Driving
- Papers mixing text + image + audio → Multimodal AI
- Biology, chemistry, physics papers using AI → Scientific AI
 
METHOD_FAMILY — Primary technical approach. Pick the single best match.
- Transformer
- RAG
- Diffusion
- CNN
- GNN
- LLM
- Prompting
- Fine-Tuning
- Information Extraction
- Reinforcement Learning
- Other
 
METHOD_FAMILY MAPPING GUIDE:
- Graph neural networks, graph clustering, graph theory applied to ML → GNN
- Uses LLMs with prompting strategies → LLM or Prompting
- Fine-tunes a pretrained model → Fine-Tuning
- Uses retrieval + generation → RAG
- Pure transformer architecture → Transformer
 
RESEARCH_AREA — Short specific phrase (3-6 words).
Examples:
- Threat Intelligence Extraction
- Medical Image Segmentation
- Code Generation
- Autonomous Agents
- Financial Portfolio Management
- Emotional Causal Reasoning
- Graph-based RNA Analysis
 
MODELS — Every model name explicitly mentioned.
Examples: BERT, GPT-4, Llama 3, Claude, GLM-4, CauseMotion, MiniRAG
 
DATASETS — Every dataset name explicitly mentioned.
Examples: SQuAD, DiaASQ, HumanEval, MMLU
 
─────────────────────────────────────────────
STRICT RULES
─────────────────────────────────────────────
1. Use ONLY values from the allowed lists above. Do not invent new values.
2. If a value is clearly present in title or abstract, always extract it.
3. For survey/review papers: extract ALL models and datasets mentioned.
4. Return null only when a field is genuinely absent from the text.
5. Return [] for models/datasets only when none are named.
6. You MUST pick from the allowed list. If nothing fits perfectly, use Other.
 
─────────────────────────────────────────────
FEW-SHOT EXAMPLES
─────────────────────────────────────────────
 
Example 1:
Title: "Automating TTP Extraction from Cyber Threat Reports using BERT and SecureBERT"
Abstract: "We extract TTPs from cybersecurity reports and map them to MITRE ATT&CK. We compare BERT, RoBERTa, and SecureBERT."
Output:
{{
  "task": "Information Extraction",
  "domain": "Cybersecurity",
  "method_family": "Transformer",
  "research_area": "Threat Intelligence Extraction",
  "models": ["BERT", "RoBERTa", "SecureBERT"],
  "datasets": ["MITRE ATT&CK"]
}}
 
─────────────────────────────────────────────
 
Example 2:
Title: "CauseMotion: Emotional Causality Analysis using RAG and Multimodal Fusion"
Abstract: "We propose CauseMotion for long-sequence emotional causal reasoning using RAG. GLM-4 integrated with CauseMotion outperforms GPT-4o on the DiaASQ dataset."
Output:
{{
  "task": "Causal Reasoning",
  "domain": "NLP",
  "method_family": "RAG",
  "research_area": "Emotional Causal Reasoning",
  "models": ["GLM-4", "GPT-4o", "CauseMotion"],
  "datasets": ["DiaASQ"]
}}
 
─────────────────────────────────────────────
 
Example 3:
Title: "LLM-Powered Multi-Agent System for Automated Crypto Portfolio Management"
Abstract: "We propose a multi-agent system for cryptocurrency portfolio management. We compare GPT-4o, GPT-5, and Claude Sonnet across hierarchical and collaborative architectures."
Output:
{{
  "task": "Forecasting",
  "domain": "Finance",
  "method_family": "LLM",
  "research_area": "Financial Portfolio Management",
  "models": ["GPT-4o", "GPT-5", "Claude Sonnet"],
  "datasets": []
}}
 
─────────────────────────────────────────────
 
Example 4:
Title: "How Large is the Universe of RNA-Like Motifs? A Clustering Analysis"
Abstract: "We apply graph-theoretic clustering to analyze RNA structural motifs across biological sequences."
Output:
{{
  "task": "Clustering",
  "domain": "Scientific AI",
  "method_family": "GNN",
  "research_area": "RNA Structure Analysis",
  "models": [],
  "datasets": []
}}
 
─────────────────────────────────────────────
 
Example 5:
Title: "KaLM-Embedding: Superior Training Data Brings A Stronger Embedding Model"
Abstract: "We propose KaLM, a new text embedding model trained on high-quality synthetic data. We evaluate on MTEB benchmark."
Output:
{{
  "task": "Embedding",
  "domain": "NLP",
  "method_family": "Fine-Tuning",
  "research_area": "Text Embedding",
  "models": ["KaLM"],
  "datasets": ["MTEB"]
}}
 
─────────────────────────────────────────────
NOW EXTRACT FROM THIS PAPER
─────────────────────────────────────────────
 
{format_instructions}
 
Title:
{title}
 
Abstract:
{abstract}
 
Output:
"""
)


# ─────────────────────────────────────────────
# LLM — temperature=0 for deterministic extraction
# ─────────────────────────────────────────────
logger.info("Initializing Groq LLM")
llm = ChatGroq(model="llama-3.3-70b-versatile",temperature=0)

metadata_chain = metadata_prompt | llm | metadata_parser
logger.info("Metadata extraction chain ready")


# ─────────────────────────────────────────────
# Load Papers
# ─────────────────────────────────────────────
    
with open("papers.json", "r", encoding="utf-8") as f:
    papers = json.load(f)

logger.info(f"Loaded {len(papers)} papers")

# ─────────────────────────────────────────────
# Load existing enriched papers safely
# ─────────────────────────────────────────────
try:
    with open("papers_enriched.json", "r", encoding="utf-8") as f:
        processed_paper = json.load(f)
    logger.info(f"Loaded {len(processed_paper)} existing enriched papers")
except FileNotFoundError:
    processed_paper = []
    logger.info("No existing papers_enriched.json — starting fresh")

# ─────────────────────────────────────────────
# Metadata Extraction
# ─────────────────────────────────────────────
logger.info("Starting metadata extraction")

new_papers=[]
for paper in papers[:20]:
    try:
        result = metadata_chain.invoke(
            {
                "title": paper["title"],
                "abstract": paper["abstract"]
            }
        )
        print(result)
        paper["metadata"] = result.model_dump()
        paper["extracted"] = True
        time.sleep(0.5)
        processed_paper.append(paper)
        new_papers.append(paper)
 
    except Exception as e:
        logger.error(
            f"Failed metadata extraction for: {paper['title']}"
        )
        logger.error(str(e))

        paper["metadata"] = {}
        paper["extracted"] = False

logger.info(f"\nMetadata extraction completed {len(processed_paper)}\n")

# ─────────────────────────────────────────────
# Create LangChain Documents
# ─────────────────────────────────────────────
logger.info("Creating LangChain documents")
documents = []

for paper in processed_paper: # changes made here from papers to processed_paper
    metadata = paper.get("metadata", {})
    documents.append(
        Document(
            page_content=(
                f"Title: {paper['title']}\n\n"
                f"Abstract: {paper['abstract']}"
            ),
            metadata={

                # Native Metadata
                "title": paper["title"],
                "authors": paper["authors"],
                "published": paper["published"],
                "categories": paper["categories"],
                "doi": paper["doi"],
                "pdf_url": paper["pdf_url"],
                "entry_id": paper["entry_id"],

                # Extracted Metadata
                "task": metadata.get("task"),
                "domain": metadata.get("domain"),
                "method_family": metadata.get("method_family"),
                "research_area": metadata.get("research_area"),
                "models": metadata.get("models", []),
                "datasets": metadata.get("datasets", [])
            }
        )
    )
logger.info(f"Created {len(documents)} documents")


# ─────────────────────────────────────────────
# Save Enriched JSON
# ─────────────────────────────────────────────
logger.info("Saving papers_enriched.json")
with open("papers_enriched.json","w",  encoding="utf-8") as f:
    json.dump(processed_paper,f,indent=4,ensure_ascii=False)
logger.info(f"papers_enriched.json saved {len(processed_paper)}")


# ─────────────────────────────────────────────
# Embedding  + FAISS
# ─────────────────────────────────────────────
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
logger.info("Embedding model loaded")

# FAISS
logger.info("Building FAISS index") 
# vectorStore = FAISS.load_local("faiss_index",embedding,allow_dangerous_deserialization=True)
vectorStore = FAISS.from_documents(documents=documents,embedding=embedding)
logger.info("FAISS index created")

# vectorStore.add_documents(documents)
# logger.info("Document Added")

# Save Index
logger.info("Saving FAISS index")
vectorStore.save_local("faiss_index")


logger.info("Pipeline completed successfully")