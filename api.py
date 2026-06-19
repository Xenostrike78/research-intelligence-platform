import arxiv
import json

client = arxiv.Client()

search = arxiv.Search(

    query='''
(
    all:"retrieval augmented generation"
    OR all:RAG
)
AND submittedDate:[202501010000 TO 202512312359]
''',
    max_results=None,
    sort_by=arxiv.SortCriterion.SubmittedDate,
    sort_order=arxiv.SortOrder.Ascending,
)

papers = []

for result in client.results(search):
    papers.append({
    "title": result.title,
    "authors": [a.name for a in result.authors],
    "abstract": result.summary,
    "published": str(result.published),
    "categories": result.categories,
    "doi": result.doi,
    "journal_ref": result.journal_ref,
    "pdf_url": result.pdf_url,
    "entry_id": result.entry_id,

    # Placeholder for future extraction
    "metadata": {
        "task": None,
        "domain": None,
        "method_family": None,
        "research_area": None,
        "models": [],
        "datasets": []
    },

    "extracted": False
})

with open("papers.json","w",encoding="utf-8") as f:
    json.dump(papers, f,indent=4,ensure_ascii=False)
print("Data extraction complete")
print("Papers Count",len(papers))