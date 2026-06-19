


# ─────────────────────────────────────────────────────────────
# metadata_match
# ─────────────────────────────────────────────────────────────


def metadata_match(doc, filters):
    meta = doc.metadata

    # ── Year filter ──────────────────────────────────────────
    # Exact year match using published date string "2026-04-01..."
    if filters.year:
        if not meta.get("published", "").startswith(str(filters.year)):
            return False

    # ── Category filter ──────────────────────────────────────
    # ArXiv category exact match e.g. "cs.AI"
    if filters.category:
        if filters.category not in meta.get("categories", []):
            return False

    # ── Author filter ─────────────────────────────────────────
    # Case-insensitive full name match
    if filters.author:
        authors_lower = [a.lower() for a in meta.get("authors", [])]
        if filters.author.lower() not in authors_lower:
            return False

    # ── Task filter ───────────────────────────────────────────
    # Exact match — task values are controlled vocabulary
    if filters.task:
        if meta.get("task") != filters.task:
            return False

    # ── Domain filter ─────────────────────────────────────────
    # Exact match — domain values are controlled vocabulary
    if filters.domain:
        if meta.get("domain") != filters.domain:
            return False

    # ── Method family filter ──────────────────────────────────
    # FIX 4: If paper is tagged "Other", do not exclude it
    # "Other" means the LLM was unsure — benefit of the doubt
    # Only exclude if the paper has a REAL conflicting tag
    if filters.method_family:
        stored_mf = meta.get("method_family")
        if stored_mf and stored_mf != "Other":
            if stored_mf != filters.method_family:
                return False
        # If stored is None or "Other" → let it through

    # ── Research area filter ──────────────────────────────────
    # FIX 3: Substring match — handles slight wording differences
    # "Threat Intelligence" matches filter "Threat Intelligence Extraction"
    # and vice versa
    if filters.research_area:
        stored_ra = meta.get("research_area") or ""
        filter_ra = filters.research_area.lower()
        stored_ra_lower = stored_ra.lower()
        if filter_ra not in stored_ra_lower and stored_ra_lower not in filter_ra:
            return False

    # ── Model filter ──────────────────────────────────────────
    # FIX 1 + 5: Case-insensitive substring match
    # "bert" matches "BERT", "Llama" matches "Llama 3"
    if filters.model:
        stored_models = [m.lower() for m in meta.get("models", [])]
        filter_model = filters.model.lower()
        match = any(
            filter_model in stored_m or stored_m in filter_model
            for stored_m in stored_models
        )
        if not match:
            return False

    # ── Dataset filter ────────────────────────────────────────
    # FIX 2: Case-insensitive substring match
    # "squad" matches "SQuAD", "mmlu" matches "MMLU"
    if filters.dataset:
        stored_datasets = [d.lower() for d in meta.get("datasets", [])]
        filter_dataset = filters.dataset.lower()
        match = any(
            filter_dataset in stored_d or stored_d in filter_dataset
            for stored_d in stored_datasets
        )
        if not match:
            return False

    return True



# ─────────────────────────────────────────────────────────────
# build_context
# ─────────────────────────────────────────────────────────────

def build_context(docs):

    context = []

    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata

        models_str   = ", ".join(meta.get("models", [])) or "None mentioned"
        datasets_str = ", ".join(meta.get("datasets", [])) or "None mentioned"
        authors_str  = ", ".join(meta.get("authors", [])) or "Unknown"

        context.append(
            f"""Paper {i}
Authors   : {authors_str}
Published : {meta.get("published", "Unknown")}
Categories: {", ".join(meta.get("categories", []))}
Task      : {meta.get("task") or "Unknown"}
Domain    : {meta.get("domain") or "Unknown"}
Method    : {meta.get("method_family") or "Unknown"}
Area      : {meta.get("research_area") or "Unknown"}
Models    : {models_str}
Datasets  : {datasets_str}
PDF       : {meta.get("pdf_url") or "Not available"}

{doc.page_content}"""
        )

    return "\n\n" + ("─" * 60 + "\n\n").join(context)