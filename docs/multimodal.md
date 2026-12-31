# Multimodal Scientific RAG

## Objective

Answer scientific questions using both research text
and original figures, diagrams, and tables.

## Visual Extraction

The ingestion pipeline extracts:

- Embedded raster images
- Caption-associated vector figures
- Scientific table regions

Caption detection, figure grouping, and section
association enrich each visual asset.

Table extraction preserves native extracted structure
and indicates when visual verification is required.

## Visual Asset Storage

Each asset includes:

- Deterministic asset identifier
- Document identifier
- Page number
- Bounding box
- Figure or table label
- Caption
- Section metadata
- Extraction method
- Original PNG location
- Image dimensions and SHA-256 checksum

Manifests and image integrity are validated before
images are supplied to the generation model.

## Parent-child Visual Representations

A scientific visual asset is the parent.

Searchable metadata and table-content segments
are child representations.

Multiple child representations can refer to the
same original image.

Retrieval aggregates child hits into unique parent
assets, preventing duplicate images in the context.

## Visual Retrieval Strategies

The visual retrieval router supports:

- Dense semantic retrieval
- BM25 sparse retrieval
- Hybrid retrieval using Reciprocal Rank Fusion

The default visual strategy is dense retrieval.

Visual embeddings are generated from textual
representations. Native image embedding similarity
is not currently implemented.

## Exact Visual Reference Retrieval

Queries such as:

- Explain Figure 1
- Compare Figures 1 and 2
- Explain Table 2

are parsed into explicit visual references.

The system performs document-scoped Qdrant payload
lookup and prioritizes exact matches before ranked
visual evidence.

Exact reference evidence has:

- exact_reference = true
- retrieval_score = null

No artificial similarity score is assigned.

The merger preserves reference order, deduplicates
assets, and enforces retrieval limits.

## Multimodal Generation

Text passages and visual assets receive source IDs.

The context builder loads original PNG images,
validates integrity, and enforces resource budgets.

Gemini receives text evidence, visual metadata, and
native image parts.

The generation instructions require visual claims
to cite their corresponding image source IDs.

## Citation Validation

Grouped citations such as [1, 2] are normalized
to canonical individual citations [1][2].

Citation validation rejects unsupported source IDs
and handles insufficient-evidence responses.

Only cited evidence is returned as answer sources.

Citation validation does not independently prove
semantic entailment or complete visual coverage.

## API Example

POST /api/v1/rag/multimodal/ask

```json
{
  "query": "Compare Figures 1 and 2",
  "document_ids": ["YOUR_DOCUMENT_ID"],
  "retrieval_strategy": "reranked",
  "include_visuals": true,
  "visual_strategy": "dense",
  "visual_top_k": 3
}
```

## Verified Reference Paper

Attention Is All You Need, version 7.

Development verification extracted:

- 5 scientific figures
- 4 scientific tables
- 9 unique visual assets
- 15 searchable visual representations
- 384-dimensional embeddings

Both explicitly requested figures were retrieved
and cited in the final combined-figure acceptance
test.

## Limitations

- Extraction accuracy varies with PDF layout.
- Native table cells may require image verification.
- Multiple papers may reuse the same visual labels.
- Explicit references remain subject to context limits.
- Image storage is local.
- Prompt-based attribution is not a deterministic
  guarantee of complete citation coverage.
