# Generated descriptions (search help, not paper text)

One file per table or figure: `<doc_id>.txt`. `doc_id` is the 32-character hash that `ingestion/tables.py` gives a table (and,
in phase 2, that the figure step gives a figure). Copied on 2026-12-13 from `text2sign/RAG_literature/data/descriptions/`
(151 files: 80 tables, 71 figures), unchanged.

| | |
|---|---|
| Model | `Qwen/Qwen3-VL-8B-Instruct-GGUF`, `Qwen3VL-8B-Instruct-Q4_K_M.gguf` with its `mmproj`, through `llama-server` |
| Settings | temperature 0, seed 0, at most 400 tokens, context 8192 |
| Table prompt | "This is a table from a research paper, in markdown. In at most 80 words, say what the table compares: its rows, its columns, the metrics and their units. Do not give numbers. Use plain text." followed by the caption and the table markdown (first 12,000 characters) |
| Figure prompt | "This is a figure from a research paper. Describe what it shows: the type of figure, its parts, axes, labels and values that you can read, and the main point. Use plain text, at most 200 words." with the image resized to at most 1024 px |
| Quality | Not checked. The S2 notebook only asserted that every description is non-empty. |

## How they are used

- `rag-lit ingest` reads `<doc_id>.txt` for each table (`[rag.corpus] descriptions_dir` in `config.toml`) and adds a *summary* child
  to the search index. The text is also stored in the parent's metadata, marked "[Generated summary, not paper text]" in the answer
  prompt. It is never part of the parent text, so an answer cannot quote it.
- The 71 figure descriptions are not used until phase 2 (figures).
- A file whose `doc_id` matches no current table is ignored. If a paper's text changes, its table `doc_id`s can change too, and the
  new tables get no summary until a description is generated for them. Generating descriptions is not built in the PoC.
- Changing a file changes the paper's `content_hash`, so the next `rag-lit ingest` re-embeds that paper.
