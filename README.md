# RAG assistant

Ask questions about a folder of research papers and get short answers that name the paper, the section and the page they come from. If the papers don't answer the question, it says so.

```console
$ rag index data
$ rag ask "..."
```

Each question goes through two searches, one by meaning and one by words. A reranking model then reads the best 20 passages, and a language model writes the answer from those that fit. The embedding model, the reranker and the index run on your own machine. The language model can too.

On 309 questions about 100 test papers from [QASPER](https://arxiv.org/abs/2105.03011), this brings 86% of the evidence that human annotators marked in front of the language model. The first version of this project, with 1,000-character pieces, vector search and the top three results, brought 62%. Part of that gap comes from passing twice as much text. With the same amount of text the two stand at 86% and 78%, or at 70% and 62% with half as much.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/maziarkanani/RAG_assistant
cd RAG_assistant
pip install -e ".[app]"
```

The first run downloads two models from Hugging Face, [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B), about 1.2 GB each. They work on a laptop CPU and are a good deal faster on a GPU or Apple silicon.

Answers need a language model behind an OpenAI-style API. With [Ollama](https://ollama.com/library/qwen3.5) nothing leaves your machine:

```bash
ollama pull qwen3.5:4b
export RAG_LLM_BASE_URL=http://localhost:11434/v1
export RAG_LLM_MODEL=qwen3.5:4b
```

With OpenAI, set `OPENAI_API_KEY`, and `RAG_LLM_MODEL` if you want another model than `gpt-6-luna`. The question and the chosen passages are then sent to OpenAI.

## Use

```bash
rag index data                     # PDF, Markdown or text; run it again after changes
rag papers                         # what is in the index
rag ask "Which datasets were used?" --paper "waggle"
rag search "bootstrap resampling"  # passages only, no language model
streamlit run src/rag_assistant/webapp.py
```

`--paper` limits the search to papers with that text in the title or file name, and `--json` prints an answer with its sources for use in other programs. From Python:

```python
from rag_assistant import Assistant

assistant = Assistant()
assistant.add("data")
answer = assistant.ask("Which datasets were used?")
print(answer.text)
for number, passage in answer.sources:
    print(number, passage.paper, passage.section, passage.pages)
```

Settings are environment variables, listed with their defaults in [config.py](src/rag_assistant/config.py). `RAG_EMBEDDING_MODEL=openai:text-embedding-3-small` goes back to OpenAI's embeddings, and an empty `RAG_RERANKER_MODEL` turns the reranker off.

## How it works

[documents.py](src/rag_assistant/documents.py) reads a PDF line by line and uses type size and position to find the title and the section headings. It also drops running headers, rejoins words split at line ends and joins sentences that continue in the next column. Scanned papers need OCR first.

[chunking.py](src/rag_assistant/chunking.py) packs paragraphs into passages of up to 180 words that never cross a section boundary. Every passage is indexed with the title and section in front of it, so that "We used three of them" can still be found by what it is about. The reference list is left out.

[index.py](src/rag_assistant/index.py) keeps everything in one SQLite file: passages, vectors and a full-text table for BM25. Vector search is exact. A folder of papers is small enough that a vector database would add a dependency and little else.

[retrieval.py](src/rag_assistant/retrieval.py) merges the two rankings with [reciprocal rank fusion](https://doi.org/10.1145/1571941.1572114) and has the reranker score the top 20.

[answering.py](src/rag_assistant/answering.py) asks for an answer with numbered citations and then checks it without a second model. Citations to passages that don't exist are removed. Sentences without a citation are flagged, and so are figures that appear in none of the passages their sentence cites. Whether a passage really supports the sentence is still for the reader to judge, which is why the sources are printed.

With `RAG_FOLLOWUPS=2` the language model may ask for up to two more searches before it answers. This is off by default because I have not measured that it helps.

## Evaluation

### Does the evidence get through?

QASPER's questions were written by people who had seen only the title and abstract of a paper, and other annotators marked the paragraphs that answer them. The score is the share of that marked text, in characters, among the first 3,000 or 6,000 characters of search results. Three pieces of 1,000 characters is what the first version passed on; the current default is 6,000. Square brackets are 95% intervals from resampling papers.

| | 3,000 characters | 6,000 characters |
|---|---|---|
| First version: 1,000-character pieces, vectors | 0.624 [0.566, 0.678] | 0.783 [0.738, 0.826] |
| Passages cut along sections, vectors | 0.605 [0.553, 0.657] | 0.765 [0.719, 0.809] |
| + title and section in front | 0.627 [0.578, 0.675] | 0.793 [0.752, 0.833] |
| + BM25 and rank fusion | 0.642 [0.592, 0.692] | 0.828 [0.790, 0.864] |
| + reranker (default) | **0.705** [0.661, 0.747] | **0.861** [0.826, 0.894] |

Compared question by question, the default gains 0.081 [0.038, 0.126] and 0.077 [0.041, 0.117] over the first version. The reranker does the most at 3,000 characters and adds 0.032 [0.001, 0.066] at 6,000, where the title and section in front of each passage account for more. Cutting along sections does nothing for this score by itself. BM25 alone is worse than vectors, and it only pays off in the fusion.

All rows use the same embedding model, so the first row is the old method with a newer model than the one it came with. Only text counts, since tables and figures are not in QASPER's paragraphs. [Mangla (2026)](https://arxiv.org/abs/2603.23533) found a larger effect of the same reranker on QASPER, from 42.7 to 54.5 with a stricter score and the top 30 passages. In that study, prefixes made of section paths had no detectable effect.

The settings are first guesses. On 40 development papers, passages of 120, 180 and 260 words came out within 0.05 of each other, well inside the noise, and I kept 180.

<!-- SCIFACT -->

<!-- ANSWERS -->

### Running it

```bash
pip install -e ".[dev]"
pytest
python -m evaluation.retrieval --split test --papers 100
python -m evaluation.scifact
python -m evaluation.answers --split test --papers 100 --questions 60   # needs a language model
```

The data is downloaded on first use. On a CPU with bfloat16 support, `RAG_DTYPE=bfloat16` made the models about four times faster on the machine used here. The numbers above were computed that way, and the scores of every question are in [evaluation/results](evaluation/results).

## Limits

- Tables come through as loose text, and figures not at all. In QASPER, about one in twelve pieces of marked evidence is a table or figure.
- The title and headings are guessed from the layout. Papers that set headings in the size and weight of the body text end up with very long sections, and the line in front of their passages says less.
- QASPER contains only papers on language processing, and its text is clean. Errors from PDF extraction are not part of these numbers.
- All questions in the first test are asked about one known paper. Questions that need several papers are not covered.
