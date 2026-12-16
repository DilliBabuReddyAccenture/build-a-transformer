# Building the Semantic Retriever: The Transformer Backbone of a RAG System

This project compares three information retrieval approaches for finding relevant company documents in response to employee questions: BM25 keyword search, Word2Vec static embeddings, and transformer-based sentence embeddings. Retrieval quality is measured with Recall@k, Precision@k, and Mean Reciprocal Rank (MRR). The comparison notebook also visualizes embeddings and explains retrieval-augmented generation (RAG).

## Getting Started

Clone or download the project and run commands from the project root, where `src/`, `streamlit/`, and `unified_retrieval_comparison.ipynb` are located.

### Dependencies

- Python 3.10 or newer (subject to installed package compatibility)
- `numpy`, `rank-bm25`, `tqdm`, `gensim`, `scikit-learn`, `sentence-transformers`, `torch`
- `matplotlib`, `pandas`, `jupyter`, `streamlit`
- Any additional dependencies listed in the project's supplied `requirements.txt`

### Installation

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the starter project has no `requirements.txt`, install the core packages:

```powershell
pip install numpy rank-bm25 tqdm gensim scikit-learn sentence-transformers torch matplotlib pandas jupyter streamlit
```

The first transformer run may download the `all-MiniLM-L6-v2` model, so an internet connection may be required initially.

## Testing

From the project root, run the Word2Vec module's built-in smoke test:

```powershell
python -m src.word2vec_retriever
```

Open the comparison notebook and run its cells in order:

```powershell
jupyter notebook unified_retrieval_comparison.ipynb
```

If the repository includes automated tests, run:

```powershell
python -m pytest
```

### Break Down Tests

- **BM25:** Verify lowercase tokenization, index creation, and top-k document index output.
- **Word2Vec:** Verify training, document/query vector dimensions, top-k retrieval, and parameter search.
- **Transformer:** Verify document/query embeddings are two-dimensional arrays and cosine-similarity ranking returns document indices.
- **Evaluation:** Check Recall@k, Precision@k, and MRR against hand-calculated examples.
- **Integration:** Confirm all three retrievers run on the same corpus, queries, and relevance judgments; verify the Streamlit app starts and can display results.

Example metric sanity check (run from the project root):

```python
from src.evaluator import IRMetrics

results = {0: [2, 5, 3], 1: [4, 1, 5]}
qrels = {0: {2: 1, 3: 1}, 1: {1: 1, 5: 1}}
assert IRMetrics.recall_at_k(results, qrels, 1) == 0.25
assert IRMetrics.precision_at_k(results, qrels, 1) == 0.5
assert abs(IRMetrics.mrr(results, qrels) - 0.75) < 1e-9
```

## Project Instructions

### Deliverables

- `src/bm25_retriever.py`: Tokenize documents and rank them using BM25.
- `src/word2vec_retriever.py`: Train static word embeddings, average word vectors, retrieve with cosine similarity, and optimize hyperparameters.
- `src/transformer_retriever.py`: Encode corpus and queries with a pretrained Sentence Transformer and retrieve top-k results using cosine similarity.
- `src/evaluator.py`: Compute Recall@k, Precision@k, and MRR from relevance judgments.
- `src/data_loader.py` and `src/utils.py`: Include the provided support modules.
- `unified_retrieval_comparison.ipynb`: Run the three methods, report retrieval results and evaluation metrics, compare performance, visualize embeddings using PCA or t-SNE, and discuss RAG.
- `streamlit/app.py`, `streamlit/rag_system.py`, and `streamlit/demo_data.py`: Include the interactive demonstration components.

### Run the Demo

```powershell
streamlit run streamlit/app.py
```

### Evaluation

All retrievers should use the **same document order, queries, ground-truth relevance judgments, and cutoff values**. Results use query indices as keys and ranked document indices as values, for example `{0: [3, 1, 2]}`. Ground-truth document IDs must use the same indexing scheme.

- **Recall@k:** Relevant documents found in top k divided by all relevant documents for a query.
- **Precision@k:** Relevant documents found in top k divided by k.
- **MRR:** Mean reciprocal rank of the first relevant retrieved document across evaluated queries.

Record actual results in the notebook rather than assuming one method always wins. A small corpus may not provide enough data to train useful Word2Vec embeddings; BM25 may outperform semantic approaches for exact terms.

### Embedding Visualization

Use PCA or t-SNE to reduce document and/or query embeddings to two dimensions. Plot points with labels or categories where available. Nearby points suggest similarity in the projected space, but dimensionality reduction can distort distances.

### Role in a RAG System

A Retrieval-Augmented Generation (RAG) system first **retrieves** relevant passages from a document collection, then supplies those passages as context to a **generator** such as a large language model. The generator uses the retrieved evidence to draft an answer, ideally with document citations. The retriever improves grounding but does not guarantee that the generated answer is correct; access controls, source quality, and evidence verification still matter.

BM25 represents lexical matching, Word2Vec introduces static word-level semantic representations, and Sentence Transformers produce contextual sentence embeddings that can connect differently worded questions and documents. Products such as Microsoft Copilot and Perplexity illustrate retrieval-grounded answering workflows, although their actual architectures may include additional retrieval and ranking components.

## Built With

- [Python](https://www.python.org/) - Core implementation language
- [rank-bm25](https://pypi.org/project/rank-bm25/) - BM25 ranking
- [Gensim](https://radimrehurek.com/gensim/) - Word2Vec training
- [Sentence Transformers](https://www.sbert.net/) - Transformer embeddings
- [scikit-learn](https://scikit-learn.org/) - Cosine similarity and dimensionality reduction
- [NumPy](https://numpy.org/) - Vector operations
- [Matplotlib](https://matplotlib.org/) - Visualizations
- [Jupyter](https://jupyter.org/) - Experiment notebook
- [Streamlit](https://streamlit.io/) - Interactive demo

## License

udacity