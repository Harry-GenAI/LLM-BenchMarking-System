# Project-03-LLM-BenchMarking-System

LLM BenchMarking System is a small RAG benchmarking project that compares multiple LLMs on the same knowledge base, tracks latency and cost, and then evaluates the generated answers with RAGAS. The project shows how to build a simple retrieval pipeline, run repeatable model comparisons, store the results, and review quality metrics in a clean workflow.

This project currently includes a local RAG pipeline, a model comparison runner, CSV/JSON result export, and RAGAS-based evaluation of the saved outputs.

## Features

- LangChain-based RAG pipeline with FAISS retrieval
- Support for multiple models through one shared pipeline
- Model comparison across `gpt_mini`, `gpt_pro`, and `claude`
- Latency, token, and cost tracking for every run
- CSV and JSON export for comparison results
- RAGAS evaluation for context precision, context recall, faithfulness, and answer relevancy
- LangSmith tracing for visual run inspection
- Local benchmark dataset for quick repeatable testing

## Workflow

```text
User / CLI
     |
     v
run_comparison.py
     |
     +--> build_ragpp() --> FAISS --> RetrievalQA --> LLM Response
     |
     +--> Track latency / tokens / cost
     |
     v
model_comparison_results.csv
model_eval_results.json
     |
     v
ragas_eval.py
     |
     v
ragas_metrics.csv
```

## Screenshots

### LangSmith Tracing View

![LangSmith Tracing View](Screenshots/LS.png)

### Model Comparison Summary

![Model Comparison Summary](Screenshots/model_comparison.png)

### RAGAS Metrics

![RAGAS Metrics](Screenshots/ragas.png)

### `run_comparison.py` Execution

![run_comparison.py Execution](Screenshots/vscode_runcomparison.png)

## Project Structure

```text
.
|-- dataset.py                # Dataset used for quick local testing
|-- dataset_eval.py           # Evaluation questions and ground truth answers
|-- llm_factory.py            # LLM factory for selecting the requested model
|-- logger.py                 # Shared logger setup
|-- rag.py                    # RAG pipeline builder
|-- ragas_eval.py             # RAGAS evaluation script
|-- run_comparison.py         # Runs model comparison and saves outputs
|-- model_comparison_results.csv
|-- model_eval_results.json
|-- ragas_metrics.csv
|-- requirements.txt          # Main dependencies
|-- requirements-model-eval.txt
|-- requirements-ragas.txt
|-- README.md                  # Project documentation
`-- Screenshots/              # Project screenshots
```

## How It Works

### `build_ragpp`

Builds the retrieval pipeline with:

- `OpenAIEmbeddings` for embeddings
- `RecursiveCharacterTextSplitter` for chunking
- `FAISS` for vector search
- `RetrievalQA` for retrieval + generation

### `run_comparison.py`

Runs the same dataset through multiple models, captures:

- answer text
- source contexts
- latency
- token usage
- estimated cost

Then saves the results to:

- `model_comparison_results.csv`
- `model_eval_results.json`

### `ragas_eval.py`

Loads the saved model outputs and evaluates them with RAGAS using:

- context precision
- context recall
- faithfulness
- answer relevancy

Then appends the scores to `ragas_metrics.csv`.

## Setup

Clone the repository:

```bash
git clone <your-repo-url>
cd LLM_Bench_Marking_System
```

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file with your API keys:

```env
OPENAI_API_KEY=your_openai_key
AWS_ACCESS_KEY_ID=your_aws_access_key
AWS_SECRET_ACCESS_KEY=your_aws_secret_key
AWS_DEFAULT_REGION=your_aws_region
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=LLM_BENCHMARKING_SYSTEM
```

## Run Comparison

Run the benchmark comparison script:

```bash
python run_comparison.py
```

This generates:

- `model_comparison_results.csv`
- `model_eval_results.json`

## Run RAGAS Evaluation

After the comparison results are saved, run:

```bash
python ragas_eval.py
```

This generates:

- `ragas_metrics.csv`

## Tech Stack

- Python
- LangChain
- FAISS
- RAGAS
- OpenAI API
- AWS Bedrock
- LangSmith
- pandas / CSV / JSON output handling

## Future Upgrades

- Add more models for broader comparison
- Add a cleaner benchmark dataset loader
- Add charts for latency, cost, and score trends
- Add automated tests for the comparison and evaluation flow
- Add a small UI for browsing benchmark history
- Add result filtering by model, dataset, and run date

## Note

This project is for learning and demonstration. Keep `.env`, virtual environments, secrets, and private API keys out of GitHub.
