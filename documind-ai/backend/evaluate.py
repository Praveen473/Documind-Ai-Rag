"""
AI Quality Evaluation using RAGAS
Measures: Faithfulness, Answer Relevancy, Context Recall

Run: python evaluate.py
"""

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from rag_pipeline import RAGPipeline

rag = RAGPipeline()

# Sample evaluation dataset
# Replace these with questions relevant to your uploaded documents
eval_data = [
    {
        "question": "What is the main topic of the document?",
        "ground_truth": "The document discusses...",   # fill in
    },
    {
        "question": "What are the key findings?",
        "ground_truth": "The key findings are...",     # fill in
    },
]

questions, answers, contexts, ground_truths = [], [], [], []

for item in eval_data:
    result = rag.query(item["question"])
    questions.append(item["question"])
    answers.append(result["answer"])
    contexts.append(result["sources"])
    ground_truths.append(item["ground_truth"])

dataset = Dataset.from_dict({
    "question": questions,
    "answer": answers,
    "contexts": [[c] for c in contexts],
    "ground_truth": ground_truths,
})

results = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_recall]
)

print("\n── RAGAS Evaluation Results ──────────────────")
print(f"  Faithfulness     : {results['faithfulness']:.3f}")
print(f"  Answer Relevancy : {results['answer_relevancy']:.3f}")
print(f"  Context Recall   : {results['context_recall']:.3f}")
print("──────────────────────────────────────────────\n")
