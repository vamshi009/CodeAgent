from flask import Flask, request, jsonify
from llm_interface import LLMInterface
from agentic_qa import AgenticQA
from knowledge_extractor import ingest_codebase
from codebase_reader import prepare_codebase_with_ast
from llama_index.core import Document
from main import answer_user_question
import json
import logging

app = Flask(__name__)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
 
@app.route("/ask", methods=["POST"])
def ask():
    logger.info("Received a question via /ask endpoint.")
    data = request.get_json()
    question = data.get("question", "")
    if not question:
        logger.warning("No question provided in request.")
        return jsonify({"error": "No question provided."}), 400

    #answer the question using answer_user_question(question) function
    answer = answer_user_question(question)
    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(debug=True)
