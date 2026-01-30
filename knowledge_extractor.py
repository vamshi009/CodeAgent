import json
from llama_index.core import VectorStoreIndex, Document, SimpleDirectoryReader
import os
import logging
from codebase_reader import prepare_codebase_with_ast
import tempfile
import git

from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Use a specific BGE model
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)
# The model will download automatically on first run

logger = logging.getLogger(__name__)


def ingest_codebase(documents: list[Document]):
    """
    Creates a LlamaIndex VectorStoreIndex from a list of Document objects.
    The input documents are expected to be generated from the codebase reader,
    containing code chunks and associated metadata.

    Args:
        documents (list[Document]): A list of LlamaIndex Document objects to be indexed.

    Returns:
        VectorStoreIndex: The created vector store index.
    """
    logger.info(f"Creating vector store index from {len(documents)} documents.")
    index = VectorStoreIndex.from_documents(documents)
    logger.info("Vector store index created successfully.")
    return index

def construct_index_from_repo(repo_url):
    """
    Orchestrates the process of cloning a repository, processing code chunks,
    and creating a LlamaIndex VectorStoreIndex.

    Args:
        repo_url (str): The URL of the repository to index.

    Returns:
        VectorStoreIndex: The created vector index.
    """
    code_chunks = prepare_codebase_with_ast(repo_url)
    documents = []
    for chunk in code_chunks:
        metadata = {"file": chunk["file"]}
        if "file_metadata" in chunk:
            metadata["file_metadata"] = chunk["file_metadata"]
        documents.append(Document(text=chunk["content"], metadata=metadata))
    
    return ingest_codebase(documents)

def construct_index_with_native_parser(repo_url):
    """
    Creates a vector index using LlamaIndex's native SimpleDirectoryReader
    without custom parsing from codebase_reader.

    Args:
        repo_url (str): The URL of the repository to index.

    Returns:
        VectorStoreIndex: The created vector index.
    """
    logger.info(f"Cloning repo {repo_url} for native LlamaIndex parsing.")
    temp_dir = tempfile.mkdtemp()
    git.Repo.clone_from(repo_url, temp_dir)

    logger.info(f"Loading documents from {temp_dir} using SimpleDirectoryReader.")
    # SimpleDirectoryReader will automatically parse supported file types.
    documents = SimpleDirectoryReader(temp_dir).load_data()
    
    # Now, use the existing ingest_codebase function to create the index.
    return ingest_codebase(documents)
