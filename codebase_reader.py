import os
import tempfile
import git
import ast
import re
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

def parse_java_metadata(java_code, **_):
    logger.info("Parsing Java code for metadata.")
    metadata = {"classes": [], "methods": [], "annotations": []}
    # Extract class names
    class_pattern = re.compile(r'class\s+(\w+)')
    metadata["classes"] = class_pattern.findall(java_code)
    # Extract method signatures (public/protected/private + return type + name + params)
    method_pattern = re.compile(r'(public|protected|private|static|\s)+[\w<>,\[\]]+\s+(\w+)\s*\(([^)]*)\)')
    for match in method_pattern.findall(java_code):
        metadata["methods"].append({
            "access": match[0].strip(),
            "name": match[1],
            "params": match[2]
        })
    # Extract annotations (e.g., @RestController, @RequestMapping)
    annotation_pattern = re.compile(r'@(\w+)')
    metadata["annotations"] = annotation_pattern.findall(java_code)
    logger.info(f"Found {len(metadata['classes'])} classes, {len(metadata['methods'])} methods, {len(metadata['annotations'])} annotations.")
    return metadata

def parse_python_metadata(python_code, filename='<string>'):
    """Parses Python code using AST to extract metadata."""
    logger.info(f"Parsing Python file {filename} for AST relationships.")
    relations = {"calls": set(), "classes": set(), "imports": set()}
    try:
        tree = ast.parse(python_code, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and hasattr(node.func, 'id'):
                relations["calls"].add(node.func.id)
            if isinstance(node, ast.ClassDef):
                relations["classes"].add(node.name)
            if isinstance(node, ast.Import):
                for n in node.names:
                    relations["imports"].add(n.name)
            if isinstance(node, ast.ImportFrom):
                if node.module:
                    relations["imports"].add(node.module)
    except Exception as e:
        logger.error(f"Failed to parse Python file {filename}: {e}")
        return None

    # Convert sets to sorted lists for consistent output and JSON serialization
    for key in relations:
        relations[key] = sorted(list(relations[key]))
    return relations


def get_file_parser(file_path):
    """
    Returns a parser function based on the file extension.
    The parser function is responsible for extracting metadata from file content.
    """
    if file_path.endswith('.py'):
        return parse_python_metadata
    elif file_path.endswith('.java'):
        return parse_java_metadata
    return None

def prepare_codebase_with_ast(repo_url):
    logger.info(f"Cloning and preparing codebase with metadata from {repo_url}")
    temp_dir = tempfile.mkdtemp()
    git.Repo.clone_from(repo_url, temp_dir)
    code_chunks = []

    for root, dirs, files in os.walk(temp_dir):
        for file in files:
            if file.endswith(('.java', '.xml', '.md', '.properties', '.py')):
                file_path = os.path.join(root, file)
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()

                parser = get_file_parser(file_path)
                metadata = parser(content, filename=file_path) if parser else None

                # Simple chunking: split large files into ~2000 char chunks
                for i in range(0, len(content), 2000):
                    chunk_content = content[i:i+2000]
                    chunk = {"file": file_path, "content": chunk_content}
                    if metadata:
                        chunk["file_metadata"] = metadata
                    code_chunks.append(chunk)

    logger.info(f"Prepared {len(code_chunks)} code chunks with metadata.")
    return code_chunks
