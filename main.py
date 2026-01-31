# we will write  a function which answers user question
from knowledge_extractor import construct_index_from_repo, construct_index_with_native_parser
from agentic_qa import AgenticQA
from llm_interface import LLMInterface
import json
# Load and index the codebase once at startup
CODEBASE_URL = "https://github.com/codejsha/spring-rest-sakila"
#index = construct_index_from_repo(CODEBASE_URL)

index = construct_index_with_native_parser(CODEBASE_URL)

# Configure to use a local Llama model.
# IMPORTANT: Replace "/path/to/your/local/model.gguf" with the actual path to your model file.
llm = LLMInterface(use_local_model=True, local_model_path="llama-2-7b-chat.Q4_K_M.gguf", use_ollama=True)
AgenticQA_object = AgenticQA(llm, index)


#write a function which acheives the above objective

def perform_knowledge_extraction():

    task = '''
Knowledge Extraction:

System should be able to answer the following questions about the codebase:

    Extract and structure relevant insights from the codebase, including:
    A high-level overview of the projects purpose and functionality.
    Key methods, method signatures, and descriptions.
    Code complexity and other noteworthy aspects.
    Ensure the extracted knowledge is structured in a well-organized, readable, and easily consumable JSON format.

'''
    list_of_questions_to_ask = [
        "extract and structure relevant insights from the code",
        "    A high-level overview of the projects purpose and functionality.",
        "  Key methods, method signatures, and descriptions.",
        "  Code complexity and other noteworthy aspects.",
    ]

    final_ans = {}
    for question in list_of_questions_to_ask:
        response = answer_user_question(question)
        final_ans[question] = response
    
    with open("extracted_knoweledge.json", "w") as f:
        json.dump(final_ans, f, indent=4)


    return final_ans

    

def answer_user_question(question):
    # Retrieve context from LlamaIndex
    retriever = index.as_retriever()
    relevant_chunks = retriever.retrieve(question) 
    context_parts = []
    for chunk in relevant_chunks:
        node = chunk.node
        text = node.get_content()
        metadata = node.metadata
        context_part = f"--- Context from file: {metadata.get('file')} ---\n"
        if "file_metadata" in metadata and metadata["file_metadata"]:
            meta = metadata["file_metadata"]
            context_part += f"File-level metadata: {json.dumps(meta)}\n\n"
        context_part += text
        context_parts.append(context_part)
    context = "\n\n".join(context_parts)    
    #uses the agentQA to answer the questions
    prompt = f"Given the following code context, answer the question: {question}\n\nContext:\n{context}"
    answer = AgenticQA_object.answer_graph(prompt)
    return answer

if(__name__ == "__main__"):
    perform_knowledge_extraction()