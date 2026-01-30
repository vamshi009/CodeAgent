from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_index.llms.llama_cpp import LlamaCPP
from llama_cpp import Llama

import os

class LLMInterface:
    def __init__(self, use_local_model=False, local_model_path=None):
        self.use_local_model = use_local_model
        if use_local_model and local_model_path:
            #self.llm = LlamaCPP(model_path=local_model_path, temperature=0)
            self.llm = Llama(model_path=local_model_path)
        else:
            print("Open AI Integration to be done")
            self.llm = None
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)

    def ask(self, prompt):
        if self.use_local_model:
            # LlamaCPP from LlamaIndex uses the .complete() method
            response = self.llm.complete(prompt)
            return str(response)
        # OpenAI from LangChain is callable
        return self.llm(prompt)
