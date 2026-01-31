from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_index.llms.llama_cpp import LlamaCPP
from llama_cpp import Llama
from ollama import chat
import os

class OLlamaclient():

    def __call__(self, *args, **kwds):
            
        response = chat(
            model='yasserrmd/Text2SQL-1.5B',
            messages=[{'role': 'user', 'content': kwds['prompt']}],
        )
        return {"text":response.message.content}


class LLMInterface:
    def __init__(self, use_local_model=False, local_model_path=None, use_ollama=False, ollama_url=None):
        self.use_local_model = use_local_model
        if use_local_model and local_model_path:
            #self.llm = LlamaCPP(model_path=local_model_path, temperature=0)
            if(use_ollama):
                self.llm = OLlamaclient()
            else:   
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
