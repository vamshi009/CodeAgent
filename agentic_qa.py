from langgraph.graph import StateGraph, END
from llm_interface import LLMInterface
import json
from typing import TypedDict

# Define the state for our graph
class AgentState(TypedDict):
    question: str
    context: str
    answer: str
    critique: str
    initial_answer: str
    final_answer: str


class AgenticQA:
    def __init__(self, llm, index):
        self.llm = llm
        self.index = index

        # Define the workflow
        workflow = StateGraph(AgentState)

        # Define the nodes
        workflow.add_node("actor", self.run_actor)
        workflow.add_node("critic", self.run_critic)
        workflow.add_node("consolidator", self.run_consolidator)

        # Build the graph
        workflow.set_entry_point("actor")
        workflow.add_edge("actor", "critic")
        workflow.add_edge("critic", "consolidator")
        workflow.add_edge("consolidator", END)

        # Compile the graph
        self.graph = workflow.compile()

    def run_actor(self, state):
        """
        Retrieves context and generates an initial answer.
        """
        question = state['question']
        
        # Retrieve context from LlamaIndex
        retriever = self.index.as_retriever()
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

        max_tokens = 512 # Adjust based on your LLM's context window
        approx_token_count = len(context) // 4
        if approx_token_count > max_tokens:
            allowed_chars = max_tokens * 4
            print("allowed chars are len ", allowed_chars)
            reduced_context =  context[:allowed_chars]
        else:
            reduced_context = context

        prompt = f"Given the following code context, answer the question: {question}\n\nContext:\n{reduced_context}"
        prompt = ' '.join(prompt.split()[:120])
        print("prompt being ised is ", prompt)
        print("total no of words in orompt ", len(prompt.split()))
        output = self.llm.llm(prompt=prompt, max_tokens=512, temperature=0.2)
        answer = output["choices"][0]["text"] if "choices" in output else output.get("text", "")
        answer =  answer.strip()
        
        return {"answer": answer, "context": context, "initial_answer": answer}

    def run_critic(self, state):
        """
        Critiques the initial answer.
        """
        question = state['question']
        context = state['context']
        answer = state['answer']
        
        prompt = (
            f"Given the following answer and context, critique the answer for correctness, completeness, and clarity. "
            f"Suggest improvements if necessary.\n\nQuestion: {question}\n\nContext: {context}\n\nAnswer: {answer}"
        )
        prompt = ' '.join(prompt.split()[:120])
        critique = self.llm.llm(prompt=prompt, max_tokens=512, temperature=0.2)
        critique = critique["choices"][0]["text"] if "choices" in critique else critique.get("text", "")
        critique = critique.strip()
        return {"critique": critique}

    def run_consolidator(self, state):
        """
        Generates a final answer based on the critique.
        """
        question = state['question']
        critique = state['critique']
        initial_answer = state['initial_answer']
        
        prompt = (
            f"Given the following answer and critique, provide a final, improved answer to the question. "
            f"Incorporate the critique and ensure the answer is clear, correct, and complete.\n\n"
            f"Question: {question}\n\nCritique: {critique}\n\nInitial Answer: {initial_answer}"
        )
        prompt = ' '.join(prompt.split()[:120])
        final_answer = self.llm.llm(prompt=prompt, max_tokens=512, temperature=0.2)
        final_answer = final_answer["choices"][0]["text"] if "choices" in final_answer else final_answer.get("text", "")
        final_answer = final_answer.strip()
        
        return {"final_answer": final_answer}

    def answer(self, question):
        return self.answer_graph(question)

    def answer_graph(self, question):
        """
        Uses the LangGraph graph to process the question through the actor, critic, and consolidator nodes.
        Returns the final output from the consolidator node.
        """
        input_data = {"question": question}
        # The output of invoke is the final state of the graph
        output = self.graph.invoke(input_data)
        return output
