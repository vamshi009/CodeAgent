
The following are the component of the systems:

codebase_reader:

- We have built two modes of parsing
    1) Custom parsing which supports python and java files
    2) Native Parsing from llama

Knowledge extracator:
- We use the Knowledge extracted to create our Vector Index 

Agentic_QA:

- We have defined an actor critic based model in order to answer the user questions.


LLM Inference:

- we used local quantized models for inferencing


Due to the local system memory limits, we could not perform rapid prompt evaluation and full development . But we do have the idea of how this problem of knowledge extraction for high level question and answering canbe performed


Next steps I want to perform: 

- Build a question decomposer

        GIven a high level question decompose it to look for sub question details

- Knowlege segregation 
        - Build two indices one for code and the other for metata mapping which captures inter and intra file relation ships

- Intelligent Answer Consolidator 

    - Build a consolidator which combines information fron all of these two come up with the final answer


Extracted Knowledge:

We have tried to infer on the local llama qunatized model, it was compute intensive. Due to limited time we coudnot capture / extract much insights from DB. 

- Next step: We can replace it with an openAPI model / Ollama  to infer efficently and capture the extracted knowledge.