Your task is to demonstrate some key feature of the LangSmith agent engineering framework.
Specifically you need to demonstrate:
- Evaluations on multi-turn, threaded conversations between a human user and an LLM.
- Mulit-modal evaluations on voice data.

You will need to create a simple chatbot agent so that there is data to evaluate. We need enough data to evaluate mulit-turn conversations. You need to synthesize sample conversations between the user and the LLM via a load generation script. I want examples of conversations that totally fail to satisfy a user's request, as well as examples that succeed in satisfying the request.

I also want to demonstrate cpaturing errors, so make sure that your sample chatbot occasionally produces an error in its execution. You can do this by making failed tool calls. For example, the chatbot could use a search tool to search the web for answers to the users questions. Occasionally you could make this tool call fail by proving incorrect parameters. 

You will also need to need to build a dataset and experiment for offline evaluations using voice data. You can take ideas from this project ~/Desktop/customers/linkedin/li-voice-evals . 

Use LangChain, LangGraph, and/or Deepagents. 

Finally, read https://docs.langchain.com/langsmith/langsmith-cli. Try to figure out if there is a way a human could use this tool to investigate traces. This part is extra credit. If you can't come up with a useful way to use this tool, that is ok too.
