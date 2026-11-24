# LinkedIn post draft

I read Stanford's new paper on **Stateless Language Agents** (arXiv 2610.07625) and built a small proof of concept to test the idea myself.

The paper's claim: long-running AI research agents stall because they carry a growing conversation. Fix it by keeping *state in the harness* and making every agent *stateless*: each call gets a fresh, role-specific context rebuilt from recorded results, and an Advisor assigns experiments to parallel Workers.

My toy version (100-city TSP, scripted agents, not LLMs):
- SLA beat a stateful autonomous swarm on 8 of 10 instances (3.8% shorter tours, 95% CI excludes zero)
- It matched the baseline's final result with a median ~84% fewer tokens
- Advisor overhead was under 2% of tokens

What I found just as interesting:
- At an *equal number of trials*, there was no advantage. The win came from bounded context (about 5.8x more trials per token budget), not from smarter decisions
- The "explicit assignments" ablation was inconclusive in my toy; I can't confirm that part of the paper

So: the context-cost mechanism reproduces in miniature, the coordination claim needs a richer task than mine. Code, tests, and every number are in the repo (link in comments). It runs on a laptop in ~2 minutes.

Credit to the authors (Zhang, Ji, Sun et al.) for the idea. This is an independent toy, not their code.

#AIAgents #LLM #AutomatedResearch #MachineLearning
