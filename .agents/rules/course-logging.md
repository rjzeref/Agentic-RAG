# Course Notes Logging

When the user asks to log course learnings:

1. **Target Files:** Keep course learnings in the existing topic files inside `Agentic-RAG`:
   - `learnings/1-setup.md`: environment setup, `uv`, shell commands, Jupyter kernels, and installation troubleshooting.
   - `learnings/2-langchain.md`: LangChain models, agents, tools, messages, structured output, and middleware.
   - `learnings/3-langgraph.md`: LangGraph state, nodes, edges, persistence, and graph or functional APIs.
   - Use the file explicitly requested by the user when specified. Do not create `learnings/course-notes.md` for content covered by these files.
2. **Read-Before-Write Deduplication:**
   - Read the relevant topic file first.
   - Skip content that is already logged.
   - Only edit existing entries if an update or correction is needed; otherwise append only new content.
3. **Include Actual Notebook Code:**
   - Include the actual code snippets the user implemented in their notebooks (e.g., `1-langchain_intro.ipynb`, `2-model_integration.ipynb`, `3-tools_creation.ipynb`) rather than generic placeholders.
4. **Study-Ready Formatting:**
   - Keep the file clean, professional, and structured for studying (update the Table of Contents, use clear headings, tables, and concise callouts).
   - Always put one blank line before code blocks (` ``` `).
5. **Diagrams for Explainability:**
   - Whenever a concept or workflow benefits from a visual diagram (e.g., Mermaid flowchart or sequence diagram), ask the user if they want one added, and include it cleanly in the relevant topic file (with one blank line before the code block).
6. **Include Outputs:**
   - Whenever code snippets are logged, also include the actual or sample output (with one blank line before the code block) so the expected result is clear when studying later.
7. **Setup & Troubleshooting Context:**
   - Record the operating system, shell, and working directory when they affect a command.
   - Include the observed error or warning, its cause, and the recovery commands.
   - Distinguish observed output from expected or sample output; do not claim commands were run unless they were.
   - Record new entries under the session date and update the Table of Contents where present.
   - Use environment variable names or placeholders for credentials; never log secret values.
