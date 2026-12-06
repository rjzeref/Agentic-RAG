# Course Notes Logging

When the user asks to log course learnings:

1. **Target File:** Log entries to `learnings/course-notes.md` inside `Agentic-RAG`.
2. **Read-Before-Write Deduplication:**
   - Read `learnings/course-notes.md` first.
   - Skip content that is already logged.
   - Only edit existing entries if an update or correction is needed; otherwise append only new content.
3. **Include Actual Notebook Code:**
   - Include the actual code snippets the user implemented in their notebooks (e.g., `1-langchain_intro.ipynb`, `2-model_integration.ipynb`, `3-tools_creation.ipynb`) rather than generic placeholders.
4. **Study-Ready Formatting:**
   - Keep the file clean, professional, and structured for studying (update the Table of Contents, use clear headings, tables, and concise callouts).
   - Always put one blank line before code blocks (` ``` `).
5. **Diagrams for Explainability:**
   - Whenever a concept or workflow benefits from a visual diagram (e.g., Mermaid flowchart or sequence diagram), ask the user if they want one added, and include it cleanly in `learnings/course-notes.md` (with one blank line before the code block).
6. **Include Outputs:**
   - Whenever code snippets are logged, also include the actual or sample output (with one blank line before the code block) so the expected result is clear when studying later.
