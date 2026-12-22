# DataSleuth: version 1

**Goal:** tell someone whether a CSV can be trusted to train a model, and show why.

**Input:** one CSV (up to 200 MB), the column to predict, and the columns only known *after* the outcome.

**Output:** a list of findings (problem, check or warning), each with a reason and a fix, plus the model
score with and without the suspicious columns.

**Checks:** leakage, exact duplicate rows, missing values, constant columns, ID-like columns, rare classes.

**Choices**
- Our own checks with pandas and scikit-learn, not a wrapper around Deepchecks: easier to learn from and explain.
- Streamlit for the page.
- No LLM. The user answers the question the data cannot: "when is this column known?"

**Not in version 1:** LLM, chat, RAG, outliers, time or group splits, comparison with other tools,
several tables, accounts, hosting.
