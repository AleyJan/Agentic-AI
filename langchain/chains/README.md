# LangChain Chains (LCEL) — Notes & Examples

This directory contains hands-on implementations and notes for **LangChain Expression Language (LCEL)** chains built with the pipe operator (`|`) and `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite`).

---

## Core Concepts & Key Learnings

### 1. How the Pipe Operator (`|`) Works
Every step in a LangChain sequence (`Step1 | Step2 | Step3`) behaves like a pure function:
* It receives an input, produces a new output, and **overwrites/replaces** the previous data for the next step.
* **Key Limitation to Remember:** Standard LCEL chains **do not persist state or data automatically** across steps. Once Step 1 outputs a result, the original input is discarded unless explicitly carried forward.

### 2. Preserving Data Across Steps (`RunnablePassthrough`)
When a downstream step needs both the **original input** and the **output of an earlier step** (for example, classifying customer sentiment first, then writing a tailored response using the original feedback text):
* **`RunnablePassthrough()`**: Passes the incoming input forward unchanged (`x -> x`).
* **`RunnablePassthrough.assign(new_key=chain)`**: Keeps all existing keys in the incoming dictionary intact and appends `new_key` with the output of `chain`.

```python
# Keeps 'feedback' in the dict while adding 'classification'
chain = RunnablePassthrough.assign(classification=classifier_chain) | branch_chain
```

> **Note:** When building complex stateful workflows where multiple variables must persist and update across steps automatically, **LangGraph** is preferred over plain LCEL chains.

---

## Chain Patterns Covered

### 1. Simple Chain (`simple_chain.py`)
A linear single-LLM pipeline: **Prompt -> Model -> Output Parser**.
* **Use case:** Single-step generation tasks (e.g., generating 5 short facts about a topic).
* **Flow:** `prompt | model | StrOutputParser()`

### 2. Sequential Chain (`sequential_chain.py`)
Chaining multiple LLM calls in sequence where the output of the first model becomes the input of the second.
* **Use case:** Multi-stage text transformation (e.g., generating a detailed report on a topic, then summarizing that report into 2 lines).
* **Flow:** `prompt1 | model | parser | prompt2 | model | parser`

### 3. Parallel Chain (`parallel_chain.py`)
Executing multiple independent chains concurrently on the same input using **`RunnableParallel`**, then merging their outputs.
* **Use case:** Generating short notes and a 5-question quiz simultaneously from one topic, then merging them into a unified document.
* **Key Point:** `RunnableParallel` takes a dictionary of runnables, runs them in parallel, and outputs a dictionary with matching keys (`{'notes': ..., 'quiz': ...}`) that feeds directly into the next prompt.
* **Flow:** `RunnableParallel({'notes': chain1, 'quiz': chain2}) | merge_chain`

### 4. Conditional Chain (`conditional_chains.py`)
Dynamic routing based on structured LLM classification using **`PydanticOutputParser`**, **`RunnablePassthrough.assign()`**, and **`RunnableBranch`**.
* **Use case:** Classifying customer feedback into `positive`, `negative`, or `neutral`, and routing each to an appropriate response chain (with a fallback `RunnableLambda` when no clear sentiment is found).
* **Important Lessons:**
  1. **Include a fallback category in Pydantic `Literal`:** If `Literal` only allows `['positive', 'negative']`, the model is forced to pick one even for neutral text—preventing the default branch from ever executing. Including `'neutral'` allows non-emotional inputs to reach the default `RunnableLambda`.
  2. **Preserve original input with `.assign()`:** Response prompts (`prompt2`, `prompt3`) need the actual customer feedback text to write a meaningful reply, not just the sentiment label.
  3. **Avoid accidental chain reassignment:** Ensure `chain = RunnablePassthrough.assign(...) | branch_chain` is not overwritten by an earlier `chain = classifier_chain | branch_chain` assignment below it.

---

## Debugging & Visualization

Any LCEL chain can print its execution graph directly in the terminal:

```python
chain.get_graph().print_ascii()
```

---

## Setup & Execution

1. **Activate your virtual environment:**
   ```powershell
   .\venv\Scripts\activate
   ```
2. **Configure your `.env` file in the project directory:**
   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```
3. **Run any chain script:**
   ```powershell
   python conditional_chains.py
   ```
