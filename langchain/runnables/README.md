# LangChain Runnables — Notes & Examples

This folder explores the core **LangChain Runnable primitives** (`RunnableSequence`, `RunnableParallel`, `RunnablePassthrough`, `RunnableLambda`, and `RunnableBranch`) using `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite`).

---

## Core Concepts & Key Learnings

### 1. `RunnableSequence` vs. Pipe Operator (`|`)
* **`RunnableSequence(step1, step2, step3)`** is the underlying class that executes steps sequentially, passing the output of one step as the input to the next.
* **`step1 | step2 | step3`** is syntactic sugar that automatically constructs a `RunnableSequence` under the hood—both behave identically at runtime.
* **Important Reminder:** Each step replaces the previous data unless you explicitly preserve it using `RunnablePassthrough`.

### 2. Core Runnable Primitives
| Primitive | What It Does | Common Use Case |
| :--- | :--- | :--- |
| **`RunnableSequence`** | Runs components one after another (`A -> B -> C`). | Chaining a prompt, LLM, and output parser sequentially. |
| **`RunnableParallel`** | Runs a dictionary of Runnables concurrently on the same input and returns a dictionary with matching keys. | Generating a tweet and a LinkedIn post simultaneously, or running parallel transformations. |
| **`RunnablePassthrough`** | Forwards the input unchanged (`x -> x`). | Keeping original generated text alongside a derived output (like an explanation or word count). |
| **`RunnableLambda`** | Wraps any standard Python function so it can participate in an LCEL chain. | Custom preprocessing, word counting, formatting, or fallback logic. |
| **`RunnableBranch`** | Evaluates `(condition, runnable)` pairs in order and runs the first matching branch (with a mandatory default fallback). | Routing based on content length, sentiment, or classification rules. |

---

## Scripts Included

### 1. `runnable_sequence.py` — Sequential Execution
* **Flow:** `RunnableSequence(prompt1, model, parser, prompt2, model, parser)`
* **What it does:** Generates a joke on a given `{topic}`, passes the generated joke text into a second prompt, and explains the joke.

### 2. `runnable_parallel.py` — Concurrent Multi-Output Generation
* **Flow:** `RunnableParallel({'tweet': ..., 'linkedin': ...})`
* **What it does:** Takes a single `{topic}` input and runs two independent `RunnableSequence` chains simultaneously—one generating a tweet and the other generating a LinkedIn post—returning both in a dictionary.

### 3. `runnable_passthrough.py` — Preserving Intermediate Data
* **Flow:** `joke_gen_chain -> RunnableParallel({'joke': RunnablePassthrough(), 'explanation': ...})`
* **What it does:** Generates a joke first, then uses `RunnablePassthrough()` inside `RunnableParallel` so the original joke is kept intact while a second chain simultaneously generates its explanation.

### 4. `runnable_lambda.py` — Integrating Custom Python Functions
* **Flow:** `joke_gen_chain -> RunnableParallel({'joke': RunnablePassthrough(), 'word_count': RunnableLambda(word_count)})`
* **What it does:** Wraps a custom Python `word_count(text)` function inside `RunnableLambda` to compute the word count of the generated joke alongside the joke itself.

### 5. `runnable_branch.py` — Conditional Routing (`if / else` in LCEL)
* **Flow:** `report_gen_chain -> RunnableBranch((lambda x: len(x.split()) > 300, summarize_chain), RunnablePassthrough())`
* **What it does:** Generates a detailed report on a topic, checks if the word count exceeds 300 words, and conditionally summarizes it—otherwise passing the original report through untouched via `RunnablePassthrough()`.

---

## Setup & Usage

1. **Activate your virtual environment:**
   ```powershell
   ..\venv\Scripts\activate
   ```
2. **Verify your `.env` file** in the root `langchain` folder contains your API key:
   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```
3. **Run any script:**
   ```powershell
   python runnable_branch.py
   ```
