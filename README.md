# Friends-NLI 🤝📺  
### Pragmatic Natural Language Inference from *Friends* Dialogues

Welcome to **Friends-NLI**, a conversational NLI dataset built from *Friends* TV show transcripts, designed to evaluate and improve **pragmatic reasoning** in NLP models.

This project explores how models handle tricky phenomena like **scalar implicatures** ("some" → "not all") and **presuppositions** ("stopped" → used to).  
It’s part of the study:

> **“Can Augmenting NLP Datasets Improve Pragmatic Reasoning?”**  
> by Liran Smadja, Shuki Zanyovka, Omer Hanan, and Shay Sitri

---

## ⭐ Project Overview

Modern transformers (BERT, RoBERTa, etc.) crush standard NLI benchmarks…  
…but still struggle with **pragmatics** — the subtle meaning beyond literal text.

Friends-NLI aims to fix that by providing:

✨ **A large conversational NLI dataset** with rich pragmatic cues  
🤖 **LLM-generated hypotheses** from *Friends* dialogue  
🧠 **Training scripts** for BERT & RoBERTa  
🎯 **Evaluation on IMPPRES**, a benchmark focused on scalar implicatures & presuppositions  
📚 **Curriculum training strategies** (MultiNLI → ANLI → Friends-NLI)

---

## 🎬 The Friends-NLI Dataset

### 📌 Source  
Derived from the Friends TV show transcripts.  
We keep utterances that are:

- longer than 10 tokens  
- **not** imperative commands  
- suitable as NLI premises

### ✨ Hypothesis Generation  
Each premise gets **three** hypotheses:

- ✔️ Entailment  
- ❌ Contradiction  
- ❓ Neutral  

Using **LLaMA-3.1-8B-Instruct**, with a carefully designed prompt:

- Must generate **one sentence only**  
- Must match the required label  
- Encouraged to use pragmatic cues when relevant (e.g., *again, some, only*)  
- Cannot copy the premise or reuse same names/objects  

Example:

Premise: "I just wanna be married again!"
Hypothesis: "She has been divorced before."
Label: entailment
Trigger: presupposition ("again")


### 🧹 Automatic Cleaning  
Generated hypotheses are filtered via:

- 🔍 **LanguageTool** (grammar errors)  
- 📉 **GPT-2 perplexity** (nonsensical text removal)  
- 🧩 **spaCy** (POS sanity checks)  

### 📊 Size  
Approx. **59,000 NLI pairs**:

- 80% train  
- 10% validation  
- 10% test  

Each entry includes: premise, hypothesis, label, and optionally a pragmatic category.

---

## 📚 Additional Datasets

Alongside Friends-NLI, we use:

- **MultiNLI** — baseline NLI  
- **ANLI** (R1–R3) — adversarial NLI  
- **IMPPRES** — pragmatic reasoning benchmark  

Place them under `data/`.

---

## ⚙️ Models & Training Strategies

We fine-tune:

- 🟦 **BERT-Large-Uncased**  
- 🟥 **RoBERTa-Large**

### Training Pipelines  
1. **MultiNLI baseline**  
2. **MultiNLI → ANLI (R3)**  
3. **MultiNLI → Friends-NLI**  
4. **Multi-stage curriculum:** MultiNLI → ANLI → Friends-NLI  

### Recommended Hyperparameters  
- LR: `2e-5`  
- Batch size: `16`  
- Max length: `128`  
- Optimizer: AdamW  
- Epochs: up to 3  
- Warmup: 500 steps  

---

## 🔍 Summary of Key Findings

- 🟥 **RoBERTa** shows a **strong improvement** after adversarial training with **ANLI**, achieving higher pragmatic reasoning performance.  
- 🟦 **BERT** demonstrates **smaller and less consistent gains**, with improvements varying across pragmatic phenomena.  
- 🗣️ **Friends-NLI** (conversational augmentation) produces **mixed results**, sometimes helping and sometimes introducing noise.  
- ⚠️ Both models continue to struggle with challenging pragmatic categories:
  - **Uniqueness presuppositions** (e.g., “the only…”)
  - **Numerical implicatures** (numbers implying limits)
  - **Neutral scalar cases** (e.g., deciding when “some” is neutral vs. implicature)

**👉 Main takeaway:**  
**Adversarial training (ANLI) enhances pragmatic reasoning more reliably than conversational augmentation alone.**

---

## 🧩 Ideas for Future Work

- Expand the dataset with **additional pragmatic trigger types**.  
- Develop **multilingual Friends-NLI datasets** to test cross-lingual pragmatic reasoning.  
- Evaluate **newer encoder models**, such as *DeBERTa-v3* or modern lightweight architectures.  
- Create **targeted data augmentation** for difficult categories like numerical implicatures and uniqueness presuppositions.

