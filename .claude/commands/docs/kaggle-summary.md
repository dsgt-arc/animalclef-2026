---
name: "Docs: Kaggle Summary"
description: Summarize vendored Kaggle notebooks and datasets for clean-room reference.
category: Research Docs
tags: [docs, kaggle, notebook, reference]
---

**Purpose**

Read vendored Kaggle notebooks/datasets and produce clean-room summaries that capture all relevant ideas, techniques, and results without copying code. The goal is to extract enough context that approaches can be independently reimplemented.

**Guardrails**

- **Clean-room principle**: Describe techniques, architectures, and ideas — never copy code verbatim.
- Focus on *what* is done and *why*, not *how* it's coded (no function names, variable names, or API-specific patterns from the notebook).
- Extract every actionable idea: architecture choices, loss functions, augmentations, post-processing, tricks.
- Note reported scores and hardware requirements.
- Link to related concepts or experiments if they exist.

**Steps**

1. **Identify targets**: Check which vendored assets need summarizing.
   - Read `.kaggle-datasets` for the manifest of all vendored notebooks and datasets.
   - Check `docs/references/kaggle/` for existing summaries.
   - If `$ARGUMENTS` is provided, summarize only that specific slug or notebook name.
   - Otherwise, ask the user which notebooks/datasets to summarize, or offer to do all unsummarized ones.

2. **Read the notebook/dataset**:
   - Notebooks are in `vendor/kaggle/notebooks/<name>/` (`.ipynb` or `.py` files + `kernel-metadata.json`).
   - Datasets are in `vendor/kaggle/datasets/<name>/`.
   - Read the full notebook content. For datasets, examine the file structure and any README/documentation.

3. **Create the summary** using template `docs/_templates/kaggle-summary.md`:
   - Filename: `<notebook-name>.md` (matching the vendor directory name).
   - Place in `docs/references/kaggle/`.
   - Fill in every section. If a section doesn't apply (e.g., no training in an inference-only notebook), write "N/A — inference only" rather than omitting it.
   - For the **Approach** section, write detailed enough descriptions that a competent engineer could reimplement the approach from scratch.
   - For **Key Ideas**, extract 3-7 distinct techniques or insights as bullet points.

4. **Cross-reference**:
   - If multiple notebooks share an approach (e.g., several baseline variants), note the relationships in the Connections section.
   - If a notebook's ideas inform an existing concept doc, update that concept's references.

5. **Batch mode**: When summarizing multiple notebooks, process them in parallel where possible for efficiency.

**Template Location**

`docs/_templates/kaggle-summary.md`

**Output Location**

`docs/references/kaggle/<notebook-name>.md`

**Example**

```bash
# Summarize a specific notebook
/docs:kaggle-summary animalclef2026-starter-notebook

# Summarize all unsummarized notebooks
/docs:kaggle-summary
```
