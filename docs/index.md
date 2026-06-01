# Documentation

Reading order for someone new to the project. Each page is self-contained; the
order below is shortest-path-to-understanding, not a chain.

| Page | Read it for |
|---|---|
| [`spec.md`](spec.md) | One-page English summary of the original task spec (`description.md`). What `signal()` must return, the markout formula, the Score, the turnover floor. |
| [`methodology.md`](methodology.md) | The quant story: what signal was built and why it works. Problem → data → method → results → risk, with the rationale behind each modelling choice (loss function, threshold selection, regime handling, feature selection). |
| [`results.md`](results.md) | What was shipped and how it scored — unified per-`(symbol, τ)` walk-forward OOS results table, embedded figures, per-cell rationale. |
| [`architecture.md`](architecture.md) | The codebase: package layout, data flow, the submission path. Read this if you intend to extend or change the code. |
| [`data-and-conventions.md`](data-and-conventions.md) | The four input tables, their schemas, the µs UTC convention, the +200 ms Bybit shift, the forward-fill mid construction, the four data semantics the loaders handle for you. |
| [`features.md`](features.md) | Catalogue of the 73 model features with units and rationale; the leak-free feature-selection methodology and verdict. |
| [`workflows.md`](workflows.md) | Make targets, the 16 GB memory patterns, reproducibility notes. Read this to run the pipeline. |
| [`roadmap.md`](roadmap.md) | Open questions, known limits, what was done and when. Read this for an honest view of what the OOS Scores do and do not generalise to. |

## At a glance

- The task and submission contract: [`spec.md`](spec.md).
- The quant claim and its evidence: [`methodology.md`](methodology.md) →
  [`results.md`](results.md).
- The code that implements it: [`architecture.md`](architecture.md).
- The data and the engineering constraints: [`data-and-conventions.md`](data-and-conventions.md) →
  [`workflows.md`](workflows.md).
- The honest gaps: [`roadmap.md`](roadmap.md) §"Open questions and known limits".
