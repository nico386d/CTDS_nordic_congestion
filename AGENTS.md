# Agent guide

## Code

- Make the smallest change that solves the request.
- Prefer clear names, short functions, and straightforward control flow.
- Keep related logic together. Avoid new abstractions, dependencies, or files
  unless they make the code easier to understand or are required for the task.
- Explain non-obvious assumptions briefly; avoid comments that repeat the code.

## This project

- The runnable code lives in Jupyter notebooks. Keep cells in a clear run order
  and avoid saving large cell outputs in the notebooks.



- Treat CSVs and PNGs as generated results. Regenerate them only when the task requires it.

## Check changes

- Run the relevant notebook cells and the checks in `tests.ipynb` when behavior changes.
- Keep checks focused on the changed behavior. Report what ran and any limitation.
