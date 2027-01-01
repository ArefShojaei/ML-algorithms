# Conventions (internal contributor guide)

This document locks the conventions of the `ML` library. Every source file
must follow it so the whole library feels like it was written by one person.

## Project facts

- PHP **8.2+**, **zero runtime dependencies** (no composer packages needed).
- PSR-4 autoloading: namespace `ML\` maps to `src/`.
- Data representation: **plain PHP arrays** everywhere.
  - A dataset's samples: `array of rows`, each row: `array of numbers` (flat).
  - Targets: a flat array, one entry per row.
- Every file starts with `<?php` + `declare(strict_types=1);`.
- No Persian comments. English only, and written for a **beginner**:
  explain the *intuition*, avoid heavy math notation, explain any formula
  in words ("multiply, then sum").

## Class docblock template (MANDATORY)

Every algorithm class must open with a docblock following the style of
`src/Regression/LinearRegression.php`:

```text
One-line summary - what the algorithm predicts/discovers.

WHAT IT IS       - plain-language explanation with a real-life analogy
HOW IT WORKS     - the learning process, step by step, no formulas
                   without a sentence explaining them
WHEN TO USE IT   - concrete real-world problems
WHEN NOT TO USE IT - anti-patterns, better alternatives
PROS | CONS      - a two-column markdown table
```

Method docblocks: short and helpful, with small inline examples when the
behavior is not obvious.

## API rules

- Models (estimators): `train(array $samples, array $targets): static`
  and `predict(array $samples): array`, plus `isTrained(): bool`.
  Clusterers: `train(array $samples)` (no targets) + `predict()` + `isTrained()`.
- Transformers: `fit(array $samples): static` + `transform(array $samples): array`.
- `train()` returns `$this` so calls can chain. `predict()` before training
  throws `RuntimeException` with the message "Call train() first." pattern:
  `The model must be trained before predicting. Call train() first.`
- Bad constructor arguments or malformed data: `InvalidArgumentException`.
- Randomness (weight init, shuffling, sampling) must be reproducible:
  constructor takes `?int $seed = null`; when a seed is given, call
  `mt_srand($seed)` at the start of `train()`.
- Gradient-based models standardize features internally (like
  `LinearRegression` does) unless there is a reason not to; document it.
- Numeric casting: inputs may be ints; cast to float when doing math.

## Tests

- Framework: `tests/bootstrap.php` (already written) provides
  `test()`, `assertEqual()`, `assertClose()`, `assertTrue()`, `run_tests()`.
  Test files are named `tests/Test<Thing>.php` and only contain `test(...)`
  registrations - `tests/run.php` discovers them automatically.
- Every algorithm needs at least one test that trains on toy data and
  checks predictions/learned parameters. Also test the error cases
  (predict before train, invalid constructor args).
- Run with: `php tests/run.php` - all tests (including the pre-existing
  `TestFoundation.php`) must pass before you consider the work done.
