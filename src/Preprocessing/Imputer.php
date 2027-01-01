<?php

declare(strict_types=1);

namespace ML\Preprocessing;

use ML\Contracts\Transformer;
use ML\Support\Math;
use RuntimeException;

/**
 * Imputer - fill the holes in your data with sensible values.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Real datasets are full of holes: a sensor that stopped reporting, a
 * customer who refused to give their age, a lost form. Most models
 * cannot digest a missing value at all. The two blunt options are:
 *
 *   - delete every row with a hole: simple, but you throw away all
 *     the OTHER (perfectly good) columns of that row - with many
 *     sparse columns you can lose most of the dataset;
 *   - delete the whole column: fine when it is 90% holes, wasteful
 *     when only a few values are missing.
 *
 * Imputing is the middle road: keep the row, replace the hole with an
 * estimate computed from the values that ARE present.
 *
 *   - 'mean':   replace with the column average. Fast and natural for
 *               symmetric data, but dragged upward by outliers.
 *   - 'median': replace with the middle value of the column. Robust:
 *               a single billionaire cannot move it.
 *
 * A missing value is recognized as `null` or `NAN`.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Almost any tabular dataset before training (models hate holes).
 *   - 'median' when the column has outliers or is skewed (income!).
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - When missingness itself carries meaning ("sensor was off" vs
 *     "sensor read zero"): add a "was missing" flag column instead of
 *     hiding the signal.
 *   - When a column is almost entirely missing: the average of three
 *     surviving values is noise in a trench coat - drop the column.
 *   - Time series with strong trends: a global mean can be far from
 *     the true local value (interpolation fits better there).
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Keeps rows that would be      | - Fills holes with a guess,
 *   deleted otherwise             |   slightly shrinking variety
 * + One-line fix, no data leak    | - Mean chases outliers
 * + Median strategy is robust     | - Cannot recover information
 *   to outliers                   |   that was never measured
 */
final class Imputer implements Transformer
{
    /**
     * The fill value for every column, remembered by fit().
     */
    private array $replacements = [];

    private bool $fitted = false;

    /**
     * @param string $strategy 'mean' (default) or 'median'.
     */
    public function __construct(
        private readonly string $strategy = 'mean'
    ) {
        if (!in_array($strategy, ['mean', 'median'], true)) {
            throw new \InvalidArgumentException(
                "Unknown strategy '{$strategy}'. Use 'mean' or 'median'."
            );
        }
    }

    /**
     * Learn one fill value per column from the values that are present.
     * A column where EVERY value is missing has nothing to learn from,
     * so its fill value falls back to 0.0.
     */
    public function fit(array $samples): static
    {
        if ($samples === []) {
            throw new \InvalidArgumentException('fit() needs at least one sample.');
        }

        self::assertRectangular($samples);

        $columnCount = count(array_values($samples)[0]);

        $this->replacements = [];

        for ($c = 0; $c < $columnCount; $c++) {
            // Collect the values that are actually present; only they
            // may vote on what a missing value should be.
            $present = [];
            foreach ($samples as $row) {
                if (!self::isMissing($row[$c])) {
                    $present[] = (float) $row[$c];
                }
            }

            $this->replacements[$c] = match ($this->strategy) {
                'mean' => Math::mean($present),
                'median' => Math::median($present),
            };
        }

        $this->fitted = true;

        return $this;
    }

    public function transform(array $samples): array
    {
        $this->assertFitted();

        $expectedColumns = count($this->replacements);
        foreach ($samples as $row) {
            if (!is_array($row) || count($row) !== $expectedColumns) {
                throw new \InvalidArgumentException(
                    "transform() expects rows with {$expectedColumns} columns (as seen by fit())."
                );
            }
        }

        $result = [];
        foreach ($samples as $row) {
            $filled = [];
            foreach (array_values($row) as $c => $value) {
                // Keep the values that exist; plug the holes with the
                // fitted replacement.
                $filled[$c] = self::isMissing($value)
                    ? $this->replacements[$c]
                    : (float) $value;
            }
            $result[] = $filled;
        }

        return $result;
    }

    /**
     * Whether fit() has been called at least once.
     */
    public function isFitted(): bool
    {
        return $this->fitted;
    }

    /**
     * A value counts as missing when it is null or NAN (the "not a
     * number" float that often arrives from CSV parsers and database
     * layers when a cell was empty).
     */
    private static function isMissing(mixed $value): bool
    {
        return $value === null || (is_float($value) && is_nan($value));
    }

    /**
     * Every row must be an array and all rows must have the same
     * number of columns.
     */
    private static function assertRectangular(array $samples): void
    {
        $columnCount = null;

        foreach ($samples as $row) {
            if (!is_array($row)) {
                throw new \InvalidArgumentException(
                    'Every sample must be a flat array of numbers.'
                );
            }

            if ($columnCount === null) {
                $columnCount = count($row);
            } elseif (count($row) !== $columnCount) {
                throw new \InvalidArgumentException(
                    'All samples must have the same number of columns.'
                );
            }
        }
    }

    private function assertFitted(): void
    {
        if (!$this->fitted) {
            throw new RuntimeException('The transformer must be fitted before transforming. Call fit() first.');
        }
    }
}
