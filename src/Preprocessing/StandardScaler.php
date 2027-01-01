<?php

declare(strict_types=1);

namespace ML\Preprocessing;

use ML\Contracts\Transformer;
use ML\Support\Math;
use RuntimeException;

/**
 * StandardScaler - put every feature on the same scale: mean 0,
 * standard deviation 1.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Imagine a dataset of houses where "size" is in square meters
 * (50..400) and "rooms" is 1..5. To most algorithms the size column
 * LOOKS a thousand times more important simply because its numbers are
 * bigger - not because it carries more information. StandardScaler
 * fixes that: after it runs, every column has mean 0 and spread 1, so
 * all features speak the same language. This is also called
 * "standardization" or "z-scores".
 *
 * ---------------------------------------------------------------------------
 * WHY SCALING MATTERS
 * ---------------------------------------------------------------------------
 *   - Gradient descent learns by taking steps sized after the feature
 *     values. When one feature lives in the thousands and another in
 *     fractions, the steps for the huge feature overshoot wildly while
 *     the tiny feature barely moves - training becomes slow, unstable,
 *     or diverges entirely.
 *   - Distance-based models (KNN, K-Means) add feature differences
 *     together. A size column measured in millimeters would completely
 *     drown out a rooms column - even if rooms matter more.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Before linear/logistic regression trained with gradient descent
 *   - Before distance-based models: KNN, K-Means, SVMs
 *   - Before neural networks
 *   - Any time features use different units (euros, kilograms, meters)
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Tree-based models (decision trees, random forests) split on
 *     questions like "is size > 42?" - rescaling does not change the
 *     answer, so they simply do not care. Scaling is harmless there,
 *     but it buys you nothing.
 *   - When the raw values ARE the message (a report in euros); scale a
 *     copy for the model, keep the original for the humans.
 *   - When the data has extreme outliers: they drag the mean and std
 *     around and squash everything else (clip outliers first, or use
 *     a median-based approach).
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Keeps the SHAPE of the data    | - One outlier can skew a column
 * + Cheap: two numbers remembered  | - Trees do not benefit
 *   per column                     | - Result has no intuitive unit
 * + Default for gradient &         |
 *   distance models                |
 */
final class StandardScaler implements Transformer
{
    /**
     * Mean of every column, remembered by fit().
     */
    private array $means = [];

    /**
     * Standard deviation of every column, remembered by fit().
     */
    private array $stddevs = [];

    private bool $fitted = false;

    public function fit(array $samples): static
    {
        if ($samples === []) {
            throw new \InvalidArgumentException('fit() needs at least one sample.');
        }

        self::assertRectangular($samples);

        $columnCount = count(array_values($samples)[0]);

        $this->means = [];
        $this->stddevs = [];

        for ($c = 0; $c < $columnCount; $c++) {
            $column = self::column($samples, $c);
            $this->means[$c] = Math::mean($column);
            $this->stddevs[$c] = Math::stddev($column);
        }

        $this->fitted = true;

        return $this;
    }

    public function transform(array $samples): array
    {
        $this->assertFitted();

        $expectedColumns = count($this->means);
        foreach ($samples as $row) {
            if (!is_array($row) || count($row) !== $expectedColumns) {
                throw new \InvalidArgumentException(
                    "transform() expects rows with {$expectedColumns} columns (as seen by fit())."
                );
            }
        }

        return array_map($this->standardizeRow(...), $samples);
    }

    /**
     * Whether fit() has been called at least once.
     */
    public function isFitted(): bool
    {
        return $this->fitted;
    }

    /**
     * The learned mean of every column, keyed by column index.
     *
     * Useful for translating scaled values back to real units:
     *     realValue = scaledValue * stddev + mean
     */
    public function means(): array
    {
        $this->assertFitted();

        return $this->means;
    }

    /**
     * The learned standard deviation of every column, keyed by column
     * index. See means() for the inverse-formula use case.
     */
    public function stddevs(): array
    {
        $this->assertFitted();

        return $this->stddevs;
    }

    /**
     * (value - mean) / std for one row. A std of (near) zero means the
     * column is constant; subtracting the mean already gives 0, which
     * is the sensible result.
     */
    private function standardizeRow(array $row): array
    {
        $result = [];
        foreach (array_values($row) as $c => $value) {
            $std = $this->stddevs[$c];
            $result[$c] = $std > 1e-12
                ? ((float) $value - $this->means[$c]) / $std
                : 0.0;
        }

        return $result;
    }

    /**
     * Extract one column as a flat list of floats.
     */
    private static function column(array $samples, int $index): array
    {
        return array_map(
            static fn (array $row): float => (float) $row[$index],
            $samples
        );
    }

    /**
     * Every row must be an array and all rows must have the same
     * number of columns - otherwise the per-column statistics would be
     * meaningless.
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
