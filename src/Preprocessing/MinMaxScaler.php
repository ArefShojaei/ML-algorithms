<?php

declare(strict_types=1);

namespace ML\Preprocessing;

use ML\Contracts\Transformer;
use RuntimeException;

/**
 * MinMaxScaler - squeeze every feature into a fixed range,
 * by default [0, 1].
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Every column is re-mapped so its smallest value becomes the bottom
 * of the range (default 0) and its largest value becomes the top
 * (default 1); everything in between keeps its relative position:
 *
 *     scaled = (x - columnMin) / (columnMax - columnMin)
 *
 * Compared to StandardScaler this keeps the output bounded: nothing
 * ever lands below 0 or above 1. That is exactly what models with
 * bounded inputs want - neural nets with sigmoid/tanh activations,
 * image pipelines where pixels live in [0, 1], or anything where
 * "how far along the observed range am I?" is the natural question.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Before neural networks and any model with bounded activations
 *   - When you want features in a known, fixed range (e.g. for display
 *     or for feeding into a system that expects 0..1)
 *   - When the data is roughly uniform and has no extreme outliers
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - When outliers exist: one billionaire in an income column maps
 *     everyone else into a sliver near 0 (StandardScaler handles this
 *     somewhat better; clipping handles it better still).
 *   - Distance/gradient models usually prefer StandardScaler, because
 *     MinMaxScaler destroys the "how many stds from the mean" meaning.
 *   - Tree-based models do not need either scaler.
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Bounded, predictable output    | - Very sensitive to outliers
 * + Intuitive: min -> 0, max -> 1  | - Distorts distances when data
 * + Preserves zero and ratios for  |   is skewed
 *   non-negative data              | - Trees do not benefit
 */
final class MinMaxScaler implements Transformer
{
    /**
     * Column minima, remembered by fit().
     */
    private array $minima = [];

    /**
     * Column maxima, remembered by fit().
     */
    private array $maxima = [];

    private bool $fitted = false;

    /**
     * @param float $min Bottom of the target range (default 0.0).
     * @param float $max Top of the target range (default 1.0).
     */
    public function __construct(
        private readonly float $min = 0.0,
        private readonly float $max = 1.0
    ) {
        if ($min >= $max) {
            throw new \InvalidArgumentException(
                "min ({$min}) must be smaller than max ({$max})."
            );
        }
    }

    public function fit(array $samples): static
    {
        if ($samples === []) {
            throw new \InvalidArgumentException('fit() needs at least one sample.');
        }

        self::assertRectangular($samples);

        $columnCount = count(array_values($samples)[0]);

        $this->minima = [];
        $this->maxima = [];

        for ($c = 0; $c < $columnCount; $c++) {
            $column = self::column($samples, $c);
            $this->minima[$c] = min($column);
            $this->maxima[$c] = max($column);
        }

        $this->fitted = true;

        return $this;
    }

    public function transform(array $samples): array
    {
        $this->assertFitted();

        $expectedColumns = count($this->minima);
        foreach ($samples as $row) {
            if (!is_array($row) || count($row) !== $expectedColumns) {
                throw new \InvalidArgumentException(
                    "transform() expects rows with {$expectedColumns} columns (as seen by fit())."
                );
            }
        }

        return array_map($this->scaleRow(...), $samples);
    }

    /**
     * Whether fit() has been called at least once.
     */
    public function isFitted(): bool
    {
        return $this->fitted;
    }

    /**
     * Map one row into [min, max]. A constant column (max == min) has
     * no range to stretch, so every value maps to the bottom of the
     * target range.
     */
    private function scaleRow(array $row): array
    {
        $result = [];
        foreach (array_values($row) as $c => $value) {
            $span = $this->maxima[$c] - $this->minima[$c];
            $result[$c] = $span > 1e-12
                ? ((float) $value - $this->minima[$c]) / $span
                    * ($this->max - $this->min) + $this->min
                : $this->min;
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
