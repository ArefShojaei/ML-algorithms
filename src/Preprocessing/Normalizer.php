<?php

declare(strict_types=1);

namespace ML\Preprocessing;

use ML\Contracts\Transformer;
use RuntimeException;

/**
 * Normalizer - scale every ROW (every single sample) to unit length.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * This transformer works differently from the scalers: they rescale
 * COLUMNS (features) across the whole dataset, this one rescales each
 * ROW on its own. Every row is treated as a vector (an arrow) and is
 * stretched or shrunk so its length becomes exactly 1:
 *
 *     normalized = row / sqrt(sum of squared values in the row)
 *
 * After that, only the DIRECTION of the row remains - its magnitude
 * is thrown away. Two rows that point the same way but have wildly
 * different sizes (a 2-word document and a 20,000-word document about
 * the same topic) become identical.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Text similarity / search: word-count vectors where long
 *     documents would otherwise always look "closer" to everything.
 *   - Comparing user preference profiles regardless of how many items
 *     a user rated.
 *   - As a cheap cousin of cosine similarity: after L2-normalizing
 *     both sides, Euclidean distance and cosine similarity tell the
 *     same story.
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - When magnitude IS the signal: for house data, a 400 m2 house
 *     genuinely differs from a 50 m2 one - normalizing rows would
 *     erase exactly the information you care about.
 *   - When you want features (columns) on a common scale instead -
 *     use StandardScaler or MinMaxScaler for that.
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Makes magnitudes comparable    | - Destroys magnitude, which is
 * + No parameters to tune          |   often real information
 * + Perfect for text/similarity    | - Not what "scaling" usually
 *   workloads                      |   means - it acts on rows
 */
final class Normalizer implements Transformer
{
    private bool $fitted = false;

    public function fit(array $samples): static
    {
        // Nothing to learn: each row is normalized independently, so
        // there are no dataset-wide statistics to remember. fit() only
        // marks the transformer as ready, keeping the same
        // fit-then-transform rhythm as every other transformer.
        $this->fitted = true;

        return $this;
    }

    public function transform(array $samples): array
    {
        $this->assertFitted();

        foreach ($samples as $row) {
            if (!is_array($row)) {
                throw new \InvalidArgumentException(
                    'Every sample must be a flat array of numbers.'
                );
            }
        }

        return array_map($this->normalizeRow(...), $samples);
    }

    /**
     * Whether fit() has been called at least once.
     */
    public function isFitted(): bool
    {
        return $this->fitted;
    }

    /**
     * Divide one row by its own length. A row of all zeros has length
     * 0 and no direction to preserve, so it is left as zeros.
     */
    private function normalizeRow(array $row): array
    {
        $squaredLength = 0.0;
        foreach ($row as $value) {
            $squaredLength += (float) $value ** 2;
        }

        $length = sqrt($squaredLength);

        if ($length < 1e-12) {
            return array_fill(0, count($row), 0.0);
        }

        $result = [];
        foreach (array_values($row) as $c => $value) {
            $result[$c] = (float) $value / $length;
        }

        return $result;
    }

    private function assertFitted(): void
    {
        if (!$this->fitted) {
            throw new RuntimeException('The transformer must be fitted before transforming. Call fit() first.');
        }
    }
}
