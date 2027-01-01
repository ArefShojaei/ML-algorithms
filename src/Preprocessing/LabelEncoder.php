<?php

declare(strict_types=1);

namespace ML\Preprocessing;

use ML\Support\Math;
use RuntimeException;

/**
 * LabelEncoder - turn categorical labels into integers 0, 1, 2, ...
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Machine learning models do math, and math needs numbers. But many
 * interesting columns are words: "cat"/"dog"/"bird", "yes"/"no",
 * "red"/"green". LabelEncoder builds a lookup table from the labels
 * it sees and replaces every label with its position in that table:
 *
 *     fit(['cat', 'dog', 'cat', 'bird'])
 *     -> classes: ['cat', 'dog', 'bird']   (first-seen order)
 *     transform(['dog', 'cat'])  -> [1, 0]
 *     inverseTransform([2, 0])   -> ['bird', 'cat']
 *
 * The codes are assigned in FIRST-SEEN order, so "cat" becomes 0
 * simply because it appeared first - the numbers carry no meaning of
 * their own.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Encoding the TARGET of a classification (most classifiers want
 *     integer class ids).
 *   - Feeding categorical columns to models that treat categories as
 *     pure symbols - tree/forest models split on "is it equal to 3?",
 *     so arbitrary codes are fine.
 *   - Anywhere you need a compact integer id per label (labels ->
 *     indices into a lookup array, for example).
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Feeding encoded CATEGORIES to linear models, neural nets or
 *     distance-based models: to them, 2 really is "twice 1" and
 *     "one step from 3", so dog would quietly become "between" cat
 *     and bird. When categories have no natural order, use
 *     OneHotEncoder instead.
 *   - When the labels themselves are meaningful numbers (keep them).
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Tiny memory footprint           | - Implies a fake order to
 * + Trivial to invert (keeps the    |   models that do arithmetic
 *   class list)                     | - Classes never seen by fit()
 * + Perfect for targets and trees   |   are rejected, not guessed
 */
final class LabelEncoder
{
    /**
     * The distinct labels in first-seen order.
     */
    private array $classes = [];

    /**
     * Lookup table: label key -> integer code.
     */
    private array $codes = [];

    private bool $fitted = false;

    /**
     * Learn the label alphabet: every distinct label, in the order it
     * was first seen, gets the next free integer starting at 0.
 *
     *     fit(['cat', 'dog', 'cat', 'bird'])
     *     -> cat = 0, dog = 1, bird = 2
     */
    public function fit(array $labels): static
    {
        if ($labels === []) {
            throw new \InvalidArgumentException('fit() needs at least one label.');
        }

        $this->classes = Math::unique($labels);

        $this->codes = [];
        foreach ($this->classes as $index => $label) {
            $this->codes[self::key($label)] = $index;
        }

        $this->fitted = true;

        return $this;
    }

    /**
     * Replace each label with its integer code.
     *
     * @param array $labels Labels to encode. Every label must have
     *                      been seen by fit(); unknown labels throw.
     *
     * @return array<int, int> One integer code per label.
     */
    public function transform(array $labels): array
    {
        $this->assertFitted();

        $encoded = [];
        foreach ($labels as $label) {
            $key = self::key($label);
            if (!isset($this->codes[$key])) {
                throw new \InvalidArgumentException(
                    'Unknown label ' . self::describe($label)
                    . '. Known labels: ' . implode(', ', $this->describeAll()) . '.'
                );
            }
            $encoded[] = $this->codes[$key];
        }

        return $encoded;
    }

    /**
     * The inverse of transform(): integer codes back to labels.
     *
     *     inverseTransform(transform($labels)) === $labels
     *
     * @param array<int, int> $encoded Codes produced by transform().
     *
     * @return array The original labels, one per code.
     */
    public function inverseTransform(array $encoded): array
    {
        $this->assertFitted();

        $labels = [];
        foreach ($encoded as $code) {
            if (!is_int($code) || $code < 0 || $code >= count($this->classes)) {
                throw new \InvalidArgumentException(
                    'Unknown code ' . self::describe($code)
                    . '. Valid codes: 0..' . (count($this->classes) - 1) . '.'
                );
            }
            $labels[] = $this->classes[$code];
        }

        return $labels;
    }

    /**
     * The learned labels in first-seen order - position i in this list
     * is the label encoded as integer i.
     */
    public function classes(): array
    {
        $this->assertFitted();

        return $this->classes;
    }

    /**
     * Whether fit() has been called at least once.
     */
    public function isFitted(): bool
    {
        return $this->fitted;
    }

    /**
     * Array key for a label. Numbers are stringified first so that
     * 1 and 1.0 hash to the same key, mirroring Math::unique().
     */
    private static function key(mixed $label): string|int
    {
        return is_int($label) || is_float($label) ? (string) $label : $label;
    }

    /**
     * Render a label for an error message.
     */
    private static function describe(mixed $label): string
    {
        return is_string($label) ? "'{$label}'" : var_export($label, true);
    }

    /**
     * @return array<int, string>
     */
    private function describeAll(): array
    {
        return array_map(self::describe(...), $this->classes);
    }

    private function assertFitted(): void
    {
        if (!$this->fitted) {
            throw new RuntimeException('The encoder must be fitted before transforming. Call fit() first.');
        }
    }
}
