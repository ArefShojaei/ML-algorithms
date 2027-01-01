<?php

declare(strict_types=1);

namespace ML\Preprocessing;

use ML\Support\Math;
use RuntimeException;

/**
 * OneHotEncoder - turn each category into its own yes/no column.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Machine learning models only understand numbers, but the naive way
 * of numbering categories hides a trap. If "red" = 1, "green" = 2 and
 * "blue" = 3, arithmetic models read that as: green is TWICE red,
 * blue is exactly ONE MORE than green, and red sits "closer" to green
 * than blue does. The numbers quietly invent an order - and even a
 * size - that the categories never had.
 *
 * One-hot encoding dissolves the trap: every category becomes its own
 * column, and a sample gets a 1.0 in the column of its category and
 * 0.0 everywhere else:
 *
 *     fit(['red', 'green', 'blue'])
 *     -> categories: ['red', 'green', 'blue']
 *     transform(['green', 'red'])
 *     -> [[0.0, 1.0, 0.0],      # green
 *         [1.0, 0.0, 0.0]]      # red
 *
 * Now no category is "between" any other; each is simply its own
 * independent question: "is this one red? is it green? is it blue?"
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Categorical input features for linear models, neural networks,
 *     KNN - anything that does arithmetic on the features.
 *   - Low-to-moderate numbers of distinct categories (colors, blood
 *     types, product lines).
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Categories that DO have a natural order (small/medium/large):
 *     plain integer encoding or ordinal encoding preserves that.
 *   - Very high-cardinality columns (user ids, product skus in the
 *     millions): one row per value explodes memory - use a hashing
 *     trick or an embedding instead.
 *   - Tree models: they can split on equality directly, so one-hot
 *     just makes them work harder.
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + No fake order or size between  | - Width explodes with the
 *   categories                     |   number of categories
 * + Every category treated as an   | - All-zero rows for unknown
 *   independent yes/no fact        |   categories are rejected,
 * + Trivially invertible           |   not guessed
 */
final class OneHotEncoder
{
    /**
     * The distinct categories in first-seen order - position i in this
     * list is the column that represents that category.
     */
    private array $categories = [];

    /**
     * Lookup table: category key -> column index.
     */
    private array $indices = [];

    private bool $fitted = false;

    /**
     * Learn the category alphabet in first-seen order. Every distinct
     * value gets its own output column.
     *
     *     fit(['red', 'green', 'red', 'blue'])
     *     -> red = column 0, green = column 1, blue = column 2
     */
    public function fit(array $values): static
    {
        if ($values === []) {
            throw new \InvalidArgumentException('fit() needs at least one value.');
        }

        $this->categories = Math::unique($values);

        $this->indices = [];
        foreach ($this->categories as $index => $category) {
            $this->indices[self::key($category)] = $index;
        }

        $this->fitted = true;

        return $this;
    }

    /**
     * Turn each value into a binary row: 1.0 in the column of its
     * category, 0.0 everywhere else.
     *
     * @param array $values Flat list of categories. Every value must
     *                      have been seen by fit(); unknown categories
     *                      throw.
     *
     * @return array<int, array<int, float>> One binary row per value.
     */
    public function transform(array $values): array
    {
        $this->assertFitted();

        $categoryCount = count($this->categories);

        $rows = [];
        foreach ($values as $value) {
            $key = self::key($value);
            if (!isset($this->indices[$key])) {
                throw new \InvalidArgumentException(
                    'Unknown category ' . self::describe($value)
                    . '. Known categories: ' . implode(', ', $this->describeAll()) . '.'
                );
            }

            $row = array_fill(0, $categoryCount, 0.0);
            $row[$this->indices[$key]] = 1.0;
            $rows[] = $row;
        }

        return $rows;
    }

    /**
     * The inverse of transform(): binary rows back to categories.
     * Each row is read as "the category whose column holds the 1".
     *
     *     inverseTransform(transform($values)) === $values
     *
     * @param array<int, array<int, float>> $rows Rows produced by
     *                                            transform().
     *
     * @return array One category per row.
     */
    public function inverseTransform(array $rows): array
    {
        $this->assertFitted();

        $categoryCount = count($this->categories);

        $values = [];
        foreach ($rows as $row) {
            if (!is_array($row) || count($row) !== $categoryCount) {
                throw new \InvalidArgumentException(
                    "inverseTransform() expects rows with {$categoryCount} columns."
                );
            }

            $values[] = $this->categories[Math::argmax($row)];
        }

        return $values;
    }

    /**
     * The learned categories in first-seen order - position i in this
     * list is the column that a 1.0 in row position i represents.
     */
    public function categories(): array
    {
        $this->assertFitted();

        return $this->categories;
    }

    /**
     * Whether fit() has been called at least once.
     */
    public function isFitted(): bool
    {
        return $this->fitted;
    }

    /**
     * Array key for a category. Numbers are stringified first so that
     * 1 and 1.0 hash to the same key, mirroring Math::unique().
     */
    private static function key(mixed $category): string|int
    {
        return is_int($category) || is_float($category)
            ? (string) $category
            : $category;
    }

    /**
     * Render a category for an error message.
     */
    private static function describe(mixed $category): string
    {
        return is_string($category) ? "'{$category}'" : var_export($category, true);
    }

    /**
     * @return array<int, string>
     */
    private function describeAll(): array
    {
        return array_map(self::describe(...), $this->categories);
    }

    private function assertFitted(): void
    {
        if (!$this->fitted) {
            throw new RuntimeException('The encoder must be fitted before transforming. Call fit() first.');
        }
    }
}
