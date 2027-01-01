<?php

declare(strict_types=1);

namespace ML\Support;

/**
 * Small math toolbox used across the whole library.
 *
 * Everything here is a plain static helper - no classes, no state,
 * no ceremony. If you know what "average" means, you can read every
 * function in this file.
 */
final class Math
{
    /** Private constructor - this class must never be instantiated. */
    private function __construct()
    {
    }

    /**
     * Sum of all values.
     * [1, 2, 3] -> 6
     */
    public static function sum(array $values): float
    {
        return array_sum(array_map(floatval(...), $values));
    }

    /**
     * Average of all values.
     * [2, 4, 6] -> 4
     */
    public static function mean(array $values): float
    {
        if ($values === []) {
            return 0.0;
        }

        return self::sum($values) / count($values);
    }

    /**
     * The middle value (data is sorted first).
     * [1, 3, 10] -> 3,   [1, 3, 10, 20] -> 6.5
     */
    public static function median(array $values): float
    {
        if ($values === []) {
            return 0.0;
        }

        sort($values);
        $count = count($values);
        $mid = intdiv($count, 2);

        // Odd count: take the middle element.
        if ($count % 2 === 1) {
            return (float) $values[$mid];
        }

        // Even count: average the two middle elements.
        return ((float) $values[$mid - 1] + (float) $values[$mid]) / 2.0;
    }

    /**
     * How spread out the values are around their mean.
     * variance([2, 4, 6]) = mean of [(2-4)^2, (4-4)^2, (6-4)^2] = 8/3 ~ 2.67
     *
     * @param bool $sample Divide by (n - 1) instead of n. Use true when your
     *                     data is a small sample of a bigger population.
     */
    public static function variance(array $values, bool $sample = false): float
    {
        $count = count($values);
        if ($count < ($sample ? 2 : 1)) {
            return 0.0;
        }

        $mean = self::mean($values);
        $squaredDiffs = array_map(
            static fn ($v): float => ((float) $v - $mean) ** 2,
            $values
        );

        $divisor = $sample ? $count - 1 : $count;

        return self::sum($squaredDiffs) / $divisor;
    }

    /**
     * Standard deviation - the square root of the variance, expressed
     * in the SAME UNIT as the data (variance is in unit squared).
     */
    public static function stddev(array $values, bool $sample = false): float
    {
        return sqrt(self::variance($values, $sample));
    }

    /**
     * Euclidean distance: the "straight line" distance between two points.
     * This is the distance you know from school geometry, generalized to
     * any number of dimensions.
     */
    public static function euclideanDistance(array $a, array $b): float
    {
        $sum = 0.0;
        $count = min(count($a), count($b));

        for ($i = 0; $i < $count; $i++) {
            $diff = (float) $a[$i] - (float) $b[$i];
            $sum += $diff * $diff;
        }

        return sqrt($sum);
    }

    /**
     * Manhattan distance: distance when you can only move along the axes,
     * like walking city blocks ("go 3 blocks east, 2 blocks north" = 5).
     */
    public static function manhattanDistance(array $a, array $b): float
    {
        $sum = 0.0;
        $count = min(count($a), count($b));

        for ($i = 0; $i < $count; $i++) {
            $sum += abs((float) $a[$i] - (float) $b[$i]);
        }

        return $sum;
    }

    /**
     * Dot product: multiply two vectors element-by-element, then sum.
     * [1, 2, 3] . [4, 5, 6] = 1*4 + 2*5 + 3*6 = 32
     */
    public static function dot(array $a, array $b): float
    {
        $sum = 0.0;
        $count = min(count($a), count($b));

        for ($i = 0; $i < $count; $i++) {
            $sum += (float) $a[$i] * (float) $b[$i];
        }

        return $sum;
    }

    /**
     * Index of the largest value in the array.
     * [3, 9, 5] -> 1   (9 is at index 1)
     */
    public static function argmax(array $values): int
    {
        $bestIndex = 0;
        $bestValue = -INF;

        foreach (array_values($values) as $i => $value) {
            if ((float) $value > $bestValue) {
                $bestValue = (float) $value;
                $bestIndex = $i;
            }
        }

        return $bestIndex;
    }

    /**
     * All distinct values, order preserved.
     * ['a', 'b', 'a', 'c'] -> ['a', 'b', 'c']
     */
    public static function unique(array $values): array
    {
        $seen = [];
        $result = [];

        foreach ($values as $value) {
            $key = is_float($value) || is_int($value) ? (string) $value : $value;
            if (!isset($seen[$key])) {
                $seen[$key] = true;
                $result[] = $value;
            }
        }

        return $result;
    }

    /**
     * The logistic sigmoid: squashes any number into the (0, 1) range.
     * Big positive -> ~1, big negative -> ~0, zero -> 0.5.
     * Used by logistic regression to turn a raw score into a probability.
     */
    public static function sigmoid(float $x): float
    {
        // Guard against overflow for extreme inputs.
        if ($x >= 0) {
            $z = exp(-$x);

            return 1.0 / (1.0 + $z);
        }

        $z = exp($x);

        return $z / (1.0 + $z);
    }
}
