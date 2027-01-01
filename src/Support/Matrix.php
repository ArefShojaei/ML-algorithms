<?php

declare(strict_types=1);

namespace ML\Support;

/**
 * Minimal matrix operations on plain PHP arrays.
 *
 * A "matrix" here is just an array of rows, and every row is an array
 * of numbers:
 *
 *     [[1, 2],
 *      [3, 4]]        <- a 2x2 matrix (2 rows, 2 columns)
 *
 * No new types to learn - if you understand nested arrays, you
 * understand these functions. Only the handful of operations the
 * library actually needs are implemented.
 */
final class Matrix
{
    /** Private constructor - this class must never be instantiated. */
    private function __construct()
    {
    }

    /**
     * Dimensions of a matrix.
     * [[1, 2], [3, 4]] -> ['rows' => 2, 'cols' => 2]
     *
     * @return array{rows: int, cols: int}
     */
    public static function shape(array $matrix): array
    {
        $rows = count($matrix);

        if ($rows === 0) {
            return ['rows' => 0, 'cols' => 0];
        }

        return ['rows' => $rows, 'cols' => count($matrix[0])];
    }

    /**
     * Flip rows and columns (rows become columns and vice versa).
     * [[1, 2],      [[1, 3],
     *  [3, 4]]  ->   [2, 4]]
     */
    public static function transpose(array $matrix): array
    {
        if ($matrix === []) {
            return [];
        }

        $result = [];
        $cols = count($matrix[0]);

        for ($c = 0; $c < $cols; $c++) {
            $result[$c] = [];
            foreach ($matrix as $row) {
                $result[$c][] = (float) $row[$c];
            }
        }

        return $result;
    }

    /**
     * Matrix multiplication, the classic "row times column" product.
     *
     * (m x k) * (k x n) -> (m x n)
     *
     * This is the workhorse of linear models: multiplying the data
     * matrix by the weight vector produces all predictions at once.
     *
     * @throws \InvalidArgumentException when inner dimensions do not match.
     */
    public static function multiply(array $a, array $b): array
    {
        $shapeA = self::shape($a);
        $shapeB = self::shape($b);

        if ($shapeA['cols'] !== $shapeB['rows']) {
            throw new \InvalidArgumentException(sprintf(
                'Cannot multiply a %dx%d matrix by a %dx%d matrix: inner dimensions must match.',
                $shapeA['rows'],
                $shapeA['cols'],
                $shapeB['rows'],
                $shapeB['cols']
            ));
        }

        $bT = self::transpose($b);
        $result = [];

        foreach ($a as $row) {
            $newRow = [];
            foreach ($bT as $bColumn) {
                $newRow[] = Math::dot($row, $bColumn);
            }
            $result[] = $newRow;
        }

        return $result;
    }

    /**
     * Element-wise addition of two same-shaped matrices.
     */
    public static function add(array $a, array $b): array
    {
        $result = [];
        foreach ($a as $i => $row) {
            foreach ($row as $j => $value) {
                $result[$i][$j] = (float) $value + (float) $b[$i][$j];
            }
        }

        return $result;
    }

    /**
     * Multiply every element of the matrix by a scalar number.
     */
    public static function scale(array $matrix, float $factor): array
    {
        return array_map(
            static fn (array $row): array => array_map(
                static fn ($v): float => (float) $v * $factor,
                $row
            ),
            $matrix
        );
    }

    /**
     * The identity matrix - ones on the diagonal, zeros everywhere else.
     * identity(3):
     *     [[1, 0, 0],
     *      [0, 1, 0],
     *      [0, 0, 1]]
     */
    public static function identity(int $n): array
    {
        $result = [];
        for ($i = 0; $i < $n; $i++) {
            for ($j = 0; $j < $n; $j++) {
                $result[$i][$j] = $i === $j ? 1.0 : 0.0;
            }
        }

        return $result;
    }

    /**
     * The inverse of a square matrix: the matrix that, multiplied by
     * the original, gives the identity.
     *
     * Needed by the "normal equation" solver of linear regression to
     * compute the perfect weights in one shot. Uses Gauss-Jordan
     * elimination - a step-by-step method you can follow on paper.
     *
     * @throws \InvalidArgumentException when the matrix is not square
     *                                   or cannot be inverted.
     */
    public static function inverse(array $matrix): array
    {
        $shape = self::shape($matrix);
        $n = $shape['rows'];

        if ($n === 0 || $shape['cols'] !== $n) {
            throw new \InvalidArgumentException('Only square matrices can be inverted.');
        }

        // Build the augmented matrix: [original | identity].
        // We will apply row operations until the left half becomes
        // the identity - then the right half is the inverse.
        $augmented = [];
        for ($i = 0; $i < $n; $i++) {
            $row = array_map(floatval(...), $matrix[$i]);
            $identityRow = self::identity($n)[$i];
            $augmented[$i] = array_merge($row, $identityRow);
        }

        // Forward elimination + normalization, column by column.
        for ($col = 0; $col < $n; $col++) {
            // Find the row with the biggest absolute value in this column
            // ("partial pivoting") for numerical stability.
            $pivotRow = $col;
            for ($r = $col; $r < $n; $r++) {
                if (abs($augmented[$r][$col]) > abs($augmented[$pivotRow][$col])) {
                    $pivotRow = $r;
                }
            }

            if (abs($augmented[$pivotRow][$col]) < 1e-12) {
                throw new \InvalidArgumentException(
                    'Matrix is singular (not invertible). Features may be duplicated or perfectly correlated.'
                );
            }

            // Swap the pivot row into position.
            [$augmented[$col], $augmented[$pivotRow]] = [$augmented[$pivotRow], $augmented[$col]];

            // Scale the pivot row so the pivot element becomes exactly 1.
            $pivot = $augmented[$col][$col];
            $augmented[$col] = array_map(
                static fn ($v): float => $v / $pivot,
                $augmented[$col]
            );

            // Eliminate this column from every other row.
            for ($r = 0; $r < $n; $r++) {
                if ($r === $col) {
                    continue;
                }
                $factor = $augmented[$r][$col];
                if (abs($factor) < 1e-15) {
                    continue;
                }
                for ($c = 0; $c < 2 * $n; $c++) {
                    $augmented[$r][$c] -= $factor * $augmented[$col][$c];
                }
            }
        }

        // Extract the right half - that is the inverse.
        $inverse = [];
        for ($i = 0; $i < $n; $i++) {
            $inverse[$i] = array_slice($augmented[$i], $n);
        }

        return $inverse;
    }
}
