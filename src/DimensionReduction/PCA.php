<?php

declare(strict_types=1);

namespace ML\DimensionReduction;

use InvalidArgumentException;
use ML\Contracts\Transformer;
use ML\Support\Math;
use ML\Support\Matrix;
use RuntimeException;

/**
 * PCA (Principal Component Analysis) - squeeze many features into a
 * few "principal components" that keep most of the information.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Imagine photographing a 3-D statue. You cannot capture all of it in
 * one photo, so you walk around it and pick the angle that shows the
 * most of the statue - the front view, say, not a photo of the top of
 * its head. PCA does exactly that with data: it looks at your samples
 * from ALL possible angles (directions in feature space) and keeps the
 * few directions from which the data looks most spread out - most
 * "interesting". Each kept direction is called a principal component,
 * and every component is just a recipe of weights over the original
 * features ("0.6 * height + 0.8 * width").
 *
 * ---------------------------------------------------------------------------
 * HOW IT WORKS
 * ---------------------------------------------------------------------------
 *   1. Center the data: subtract each column's mean so the data cloud
 *      sits at the origin (directions through the origin are the ones
 *      we are choosing between).
 *   2. Compute the covariance matrix: a square table saying how much
 *      every pair of features moves together. Big diagonal entries =
 *      features that spread a lot; off-diagonal entries = features
 *      that rise and fall together.
 *   3. Find the eigenvectors of that matrix - mathematically, these ARE
 *      the directions of maximal spread, sorted from most to least.
 *      We find them with the Jacobi rotation method: repeatedly find
 *      the biggest off-diagonal entry of the covariance matrix and
 *      "rotate it away" with a small turn of the axes, until only the
 *      diagonal is left. It is slow-but-sure, like untangling a knot
 *      one loop at a time - and it is the honest way to get ALL
 *      eigenvectors in pure PHP without any external library.
 *   4. Keep the top `nComponents` directions (the ones with the biggest
 *      eigenvalues = the biggest spread) and project the data onto
 *      them: each sample becomes a short list of "coordinates along
 *      the chosen angles".
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Compressing features before feeding another model (fewer inputs
 *     often means faster training and less overfitting)
 *   - Visualizing high-dimensional data as a 2-D scatter plot
 *   - Noise reduction: the last components usually carry mostly noise,
 *     so dropping them can clean the data
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - When you need to EXPLAIN a model: every component is a mixture
 *     of ALL features, so "component 1 went up" tells you little
 *   - When features are on different scales and you skip standardizing
 *     first: the feature measured in thousands will dominate the
 *     directions for no good reason
 *
 * IMPORTANT: always fit a StandardScaler BEFORE PCA. A feature measured
 * in thousands (income in dollars) has a much bigger variance than one
 * measured in fractions (age in years / 100), and PCA blindly chases
 * variance - so without standardization the components simply point at
 * the biggest-scaled feature. "StandardScaler + PCA" is the standard
 * pairing; see ML\Pipeline for doing both in one object.
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Shrinks many features to a few | - Components are mixtures of ALL
 * + Removes correlated redundancy  |   features -> hard to interpret
 * + Great for 2-D visualization    | - Variance != usefulness: the
 * + Unsupervised - needs no labels |   "spread out" direction is not
 *                                   |   always the predictive one
 * + Eigenvalues quantify how much  | - Needs standardization first
 *   information each direction     | - Nonlinear structure is invisible
 *   keeps (explainedVarianceRatio) |   to it (it only sees straight lines)
 */
final class PCA implements Transformer
{
    /**
     * The mean of every column, remembered by fit() so transform()
     * can center new data with the SAME means as the training data.
     */
    private array $means = [];

    /**
     * The kept principal components: component i is a row of loadings,
     * one weight per original feature, describing direction i.
     */
    private array $components = [];

    /**
     * ALL eigenvalues (spread along every direction), sorted from
     * biggest to smallest - kept and dropped alike.
     */
    private array $allEigenvalues = [];

    private bool $fitted = false;

    /**
     * @param int $nComponents How many principal components to keep.
     *                         2 is the popular choice (draw the data
     *                         as a scatter plot); must be at least 1
     *                         and at most the number of features.
     */
    public function __construct(private readonly int $nComponents = 2)
    {
        if ($this->nComponents < 1) {
            throw new InvalidArgumentException(
                "nComponents must be at least 1, got {$this->nComponents}."
            );
        }
    }

    /**
     * Learn the principal components from data.
     *
     * Step by step: center the columns, build the covariance matrix,
     * eigendecompose it with the Jacobi rotation method, then keep the
     * directions with the biggest spread.
     */
    public function fit(array $samples): static
    {
        $this->assertValidSamples($samples);

        $featureCount = count($samples[0]);
        $sampleCount = count($samples);

        if ($this->nComponents > $featureCount) {
            throw new InvalidArgumentException(sprintf(
                'nComponents (%d) cannot exceed the number of features (%d).',
                $this->nComponents,
                $featureCount
            ));
        }

        // Step 1: remember the column means and center the data,
        // so every column is centered on zero.
        $this->means = [];
        for ($j = 0; $j < $featureCount; $j++) {
            $column = array_map(static fn (array $row): float => (float) $row[$j], $samples);
            $this->means[$j] = Math::mean($column);
        }

        $centered = array_map($this->centerRow(...), $samples);

        // Step 2: the covariance matrix. Entry (i, j) says how much
        // feature i and feature j move together. Dividing by (n - 1)
        // is the standard "sample" convention. A single sample has
        // no spread at all, so the divisor is clamped to 1 to avoid
        // dividing by zero (the covariance is all zeros anyway).
        $covariance = Matrix::scale(
            Matrix::multiply(Matrix::transpose($centered), $centered),
            1.0 / max(1, $sampleCount - 1)
        );

        // Step 3: eigen-decompose the symmetric covariance matrix.
        // Each eigenvalue is the spread along its eigenvector's
        // direction; together they describe the shape of the cloud.
        [$eigenvalues, $eigenvectors] = $this->jacobiEigen($covariance);

        // Step 4: sort the directions from most to least spread and
        // keep only the first nComponents of them.
        $pairs = [];
        foreach ($eigenvalues as $index => $eigenvalue) {
            $pairs[] = ['value' => $eigenvalue, 'vector' => $eigenvectors[$index]];
        }
        usort($pairs, static fn (array $a, array $b): int => $b['value'] <=> $a['value']);

        $this->allEigenvalues = array_map(static fn (array $pair): float => $pair['value'], $pairs);

        $this->components = [];
        for ($i = 0; $i < $this->nComponents; $i++) {
            $this->components[] = $pairs[$i]['vector'];
        }

        $this->fitted = true;

        return $this;
    }

    /**
     * Project rows onto the kept components.
     *
     * Each output row has nComponents numbers: the coordinates of the
     * sample along each kept direction. The same rows transformed
     * twice always give identical output - transform() changes nothing
     * about the fitted state.
     */
    public function transform(array $samples): array
    {
        $this->assertFitted();
        $this->assertValidSamples($samples);

        if (count($samples[0]) !== count($this->means)) {
            throw new InvalidArgumentException(sprintf(
                'transform() expects rows with %d features (as seen by fit()), got %d.',
                count($this->means),
                count($samples[0])
            ));
        }

        return array_map($this->projectRow(...), $samples);
    }

    /**
     * How much of the data's variety each kept direction preserves.
     *
     * One number per kept component: its eigenvalue divided by the sum
     * of ALL eigenvalues. If the first ratio is 0.95, the first
     * component alone keeps 95% of the total spread - dropping the
     * rest lost only 5%.
     *
     * @return array<float> Values between 0 and 1, one per kept
     *                      component, in component order.
     */
    public function explainedVarianceRatio(): array
    {
        $this->assertFitted();

        // Tiny negative eigenvalues can appear from rounding noise;
        // spread is never negative, so clamp them at zero.
        $total = 0.0;
        foreach ($this->allEigenvalues as $eigenvalue) {
            $total += max(0.0, $eigenvalue);
        }

        if ($total < 1e-15) {
            // All directions have zero spread (e.g. every row identical):
            // nothing is "kept" or "lost", report zeros.
            return array_fill(0, $this->nComponents, 0.0);
        }

        $ratios = [];
        foreach ($this->components as $i => $component) {
            $ratios[] = max(0.0, $this->allEigenvalues[$i]) / $total;
        }

        return $ratios;
    }

    /**
     * The kept principal components: an array of rows, component i
     * being one row of loadings with one weight per original feature.
     */
    public function components(): array
    {
        $this->assertFitted();

        return $this->components;
    }

    /**
     * ALL eigenvalues (kept and dropped), sorted from biggest to
     * smallest. Each one is the variance of the data along the
     * matching direction - the "size" of the shadow the data casts
     * on that axis.
     */
    public function eigenvalues(): array
    {
        $this->assertFitted();

        return $this->allEigenvalues;
    }

    /**
     * Eigen-decomposition of a symmetric matrix via the Jacobi
     * rotation method.
     *
     * The idea: for a symmetric matrix A, find the biggest
     * off-diagonal entry A[p][q] (currently "leaking" information
     * between directions p and q), then rotate the p and q axes by
     * exactly the angle that zeroes that entry. Each rotation makes
     * the matrix "more diagonal" while we apply the same rotation to
     * a running copy of the identity matrix. When every off-diagonal
     * entry is practically zero, the diagonal holds the eigenvalues
     * and the columns of the accumulated rotation are the
     * eigenvectors.
     *
     * @param array $a A symmetric square matrix (the covariance).
     *
     * @return array{0: array<float>, 1: array<array<float>>}
     *         Eigenvalues, and eigenvectors as rows (eigenvectors[i]
     *         belongs to eigenvalues[i]).
     */
    private function jacobiEigen(array $a): array
    {
        $n = count($a);

        // Work on a float copy of the matrix; $v accumulates every
        // rotation, so its COLUMNS gradually become the eigenvectors.
        $work = [];
        for ($i = 0; $i < $n; $i++) {
            $work[$i] = array_map(floatval(...), $a[$i]);
        }
        $v = Matrix::identity($n);

        // Each rotation zeroes one off-diagonal entry, and new tiny
        // entries can reappear elsewhere - but the total off-diagonal
        // "energy" shrinks every time, so a generous rotation budget
        // is enough for the small matrices PCA meets in practice.
        $maxRotations = 100 * $n * $n + 100;
        $tolerance = 1e-12;

        for ($rotation = 0; $rotation < $maxRotations; $rotation++) {
            // Find the biggest off-diagonal element: the worst leak
            // between two directions. If it is already negligible,
            // the matrix is diagonal and we are done.
            $p = 0;
            $q = 1;
            $biggest = abs($work[0][1] ?? 0.0);
            for ($i = 0; $i < $n - 1; $i++) {
                for ($j = $i + 1; $j < $n; $j++) {
                    if (abs($work[$i][$j]) > $biggest) {
                        $biggest = abs($work[$i][$j]);
                        $p = $i;
                        $q = $j;
                    }
                }
            }

            if ($biggest < $tolerance) {
                break;
            }

            // Choose the rotation angle that zeroes A[p][q]:
            // tan(2*angle) = 2*A[p][q] / (A[q][q] - A[p][p]),
            // solved for the smaller |t| for numerical stability.
            $app = $work[$p][$p];
            $aqq = $work[$q][$q];
            $apq = $work[$p][$q];

            $theta = ($aqq - $app) / (2.0 * $apq);
            $sign = $theta >= 0.0 ? 1.0 : -1.0;
            $t = $sign / (abs($theta) + sqrt($theta * $theta + 1.0));
            $c = 1.0 / sqrt($t * $t + 1.0); // cos of the rotation angle
            $s = $t * $c;                   // sin of the rotation angle

            // Apply the rotation to columns p and q of A ...
            for ($k = 0; $k < $n; $k++) {
                $akp = $work[$k][$p];
                $akq = $work[$k][$q];
                $work[$k][$p] = $c * $akp - $s * $akq;
                $work[$k][$q] = $s * $akp + $c * $akq;
            }

            // ... and then to rows p and q of A (A stays symmetric).
            for ($k = 0; $k < $n; $k++) {
                $apk = $work[$p][$k];
                $aqk = $work[$q][$k];
                $work[$p][$k] = $c * $apk - $s * $aqk;
                $work[$q][$k] = $s * $apk + $c * $aqk;
            }

            // Rotate columns p and q of V the same way, so V keeps
            // track of the total turn applied so far.
            for ($k = 0; $k < $n; $k++) {
                $vkp = $v[$k][$p];
                $vkq = $v[$k][$q];
                $v[$k][$p] = $c * $vkp - $s * $vkq;
                $v[$k][$q] = $s * $vkp + $c * $vkq;
            }
        }

        // The diagonal now holds the eigenvalues; column j of $v is
        // the eigenvector for eigenvalue j. Return eigenvectors as
        // ROWS to match the components() shape.
        $eigenvalues = [];
        $eigenvectors = [];
        for ($j = 0; $j < $n; $j++) {
            $eigenvalues[$j] = $work[$j][$j];
            $vector = [];
            for ($i = 0; $i < $n; $i++) {
                $vector[] = $v[$i][$j];
            }
            $eigenvectors[$j] = $vector;
        }

        return [$eigenvalues, $eigenvectors];
    }

    /**
     * Subtract the remembered column means from one row.
     */
    private function centerRow(array $row): array
    {
        $centered = [];
        foreach (array_values($row) as $j => $value) {
            $centered[] = (float) $value - $this->means[$j];
        }

        return $centered;
    }

    /**
     * Project one centered row onto every kept component:
     * the dot product "how far along this direction is the sample?".
     */
    private function projectRow(array $row): array
    {
        $centered = $this->centerRow($row);

        $coordinates = [];
        foreach ($this->components as $component) {
            $coordinates[] = Math::dot($centered, $component);
        }

        return $coordinates;
    }

    /**
     * Rows must be non-empty, same-width arrays of numbers.
     */
    private function assertValidSamples(array $samples): void
    {
        if ($samples === []) {
            throw new InvalidArgumentException('Expected at least one sample row, got none.');
        }

        $featureCount = count($samples[0]);
        if ($featureCount === 0) {
            throw new InvalidArgumentException('Sample rows must contain at least one feature.');
        }

        foreach ($samples as $i => $row) {
            if (!is_array($row) || count($row) !== $featureCount) {
                throw new InvalidArgumentException(sprintf(
                    'Every sample row must be an array with exactly %d features (row %d is different).',
                    $featureCount,
                    $i
                ));
            }

            foreach ($row as $value) {
                if (!is_int($value) && !is_float($value)) {
                    throw new InvalidArgumentException(sprintf(
                        'Sample values must be numbers, got %s in row %d.',
                        gettype($value),
                        $i
                    ));
                }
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
