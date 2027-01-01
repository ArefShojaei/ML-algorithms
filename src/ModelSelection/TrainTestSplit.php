<?php

declare(strict_types=1);

namespace ML\ModelSelection;

/**
 * TrainTestSplit - cut the dataset into a learning part and a
 * judging part.
 *
 * ---------------------------------------------------------------------------
 * WHY SPLIT AT ALL?
 * ---------------------------------------------------------------------------
 * Evaluating a model on the same data it learned from rewards
 * memorization: a model that simply recites its training rows scores
 * perfectly while having learned nothing general. It is like grading
 * a student on the exact questions you let them study the night
 * before - the grade tells you about the memory, not the
 * understanding.
 *
 * The honest procedure: hide a slice of the data during training,
 * then judge the model on that unseen slice. Mistakes there are
 * mistakes the model will also make in production - that is the
 * number you can trust.
 *
 * ---------------------------------------------------------------------------
 * HOW IT WORKS
 * ---------------------------------------------------------------------------
 *   1. Every sample is paired with its own target, so the coming
 *      shuffle can never separate them.
 *   2. The pairs are shuffled (deterministically when a seed is
 *      given) - without shuffling, splitting "the last 20%" would be
 *      biased whenever the data arrives sorted (by date, by class...).
 *   3. The first slice of the shuffled pairs becomes the test set,
 *      the rest becomes the training set.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - The default quick evaluation for any dataset big enough to
 *     spare a slice (roughly: at least a few hundred rows).
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Tiny datasets: a single 20% test slice can be luck or bad luck
 *     (see CrossValidator, which rotates the slice instead).
 *   - Time series: shuffling here would let the model peek into the
 *     future; split by time instead (train on the past, test on the
 *     future).
 */
final class TrainTestSplit
{
    /** Private constructor - this class must never be instantiated. */
    private function __construct()
    {
    }

    /**
     * Shuffle samples+targets together and cut off a test slice.
     *
     *     split($samples, $targets, testSize: 0.2)
     *     -> ['train_samples' => ..., 'train_targets' => ...,
     *         'test_samples'  => ..., 'test_targets'  => ...]
     *
     * The test count is rounded to the nearest whole row, and both
     * sides are kept non-empty (at least one row each).
     *
     * @param array     $samples  Rows to split.
     * @param array     $targets  One target per row, same order.
     * @param float     $testSize Fraction of rows reserved for testing,
     *                            strictly between 0 and 1.
     * @param int|null  $seed     Shuffle seed; the same seed always
     *                            produces the same split, so results
     *                            are reproducible.
     *
     * @return array{
     *     train_samples: array,
     *     train_targets: array,
     *     test_samples: array,
     *     test_targets: array
     * }
     */
    public static function split(
        array $samples,
        array $targets,
        float $testSize = 0.2,
        ?int $seed = null
    ): array {
        if ($samples === [] || count($samples) !== count($targets)) {
            throw new \InvalidArgumentException(
                'split() needs the same, non-zero number of samples and targets.'
            );
        }

        if ($testSize <= 0.0 || $testSize >= 1.0) {
            throw new \InvalidArgumentException(
                "testSize must be strictly between 0 and 1, got {$testSize}."
            );
        }

        if (count($samples) < 2) {
            throw new \InvalidArgumentException(
                'split() needs at least 2 samples to fill both sides.'
            );
        }

        $count = count($samples);

        // Pair every sample with its own target so shuffling can
        // never separate them.
        $pairs = array_map(
            static fn ($sample, $target): array => [$sample, $target],
            array_values($samples),
            array_values($targets)
        );

        // Deterministic shuffle: give every pair a random position
        // number, then sort the pairs by it.
        if ($seed !== null) {
            mt_srand($seed);
        }

        $keys = array_keys($pairs);
        $randomPosition = [];
        foreach ($keys as $key) {
            $randomPosition[$key] = mt_rand() / mt_getrandmax();
        }
        usort($keys, static fn ($a, $b) => $randomPosition[$a] <=> $randomPosition[$b]);

        if ($seed !== null) {
            // Restore unseeded randomness so later code is unaffected.
            mt_srand((int) (microtime(true) * 1000));
        }

        $shuffled = [];
        foreach ($keys as $key) {
            $shuffled[] = $pairs[$key];
        }

        // How many rows the test slice gets; keep both sides non-empty.
        $testCount = (int) round($count * $testSize);
        $testCount = max(1, min($testCount, $count - 1));

        $test = array_slice($shuffled, 0, $testCount);
        $train = array_slice($shuffled, $testCount);

        return [
            'train_samples' => array_map(static fn (array $pair) => $pair[0], $train),
            'train_targets' => array_map(static fn (array $pair) => $pair[1], $train),
            'test_samples' => array_map(static fn (array $pair) => $pair[0], $test),
            'test_targets' => array_map(static fn (array $pair) => $pair[1], $test),
        ];
    }
}
