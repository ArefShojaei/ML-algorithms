<?php

declare(strict_types=1);

namespace ML\Classification;

use ML\Contracts\Classifier;
use ML\Support\Math;
use RuntimeException;

/**
 * K-Nearest Neighbors (KNN) - classify a new point by letting its
 * closest neighbors vote. "Show me your friends and I'll tell you who
 * you are."
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Instead of learning any formula, KNN memorizes the entire training
 * set. When asked about a new point, it measures the distance to every
 * stored point, picks the k closest ones (the "neighbors"), and lets
 * them vote: the most common label among the neighbors wins.
 *
 *     k = 1  -> copy the label of the single closest point
 *     k = 3  -> majority vote of the 3 closest points
 *     k = 20 -> smoother, more "democratic" but blunter decision
 *
 * With 'distance' weighting the vote is not one-person-one-vote:
 * closer neighbors vote louder (weight 1/distance), so a very close
 * neighbor can outvote two far ones.
 *
 * ---------------------------------------------------------------------------
 * HOW IT LEARNS
 * ---------------------------------------------------------------------------
 * It doesn't - that is the joke. train() just remembers the samples
 * and their labels (a "lazy learner"). ALL the work happens at
 * prediction time: for every new point, compute the distance to every
 * training point, sort, take the k nearest, tally the votes.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Small to medium datasets where predictions are not needed in
 *     bulk (a slow predict is acceptable)
 *   - Irregular, blobby class shapes that no straight boundary could
 *     capture
 *   - As a first BASELINE: hard to beat for simplicity, and if KNN
 *     can't solve it, you know the problem is real
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Big data: every prediction scans every training point
 *   - Features on wildly different scales: distance is dominated by
 *     whichever feature has the biggest numbers - standardize first
 *   - Many features ("curse of dimensionality"): in high dimensions
 *     everything is far from everything, so "nearest" stops meaning
 *     much
 *
 * WHY AN ODD k IS RECOMMENDED
 * ---------------------------------------------------------------------------
 * In a two-class problem an even k can split the vote evenly
 * (2 vs 2), forcing a tie-break. An odd k guarantees one side always
 * has a strict majority. (This model still breaks ties when forced,
 * by favoring the label whose neighbors are closer on average.)
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + No training phase, trivially    | - Slow at predict on big data
 *   simple to understand            | - Needs feature scaling
 * + No assumptions about the       | - Suffers from the curse of
 *   shape of the classes           |   dimensionality
 * + Great baseline; k=1 perfectly  | - Memory: keeps all training
 *   memorizes the training data    |   data forever
 */
final class KNearestNeighbors implements Classifier
{
    /**
     * The memorized training samples. All the "learning" KNN does.
     *
     * @var array<int, array<float>>
     */
    private array $trainingSamples = [];

    /**
     * The memorized training labels, aligned with trainingSamples.
     *
     * @var array<int, mixed>
     */
    private array $trainingTargets = [];

    /**
     * @var array<int, mixed>
     */
    private array $classes = [];

    private bool $trained = false;

    /**
     * @param int    $k        How many neighbors get a vote. Must be at
     *                        least 1. Odd values are recommended for
     *                        two-class problems (they avoid tied votes).
     * @param string $distance 'euclidean' (straight line) or
     *                        'manhattan' (city-block: only moves along
     *                        the axes).
     * @param string $weights  'uniform' (every neighbor votes equally)
     *                        or 'distance' (closer neighbors vote
     *                        louder - weight 1/distance).
     */
    public function __construct(
        private readonly int $k = 3,
        private readonly string $distance = 'euclidean',
        private readonly string $weights = 'uniform'
    ) {
        if ($this->k < 1) {
            throw new \InvalidArgumentException(
                "k must be at least 1, got {$this->k}."
            );
        }

        if (!in_array($this->distance, ['euclidean', 'manhattan'], true)) {
            throw new \InvalidArgumentException(
                "Unknown distance '{$this->distance}'. Use 'euclidean' or 'manhattan'."
            );
        }

        if (!in_array($this->weights, ['uniform', 'distance'], true)) {
            throw new \InvalidArgumentException(
                "Unknown weights '{$this->weights}'. Use 'uniform' or 'distance'."
            );
        }
    }

    /**
     * "Learning" = remembering. No math happens here; every
     * calculation is postponed to predict().
     */
    public function train(array $samples, array $targets): static
    {
        if (count($samples) !== count($targets) || $samples === []) {
            throw new \InvalidArgumentException(
                'train() needs the same, non-zero number of samples and targets.'
            );
        }

        $this->trainingSamples = array_map(
            static fn (array $sample): array => array_map(floatval(...), $sample),
            $samples
        );
        $this->trainingTargets = array_values($targets);
        $this->classes = Math::unique($targets);

        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        return array_map(
            fn (array $sample): mixed => $this->predictSample($sample),
            $samples
        );
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * The class labels seen during training, in first-seen order.
     */
    public function classes(): array
    {
        $this->assertTrained();

        return $this->classes;
    }

    /**
     * Classify one sample: find the k closest training points and
     * let their labels vote.
     */
    private function predictSample(array $sample): mixed
    {
        $distanceOf = $this->distance === 'euclidean'
            ? Math::euclideanDistance(...)
            : Math::manhattanDistance(...);

        // Score every training point by its distance to the sample.
        $candidates = [];
        foreach ($this->trainingSamples as $i => $trainingSample) {
            $candidates[] = [
                'distance' => $distanceOf($sample, $trainingSample),
                'label' => $this->trainingTargets[$i],
            ];
        }

        // Closest first.
        usort($candidates, static fn (array $a, array $b): int =>
            $a['distance'] <=> $b['distance']);

        $neighborCount = min($this->k, count($candidates));

        // Tally the votes.
        $votes = [];
        foreach (array_slice($candidates, 0, $neighborCount) as $candidate) {
            $weight = $this->weights === 'distance'
                ? 1.0 / ($candidate['distance'] + 1e-9)
                : 1.0;

            $key = (string) $candidate['label'];
            $votes[$key]['label'] ??= $candidate['label'];
            $votes[$key]['score'] = ($votes[$key]['score'] ?? 0.0) + $weight;
            $votes[$key]['distanceSum'] = ($votes[$key]['distanceSum'] ?? 0.0) + $candidate['distance'];
        }

        // Winner: most votes (loudest score). On a tie, prefer the
        // label whose neighbors are closer on average - deterministic
        // and sensible.
        $bestLabel = null;
        $bestScore = -INF;
        $bestDistanceSum = INF;

        foreach ($votes as $vote) {
            $wins = $vote['score'] > $bestScore
                || ($vote['score'] === $bestScore && $vote['distanceSum'] < $bestDistanceSum);

            if ($wins) {
                $bestLabel = $vote['label'];
                $bestScore = $vote['score'];
                $bestDistanceSum = $vote['distanceSum'];
            }
        }

        return $bestLabel;
    }

    private function assertTrained(): void
    {
        if (!$this->trained) {
            throw new RuntimeException('The model must be trained before predicting. Call train() first.');
        }
    }
}
