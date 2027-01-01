<?php

declare(strict_types=1);

namespace ML\NeuralNetwork;

use InvalidArgumentException;
use ML\Contracts\Classifier;
use ML\Support\Math;
use RuntimeException;

/**
 * Multilayer Perceptron (MLP) - a small neural network that learns
 * non-linear patterns by stacking layers of simple "neurons".
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Think of a committee of very simple voters. Each neuron looks at the
 * numbers it receives, multiplies each by its own importance weight,
 * adds them up, and votes "yes" (fires) if the total passes a threshold.
 * One layer of such voters can only draw straight decision boundaries -
 * but feed the votes of the first layer into a SECOND layer of voters,
 * and the second layer can combine those simple opinions into curved,
 * complicated ones. Stack a few layers and the network can, in
 * principle, learn any input-to-output pattern at all.
 *
 * ---------------------------------------------------------------------------
 * HOW IT LEARNS (backpropagation)
 * ---------------------------------------------------------------------------
 *   1. Forward pass: a sample flows through the layers - each layer
 *      computes weighted sums plus a bias, then applies an activation
 *      function (ReLU for hidden layers: "output the sum, unless it is
 *      negative, then output zero"; softmax/sigmoid for the output:
 *      squashed into probabilities).
 *   2. Measure the error: the network's probability for the correct
 *      class is compared against 100% using cross-entropy loss
 *      ("how surprised were you by the right answer?").
 *   3. Backward pass: the error flows BACKWARDS through the layers.
 *      The output layer reports "I predicted 0.7 but should have said
 *      1.0 - I am 0.3 too low"; each earlier neuron then asks the
 *      later layer "how much did YOU depend on my output?" and gets
 *      its share of the blame. Every weight ends up with a small
 *      correction: "nudge me this way to reduce the error".
 *   4. Update: all weights take a small step (the learning rate) in
 *      the direction that reduces the error, averaged over the whole
 *      training set. Repeat for many epochs.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Non-linear patterns too complex for a single linear model or a
 *     small decision tree
 *   - Tabular data with many interacting features
 *   - As a learning exercise - this is the honest classic algorithm
 *     that powers modern deep learning, kept small on purpose
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Small datasets: with few samples a flexible network memorizes
 *     the training data instead of learning the pattern (overfitting)
 *   - Ordinary tabular problems: gradient-boosted trees / random
 *     forests usually win these out of the box, with no scaling needed
 *   - Large datasets: pure PHP is far too slow - use it for hundreds
 *     or thousands of samples, not millions
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Universal approximator: can   | - Sensitive to hyperparameters
 *   learn almost any pattern if    |   (layer sizes, learning rate, epochs)
 *   you find the right size        | - Slow in pure PHP - many epochs,
 * + Probabilities out of the box   |   many multiplications
 *   (predictProbability)           | - Needs feature scaling (done
 * + One algorithm, many problems:  |   internally here, but only because
 *   change the output layer        |   it simply does not converge otherwise)
 *                                   | - Least interpretable model in
 *                                     this library ("why" = 1000 weights)
 */
final class MultilayerPerceptron implements Classifier
{
    /**
     * The distinct class labels, in first-seen order. Output neurons
     * are aligned with this list: predictProbability() row j is the
     * probability of classes()[j].
     */
    private array $classes = [];

    /**
     * Learned weights. weights[layer][i][j] connects neuron i of layer
     * L to neuron j of layer L+1 (layer 0 = the input features).
     */
    private array $weights = [];

    /**
     * Learned biases, one per non-input neuron: biases[layer][j].
     */
    private array $biases = [];

    /**
     * Column means and standard deviations, remembered at train time
     * so the internal standardization can be applied to new data in
     * predict() - exactly like LinearRegression does. Without this,
     * features measured in thousands would drown out features
     * measured in fractions and gradient descent would crawl.
     */
    private array $featureMeans = [];

    private array $featureStddevs = [];

    /**
     * Cross-entropy loss per epoch - the network's "report card".
     * Watching it fall epoch by epoch is the classic sign that
     * training is working.
     *
     * @var array<float>
     */
    private array $lossHistory = [];

    /**
     * True when the problem has exactly two classes, in which case a
     * single sigmoid output neuron plays the role of a whole softmax
     * layer (its output IS the probability of the second class).
     */
    private bool $binary = false;

    private bool $trained = false;

    /**
     * @param array $hiddenLayers  Sizes of the hidden layers, outermost
     *                             first, e.g. [10] = one hidden layer of
     *                             10 neurons, [16, 8] = two layers. More
     *                             or bigger layers = more flexible but
     *                             slower and easier to overfit.
     * @param float $learningRate  How big each weight-update step is.
     *                             Too big -> training oscillates or
     *                             diverges; too small -> crawling.
     * @param int   $epochs        How many passes over the full training
     *                             set. Watch lossHistory() to pick this.
     * @param int   $seed          Makes the random weight start
     *                             reproducible: same seed + same data =
     *                             same trained network, every time.
     */
    public function __construct(
        private readonly array $hiddenLayers = [10],
        private readonly float $learningRate = 0.1,
        private readonly int $epochs = 500,
        private readonly int $seed = 42
    ) {
        if ($this->hiddenLayers === []) {
            throw new InvalidArgumentException(
                'hiddenLayers must contain at least one layer size, e.g. [10].'
            );
        }

        foreach ($this->hiddenLayers as $i => $size) {
            if (!is_int($size) || $size < 1) {
                throw new InvalidArgumentException(sprintf(
                    'Every hidden layer size must be an integer >= 1 (layer %d is %s).',
                    $i,
                    var_export($size, true)
                ));
            }
        }

        if ($this->learningRate <= 0.0) {
            throw new InvalidArgumentException(
                "learningRate must be positive, got {$this->learningRate}."
            );
        }

        if ($this->epochs < 1) {
            throw new InvalidArgumentException(
                "epochs must be at least 1, got {$this->epochs}."
            );
        }
    }

    public function train(array $samples, array $targets): static
    {
        if (count($samples) !== count($targets) || $samples === []) {
            throw new InvalidArgumentException(
                'train() needs the same, non-zero number of samples and targets.'
            );
        }

        $this->assertNumericSamples($samples);

        $this->classes = Math::unique($targets);
        if ($this->classes === []) {
            throw new InvalidArgumentException('train() needs at least one class label.');
        }

        // Reproducibility: with a fixed seed the random starting
        // weights are the same on every run, so training is
        // deterministic for a given dataset.
        mt_srand($this->seed);

        $featureCount = count($samples[0]);
        $this->binary = count($this->classes) === 2;

        // Class -> output-neuron index. For binary problems the single
        // output neuron predicts the probability of classes()[1].
        $classIndex = [];
        foreach ($this->classes as $index => $class) {
            $classIndex[$this->classKey($class)] = $index;
        }

        // Standardize internally: mean 0, std 1 per column.
        $this->computeFeatureStats($samples);
        $standardized = array_map($this->standardizeRow(...), $samples);

        // Layer sizes: input features -> hidden layers -> outputs.
        $outputCount = $this->binary ? 1 : count($this->classes);
        $sizes = array_merge([$featureCount], $this->hiddenLayers, [$outputCount]);

        // Fresh weights on every train() call: small random values in
        // roughly [-0.5, 0.5] break symmetry between neurons, while
        // biases start at zero (a neutral starting vote).
        $this->weights = [];
        $this->biases = [];
        for ($layer = 0; $layer < count($sizes) - 1; $layer++) {
            $inputs = $sizes[$layer];
            $outputs = $sizes[$layer + 1];

            for ($i = 0; $i < $inputs; $i++) {
                for ($j = 0; $j < $outputs; $j++) {
                    $this->weights[$layer][$i][$j] = $this->randomWeight();
                }
            }
            for ($j = 0; $j < $outputs; $j++) {
                $this->biases[$layer][$j] = 0.0;
            }
        }

        // One-hot targets aligned with the output neurons. For binary
        // problems the single neuron gets a 0/1 target instead.
        $oneHot = [];
        foreach ($targets as $target) {
            $index = $classIndex[$this->classKey($target)];
            if ($this->binary) {
                $oneHot[] = [(float) $index];
            } else {
                $row = array_fill(0, $outputCount, 0.0);
                $row[$index] = 1.0;
                $oneHot[] = $row;
            }
        }

        // Full-batch gradient descent: every epoch sees ALL samples,
        // gradients are averaged, then weights take one step.
        $this->lossHistory = [];
        $sampleCount = count($standardized);

        for ($epoch = 0; $epoch < $this->epochs; $epoch++) {
            // Zero-initialized gradient accumulators, shaped like the
            // weights and biases they will correct.
            $weightGradients = [];
            $biasGradients = [];
            for ($layer = 0; $layer < count($sizes) - 1; $layer++) {
                $weightGradients[$layer] = array_fill(0, $sizes[$layer], array_fill(0, $sizes[$layer + 1], 0.0));
                $biasGradients[$layer] = array_fill(0, $sizes[$layer + 1], 0.0);
            }

            $loss = 0.0;

            foreach ($standardized as $i => $sample) {
                // FORWARD: push the sample through the layers,
                // remembering every layer's activations so the
                // backward pass can assign blame to them.
                $activations = $this->forward($sample);

                // Cross-entropy loss: -log(probability given to the
                // correct class). Predict 0.99 -> tiny loss;
                // predict 0.01 -> huge loss.
                $loss += $this->crossEntropyLoss($activations[count($activations) - 1], $oneHot[$i]);

                // BACKWARD: errors flow backwards through the same
                // layers, producing this sample's gradient share.
                $deltas = $this->backward($activations, $oneHot[$i]);

                // Accumulate: neuron i of layer L contributed to the
                // error of output j in proportion to its activation
                // times j's delta - that is the weight's gradient.
                foreach ($this->weights as $layer => $layerWeights) {
                    foreach ($layerWeights as $i2 => $neuronWeights) {
                        foreach ($neuronWeights as $j => $weight) {
                            $weightGradients[$layer][$i2][$j] += $activations[$layer][$i2] * $deltas[$layer + 1][$j];
                        }
                    }
                    foreach ($deltas[$layer + 1] as $j => $delta) {
                        $biasGradients[$layer][$j] += $delta;
                    }
                }
            }

            // One averaged step downhill for every weight and bias.
            foreach ($this->weights as $layer => $layerWeights) {
                foreach ($layerWeights as $i => $neuronWeights) {
                    foreach ($neuronWeights as $j => $weight) {
                        $this->weights[$layer][$i][$j] = $weight
                            - $this->learningRate * $weightGradients[$layer][$i][$j] / $sampleCount;
                    }
                }
            }
            foreach ($this->biases as $layer => $layerBiases) {
                foreach ($layerBiases as $j => $bias) {
                    $this->biases[$layer][$j] = $bias
                        - $this->learningRate * $biasGradients[$layer][$j] / $sampleCount;
                }
            }

            $this->lossHistory[] = $loss / $sampleCount;
        }

        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();
        $this->assertNumericSamples($samples);

        $predictions = [];
        foreach ($samples as $sample) {
            $standardized = $this->standardizeRow($sample);
            $output = $this->forward($standardized)[count($this->sizes()) - 1];

            if ($this->binary) {
                // The single sigmoid neuron is the probability of the
                // second class; past 0.5 that class wins.
                $predictions[] = $output[0] >= 0.5 ? $this->classes[1] : $this->classes[0];
            } else {
                // Softmax: the class whose output neuron fired most.
                $predictions[] = $this->classes[Math::argmax($output)];
            }
        }

        return $predictions;
    }

    /**
     * Class probabilities for the given samples.
     *
     *     $mlp->predictProbability([[5.1, 3.5, 1.4, 0.2]]);
     *     // [[0.94, 0.05, 0.01]]  -> aligned with $mlp->classes()
     *
     * Each row sums to ~1: the network's belief, split over the
     * classes, no single winner forced yet.
     *
     * @param array $samples One or more input rows (same shape as train()).
     *
     * @return array One probability row per sample, aligned with classes().
     */
    public function predictProbability(array $samples): array
    {
        $this->assertTrained();
        $this->assertNumericSamples($samples);

        $probabilities = [];
        foreach ($samples as $sample) {
            $standardized = $this->standardizeRow($sample);
            $output = $this->forward($standardized)[count($this->sizes()) - 1];

            if ($this->binary) {
                // Sigmoid outputs the probability of the second class;
                // the first class gets the rest.
                $probabilities[] = [1.0 - $output[0], $output[0]];
            } else {
                // Softmax outputs are already probabilities aligned
                // with classes() - nothing to do.
                $probabilities[] = $output;
            }
        }

        return $probabilities;
    }

    /**
     * The cross-entropy loss after every epoch. On learnable data the
     * values should fall visibly from start to finish; a flat line
     * means the learning rate is wrong or the network is too small.
     *
     * @return array<float> One loss value per epoch.
     */
    public function lossHistory(): array
    {
        $this->assertTrained();

        return $this->lossHistory;
    }

    /**
     * The class labels this model was trained on, in the same order as
     * the columns of predictProbability() rows.
     */
    public function classes(): array
    {
        $this->assertTrained();

        return $this->classes;
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * FORWARD PASS - push one standardized sample through the network.
     *
     * Returns the activations of every layer, input included:
     * activations[0] is the sample itself, activations[L] is layer L's
     * output. Hidden layers use ReLU (clip negatives to zero) so the
     * network can bend its decision boundaries; the output layer uses
     * softmax (multi-class) or sigmoid (binary) to produce
     * probabilities.
     *
     * @param array<float> $sample A standardized input row.
     *
     * @return array<array<float>> Activations per layer.
     */
    private function forward(array $sample): array
    {
        $activations = [$sample];
        $layerCount = count($this->weights);
        $current = $sample;

        for ($layer = 0; $layer < $layerCount; $layer++) {
            $inputs = $current;
            $outputs = [];

            foreach ($this->biases[$layer] as $j => $bias) {
                // Each neuron: weighted sum of its inputs, plus bias.
                $sum = $bias;
                foreach ($inputs as $i => $value) {
                    $sum += $value * $this->weights[$layer][$i][$j];
                }

                if ($layer === $layerCount - 1) {
                    // Output layer: probabilities, filled in below
                    // once the whole layer's sums are known (softmax
                    // needs all of them at once).
                    $outputs[] = $sum;
                } else {
                    // Hidden layer: ReLU - pass positives, clip
                    // negatives to zero.
                    $outputs[] = $sum > 0.0 ? $sum : 0.0;
                }
            }

            if ($layer === $layerCount - 1) {
                $outputs = $this->binary
                    ? array_map(Math::sigmoid(...), $outputs)
                    : $this->softmax($outputs);
            }

            $activations[] = $outputs;
            $current = $outputs;
        }

        return $activations;
    }

    /**
     * BACKWARD PASS - blame flows backwards through the layers.
     *
     * Returns one delta row per layer (same indexing as forward()'s
     * activations): deltas[L][j] is "how much and in which direction
     * neuron j of layer L should change its output to reduce the
     * error". Thanks to cross-entropy, the output layer's delta is
     * simply (prediction - truth) - no scary derivative chains.
     *
     * @param array<array<float>> $activations Output of forward().
     * @param array<float>        $target      One-hot target row.
     *
     * @return array<array<float>> Deltas per layer.
     */
    private function backward(array $activations, array $target): array
    {
        $layerCount = count($this->weights);

        // Layer numbering matches forward(): deltas[L] belongs to the
        // output of layer L-1 (deltas[0] is unused).
        $deltas = [ [] ];

        // Start at the output layer: prediction minus truth. If the
        // network said 0.7 for a class whose truth is 1.0, that
        // neuron's delta is -0.3: "raise me".
        $deltas[$layerCount] = [];
        foreach ($activations[$layerCount] as $j => $prediction) {
            $deltas[$layerCount][$j] = $prediction - $target[$j];
        }

        // Walk backwards: each earlier neuron collects its share of
        // the blame from every later neuron it feeds into, scaled by
        // how much it actually contributed (its activation) - then
        // ReLU's "gate" is applied: neurons that were clipped to zero
        // pass no blame further back.
        for ($layer = $layerCount - 1; $layer >= 1; $layer--) {
            $deltas[$layer] = [];

            foreach ($activations[$layer] as $i => $activation) {
                $blame = 0.0;
                foreach ($deltas[$layer + 1] as $j => $downstreamDelta) {
                    $blame += $this->weights[$layer][$i][$j] * $downstreamDelta;
                }

                // ReLU derivative: 1 where the neuron fired, 0 where
                // it was clipped to zero (activation > 0 <=> sum > 0).
                $gate = $activation > 0.0 ? 1.0 : 0.0;
                $deltas[$layer][$i] = $blame * $gate;
            }
        }

        return $deltas;
    }

    /**
     * Softmax: turn raw scores into positive probabilities that sum
     * to exactly 1. The biggest score gets the biggest share, but no
     * score gets zero - which is what keeps cross-entropy math
     * friendly.
     *
     * @param array<float> $scores Raw output-layer sums.
     *
     * @return array<float> Probabilities summing to 1.
     */
    private function softmax(array $scores): array
    {
        // Subtract the max score before exponentiating so the
        // exponentials cannot overflow into INF.
        $max = max($scores);
        $exponentials = array_map(static fn (float $score): float => exp($score - $max), $scores);
        $total = array_sum($exponentials);

        return array_map(static fn (float $exp): float => $exp / $total, $exponentials);
    }

    /**
     * Cross-entropy loss for one sample: "how surprised was the
     * network by the correct answer?". Predicting a probability near
     * 1 for the truth gives a loss near 0; predicting near 0 gives a
     * big loss (clamped so log(0) cannot explode).
     *
     * @param array<float> $prediction Output-layer probabilities.
     * @param array<float> $target     One-hot target row.
     */
    private function crossEntropyLoss(array $prediction, array $target): float
    {
        $loss = 0.0;

        foreach ($prediction as $j => $probability) {
            $truth = $target[$j];
            if ($truth == 0.0) {
                continue;
            }

            $loss -= $truth * log(max($probability, 1e-12));
        }

        return $loss;
    }

    /**
     * Small random starting weight in [-0.5, 0.5]. Starting from
     * exact zeros would make all neurons in a layer identical -
     * random (but seeded, so reproducible) breaks the symmetry.
     */
    private function randomWeight(): float
    {
        return mt_rand(-5000, 5000) / 10000.0;
    }

    /**
     * Layer sizes as [inputs, hidden..., outputs] - derived from the
     * weight matrices, so forward()/predict() share one source of
     * truth about the architecture.
     *
     * @return array<int>
     */
    private function sizes(): array
    {
        $sizes = [ count($this->weights[0]) ];
        foreach ($this->weights as $layerWeights) {
            $sizes[] = count($layerWeights[0]);
        }

        return $sizes;
    }

    /**
     * Remember the mean/std of every column for standardization.
     */
    private function computeFeatureStats(array $samples): void
    {
        $featureCount = count($samples[0]);

        $this->featureMeans = [];
        $this->featureStddevs = [];

        for ($j = 0; $j < $featureCount; $j++) {
            $column = array_map(static fn (array $row): float => (float) $row[$j], $samples);
            $this->featureMeans[$j] = Math::mean($column);
            $this->featureStddevs[$j] = Math::stddev($column);
        }
    }

    /**
     * (value - mean) / std for one row; a std of zero means the
     * column is constant, which is safe to leave at 0.
     */
    private function standardizeRow(array $sample): array
    {
        $result = [];
        foreach (array_values($sample) as $j => $value) {
            $std = $this->featureStddevs[$j];
            $result[$j] = $std > 1e-12
                ? ((float) $value - $this->featureMeans[$j]) / $std
                : 0.0;
        }

        return $result;
    }

    /**
     * Array key for a class label: everything is stringified, so int
     * labels and string labels both work as array keys (1 and "1"
     * deliberately collide, exactly like Math::unique treats them).
     */
    private function classKey(mixed $class): string
    {
        return (string) $class;
    }

    /**
     * Rows must be non-empty arrays of numbers.
     */
    private function assertNumericSamples(array $samples): void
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

    private function assertTrained(): void
    {
        if (!$this->trained) {
            throw new RuntimeException('The model must be trained before predicting. Call train() first.');
        }
    }
}
