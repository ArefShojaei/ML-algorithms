<?php

declare(strict_types=1);

namespace ML;

use InvalidArgumentException;
use ML\Contracts\Estimator;
use ML\Contracts\Transformer;
use RuntimeException;

/**
 * Pipeline - chain transformers and a model into ONE object.
 *
 * ---------------------------------------------------------------------------
 * WHY PIPELINES EXIST
 * ---------------------------------------------------------------------------
 * The #1 bug in real-world ML code is quietly scaling the test data
 * with DIFFERENT parameters than the training data: you fit a
 * StandardScaler on the training set, then accidentally fit a fresh
 * one on the test set (or forget to scale at all, or scale in the
 * wrong order). Every one of these mistakes silently corrupts the
 * predictions - the code runs fine, the numbers are just wrong.
 *
 * A pipeline makes that whole class of bugs impossible: the scaling
 * steps and the model live inside ONE object, so there is no way to
 * transform test data with anything other than the exact parameters
 * learned from the training data, and no way to skip a step. Fit
 * once, reuse everywhere:
 *
 *     use ML\Classification\KNearestNeighbors;
 *     use ML\Preprocessing\StandardScaler;
 *
 *     $pipeline = new Pipeline(
 *         [new StandardScaler()],
 *         new KNearestNeighbors(3)
 *     );
 *
 *     $pipeline->train($trainSamples, $trainLabels);
 *     $predictions = $pipeline->predict($testSamples);
 *
 * That snippet is the entire workflow: train() fits the scaler on the
 * training data, transforms the training data with it, and hands the
 * result to the KNN; predict() runs the test data through the SAME
 * fitted scaler (never refit!) and then the trained KNN. The caller
 * never touches the intermediate steps again.
 *
 * ---------------------------------------------------------------------------
 * HOW IT WORKS
 * ---------------------------------------------------------------------------
 *   train(samples, targets):
 *       data = samples
 *       for each transformer, in order:  fit on data, then transform
 *       data the final data goes to the estimator's train()
 *
 *   predict(samples):
 *       data = samples
 *       for each transformer, in order:  transform (already fitted
 *       by train - never fitted again) the final data goes to the
 *       estimator's predict()
 *
 * The pipeline CLONES every transformer at construction time, so the
 * instances you passed in stay pristine: the caller could not care
 * less what the pipeline does internally, and the same transformer
 * object can safely be handed to several pipelines (or reused) - each
 * pipeline keeps its own private copy. Training a pipeline again
 * simply refits its private copies from scratch, so a pipeline can be
 * retrained on new data any number of times.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Any time a model needs scaled/encoded/PCA-ed input - which is
 *     almost always. "StandardScaler + model" is the default recipe.
 *   - Cross-validation and train/test workflows: the pipeline IS the
 *     estimator, so it can be passed around like any model while
 *     keeping its preprocessing guaranteed consistent.
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - When you need the TRANSFORMED data itself (e.g. for a scatter
 *     plot after PCA) - call the transformers directly instead.
 *   - When the transformation depends on the target column (e.g.
 *     label encoding of y) - pipelines transform only the samples.
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Makes train/test preprocessing  | - The final model sees
 *   mismatch bugs impossible          |   transformed features, so its
 * + One object = the whole workflow  |   learned parameters are in the
 * + Drop-in Estimator: swap the      |   transformed space
 *   inner model without touching     | - Less direct control over the
 *   the calling code                   |   intermediate steps
 * + Caller's transformers stay       | - Transformers fit in a fixed
 *   pristine (private clones)          |   order, no branching logic
 */
final class Pipeline implements Estimator
{
    /**
     * The private, cloned copies of the transformers this pipeline
     * fits and applies - in order.
     *
     * @var array<Transformer>
     */
    private readonly array $transformers;

    private bool $trained = false;

    /**
     * @param array                  $transformers The data-preparation
     *                                            steps, applied in the
     *                                            given order. Each one
     *                                            must implement
     *                                            ML\Contracts\Transformer.
     *                                            At least one is required.
     * @param ML\Contracts\Estimator $estimator    The model that learns
     *                                            from the fully
     *                                            transformed data.
     *
     * @throws InvalidArgumentException when the transformers list is
     *                                   empty or contains something
     *                                   that is not a Transformer.
     */
    public function __construct(array $transformers, private readonly Estimator $estimator)
    {
        if ($transformers === []) {
            throw new InvalidArgumentException(
                'A pipeline needs at least one transformer, e.g. new Pipeline([new StandardScaler()], $estimator).'
            );
        }

        foreach ($transformers as $index => $transformer) {
            if (!$transformer instanceof Transformer) {
                throw new InvalidArgumentException(sprintf(
                    'Every pipeline step must implement ML\Contracts\Transformer; entry %d is %s. '
                    . 'Only the final step may be an estimator - pass it as the second argument.',
                    $index,
                    is_object($transformer) ? get_class($transformer) : gettype($transformer)
                ));
            }
        }

        // Private clones: the pipeline fits ITS OWN copies, so the
        // caller's instances are never touched and one pipeline can be
        // retrained freely without leaking state anywhere else.
        $this->transformers = array_map(
            static fn (Transformer $transformer): Transformer => clone $transformer,
            $transformers
        );
    }

    /**
     * Fit every transformer in order, then train the estimator on the
     * fully transformed data. The transformers are refit from scratch
     * on every train() call, so retraining on new data is always safe.
     */
    public function train(array $samples, array $targets): static
    {
        $data = $samples;

        foreach ($this->transformers as $transformer) {
            $transformer->fit($data);
            $data = $transformer->transform($data);
        }

        $this->estimator->train($data, $targets);
        $this->trained = true;

        return $this;
    }

    /**
     * Run the samples through every ALREADY-FITTED transformer (in the
     * same order as train()), then let the estimator predict. The
     * transformers are never refit here - that is the whole point.
     */
    public function predict(array $samples): array
    {
        $this->assertTrained();

        $data = $samples;
        foreach ($this->transformers as $transformer) {
            $data = $transformer->transform($data);
        }

        return $this->estimator->predict($data);
    }

    /**
     * Predict for a single row - the pipeline equivalent of
     * predictSample() on a model:
     *
     *     $pipeline->predictSample([150, 7]);  // one row in, one answer out
     */
    public function predictSample(array $sample): mixed
    {
        return $this->predict([$sample])[0];
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * The estimator this pipeline trains and predicts with - useful
     * for inspecting the learned model afterwards, e.g.
     * `$pipeline->estimator()->coefficients()`.
     */
    public function estimator(): Estimator
    {
        return $this->estimator;
    }

    /**
     * The pipeline's own (fitted) transformer instances, in order.
     * Handy for inspecting what the preprocessing learned, e.g.
     * `$pipeline->transformers()[0]->means()` after training.
     */
    public function transformers(): array
    {
        return $this->transformers;
    }

    private function assertTrained(): void
    {
        if (!$this->trained) {
            throw new RuntimeException('The pipeline must be trained before predicting. Call train() first.');
        }
    }
}
