# ML Algorithms for PHP

**[English](README.md)** | **[فارسی](README.fa.md)**

A machine learning library for PHP, written **from scratch** with one goal:
you should be able to read every line, understand every algorithm, and use
it in real projects. No math degree required - every class explains itself
in plain language: *what it is, how it works, when to use it, when not to.*

- **Zero dependencies** - pure PHP 8.2+, nothing else.
- **Beginner-first** - every algorithm opens with an intuition-first explanation.
- **Production-shaped API** - contracts, pipelines, metrics, cross-validation.
- **PSR-4** autoloading via Composer.

```bash
composer require arefshojaei/ml-algorithms
```

---

## Table of contents

1. [Quick start](#quick-start)
2. [The workflow in one picture](#the-workflow-in-one-picture)
3. [Algorithms](#algorithms)
4. [Preprocessing](#preprocessing)
5. [Model evaluation](#model-evaluation)
6. [Pipeline](#pipeline)
7. [Examples](#examples)
8. [Projects](#projects)
9. [How the code is organized](#how-the-code-is-organized)
10. [Running the tests](#running-the-tests)
11. [Design principles](#design-principles)

---

## Quick start

```php
require 'vendor/autoload.php';   // or require 'autoload.php' without Composer

use ML\Classification\KNearestNeighbors;
use ML\Metrics\Accuracy;
use ML\Pipeline;
use ML\Preprocessing\StandardScaler;

// 1. Data: [weight (g), sweetness (0-1)] -> fruit name
$samples = [
    [150, 0.2], [160, 0.1], [155, 0.2],          // apples
    [10,  0.9], [12,  0.8], [11,  0.95],         // strawberries
];
$labels = ['apple', 'apple', 'apple', 'strawberry', 'strawberry', 'strawberry'];

// 2. Bundle "scaling + model" into a single object and train it
$model = new Pipeline([new StandardScaler()], new KNearestNeighbors(k: 3));
$model->train($samples, $labels);

// 3. Ask about a new, unseen fruit
[$prediction] = $model->predict([[120, 0.5]]);

echo "That fruit is probably a: {$prediction}\n";
// -> That fruit is probably a: apple
```

Every model follows the same two-step rhythm:

```php
$model->train($samples, $targets);   // learn from examples
$model->predict($newSamples);        // answer new questions
```

---

## The workflow in one picture

```
                ┌────────────┐   ┌────────────┐   ┌────────────┐
 raw data ───►  │ preprocess │ ─►│   train    │ ─►│  predict   │ ─► answers
                │ (scale,    │   │ (learn the │   │ (apply the │
                │  encode)   │   │  patterns) │   │  patterns) │
                └────────────┘   └────────────┘   └────────────┘
                       ▲               ▲
                       └── always fit preprocessing on TRAIN data only,
                           then reuse it on test data (Pipeline does this for you)
```

1. **Split** your data: hold out a test set you never train on
   (`ModelSelection\TrainTestSplit`).
2. **Preprocess**: put features on comparable scales (`Preprocessing\*`).
3. **Train** a model (`train()`).
4. **Evaluate** on the held-out set (`Metrics\*`) - never on training data.
5. **Cross-validate** for a trustworthy score (`ModelSelection\CrossValidator`).

---

## Algorithms

### Regression - predicting a number

| Class | What it does | Typical use |
|---|---|---|
| `Regression\LinearRegression` | Fits the best straight line/plane. Two solvers: exact (`normal-equation`) or iterative (`gradient-descent`). | House prices, sales forecasts, salary estimation |
| `Regression\RidgeRegression` | Linear regression + weight-shrinking penalty for stable results on correlated features. | Same as above, with risky/multicollinear features |
| `Regression\PolynomialRegression` | Adds powers of features so the "line" can bend along curves. | Growth curves, physics-like relationships |
| `Regression\DecisionTreeRegressor` | Predicts with a staircase of if/else rules (piecewise constant). | Non-linear data where a line is too stiff |
| `Ensemble\RandomForestRegressor` | Many regression trees on random data subsets, averaged. | Robust default for tabular regression |

### Classification - predicting a category

| Class | What it does | Typical use |
|---|---|---|
| `Classification\LogisticRegression` | Squashes a linear score into a probability (0..1). Binary and multi-class. | Churn, pass/fail, disease risk |
| `Classification\KNearestNeighbors` | A new point gets the label of its k closest known points. No training phase. | Quick baselines, recommendation-like problems |
| `Classification\GaussianNaiveBayes` | Per-class feature distributions, multiplied (in log space). Fast and frugal. | Medical diagnosis, text with numeric features |
| `Classification\MultinomialNaiveBayes` | Works on counts (e.g. word frequencies). The classic spam filter. | Spam detection, document categorization |
| `Classification\DecisionTreeClassifier` | Learns human-readable if/else rules (Gini criterion). | Loan approval, any decision-rule problem |
| `Ensemble\RandomForestClassifier` | Many slightly-different trees voting together. | Strong general-purpose classifier for tabular data |
| `Classification\Perceptron` | The 1957 ancestor of neural networks. Linear only. | Education, linearly separable problems |
| `Classification\LinearSVC` | Draws the separator with the widest margin (hinge loss). | High-dimensional data, text classification |
| `NeuralNetwork\MultilayerPerceptron` | Small real neural network with backpropagation (ReLU + softmax). | Complex non-linear patterns, learning how nets learn |

### Clustering - finding groups without labels

| Class | What it does | Typical use |
|---|---|---|
| `Clustering\KMeans` | Finds k cluster centers, assigns every point to the nearest. | Customer segmentation, image color reduction |
| `Clustering\DBSCAN` | Grows clusters of any shape from dense regions; detects outliers. | Fraud/anomaly detection, weird-shaped clusters |

### Dimensionality reduction - squeezing features

| Class | What it does | Typical use |
|---|---|---|
| `DimensionReduction\PCA` | Finds the most informative directions; keeps only the top ones. | Visualization (n-D -> 2-D), noise reduction, compression |

Every class documents its own **pros, cons and when NOT to use it** -
read the docblock, it is written for you.

---

## Preprocessing

Real data is messy. These tools clean and reshape it:

| Class | Job |
|---|---|
| `Preprocessing\StandardScaler` | Each column -> mean 0, std 1. **The default choice** for distance- and gradient-based models. |
| `Preprocessing\MinMaxScaler` | Each column squeezed into a range (default 0..1). |
| `Preprocessing\Normalizer` | Each row scaled to unit length. Good for text/similarity vectors. |
| `Preprocessing\Imputer` | Fills missing values (`null`/`NAN`) with the column mean or median. |
| `Preprocessing\LabelEncoder` | Categories -> integers (`cat/dog` -> `0/1`). |
| `Preprocessing\OneHotEncoder` | Categories -> binary columns; avoids inventing a fake order between categories. |

```php
$scaler = new StandardScaler();
$scaler->fit($trainSamples);              // learn mean/std from TRAIN data only
$trainReady = $scaler->transform($trainSamples);
$testReady  = $scaler->transform($testSamples);   // same parameters, reused
```

---

## Model evaluation

Never trust a score computed on training data - that rewards memorization.
The library gives you the tools to be honest:

```php
use ML\Metrics\Accuracy;
use ML\Metrics\ClassificationReport;
use ML\Metrics\ConfusionMatrix;
use ML\Metrics\RegressionMetrics;
use ML\ModelSelection\TrainTestSplit;
use ML\ModelSelection\CrossValidator;

// Hold out 20% for a clean final check
$split = TrainTestSplit::split($samples, $labels, testSize: 0.2, seed: 42);

$model->train($split['train_samples'], $split['train_targets']);
$predicted = $model->predict($split['test_samples']);

// Classification
Accuracy::score($actual, $predicted);              // 0.95
ClassificationReport::generate($actual, $predicted);
// ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'per_class' => [...]]
ConfusionMatrix::prettyPrint(ConfusionMatrix::compute($actual, $predicted));

// Regression
RegressionMetrics::r2Score($actual, $predicted);   // 1.0 = perfect
RegressionMetrics::rmse($actual, $predicted);      // error in the target's unit

// Cross-validation: every sample gets tested once, in k rounds
$result = CrossValidator::validate($model, $samples, $labels, folds: 5, seed: 42);
// ['scores' => [...], 'mean' => 0.93, 'std' => 0.02]
```

**Which metric matters?** Accuracy lies on imbalanced data (99% accuracy by
always saying "no" when 1% is "yes"). Precision = how much of what you flagged
was real; recall = how much of the real thing you caught; F1 balances both.
The docblocks walk you through the spam-filter example.

---

## Pipeline

The number one bug in real ML code: preprocessing the test set with different
statistics than the training set. `Pipeline` makes that bug impossible:

```php
use ML\Pipeline;
use ML\Classification\LogisticRegression;
use ML\Preprocessing\StandardScaler;

$pipeline = new Pipeline(
    [new StandardScaler()],
    new LogisticRegression()
);

$pipeline->train($samples, $labels);   // fits the scaler, transforms, trains
$pipeline->predict($newSamples);       // transforms with THE SAME scaler, predicts
```

A `Pipeline` implements the same `Estimator` contract as any model - anywhere
a model fits, a pipeline fits.

---

## Examples

Runnable, commented, numbered - start at 01 and work down:

```bash
php examples/01_linear_regression.php           # predict house prices
php examples/02_logistic_regression.php         # pass/fail from study hours
php examples/03_knn.php                         # fruit classification + why scaling matters
php examples/04_naive_bayes_spam.php            # the classic spam filter
php examples/05_decision_tree_and_forest.php    # loan approval + readable rules
php examples/06_kmeans.php                      # customer segmentation
php examples/07_pca.php                         # 4-D flowers on a 2-D chart
php examples/08_mlp.php                         # a neural net learns XOR
php examples/09_pipeline_and_cross_validation.php  # the full professional workflow

php examples/run_all.php                        # run everything as a smoke test
```

## Projects

Complete, small, realistic applications built on the library - each with its
own data file and README:

| Project | What you learn |
|---|---|
| [`projects/house-price-predictor`](projects/house-price-predictor) | CSV loading, pipeline, honest evaluation, CLI price estimates |
| [`projects/spam-detector`](projects/spam-detector) | Text -> word counts (bag of words), precision/recall thinking |
| [`projects/customer-segmentation`](projects/customer-segmentation) | Unsupervised K-Means + turning clusters into business actions |

---

## How the code is organized

```
src/
├── Contracts/          interfaces: Estimator, Classifier, Regressor,
│                       Clusterer, Transformer  (the public vocabulary)
├── Support/            Math helpers, Matrix operations, Dataset (CSV loading)
├── Preprocessing/      scalers, encoders, imputer
├── Regression/         number-predicting models
├── Classification/     category-predicting models
├── Ensemble/           random forests (many models voting)
├── Clustering/         unsupervised grouping (KMeans, DBSCAN)
├── DimensionReduction/ PCA
├── NeuralNetwork/      MultilayerPerceptron
├── ModelSelection/     train/test split, cross-validation
├── Metrics/            accuracy, precision/recall/F1, confusion matrix,
│                       MSE/RMSE/MAE/R2
└── Pipeline.php        transformers + estimator as one object
```

---

## Running the tests

No PHPUnit needed - a tiny zero-dependency harness is included:

```bash
php tests/run.php
```

Every algorithm ships with tests that train on toy data and verify both
predictions and error handling.

---

## Design principles

- **SOLID**: small single-purpose classes; `Contracts\*` interfaces let you
  swap algorithms without touching calling code (Dependency Inversion).
- **Strategy pattern**: `LinearRegression` picks between solvers,
  `TrainTestSplit`/`CrossValidator` accept custom metric callables,
  `Pipeline` chains any transformers behind any estimator.
- **Prototype pattern**: `CrossValidator` clones the model you pass it -
  every fold trains from scratch.
- **Fail loudly, fail early**: invalid arguments throw
  `InvalidArgumentException`; predicting before training throws
  `RuntimeException` with a message that tells you what to do.
- **Deterministic by choice**: anywhere randomness exists (forests, K-Means,
  neural nets), pass a `seed` to get identical results across runs.
- **Read the code, learn the algorithm**: docblocks are the documentation -
  plain language first, formulas second, always with the *why*.

## License

MIT - see [LICENSE](LICENSE).
