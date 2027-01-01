<?php

declare(strict_types=1);

namespace ML\Support;

/**
 * A simple container for a dataset: the samples (inputs) and their
 * targets (answers), kept side by side so they can never get out of
 * sync - shuffle them together, split them together.
 *
 * It also knows how to load data from a CSV file, which is the most
 * common exchange format for tabular data in real projects.
 */
final class Dataset
{
    /**
     * @param array $samples Rows of input values (numbers or strings).
     * @param array $targets  The answer for each row (may be empty when
     *                        working with unlabeled/clustering data).
     */
    public function __construct(
        private readonly array $samples,
        private readonly array $targets = []
    ) {
        if ($targets !== [] && count($targets) !== count($samples)) {
            throw new \InvalidArgumentException(
                'Number of samples and targets must match.'
            );
        }
    }

    /**
     * Create a dataset from plain arrays.
     */
    public static function fromArray(array $samples, array $targets = []): self
    {
        return new self($samples, $targets);
    }

    /**
     * Load a dataset from a CSV file.
     *
     * Example CSV (with header):
     *
     *     size,rooms,price
     *     120,3,245000
     *     80,2,180000
     *
     * If $targetColumn is given, that column becomes the targets and
     * the rest become the features. Numeric values are converted to
     * floats automatically; anything else stays a string.
     *
     * @param string      $path         Path to the CSV file.
     * @param bool        $hasHeader    Skip the first row when true.
     * @param string|null $targetColumn Name of the column holding the
     *                                  answers (null = no targets).
     */
    public static function fromCsv(
        string $path,
        bool $hasHeader = true,
        ?string $targetColumn = null
    ): self {
        if (!is_file($path)) {
            throw new \InvalidArgumentException("CSV file not found: {$path}");
        }

        $handle = fopen($path, 'r');
        if ($handle === false) {
            throw new \RuntimeException("Cannot open CSV file: {$path}");
        }

        $header = null;
        $rows = [];

        try {
            $lineNumber = 0;
            while (($row = fgetcsv($handle)) !== false) {
                $lineNumber++;

                // Skip completely empty lines.
                if ($row === [null] || $row === ['']) {
                    continue;
                }

                if ($hasHeader && $header === null) {
                    $header = array_map(trim(...), $row);
                    continue;
                }

                $rows[] = array_map(trim(...), $row);
            }
        } finally {
            fclose($handle);
        }

        if ($rows === []) {
            throw new \RuntimeException("CSV file contains no data rows: {$path}");
        }

        // Convert "123" -> 123.0, keep "hello" as-is.
        $rows = array_map(
            static fn (array $row): array => array_map(
                static function ($value) {
                    if (is_numeric($value)) {
                        return (float) $value;
                    }

                    return $value;
                },
                $row
            ),
            $rows
        );

        $targetIndex = null;
        if ($targetColumn !== null) {
            if ($header === null) {
                throw new \InvalidArgumentException(
                    'A target column can only be selected when the CSV has a header row.'
                );
            }

            $targetIndex = array_search($targetColumn, $header, true);
            if ($targetIndex === false) {
                throw new \InvalidArgumentException(
                    "Target column '{$targetColumn}' not found. Available: " . implode(', ', $header)
                );
            }
        }

        $samples = [];
        $targets = [];

        foreach ($rows as $row) {
            if ($targetIndex !== null) {
                $targets[] = $row[$targetIndex];
                unset($row[$targetIndex]);
                $samples[] = array_values($row);
            } else {
                $samples[] = $row;
            }
        }

        return new self($samples, $targets);
    }

    /**
     * The input rows.
     */
    public function samples(): array
    {
        return $this->samples;
    }

    /**
     * The answer for each row (empty for unlabeled data).
     */
    public function targets(): array
    {
        return $this->targets;
    }

    /**
     * How many rows the dataset has.
     */
    public function count(): int
    {
        return count($this->samples);
    }

    /**
     * The values of one column, e.g. Dataset::column(0) returns the
     * first feature of every row.
     */
    public function column(int|string $index): array
    {
        return array_map(
            static fn (array $row) => $row[$index],
            $this->samples
        );
    }

    /**
     * A random permutation of the data - samples and targets are
     * shuffled TOGETHER, so every sample keeps its own answer.
     *
     * Pass the same seed to get the same shuffle twice, which makes
     * experiments reproducible.
     */
    public function shuffle(?int $seed = null): self
    {
        if ($this->samples === []) {
            return new self([], []);
        }

        if ($seed !== null) {
            mt_srand($seed);
        }

        // Deterministic shuffle: give every row a random position
        // number, then sort the rows by it.
        $keys = array_keys($this->samples);
        $randomPosition = [];
        foreach ($keys as $key) {
            $randomPosition[$key] = mt_rand() / mt_getrandmax();
        }
        usort($keys, static fn ($a, $b) => $randomPosition[$a] <=> $randomPosition[$b]);

        if ($seed !== null) {
            // Restore random seeding so later randomness is unaffected.
            mt_srand((int) (microtime(true) * 1000));
        }

        $samples = [];
        $targets = [];

        foreach ($keys as $key) {
            $samples[] = $this->samples[$key];
            if ($this->targets !== []) {
                $targets[] = $this->targets[$key];
            }
        }

        return new self($samples, $targets);
    }

    /**
     * Human-readable summary: row count, and for every column the
     * mean / min / max (numeric columns only).
     */
    public function describe(): array
    {
        $summary = [
            'rows' => $this->count(),
            'columns' => $this->count() > 0 ? count($this->samples[0]) : 0,
            'features' => [],
        ];

        if ($this->samples === []) {
            return $summary;
        }

        $columnCount = count($this->samples[0]);
        for ($c = 0; $c < $columnCount; $c++) {
            $values = $this->column($c);

            // Skip non-numeric columns.
            if (in_array(false, array_map(is_numeric(...), $values), true)) {
                continue;
            }

            $numeric = array_map(floatval(...), $values);
            $summary['features'][$c] = [
                'mean' => round(Math::mean($numeric), 4),
                'min' => min($numeric),
                'max' => max($numeric),
                'std' => round(Math::stddev($numeric), 4),
            ];
        }

        return $summary;
    }
}
