<?php

/**
 * Generates the synthetic datasets for the bundled projects.
 * Run: php projects/tools/generate_data.php
 */

declare(strict_types=1);

$root = dirname(__DIR__);

// ---------------------------------------------------------------------------
// 1. houses.csv - price driven by size, rooms, age and distance to center
// ---------------------------------------------------------------------------
mt_srand(42);
$rows = [['size', 'rooms', 'age', 'distance_to_center', 'price']];
for ($i = 0; $i < 80; $i++) {
    $size = random_int(50, 220);
    $rooms = random_int(1, 5);
    $age = random_int(0, 60);
    $distance = random_int(1, 30);

    $price = 1550 * $size
        + 12000 * $rooms
        - 800 * $age
        - 2500 * $distance
        + random_int(-25000, 25000);
    $price = max(80000, $price);

    $rows[] = [$size, $rooms, $age, $distance, $price];
}
writeCsv("{$root}/house-price-predictor/data/houses.csv", $rows);

// ---------------------------------------------------------------------------
// 2. customers.csv - four natural shopper groups
// ---------------------------------------------------------------------------
mt_srand(7);
$rows = [['annual_income_k', 'spending_score']];

/** Each group: [income mean, spending mean, label used only for checking] */
$groups = [
    [25, 78],   // careful with money but spends a lot -> "young enthusiasts"
    [26, 22],   // low income, low spending            -> "careful spenders"
    [82, 81],   // high income, high spending          -> "VIP"
    [78, 18],   // high income, low spending           -> "savers"
];

foreach ($groups as $group) {
    for ($i = 0; $i < 18; $i++) {
        $income = $group[0] + gauss() * 6;
        $spending = $group[1] + gauss() * 7;
        $rows[] = [round(max(5, $income), 1), round(clamp01($spending), 1)];
    }
}
writeCsv("{$root}/customer-segmentation/data/customers.csv", $rows);

// ---------------------------------------------------------------------------
// 3. messages.csv - short spam / ham messages
// ---------------------------------------------------------------------------
mt_srand(99);
$messages = [
    // spam
    ['buy cheap pills online now', 'spam'],
    ['cheap pills best price buy now', 'spam'],
    ['win a free prize claim now', 'spam'],
    ['congratulations you won a free prize', 'spam'],
    ['claim your free prize today', 'spam'],
    ['buy now cheap luxury watches', 'spam'],
    ['luxury watches cheap discount buy', 'spam'],
    ['free pills win money now', 'spam'],
    ['you won money claim your prize', 'spam'],
    ['discount pills best price online', 'spam'],
    ['win money fast free bonus', 'spam'],
    ['buy cheap software discount now', 'spam'],
    ['get rich fast claim your money', 'spam'],
    ['free bonus pills buy online', 'spam'],
    ['best price luxury watches claim now', 'spam'],
    ['cheap discount win a free prize', 'spam'],
    ['fast money now buy pills', 'spam'],
    ['your free luxury watches discount', 'spam'],
    ['claim now cheap pills bonus', 'spam'],
    ['win fast money free online', 'spam'],
    // ham
    ['please review the meeting report', 'ham'],
    ['the meeting is scheduled for friday', 'ham'],
    ['can we reschedule our meeting tomorrow', 'ham'],
    ['i attached the project report for review', 'ham'],
    ['lunch tomorrow with the team', 'ham'],
    ['thanks for sending the report', 'ham'],
    ['the project deadline is next week', 'ham'],
    ['can you review my pull request', 'ham'],
    ['family dinner on sunday', 'ham'],
    ['the report looks good to me', 'ham'],
    ['meeting notes attached for the team', 'ham'],
    ['our project review is on monday', 'ham'],
    ['dinner with family this weekend', 'ham'],
    ['please send the meeting agenda', 'ham'],
    ['the team finished the project review', 'ham'],
    ['coffee with friends tomorrow morning', 'ham'],
    ['review the report before the meeting', 'ham'],
    ['the weekly team meeting is confirmed', 'ham'],
    ['i will send the final report today', 'ham'],
    ['project update attached thanks', 'ham'],
];

writeCsv("{$root}/spam-detector/data/messages.csv", array_merge(
    [['message', 'label']],
    array_map(
        static fn ($m) => ['message' => $m[0], 'label' => $m[1]],
        $messages
    )
));

echo "Datasets generated.\n";

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
function writeCsv(string $path, array $rows): void
{
    @mkdir(dirname($path), 0777, true);
    $handle = fopen($path, 'w');
    foreach ($rows as $row) {
        fputcsv($handle, $row);
    }
    fclose($handle);
    echo 'wrote ' . $path . ' (' . (count($rows) - 1) . " rows)\n";
}

/** Rough normal distribution via sum of uniform randoms (central limit theorem). */
function gauss(): float
{
    return (mt_rand() / mt_getrandmax()
        + mt_rand() / mt_getrandmax()
        + mt_rand() / mt_getrandmax()
        - 1.5);
}

function clamp01(float $v): float
{
    return max(1.0, min(99.0, $v));
}
