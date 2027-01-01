# Project 1 - House Price Predictor

**[English](#english)** | **[فارسی](#فارسی)**

A complete supervised regression workflow in one CLI script: CSV loading,
honest train/test split, a scaling + linear model pipeline, an evaluation
report on unseen data, and interactive price estimates from the command line.

---

## English

### What you will learn

- Loading a real dataset from CSV with `Dataset::fromCsv()`
- Why evaluation must happen on data the model never studied
- (via `TrainTestSplit`)
- Building a `Pipeline` (StandardScaler + LinearRegression) so scaling
  can never be applied inconsistently
- Reading R2 / RMSE / MAPE and explaining the model with its weights

### The data

`data/houses.csv` - 80 houses with 4 features:

| column | meaning |
|---|---|
| `size` | area in m2 |
| `rooms` | number of rooms |
| `age` | years since built |
| `distance_to_center` | km to city center |
| `price` | target, in $ |

### Run it

```bash
# Train + evaluation report only
php predict.php

# ...and estimate a specific house: 120 m2, 3 rooms, 5 years old, 10 km away
php predict.php 120 3 5 10
```

### Sample output

```
Loaded 80 houses.

--- Evaluation on 20 unseen houses ---
R2   : 0.931   (1.0 = perfect)
RMSE : $17549  (typical error in $)
MAPE : 12.4%  (typical error in %)

--- What drives the price? ---
size (m2)        +1430 $ per unit
rooms            +11632 $ per unit
age (years)       -527 $ per unit
distance (km)    -2199 $ per unit
base price       +7662 $
```

The weights read like a story: every extra m2 adds ~$1430, every year of
age removes ~$527, and so on. That interpretability is exactly why linear
regression is still the first model to try.

---

## فارسی

**پیش‌بینی‌کننده قیمت خانه** — یک روند کامل رگرسیونِ تحت نظارت در یک اسکریپت
خط فرمان: خواندن CSV، تفکیک صادقانه آموزش/تست، خط لوله (مقیاس‌سازی + مدل
خطی)، گزارش ارزیابی روی داده‌ی دیده‌نشده و تخمین قیمت از خط فرمان.

**چیزهایی که یاد می‌گیرید:**

- بارگذاری داده از CSV با `Dataset::fromCsv()`
- چرا ارزیابی باید روی داده‌ای باشد که مدل هرگز ندیده (با `TrainTestSplit`)
- ساخت `Pipeline` تا مقیاس‌سازی هرگز ناسازگار اعمال نشود
- خواندن R2 / RMSE / MAPE و تفسیر مدل از روی وزن‌هایش

**اجرا:**

```bash
php predict.php            # آموزش + گزارش ارزیابی
php predict.php 120 3 5 10 # تخمین خانه‌ی مشخص (متر مربع، اتاق، سن، فاصله)
```

وزن‌های مدل مثل یک داستان خوانده می‌شوند: هر متر مربع اضافه ~۱۴۳۰ دلار
اضافه می‌کند، هر سال سن ~۵۳۰ دلار کم می‌کند و... — همین تفسیرپذیری است که
رگرسیون خطی را هنوز «اولین مدلِ همیشه‌آزمایش» می‌کند.
