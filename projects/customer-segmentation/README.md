# Project 3 - Customer Segmentation

**[English](#english)** | **[فارسی](#فارسی)**

An unsupervised learning project: nobody labeled the customers - the whole
point is that the algorithm *discovers* the groups. K-Means finds the
segments; a small report turns raw cluster numbers into business decisions.

---

## English

### What you will learn

- The difference from the other projects: **no labels exist**.
  `Dataset::fromCsv()` is loaded without a target column.
- Why standardization is non-negotiable for distance-based algorithms
  (income in thousands vs. a score from 0-100)
- Running K-Means with `nInit` restarts and reading `inertia()`
- The most important skill in unsupervised ML: **interpreting** clusters
  - translating "cluster 2" into "people with money who don't spend it"

### The data

`data/customers.csv` - 72 customers, 2 features:

| column | meaning |
|---|---|
| `annual_income_k` | yearly income in $1000s |
| `spending_score` | how much they like to spend, 0-100 |

Four natural groups are hiding inside (high/low income crossed with
high/low spending) - K-Means must find them *without being told*.

### Run it

```bash
php segment.php              # full segmentation report

php segment.php 60 50        # locate one customer: 60k$ income, score 50
```

### Sample output

```
Loaded 72 customers (2 features: income, spending score).
Found 4 groups (inertia 1.64 - lower means tighter groups).

--- Segmentation report ---
Group 0: 18 customers | income  26.5k$ | spending  22.7 | Careful - low income, low spending. Do not burn ad budget here
Group 1: 18 customers | income  81.7k$ | spending  80.6 | VIP - keep them happy, they pay and they spend
Group 2: 18 customers | income  78.0k$ | spending  17.1 | Saver - has money, spends little. Try premium offers
Group 3: 18 customers | income  24.8k$ | spending  78.0 | Enthusiast - loves spending on a budget. Push affordable deals
```

### The lesson

K-Means only says "these 18 customers behave alike". It has no idea what
"VIP" means - the human does. Clustering finds the structure; business
knowledge gives it meaning. That final interpretation step (`describe()`
in the script) is what turns statistics into decisions.

---

## فارسی

**دسته‌بندی مشتریان** — یک پروژه‌ی یادگیریِ بدون نظارت: هیچکس این
مشتریان را برچسب‌گذاری نکرده — کل ماجرا این است که الگوریتم خودش
گروه‌ها را *کشف* می‌کند. K-Means بخش‌ها را پیدا می‌کند؛ یک گزارش کوچک،
اعداد خام خوشه‌ها را به تصمیم‌های کسب‌وکاری تبدیل می‌کند.

**چیزهایی که یاد می‌گیرید:**

- تفاوت با پروژه‌های قبلی: **برچسبی وجود ندارد**؛ داده بدون ستون هدف بارگذاری می‌شود
- چرا برای الگوریتم‌های فاصله‌محور، مقیاس‌سازی اجباری است
  (درآمد به هزار دلار در برابر امتیاز ۰ تا ۱۰۰)
- اجرای K-Means با چند بار شروع مجدد (`nInit`) و خواندن `inertia()`
- مهم‌ترین مهارت در یادگیری بدون نظارت: **تفسیر** خوشه‌ها — تبدیل
  «خوشه‌ی ۲» به «کسانی که پول دارند ولی خرج نمی‌کنند»

**اجرا:**

```bash
php segment.php           # گزارش کامل دسته‌بندی
php segment.php 60 50     # جای‌گذاری یک مشتری: درآمد ۶۰ هزار دلار، امتیاز ۵۰
```

**درس مهم:** K-Means فقط می‌گوید «این ۱۸ مشتری رفتار شبیهی دارند». او
نمی‌داند «VIP» یعنی چه — انسان می‌داند. خوشه‌بندی ساختار را پیدا می‌کند؛
دانش کسب‌وکار به آن معنا می‌دهد. همین مرحله‌ی تفسیر نهایی
(تابع `describe()` در اسکریپت) است که آمار را به تصمیم تبدیل می‌کند.
