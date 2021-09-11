# Is History Worth Learning?

Most traders rely on historical price series in their attempt to predict the future price moves. It may be technical analysis and indicators, it may be quantitative trader's momentum strategies, or it may even be some sophisticated machine learning models. There are countless books and research papers on the subject, and once in a while we hear great success stories from a few very lucky traders turning $5K into $1M or some such. However, it appears that it's not particularly easy to replicate such success - or else millions of people would now be very rich.

At the same time, all brokers clearly state in their legal disclaimer that "historical prices are not an indication of future performance". Which, if true, would render all the above strategies completely useless. So, is this just a legal speak, or they actually mean it?

Therefore, the fundamental question is, how much predictive information do historical prices actually have? Let's find out!

## Prices, changes, and random variables

Let's start at the very beginning. Say, we have a stock `A` with its historical price series `p(t)`. While the actual price is ultimately discrete (it changes in _ticks_, the individual buy/sell transactions), the ticks happen so rapidly (sometimes every microsecond!) that it is convenient to assume that the price is continuous. The absolute price value is often irrelevant, as long as we can afford to buy at least one stock. What's really relevant for us as traders is the relative change of the price: will it grow by 1%, by 10%, or will drop by 50%? And therefore, the really interesting time series is not `p(t)` itself, but rather the series of the relative changes:

```
d(t) = (p(t) - p(t-1)) / p(t-1).
```

In particular, `d(t)=0.01` means the price has gone up by 1% since the previous bar, while `d(t)=-0.5` means it dropped by 50%.

In the literature, people sometimes use the log-price difference, such as `l(t) = log(p(t)) - log(p(t-1))`, but for relatively small changes this happens to be about the same as `d(t)`:

```
log(p(t)) - log(p(t-1)) = log(p(t)/p(t-1)) 
 = log(1 + (p(t) - p(t-1)) / p(t-1))
 =~ (p(t) - p(t-1)) / p(t-1)
 = d(t)
```

So, to make our live simpler, we just use `d(t)`.

Since the market obviously moves with high degree of randomness, it is reasonable to model `d(t)` as a series of _random variables_ `D(t)`. Further, to make things simple, we assume that all these variables for each stock have exactly the same probability distribution. Furthermore, although the price is technically discrete, for convenience we assume it's continuous, and therefore, its distribution is characterized by a p.d.f. `f(x)`.

As a side note, `f(x)` for most of the stocks traded on the major US exchanges is very closely approximated by the Student T distribution with the parameter `a=3`. That is:
```
f(y) = C * (1 + y^2 / a)^(-(a+1)/2)
```
where `C = 1 / (sqrt(a)*Beta(1/2, a/2))`, and `x = k*y+m` to account for scaling and non-zero mean (since generally stocks tend to grow over long term). However, this fact is not particularly relevant to our discussion below, other than, perhaps, the fact that `f(y)` is a _fat tail_ distribution with the degree `a`. That is, the tails of the cumulative distribution function converge to 0 and 1 respectively as polynomials of degree `a`.

## Independent random variables

By definition, a random variable `X` is _independent_ of `Y` if `f(x | y) = f(x)`. Therefore, it is sufficient to compare the two distributions in order to test whether two variables are independent.

We can now consider random variables `X=D(t)` and `Y=D(t-k)` from the sequence `D` as defined above, and collect values of `d(t)` as _samples_ from the distribution of `D(t)`. Now, if we can compute `f(x|y)` and `f(x)` from the samples, and then meaningfully compare them for various values of `k>0`, we'll be able to tell if there is any useful information in the previous samples to predict the value of a future price move.

Recall, that `f(x|y) = f(x, y) / f(y)`, where `f(y)` for a given value of `y` is just a normalizing constant, and the residual p.d.f. `f(x)` can be computed as an integral `\int f(x, y) dx`. Thus, it is sufficient to construct an approximation of `f(x, y)` from the available samples.

## Sample Distributions

To reduce the sample noise, we construct `f(x, y)` as a 2D histogram of values `(dt(t), dt(t-k))`. The integral then becomes a normalized sum over the corresponding buckets, where `dx` is the width of the bucket (for linear buckets, `dx = (x_max - x_min) / N`), where `N` is the number of buckets in each dimension.

Furthermore, we normalize the volatility of the distribution of `D(t)` to be 1.0. Specifically, we compute `MAD(D)` (mean absolute deviation): 
```
MAD(samples) = sum(|s - mean| for s in samples) / #samples
```

In particular, this allows us to merge the samples from many different stocks with possibly different volatility. Ideally, we should also normalize `D(t)` to `mean==0.0`, but in practice the mean is already very small even for daily samples. (E.g. for a stock that doubles each year, its daily average growth is `2^(1/250) = 1.0028` - as there are about 250 trading days in a year, making its `E(D(t)) =~ 0.0028`.)

In our specific experiment, we used two samples:
- "Daily" set: 20 years (2000 - 2020) worth of daily closing prices from all the stocks traded on major US exchanges: NASDAQ, NYSE and AMEX, including stocks that existed in the past but now delisted (so called "survivorship bias free" dataset), about 36M samples total
- "Minutely" set: about 6 months (Jan - Jun 2020) worth of minutely prices from the same US exchanges, about 150M samples total.

We then used `N=100` (so, the 2D histogram has 10K buckets) with a range of values for normalized `d(t)` `[-40..40]`. Recall, that this scale is in "MADs" (mean absolute deviations), which for the Gaussian would be 12% larger than the standard deviation. In other words, we are definitely seeing a lot of very large deviations from the mean in the data that shouldn't be possible if the distribution was Gaussian.

We then construct 300 such histograms for the "daily" set for `k=[1..300]`, and 100 histograms for the "minutely" set for `k=1..100`. Thus, we are setting up the analysis for checking if there is any influence that many bars into the future.

## Measure of "sameness"



[To be continued...]