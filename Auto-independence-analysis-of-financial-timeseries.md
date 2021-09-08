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

Since the market obviously moves with high degree of randomness, it is reasonable to model `d(t)` as a series of _random variables_. Further, to make things simple, we assume that all these variables for each stock have exactly the same probability distribution. Furthermore, although the price is technically discrete, for convenience we assume it's continuous, and therefore, its distribution is characterized by a p.d.f. `f(x)`, where `x` is the value of `d(t)`.

As a side note, `f(x)` for most of the stocks traded on the major US exchanges is very closely approximated by the Student T distribution with the parameter `a=3`. That is:
```
f(y) = C * (1 - y^2 / a)^(-(a+1)/2)
```
where `C = 1 / (sqrt(a)*Beta(1/2, a/2))`, and `x = k*y+m` for some scaling constants.

## Independent random variables



[To be continued...]