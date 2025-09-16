# What is a p-value?
A p-value is the probability, under the null hypothesis, of observing a test statistic at least as extreme as the one observed. It is not the probability the null is true.

# What is a confidence interval?
A 95% confidence interval is a procedure that, over repeated sampling, captures the true parameter 95% of the time. It is not a 95% probability statement about a fixed parameter.

# When do I use a z-test vs a t-test?
Use a z-test when the population standard deviation is known or n is large and σ is well-approximated. Use a t-test for unknown σ with small/moderate n assuming normality.

# Type I vs Type II error?
Type I (α): rejecting a true H0 (false positive). Type II (β): failing to reject a false H0 (false negative). Power = 1 − β.

# What is the Central Limit Theorem (CLT)?
For large n, the sampling distribution of the sample mean is approximately normal with mean μ and variance σ²/n, regardless of the population distribution (under mild conditions).

# What is the Law of Large Numbers (LLN)?
The sample mean converges in probability to the population mean as the sample size increases.

# What is MLE (Maximum Likelihood Estimation)?
Choose parameters that maximize the likelihood of observed data. Often take logs, differentiate, set derivative to zero, and solve.

# One-tailed vs two-tailed tests?
One-tailed tests focus on deviations in one direction (>, <). Two-tailed tests detect differences in either direction (≠) and split α across both tails.

# Paired vs independent samples?
Paired samples have natural one-to-one matches (before/after, twins). Independent samples are unrelated groups.

# What is overfitting in regression?
A model fits noise rather than signal. Symptoms: high train R² but poor test performance. Fix via simpler models, regularization, or more data.

# Interpreting linear regression coefficients
Coefficient β_j is the expected change in the response for a one-unit increase in x_j, holding other predictors fixed.

# What does “statistically significant” mean?
The observed effect is unlikely under H0 at the chosen α. It does not imply practical significance.

# What is Bonferroni correction?
Adjusts for multiple comparisons by testing each hypothesis at α/m (m = number of tests) to control the family-wise error rate.

# What is a permutation test?
A nonparametric test that estimates the null distribution by randomly shuffling labels and recomputing the test statistic many times.

# How do I pick sample size?
Specify α, desired power (1−β), the minimal detectable effect size, and variability; then solve a power equation (or use software) for n.
