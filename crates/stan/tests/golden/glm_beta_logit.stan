functions {
  real flatppl_beta_logit_glm_lpdf(vector y, matrix x, real alpha, vector beta, real precision) {
    // Beta(precision * invlogit(eta), precision * invlogit(-eta)): each shape keeps its digits in its own
    // tail. lmultiply(0, 0) = 0 gives the limit at y = 0 or 1 for a shape of 1; a shape below or above 1
    // gives +inf or -inf there.
    if (min(y) < 0 || max(y) > 1) return negative_infinity();
    vector[rows(x)] eta = alpha + x * beta;
    vector[rows(x)] a = precision * inv_logit(eta);
    vector[rows(x)] b = precision * inv_logit(-eta);
    return sum(lmultiply(a - 1, y) + lmultiply(b - 1, 1 - y) - lbeta(a, b));
  }
  int flatppl_regression_finite(real x) {
    return !(is_inf(x) || is_nan(x));
  }
  int flatppl_regression_finite(vector x) {
    for (i in 1:num_elements(x))
      if (!flatppl_regression_finite(x[i])) return 0;
    return 1;
  }
  int flatppl_regression_finite(matrix x) {
    for (i in 1:rows(x))
      for (j in 1:cols(x))
        if (!flatppl_regression_finite(x[i, j])) return 0;
    return 1;
  }
  int flatppl_regression_finite(array[] matrix x) {
    for (i in 1:size(x))
      if (!flatppl_regression_finite(x[i])) return 0;
    return 1;
  }
  int flatppl_regression_finite(array[] vector x) {
    for (i in 1:size(x))
      if (!flatppl_regression_finite(x[i])) return 0;
    return 1;
  }
  int flatppl_regression_finite(array[] real x) {
    for (i in 1:size(x))
      if (!flatppl_regression_finite(x[i])) return 0;
    return 1;
  }
  int flatppl_regression_check_x(int finite) {
    if (!finite) reject("FlatPPL regression argument x must be finite");
    return 1;
  }
  int flatppl_regression_check_alpha(int finite) {
    if (!finite) reject("FlatPPL regression argument alpha must be finite");
    return 1;
  }
  int flatppl_regression_check_beta(int finite) {
    if (!finite) reject("FlatPPL regression argument beta must be finite");
    return 1;
  }
  int flatppl_regression_check_precision(int finite) {
    if (!finite) reject("FlatPPL regression argument precision must be finite");
    return 1;
  }
}
data {
  int<lower=0> N;
  int<lower=0> N_x_1;
  int<lower=0> N_x_2;
  vector[N] y;
  matrix[N_x_1, N_x_2] x;
}
transformed data {
  int regression_x_finite = flatppl_regression_finite(x);
}
parameters {
  real alpha;
  vector[2] beta;
  real<lower=0> precision;
}
model {
  alpha ~ std_normal();
  beta ~ std_normal();
  precision ~ exponential(0.2);
  if (flatppl_regression_check_x(regression_x_finite) && flatppl_regression_check_alpha(flatppl_regression_finite(alpha)) && flatppl_regression_check_beta(flatppl_regression_finite(beta)) && flatppl_regression_check_precision(flatppl_regression_finite(precision))) {
    y ~ flatppl_beta_logit_glm(x, alpha, beta, precision);
  }
}
