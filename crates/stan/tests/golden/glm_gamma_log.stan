functions {
  real flatppl_gamma_log_glm_lpdf(vector y, matrix x, real alpha, vector beta, real shape) {
    // Gamma(shape, shape * exp(-eta)) in link scale: log rate = log(shape) - eta. lmultiply(0, 0) = 0
    // gives the right-hand limit at y = 0 for shape = 1; shape < 1 and shape > 1 give +inf and -inf.
    if (min(y) < 0) return negative_infinity();
    vector[rows(x)] eta = alpha + x * beta;
    return rows(x) * (shape * log(shape) - lgamma(shape)) - shape * sum(eta)
           + sum(lmultiply(shape - 1, y)) - shape * dot_product(exp(-eta), y);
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
  int flatppl_regression_check_shape(int finite) {
    if (!finite) reject("FlatPPL regression argument shape must be finite");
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
  real<lower=0> shape;
}
model {
  alpha ~ std_normal();
  beta ~ std_normal();
  shape ~ exponential(1);
  if (flatppl_regression_check_x(regression_x_finite) && flatppl_regression_check_alpha(flatppl_regression_finite(alpha)) && flatppl_regression_check_beta(flatppl_regression_finite(beta)) && flatppl_regression_check_shape(flatppl_regression_finite(shape))) {
    y ~ flatppl_gamma_log_glm(x, alpha, beta, shape);
  }
}
