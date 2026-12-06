functions {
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
  vector lagged(int t, vector y_obs, int K) {
    return y_obs[reverse(linspaced_int_array(K, t - K, t - 1))];
  }
  int flatppl_regression_check_alpha(int finite) {
    if (!finite) reject("FlatPPL regression argument alpha must be finite");
    return 1;
  }
  int flatppl_regression_check_beta(int finite) {
    if (!finite) reject("FlatPPL regression argument beta must be finite");
    return 1;
  }
  int flatppl_regression_check_sigma(int finite) {
    if (!finite) reject("FlatPPL regression argument sigma must be finite");
    return 1;
  }
}
data {
  int<lower=0> N;
  int<lower=0> K;
  vector[N] y_obs;
  int<lower=0> T;
}
transformed data {
  array[T - K] int times = linspaced_int_array(T - K, K + 1, T);
  vector[T - K] y = y_obs[times];
  matrix[T - K, K] X;
  for (i in 1:T - K) {
    X[i] = lagged(times[i], y_obs, K)';
  }
  int regression_x_finite = flatppl_regression_finite(X);
}
parameters {
  real alpha;
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  alpha ~ std_normal();
  beta ~ std_normal();
  sigma ~ exponential(1.0);
  if (flatppl_regression_check_x(regression_x_finite) && flatppl_regression_check_alpha(flatppl_regression_finite(alpha)) && flatppl_regression_check_beta(flatppl_regression_finite(beta)) && flatppl_regression_check_sigma(flatppl_regression_finite(sigma))) {
    y ~ normal_id_glm(X, alpha, beta, sigma);
  }
}
