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
  int flatppl_regression_check_alpha(int finite) {
    if (!finite) reject("FlatPPL regression argument alpha must be finite");
    return 1;
  }
  int flatppl_regression_check_beta(int finite) {
    if (!finite) reject("FlatPPL regression argument beta must be finite");
    return 1;
  }
}
data {
  int<lower=0> N;
  int<lower=0> N_x_1;
  int<lower=0> N_x_2;
  array[N] int y;
  matrix[N_x_1, N_x_2] x;
}
transformed data {
  int regression_x_finite = flatppl_regression_finite(x);
}
parameters {
  vector[3] alpha;
  matrix[2, 3] beta;
}
model {
  alpha ~ std_normal();
  to_vector(beta) ~ std_normal();
  if (flatppl_regression_check_x(regression_x_finite) && flatppl_regression_check_alpha(flatppl_regression_finite(alpha)) && flatppl_regression_check_beta(flatppl_regression_finite(beta))) {
    y ~ categorical_logit_glm(x, alpha, beta);
  }
}
