data {
  real y;
}
parameters {
  vector[4] theta_input;
}
model {
  if (min(theta_input) <= 0) {
    target += negative_infinity();
  } else {
    if (min(theta_input) < 0) {
      target += negative_infinity();
    } else {
      theta_input ~ normal([1.0, 0.05, 1.0, 0.05]', [0.5, 0.05, 0.5, 0.05]');
    }
  }
  y ~ normal(theta_input[1], 1);
}
