data {
  real y;
}
parameters {
  vector<lower=0>[4] theta;
}
model {
  theta ~ normal([1.0, 0.05, 1.0, 0.05]', [0.5, 0.05, 0.5, 0.05]');
  y ~ normal(theta[1], 1);
}
