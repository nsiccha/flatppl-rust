data {
  real y;
}
parameters {
  vector<lower=0>[2] theta;
}
model {
  theta ~ normal(0, 2) T[0, ];
  y ~ normal(theta[1], 1);
}
