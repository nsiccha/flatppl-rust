functions {
  vector flatppl_scatter(vector v, int n, array[] int i) {
    // A position selected more than once holds the sum.
    vector[n] s = rep_vector(0, n);
    for (k in 1:size(i)) s[i[k]] += v[k];
    return s;
  }
  vector flatppl_scatter(real v, int n, int i) {
    vector[n] s = rep_vector(0, n);
    s[i] = v;
    return s;
  }
  vector flatppl_scatter0(vector v, int n, array[] int i) {
    // A position selected more than once holds the sum.
    vector[n] s = rep_vector(0, n);
    for (k in 1:size(i)) s[i[k] + 1] += v[k];
    return s;
  }
  vector flatppl_scatter0(real v, int n, int i) {
    vector[n] s = rep_vector(0, n);
    s[i + 1] = v;
    return s;
  }
}
data {
  int<lower=0> N;
  int<lower=0> N_idx;
  vector[N] y;
  array[N_idx] int idx;
}
parameters {
  vector[3] x;
}
model {
  vector[4] s = flatppl_scatter(x, 4, idx);
  vector[4] t = flatppl_scatter0(x, 4, {1, 3, 1});
  vector[4] u = flatppl_scatter(x[1], 4, 3);

  x ~ std_normal();
  y ~ multi_normal(s + t + u, identity_matrix(4));
}
