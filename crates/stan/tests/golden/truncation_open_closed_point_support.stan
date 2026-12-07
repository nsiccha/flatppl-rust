data {
  int y;
  int y_2;
}
parameters {
  real x_open;
  real x_closed;
}
model {
  if (x_open <= 0) {
    target += negative_infinity();
  } else {
    if (x_open < 0) {
      target += negative_infinity();
    } else {
      x_open ~ std_normal();
    }
  }
  if (x_open <= 0) {
    target += negative_infinity();
  } else {
    x_open ~ std_normal() T[0, ];
  }
  if (x_closed < 0) {
    target += negative_infinity();
  } else {
    x_closed ~ std_normal();
  }
  x_closed ~ std_normal() T[0, ];
  y ~ poisson(2) T[1, ];
  if (y_2 < 0) {
    target += negative_infinity();
  } else {
    y_2 ~ poisson(2);
  }
}
