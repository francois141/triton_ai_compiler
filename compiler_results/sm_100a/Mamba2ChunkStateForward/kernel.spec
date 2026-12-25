dim T;
dim H;
dim G;
dim D;
dim N;
array x[T, H, D];
array b[T, G, N];
array dt[T];
array da[T];
array state[D, N];

state[d, n] = sum(t in 0..T,
    x[t, 0, d] * b[t, 0, n] * dt[t] * exp(min(da[T - 1] - da[t], 0)));
