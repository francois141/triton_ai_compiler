dim T;
dim H;
dim G;
dim D;
dim N;
dim TT;
array cb[T, T];
array x[T, H, D];
array dt[T];
array da[T];
array c[T, G, N];
array state[D, N];
array out[TT, H, D];
array out_x[TT, H, D];

out[t, h, d] = where(h == 0,
    sum(n in 0..N, c[t, 0, n] * state[d, n]) * exp(da[t]) +
    sum(k in 0..T, cb[t, k] * exp(min(da[t] - da[k], 0)) * dt[k] * x[k, 0, d]),
    unwritten);
out_x[t, h, d] = where(h == 0, 0, unwritten);
