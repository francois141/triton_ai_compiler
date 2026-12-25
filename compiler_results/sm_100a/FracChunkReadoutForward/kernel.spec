dim T;
dim R;
dim M;
dim TT;
dim TR;
array u[T, R];
array c[T, M];
array state[R, M];
array w[T, T];
array rho[T, M];
array h[TT, R];

h[t, r] = where(r < TR,
    sum(m in 0..M, c[t, m] * exp(rho[t, m]) * state[r, m]) +
    sum(k in 0..TT, w[t, k] * u[k, r]), unwritten);
