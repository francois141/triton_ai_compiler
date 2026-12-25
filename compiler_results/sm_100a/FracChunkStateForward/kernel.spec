dim T;
dim R;
dim M;
dim TR;
array u[T, R];
array kappa[T, M];
array rho[T, M];
array state[TR, M];

state[r, m] = sum(t in 0..T,
    u[t, r] * kappa[t, m] * exp(rho[T - 1, m] - rho[t, m]));
