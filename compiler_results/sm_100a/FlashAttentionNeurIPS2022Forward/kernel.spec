dim T;
dim D;
dim R;
array q[R, D];
array k[T, D];
array v[T, D];
array o[R, D];
array lse[R];

o[r, d] =
    sum(j in 0..T, exp(0.125 * sum(i in 0..D, q[r, i] * k[j, i])) * v[j, d]) /
    sum(j in 0..T, exp(0.125 * sum(i in 0..D, q[r, i] * k[j, i])));
lse[r] = log(sum(j in 0..T, exp(0.125 * sum(i in 0..D, q[r, i] * k[j, i]))));
