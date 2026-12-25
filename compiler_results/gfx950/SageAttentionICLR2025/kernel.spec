dim Q_BLOCKS;
dim K_BLOCKS;
dim R;
dim T;
dim D;
array q[R, D];
array k[T, D];
array v[T, D];
array q_scale[Q_BLOCKS];
array k_scale[K_BLOCKS];
array o[R, D];

o[r, d] =
    sum(j in 0..T, exp2(sum(i in 0..D, q[r, i] * k[j, i])
        * q_scale[0] * where(j < 64, k_scale[0], k_scale[1])) * v[j, d]) /
    sum(j in 0..T, exp2(sum(i in 0..D, q[r, i] * k[j, i])
        * q_scale[0] * where(j < 64, k_scale[0], k_scale[1])));
