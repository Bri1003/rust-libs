# ulp

Mathematics for a simulation that must give the same bits on every machine,
fast. The name is the unit in the last place, the one its errors are counted in.

- `exp`, `expm1`, `log`, `log1p`, `pow` and `cbrt`, 1.5 to 5 times
  faster than those of the crate [`libm`](https://crates.io/crates/libm).
- `Curve`, a smooth function read from a table with its first two derivatives;
  `debye` (Debye's function D₃) and `ln_i0_scaled` (the modified Bessel function
  of order 0) are read from one.
- Every other function of `libm`, as it is there: change `libm::` to `ulp::`.

Every operation is one IEEE 754 defines to the last bit, so the results do not
depend on the processor, the system or the options of the build. The tests hold
them to a hash. The sign and the payload of a NaN are not promised, nor x86
without SSE2, nor that a new version gives the bits of the one before. There is
no `unsafe`.

## Build

The functions use the fused multiply and add. On x86-64 the build must be told
that the processor has it (Haswell, 2013, on): `-C target-cpu=x86-64-v3` or
`-C target-feature=+fma`. Without it the bits are the same, computed in software,
and all but `pow` are slower than those of `libm` (`exp` 8 ns, `log` 10 ns).

## Measurements

`cargo bench -p ulp` with `-C target-cpu=x86-64-v3`, Windows 11, Ryzen 7
9800X3D, Rust 1.94: nanoseconds a call. The error is the largest found, in units
in the last place, over 60 000 to 240 000 numbers against mpmath at 140 bits.

| Function | ulp ns | libm ns | std ns | ulp error | libm error |
| --- | --- | --- | --- | --- | --- |
| `exp` | 1.23 | 4.57 | 1.81 | 0.504 | 0.844 |
| `expm1` | 1.97 | 6.68 | 3.17 | 0.773 | 0.810 |
| `log` | 1.68 | 3.73 | 2.60 | 0.514 | 0.776 |
| `log1p` | 2.04 | 3.84 | 3.61 | 0.517 | 0.773 |
| `pow` | 5.49 | 23.48 | 8.37 | 0.504 | 0.800 |
| `cbrt` | 3.90 | 16.06 | 8.93 | 0.500 | 0.500 |
| `debye` | 1.91 | | | | |
| `ln_i0_scaled` | 6.14 | | | | |

## License

MIT or Apache-2.0, at your option; the port of Arm's routines owes the notice in
[NOTICE](NOTICE).
