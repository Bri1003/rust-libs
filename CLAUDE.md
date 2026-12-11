# rust-libs

Progetto personale (modalità «personale»). Il repo GitHub è pubblico.

- Release di una crate: versione nel suo `Cargo.toml` (e `Cargo.lock`), tag nel
  README di radice, numeri nel README della crate rimisurati con
  `cargo bench -p <crate>`, tag git `<crate>-vX.Y.Z`.
- Modifiche a `unsafe` o ai lock di `hold`: anche Miri (target Linux,
  `-Zmiri-permissive-provenance -Zmiri-ignore-leaks`), che la CI non esegue.
