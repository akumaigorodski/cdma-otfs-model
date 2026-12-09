use nalgebra::{Complex, Matrix4, Vector4};
use std::f64::consts::PI;
use std::fmt;

// OTFS as 2D CDMA on an N x M Time-Frequency grid:
//   - 1D CDMA spreads each symbol across 1 axis (a vector of chips) using 1D orthogonal codes.
//   - OTFS spreads each Delay-Doppler symbol across BOTH Time and Frequency (a 2D matrix)
//     using 2D orthogonal complex-exponential spreading codes.
//
// Explicit signal-processing state machine:
//
//   DelayDoppler ── spread_2d (ISFFT) -> TransmittedTf ── through(Channel) -> ReceivedTf ── despread_2d (SFFT) -> Decoded

const N: usize = 4; // Time slots (rows) / Doppler bins
const M: usize = 4; // Frequency subcarriers (cols) / Delay bins

#[derive(Clone, Copy, PartialEq, Eq)]
struct Bin {
    doppler: usize,
    delay: usize,
}

impl Bin {
    fn shifted(self, by: Bin) -> Self {
        Self {
            doppler: (self.doppler + by.doppler) % N,
            delay: (self.delay + by.delay) % M,
        }
    }
}

fn all_bins() -> impl Iterator<Item = Bin> {
    (0..N).flat_map(|doppler| (0..M).map(move |delay| Bin { doppler, delay }))
}

/// Builds the 2D orthogonal spreading code (N x M Time-Frequency matrix) for a
/// Delay-Doppler bin as the outer product of two 1D orthogonal Fourier codes:
///   - `time_code[n] = exp(+j * 2*pi * n * k / N) / sqrt(N)`  (spreads Doppler `k` across Time)
///   - `freq_code[m] = exp(-j * 2*pi * m * l / M) / sqrt(M)`  (spreads Delay   `l` across Frequency)
///
/// Entry `(n, m)` is `exp(j * 2*pi * (n*k/N - m*l/M)) / sqrt(N*M)` — the ISFFT basis.
fn spreading_code_2d(bin: Bin) -> Matrix4<Complex<f64>> {
    let time_code = Vector4::from_fn(|n, _| {
        let phase = 2.0 * PI * (n * bin.doppler) as f64 / N as f64;
        Complex::from_polar(1.0 / (N as f64).sqrt(), phase)
    });
    let freq_code = Vector4::from_fn(|m, _| {
        let phase = -2.0 * PI * (m * bin.delay) as f64 / M as f64;
        Complex::from_polar(1.0 / (M as f64).sqrt(), phase)
    });

    time_code * freq_code.transpose()
}

fn fmt_complex(z: Complex<f64>) -> String {
    let snap = |x: f64| if x.abs() < 1e-9 { 0.0 } else { x };
    let text = match (snap(z.re), snap(z.im)) {
        (0.0, 0.0) => "0".to_string(),
        (re, 0.0) => format!("{re:+.2}"),
        (0.0, im) => format!("{im:+.2}j"),
        (re, im) => format!("{re:+.2}{im:+.2}j"),
    };
    format!("{text:>11}")
}

fn fmt_grid(grid: &Matrix4<Complex<f64>>, row_axis: &str, col_axis: &str) -> String {
    let header = (0..M)
        .map(|c| format!("{:>11}", format!("{col_axis}={c}")))
        .collect::<Vec<_>>()
        .join(" ");
    let rows = (0..N)
        .map(|r| {
            let cells = (0..M)
                .map(|c| fmt_complex(grid[(r, c)]))
                .collect::<Vec<_>>()
                .join(" ");
            format!("  {row_axis}={r} {cells}")
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("      {header}\n{rows}")
}

#[derive(Clone, Copy)]
enum Channel {
    Ideal,
    /// Single-path ideal integer Delay-Doppler shift: multiplies the TF grid
    /// elementwise by `exp(j * 2*pi * (n*k_shift/N - m*l_shift/M))`.
    Shift(Bin),
}

#[derive(Clone, Copy)]
struct DelayDoppler(Matrix4<Complex<f64>>);

#[derive(Clone, Copy)]
struct TransmittedTf(Matrix4<Complex<f64>>);

#[derive(Clone, Copy)]
struct ReceivedTf(Matrix4<Complex<f64>>);

#[derive(Clone, Copy)]
struct Decoded(Matrix4<Complex<f64>>);

impl fmt::Display for DelayDoppler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", fmt_grid(&self.0, "k", "l"))
    }
}

impl fmt::Display for TransmittedTf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", fmt_grid(&self.0, "n", "m"))
    }
}

impl fmt::Display for ReceivedTf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", fmt_grid(&self.0, "n", "m"))
    }
}

impl fmt::Display for Decoded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", fmt_grid(&self.0, "k", "l"))
    }
}

impl DelayDoppler {
    fn from_symbols(symbols: &[(Bin, f64)]) -> Self {
        Self(Matrix4::from_fn(|doppler, delay| {
            symbols
                .iter()
                .find(|(b, _)| *b == Bin { doppler, delay })
                .map_or(Complex::from(0.0), |&(_, bit)| Complex::from(bit))
        }))
    }

    /// TX (ISFFT): spread each Delay-Doppler symbol across the entire 2D
    /// Time-Frequency grid with its orthogonal 2D code, then superpose (sum).
    fn spread_2d(self) -> TransmittedTf {
        let grid = all_bins()
            .map(|bin| spreading_code_2d(bin) * self.0[(bin.doppler, bin.delay)])
            .fold(Matrix4::zeros(), |acc, spread| acc + spread);
        TransmittedTf(grid)
    }
}

impl TransmittedTf {
    /// Applies the Time-Frequency channel. For `Channel::Shift`, multiplying
    /// Fourier exponentials adds their indices, so every 2D code shifts cyclically
    /// by `shift` while staying mutually orthogonal.
    fn through(self, channel: Channel) -> ReceivedTf {
        let rx = match channel {
            Channel::Ideal => self.0,
            Channel::Shift(shift) => {
                let scale = Complex::from(((N * M) as f64).sqrt());
                self.0.component_mul(&(spreading_code_2d(shift) * scale))
            }
        };
        ReceivedTf(rx)
    }
}

impl ReceivedTf {
    /// RX (SFFT): despread every Delay-Doppler bin via 2D conjugate inner product
    /// with its spreading code, eliminating all other symbols by orthogonality.
    fn despread_2d(self) -> Decoded {
        let grid = Matrix4::from_fn(|doppler, delay| {
            spreading_code_2d(Bin { doppler, delay }).dotc(&self.0)
        });
        Decoded(grid)
    }
}

impl Decoded {
    fn matches(self, expected: DelayDoppler) -> bool {
        (self.0 - expected.0).norm() < 1e-12
    }

    fn decide_bpsk(self, bin: Bin) -> f64 {
        if self.0[(bin.doppler, bin.delay)].re >= 0.0 { 1.0 } else { -1.0 }
    }
}

pub fn otfs_as_2d_cdma() {
    println!("=== OTFS as 2D CDMA ({N}x{M} Time-Frequency grid, Fourier 2D codes) ===");

    // 1. All N*M = 16 2D spreading codes form an orthonormal basis on the Time-Frequency grid
    assert!(all_bins().all(|a| {
        all_bins().all(|b| {
            let expected = if a == b { 1.0 } else { 0.0 };
            (spreading_code_2d(a).dotc(&spreading_code_2d(b)) - Complex::from(expected)).norm()
                < 1e-12
        })
    }));

    // 2. Three 1-bit BPSK symbols at distinct Delay-Doppler bins (like 3 CDMA "users")
    let symbols = [
        (Bin { doppler: 0, delay: 1 },  1.0),
        (Bin { doppler: 1, delay: 2 }, -1.0),
        (Bin { doppler: 3, delay: 1 },  1.0),
    ];
    let tx = DelayDoppler::from_symbols(&symbols);
    println!("TX Delay-Doppler grid (rows = Doppler k, cols = Delay l):\n{tx}");

    let sample_bin = symbols[1].0;
    println!(
        "\nSample 2D spreading code for bin (k={}, l={}) (rows = Time n, cols = Freq m):\n{}",
        sample_bin.doppler,
        sample_bin.delay,
        fmt_grid(&spreading_code_2d(sample_bin), "n", "m"),
    );

    // 3. Ideal channel: DelayDoppler -> TransmittedTf (ISFFT) -> ReceivedTf -> Decoded (SFFT)
    let tx_tf = tx.spread_2d();
    println!("\nTX Time-Frequency superposition / ISFFT (rows = Time n, cols = Freq m):\n{tx_tf}");

    let rx = tx_tf.through(Channel::Ideal).despread_2d();
    println!("\nRX Decoded Delay-Doppler grid / SFFT (ideal channel):\n{rx}");
    assert!(rx.matches(tx));
    assert!(symbols.iter().all(|&(bin, bit)| rx.decide_bpsk(bin) == bit));

    // 4. Ideal integer Delay-Doppler channel:
    //    Why OTFS uses *Fourier* 2D codes (instead of Walsh-Hadamard) —
    //    a path shift (doppler, delay) cyclically shifts every symbol's bin without
    //    breaking orthogonality or mixing symbols.
    let shift = Bin { doppler: 1, delay: 1 };
    let rx_shifted = tx_tf.through(Channel::Shift(shift)).despread_2d();
    println!(
        "\nRX Decoded Delay-Doppler grid / SFFT (after channel shift k=+{}, l=+{}):\n{rx_shifted}",
        shift.doppler, shift.delay,
    );

    let expected_shifted = DelayDoppler::from_symbols(
        &symbols.map(|(bin, bit)| (bin.shifted(shift), bit)),
    );
    assert!(rx_shifted.matches(expected_shifted));
    assert!(symbols
        .iter()
        .all(|&(bin, bit)| rx_shifted.decide_bpsk(bin.shifted(shift)) == bit));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dft_matrix() -> Matrix4<Complex<f64>> {
        Matrix4::from_fn(|r, c| {
            let phase = -2.0 * PI * (r * c) as f64 / N as f64;
            Complex::from_polar(1.0 / (N as f64).sqrt(), phase)
        })
    }

    #[test]
    fn spreading_and_despreading_equal_matrix_isfft_and_sfft() {
        // Use complex symbols to also verify conjugate direction of `dotc`
        let dd = Matrix4::from_fn(|k, l| Complex::new((k + 1) as f64, -((l + 1) as f64)));
        let f = dft_matrix();

        let tf_cdma = DelayDoppler(dd).spread_2d();
        let tf_isfft = f.adjoint() * dd * f;
        assert!((tf_cdma.0 - tf_isfft).norm() < 1e-12);

        let rx_cdma = tf_cdma.through(Channel::Ideal).despread_2d();
        let rx_sfft = f * tf_isfft * f.adjoint();
        assert!((rx_cdma.0 - rx_sfft).norm() < 1e-12);
        assert!(rx_cdma.matches(DelayDoppler(dd)));
    }

    #[test]
    fn otfs_2d_cdma_example_runs() {
        otfs_as_2d_cdma();
    }
}
