mod otfs;

use nalgebra::DVector;
use nalgebra::Vector4;

fn main() {
    cdma_1d();
    println!();
    otfs::otfs_as_2d_cdma();
}

fn fmt_vec(v: &[f64]) -> String {
    let items: Vec<String> = v.iter().map(|x| format!("{x:+3.0}")).collect();
    format!("[{} ]", items.join(", "))
}

fn cdma_1d() {
    println!("=== 1D CDMA (4 chips, Walsh-Hadamard codes) ===");

    // Walsh-Hadamard orthogonal spreading codes
    let code_user1 = Vector4::new(1.0,  1.0,  1.0,  1.0);
    let code_user2 = Vector4::new(1.0, -1.0,  1.0, -1.0);
    let code_user3 = Vector4::new(1.0,  1.0, -1.0, -1.0);

    // 1-bit user data
    let data_user1 =  1.0;
    let data_user2 = -1.0;
    let data_user3 =  1.0;

    // TX send

    // each user spreads their data before sending, more bandwidth is needed now
    // this is why CDMA is a essentially a frequency-spreading technique
    let signal_user1 = code_user1 * data_user1;
    let signal_user2 = code_user2 * data_user2;
    let signal_user3 = code_user3 * data_user3;

    println!("TX spread (code * bit):");
    println!("  User 1: bit = {:+2.0}, code = {} -> {}", data_user1, fmt_vec(code_user1.as_slice()), fmt_vec(signal_user1.as_slice()));
    println!("  User 2: bit = {:+2.0}, code = {} -> {}", data_user2, fmt_vec(code_user2.as_slice()), fmt_vec(signal_user2.as_slice()));
    println!("  User 3: bit = {:+2.0}, code = {} -> {}", data_user3, fmt_vec(code_user3.as_slice()), fmt_vec(signal_user3.as_slice()));

    // RX receive

    // received signal is a superposition (vector sum) of all individual user signals
    let received_signal = DVector::<f64>::zeros(4) + signal_user1 + signal_user2 + signal_user3;
    println!("\nRX superposition (sum of spread signals):\n  {}", fmt_vec(received_signal.as_slice()));

    // RX decode, decide

    // leveraging orthogonality
    // spreading code eliminates everthing but related user data
    let decoded_user1 = received_signal.dot(&code_user1);
    let decoded_user2 = received_signal.dot(&code_user2);
    let decoded_user3 = received_signal.dot(&code_user3);

    // making a decision at receiver
    let data_out_user1 = if decoded_user1 >= 0.0 { 1.0 } else { -1.0 };
    let data_out_user2 = if decoded_user2 >= 0.0 { 1.0 } else { -1.0 };
    let data_out_user3 = if decoded_user3 >= 0.0 { 1.0 } else { -1.0 };

    println!("\nRX despread (dot product -> BPSK decision):");
    println!("  User 1: dot = {decoded_user1:+3.0} -> bit = {data_out_user1:+2.0}");
    println!("  User 2: dot = {decoded_user2:+3.0} -> bit = {data_out_user2:+2.0}");
    println!("  User 3: dot = {decoded_user3:+3.0} -> bit = {data_out_user3:+2.0}");

    assert!(data_user1 == data_out_user1);
    assert!(data_user2 == data_out_user2);
    assert!(data_user3 == data_out_user3);
}
