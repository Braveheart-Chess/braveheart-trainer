use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};

fn main() {
    // Build the checker from the approved bytes. Never copy a file into
    // the build before checking the digest supplied by the verifier owner.
    println!("cargo:rerun-if-env-changed=BRAVEHEART_INSPECTION_REFERENCE");
    println!("cargo:rerun-if-env-changed=BRAVEHEART_INSPECTION_SHA256");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("reference.bin");
    match (
        env::var_os("BRAVEHEART_INSPECTION_REFERENCE"),
        env::var_os("BRAVEHEART_INSPECTION_SHA256"),
    ) {
        (Some(file), Some(pin)) => {
            let path = PathBuf::from(file);
            assert!(path.is_absolute() && path.symlink_metadata().unwrap().is_file());
            assert!(path.metadata().unwrap().len() <= 12 << 20);
            println!("cargo:rerun-if-changed={}", path.display());
            let data = fs::read(path).unwrap();
            let actual: String = Sha256::digest(&data)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(
                pin.to_str(),
                Some(actual.as_str()),
                "inspection reference digest mismatch"
            );
            fs::write(out, data).unwrap();
        }
        (None, None) => fs::write(out, []).unwrap(),
        _ => panic!("supply both an inspection reference and its independent SHA-256"),
    }
}
