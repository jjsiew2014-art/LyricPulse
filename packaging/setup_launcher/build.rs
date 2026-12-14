use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let rc_path = manifest_dir.join("setup.rc");
    let ico_path = manifest_dir.parent().unwrap().join("LyricPulse.ico");

    println!("cargo:rerun-if-changed={}", rc_path.display());
    println!("cargo:rerun-if-changed={}", ico_path.display());

    let res_obj = out_dir.join("setup_res.o");
    let status = Command::new("windres")
        .current_dir(&manifest_dir)
        .arg(rc_path.to_str().unwrap())
        .arg("-O")
        .arg("coff")
        .arg("-o")
        .arg(res_obj.to_str().unwrap())
        .status()
        .expect("Failed to execute windres");

    if !status.success() {
        panic!("windres failed with status {status}");
    }

    println!("cargo:rustc-link-arg={}", res_obj.display());
}
