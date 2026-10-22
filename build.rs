fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Tell cargo to re-run if proto file changes
    println!("cargo:rerun-if-changed=backend.proto");

    let out_dir = std::env::var("OUT_DIR")?;

    // Generate code from proto file
    tonic_build::configure()
        .build_client(true)
        .build_server(true)
        .out_dir(&out_dir)
        .compile_protos(&["backend.proto"], &["."])?;

    // Re-run if Cargo.toml changes (for dependency version bumps)
    println!("cargo:rerun-if-changed=Cargo.toml");

    Ok(())
}
