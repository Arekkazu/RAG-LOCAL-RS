{ pkgs ? import <nixpkgs> { } }:

pkgs.mkShell {
  packages = with pkgs; [
    # Rust
    rustc
    cargo
    rustfmt
    clippy
    rust-analyzer

    # Para compilar crates nativos: reqwest/native-tls (openssl), rusqlite y sqlite-vec (C vía cc)
    pkg-config
    openssl
    sqlite

    # Para inspeccionar el store y probar la API de Ollama
    sqlite-interactive
    curl
    jq
  ];

  RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
  OLLAMA_HOST = "http://localhost:11434";

  # La carpeta tiene un espacio ("RAG RUST") y el linker parte "-rpath $out/lib" en dos.
  NIX_NO_SELF_RPATH = true;
}
