mod chunker;

fn main() {
    match chunker::functions::chunk_md("README.md", 1024) {
        Ok(chunks) => println!("{} chunks, {:?}", chunks.len(), chunks[0].text),
        Err(e) => eprintln!("No pude leer el archivo: {e}"),
    }
}
