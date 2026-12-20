mod chunker;
mod ollama;

const MODEL_EMBEDDING: &str = "nomic-embed-text-v2-moe";
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = reqwest::Client::new();
    let (text, hash) = chunker::functions::read_md("README.md")?;
    println!("hash: {hash}");
    let chunks = chunker::functions::chunk_text(&text, 1024);
    let texts: Vec<String> = chunks
        .iter()
        .map(|c| format!("{}\n{}", c.headings, c.text))
        .collect();
    let embeddings = ollama::ollamfn::embedding_sending(&client, texts, MODEL_EMBEDDING).await?;
    println!("{} embeddings generados", embeddings.len());
    Ok(())
}
