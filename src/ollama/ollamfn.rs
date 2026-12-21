use reqwest::{Client, Error};

#[derive(Debug, serde::Serialize)]
struct EmbeddingRequest {
    pub input: Vec<String>,
    pub model: String,
}
#[derive(serde::Deserialize)]
struct OllamaEmbedResponse {
    embeddings: Vec<Vec<f32>>,
}
const LLAMA_API_URL: &str = "http://localhost:11434/api/embed";

pub async fn embedding_sending(
    client: &Client,
    chunks: Vec<String>,
    model_embedding: &str,
) -> Result<Vec<Vec<f32>>, Error> {
    let payload = EmbeddingRequest {
        input: chunks,
        model: model_embedding.to_string(),
    };

    let response = client
        .post(LLAMA_API_URL)
        .json(&payload)
        .send()
        .await?
        .error_for_status()?;

    let body: OllamaEmbedResponse = response.json().await?;
    Ok(body.embeddings)
}
