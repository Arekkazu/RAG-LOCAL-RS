use anyhow::{Context, bail};
use reqwest::{Client, Error};
use serde_json::json;

#[derive(Debug, serde::Serialize)]
struct EmbeddingRequest {
    pub input: Vec<String>,
    pub model: String,
    pub options: serde_json::Value,
}
#[derive(serde::Deserialize)]
struct OllamaEmbedResponse {
    embeddings: Vec<Vec<f32>>,
}
#[derive(serde::Deserialize)]
struct ChatPart {
    message: Option<Message>,
    #[serde(default)]
    done: bool,
    error: Option<String>,
}
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Message {
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
}
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ToolCall {
    pub function: ToolFunction,
}
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ToolFunction {
    pub name: String,
    pub arguments: serde_json::Value,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.to_string(),
            content: content.into(),
            tool_calls: Vec::new(),
        }
    }
}
const LLAMA_API_URL: &str = "http://localhost:11434/api/embed";
const LLAMA_CHAT_URL: &str = "http://localhost:11434/api/chat";

pub async fn embedding_sending(
    client: &Client,
    chunks: Vec<String>,
    model_embedding: &str,
    use_gpu: bool,
) -> Result<Vec<Vec<f32>>, Error> {
    let payload = EmbeddingRequest {
        input: chunks,
        model: model_embedding.to_string(),
        options: json!({ "num_gpu": if use_gpu { 99 } else { 0 } }),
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

pub async fn chat_sending(
    client: &Client,
    model: &str,
    messages: &[Message],
    tools: &serde_json::Value,
    mut on_text: impl FnMut(&str),
) -> anyhow::Result<Message> {
    let mut response = client
        .post(LLAMA_CHAT_URL)
        .json(&json!({
            "model": model,
            "think": false,
            "options": { "temperature": 0, "num_ctx": 65536 },
            "tools": tools,
            "messages": messages,
        }))
        .send()
        .await?
        .error_for_status()
        .with_context(|| format!("si no tienes el modelo: ollama pull {model}"))?;

    let mut reply = Message::new("assistant", "");
    let mut buffer = Vec::new();
    while let Some(bytes) = response.chunk().await? {
        buffer.extend_from_slice(&bytes);
        while let Some(end) = buffer.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buffer.drain(..=end).collect();
            let (part, done) = read_part(&line)?;
            if !part.content.is_empty() {
                on_text(&part.content);
            }
            reply.content.push_str(&part.content);
            reply.tool_calls.extend(part.tool_calls);
            if done {
                return Ok(reply);
            }
        }
    }
    bail!("Ollama cortó la respuesta antes de terminar")
}

fn read_part(line: &[u8]) -> anyhow::Result<(Message, bool)> {
    let part: ChatPart = serde_json::from_slice(line)?;
    if let Some(error) = part.error {
        bail!("Ollama: {error}");
    }
    let message = part
        .message
        .unwrap_or_else(|| Message::new("assistant", ""));
    Ok((message, part.done))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lee_texto_llamada_y_error_del_stream() {
        let texto = read_part(br#"{"message":{"role":"assistant","content":"hola"},"done":false}"#);
        let llamada = read_part(
            br#"{"message":{"role":"assistant","content":"","tool_calls":[{"id":"x","function":{"index":0,"name":"buscar_documentos","arguments":{"consulta":"reglas"}}}]},"done":true}"#,
        );
        let error = read_part(br#"{"error":"sin memoria"}"#);

        assert_eq!(texto.unwrap(), (Message::new("assistant", "hola"), false));
        let (llamada, fin) = llamada.unwrap();
        assert!(fin);
        assert_eq!(
            llamada.tool_calls[0].function.arguments["consulta"],
            "reglas"
        );
        assert!(error.unwrap_err().to_string().contains("sin memoria"));
    }
}
