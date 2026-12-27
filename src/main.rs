mod chunker;
mod db;
mod ollama;
mod tui;

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use ollama::ollamfn::{Message, ToolCall, ToolFunction};
use tokio_postgres::Client;
use walkdir::WalkDir;

const MODEL_EMBEDDING: &str = "nomic-embed-text-v2-moe";
const MODEL_CHAT: &str = "qwen3.5:2b-q4_K_M";
const MAX_DISTANCE: f64 = 0.7;
const SEARCH_ROUNDS: usize = 2;
const USED_FRAGMENTS: &str = "(fragmentos ya usados en la respuesta)";
const SYSTEM: &str = "Eres el asistente de rag-local: conversas en español como cualquier asistente y además puedes buscar en los documentos Markdown que el usuario guardó.
Reglas:
- Saludos, agradecimientos y charla: responde normal y breve, sin buscar.
- Si preguntan qué sabes, qué información tienes o qué hay guardado: di qué documentos tienes, con la lista de Documentos guardados del final, y que también puedes responder temas generales.
- Ante cualquier otra pregunta llama primero a buscar_documentos. Escribe la consulta con el tema completo, aunque la pregunta dependa de la conversación, como \"¿qué más?\".
- Si la búsqueda trae fragmentos sobre el tema, responde solo con lo que dicen. Si la respuesta está repartida en varios fragmentos, júntala.
- Si la búsqueda no trae nada sobre el tema, responde con lo que sabes, empezando con: No está en tus documentos, pero
- Si la pregunta pide un dato, responde en una o dos oraciones. Si pide varios elementos, en una lista.
Ejemplos:
- \"hola\" → responde el saludo, sin buscar.
- \"¿qué sabes?\" → lista los documentos guardados, sin buscar.
- \"¿qué reglas tiene el pedido?\" → buscar_documentos(\"reglas del pedido\").
- \"¿qué es un webhook?\" → buscar_documentos(\"qué es un webhook\"); si no hay nada: No está en tus documentos, pero un webhook es…";

#[derive(Parser)]
#[command(about = "RAG local sobre archivos Markdown. Sin comando abre el chat")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[arg(short, long, global = true, default_value = MODEL_CHAT, help = "Modelo de chat de Ollama")]
    modelo: String,
}

#[derive(Subcommand)]
enum Command {
    #[command(about = "Guarda archivos o carpetas de .md; salta los que no cambiaron")]
    Indexar {
        #[arg(required = true)]
        rutas: Vec<PathBuf>,
    },
    #[command(about = "Muestra los archivos guardados")]
    Listar,
    #[command(about = "Quita archivos o carpetas de la base, no del disco")]
    Quitar {
        #[arg(required = true)]
        rutas: Vec<PathBuf>,
    },
    #[command(about = "Busca los fragmentos más parecidos a una pregunta")]
    Buscar {
        pregunta: String,
        #[arg(short, default_value_t = 5, value_parser = clap::value_parser!(i64).range(1..), help = "Cantidad de resultados")]
        k: i64,
    },
    #[command(about = "Responde una pregunta con un modelo local usando lo guardado")]
    Preguntar {
        pregunta: String,
        #[arg(short, default_value_t = 20, value_parser = clap::value_parser!(i64).range(1..), help = "Cantidad de fragmentos que lee el modelo")]
        k: i64,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    dotenvy::dotenv().ok();
    let url =
        std::env::var("DATABASE_URL").context("falta DATABASE_URL: copia .env.example a .env")?;
    let mut db = db::connect(&url)
        .await
        .context("no se pudo conectar a Postgres: docker compose up -d")?;
    let http = reqwest::Client::new();

    match cli.command {
        None => tui::run(db, http, cli.modelo),
        Some(Command::Indexar { rutas }) => {
            index(&mut db, &http, &rutas, |line| println!("{line}")).await
        }
        Some(Command::Listar) => list(&db).await,
        Some(Command::Quitar { rutas }) => remove(&db, &rutas).await,
        Some(Command::Buscar { pregunta, k }) => search(&db, &http, &pregunta, k).await,
        Some(Command::Preguntar { pregunta, k }) => {
            ask(&db, &http, &pregunta, k, &cli.modelo).await
        }
    }
}

async fn index(
    db: &mut Client,
    http: &reqwest::Client,
    paths: &[PathBuf],
    mut report: impl FnMut(String),
) -> Result<()> {
    let mut files = Vec::new();
    for path in paths {
        let path = path
            .canonicalize()
            .with_context(|| format!("no se pudo abrir {}", path.display()))?;
        files.extend(md_files(&path)?);
    }
    if files.is_empty() {
        bail!("no hay archivos .md en esas rutas");
    }

    let mut failed = 0;
    for file in &files {
        let path = file.to_string_lossy();
        let name = short_path(&path);
        let (text, hash) = match chunker::functions::read_md(&path) {
            Ok(read) => read,
            Err(e) => {
                report(format!("error       {name}: {e}"));
                failed += 1;
                continue;
            }
        };
        if db::document_hash(db, &path).await?.as_deref() == Some(hash.as_str()) {
            report(format!("sin cambios {name}"));
            continue;
        }

        let chunks = chunker::functions::chunk_text(&text, 1024);
        let texts = chunks
            .iter()
            .map(|c| format!("{}\n{}", c.headings, c.text))
            .collect();
        let embeddings = ollama::ollamfn::embedding_sending(http, texts, MODEL_EMBEDDING, true)
            .await
            .with_context(|| format!("Ollama no generó los embeddings de {name}"))?;
        db::save_document(db, &path, &hash, &chunks, embeddings).await?;
        report(format!("guardado    {name} ({} fragmentos)", chunks.len()));
    }

    if failed > 0 {
        bail!("{failed} archivo(s) no se pudieron leer");
    }
    Ok(())
}

async fn list(db: &Client) -> Result<()> {
    let documents = db::list_documents(db).await?;
    if documents.is_empty() {
        println!("no hay archivos guardados");
    }
    for (path, chunks) in documents {
        println!("{chunks:>5}  {}", short_path(&path));
    }
    Ok(())
}

async fn remove(db: &Client, paths: &[PathBuf]) -> Result<()> {
    for path in paths {
        let path = path.canonicalize().or_else(|_| std::path::absolute(path))?;
        let path = path.to_string_lossy();
        let removed = db::remove_documents(db, path.trim_end_matches('/')).await?;
        println!("{removed} archivo(s) quitados de {}", short_path(&path));
    }
    Ok(())
}

async fn find(db: &Client, http: &reqwest::Client, question: &str, k: i64) -> Result<Vec<db::Hit>> {
    let query = ollama::ollamfn::embedding_sending(
        http,
        vec![question.to_string()],
        MODEL_EMBEDDING,
        false,
    )
    .await
    .context("Ollama no generó el embedding de la pregunta")?
    .pop()
    .context("Ollama no devolvió ningún embedding")?;
    Ok(db::search(db, query, k).await?)
}

async fn search(db: &Client, http: &reqwest::Client, question: &str, k: i64) -> Result<()> {
    for hit in find(db, http, question, k).await? {
        let preview: String = hit.text.chars().take(80).collect();
        println!(
            "{:.3}  {}\n       {}",
            hit.distance,
            source(&hit),
            preview.replace('\n', " ")
        );
    }
    Ok(())
}

async fn ask(
    db: &Client,
    http: &reqwest::Client,
    question: &str,
    k: i64,
    model: &str,
) -> Result<()> {
    let mut history = vec![Message::new("user", question)];
    let searched = |query: &str| println!("(buscando: {query})");
    let hits = answer(db, http, &mut history, k, model, searched, |text| {
        print!("{text}");
        let _ = std::io::stdout().flush();
    })
    .await?;
    println!();
    if !hits.is_empty() {
        println!("\n{}", sources(&hits));
    }
    Ok(())
}

async fn answer(
    db: &Client,
    http: &reqwest::Client,
    history: &mut Vec<Message>,
    k: i64,
    model: &str,
    mut on_search: impl FnMut(&str),
    mut on_text: impl FnMut(&str),
) -> Result<Vec<db::Hit>> {
    let saved: Vec<String> = db::list_documents(db)
        .await?
        .into_iter()
        .map(|(path, _)| format!("- {}", short_path(&path)))
        .collect();
    let saved = if saved.is_empty() {
        "- ninguno".to_string()
    } else {
        saved.join("\n")
    };
    let mut messages = vec![Message::new(
        "system",
        format!("{SYSTEM}\nDocumentos guardados:\n{saved}"),
    )];
    messages.extend(history.iter().cloned());
    let start = messages.len();
    let mut hits = Vec::new();

    let question = history.last().map(|m| m.content.clone()).unwrap_or_default();
    let mut reply = Message::new("assistant", "");
    reply.tool_calls.push(ToolCall {
        function: ToolFunction {
            name: "buscar_documentos".to_string(),
            arguments: serde_json::json!({ "consulta": question }),
        },
    });

    let mut round = 0;
    let text = loop {
        let calls = reply.tool_calls.clone();
        messages.push(reply);
        for call in calls {
            let query = call.function.arguments["consulta"]
                .as_str()
                .unwrap_or_default();
            on_search(query);
            let mut found = find(db, http, query, k).await?;
            found.retain(|hit| hit.distance <= MAX_DISTANCE);
            messages.push(Message::new("tool", fragments(&found, hits.len())));
            hits.extend(found);
        }
        if hits.is_empty() && round == 0 {
            messages.truncate(start);
        }

        let tools = if round < SEARCH_ROUNDS {
            search_tool()
        } else {
            serde_json::json!([])
        };
        reply = ollama::ollamfn::chat_sending(http, model, &messages, &tools, &mut on_text)
            .await
            .with_context(|| format!("el modelo {model} no respondió"))?;
        if reply.tool_calls.is_empty() || round == SEARCH_ROUNDS {
            break reply.content;
        }
        round += 1;
    };

    for message in &mut messages[start..] {
        if message.role == "tool" {
            message.content = USED_FRAGMENTS.to_string();
        }
    }
    history.extend(messages.drain(start..));
    history.push(Message::new("assistant", text));
    Ok(hits)
}

fn search_tool() -> serde_json::Value {
    serde_json::json!([{
        "type": "function",
        "function": {
            "name": "buscar_documentos",
            "description": "Busca en los documentos guardados los fragmentos más parecidos a la consulta.",
            "parameters": {
                "type": "object",
                "properties": {
                    "consulta": {
                        "type": "string",
                        "description": "Qué buscar, con el tema completo.",
                    },
                },
                "required": ["consulta"],
            },
        },
    }])
}

fn sources(hits: &[db::Hit]) -> String {
    let mut files: Vec<String> = Vec::new();
    for hit in hits {
        let file = short_path(&hit.path);
        if !files.contains(&file) {
            files.push(file);
        }
    }
    format!("Fuentes:\n  {}", files.join("\n  "))
}

fn fragments(hits: &[db::Hit], first: usize) -> String {
    if hits.is_empty() {
        return "Sin resultados.".to_string();
    }
    let fragments: Vec<String> = hits
        .iter()
        .enumerate()
        .map(|(n, hit)| format!("[{}] {}\n{}", first + n + 1, source(hit), hit.text))
        .collect();
    fragments.join("\n\n")
}

fn source(hit: &db::Hit) -> String {
    format!("{}#{}", short_path(&hit.path), hit.headings)
}

fn short_path(path: &str) -> String {
    let path = Path::new(path);
    std::env::current_dir()
        .ok()
        .and_then(|dir| path.strip_prefix(dir).ok())
        .filter(|short| !short.as_os_str().is_empty())
        .unwrap_or(path)
        .display()
        .to_string()
}

fn md_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut files = Vec::new();
    let entries = WalkDir::new(path)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !e.file_name().to_string_lossy().starts_with('.'));
    for entry in entries {
        let entry = entry?;
        let is_md = entry
            .path()
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
        if entry.file_type().is_file() && is_md {
            files.push(entry.into_path());
        }
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encuentra_solo_md_visibles() {
        let dir = std::env::temp_dir().join(format!("rag-local-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::create_dir_all(dir.join(".oculta")).unwrap();
        for file in ["a.md", "nota.txt", "sub/b.MD", ".oculta/c.md"] {
            std::fs::write(dir.join(file), "x").unwrap();
        }

        let carpeta = md_files(&dir).unwrap();
        let archivo = md_files(&dir.join("nota.txt")).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        assert_eq!(carpeta, [dir.join("a.md"), dir.join("sub/b.MD")]);
        assert_eq!(archivo, [dir.join("nota.txt")]);
    }

    #[test]
    fn numera_los_fragmentos_y_acorta_la_ruta() {
        let hit = |path: String, text: &str| db::Hit {
            path,
            headings: "Doc / A".into(),
            text: text.into(),
            distance: 0.1,
        };
        let local = std::env::current_dir().unwrap().join("docs/a.md");
        let hits = [
            hit(local.to_string_lossy().into_owned(), "uno"),
            hit("/otra/b.md".into(), "dos"),
            hit(local.to_string_lossy().into_owned(), "tres"),
        ];

        assert_eq!(
            fragments(&hits[..2], 0),
            "[1] docs/a.md#Doc / A\nuno\n\n[2] /otra/b.md#Doc / A\ndos"
        );
        assert!(fragments(&hits[1..], 2).starts_with("[3] /otra/b.md"));
        assert_eq!(fragments(&[], 0), "Sin resultados.");
        assert_eq!(sources(&hits), "Fuentes:\n  docs/a.md\n  /otra/b.md");
    }
}
