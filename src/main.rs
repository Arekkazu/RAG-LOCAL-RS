mod chunker;
mod db;
mod ollama;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use tokio_postgres::Client;
use walkdir::WalkDir;

const MODEL_EMBEDDING: &str = "nomic-embed-text-v2-moe";

#[derive(Parser)]
#[command(about = "RAG local sobre archivos Markdown")]
struct Cli {
    #[command(subcommand)]
    command: Command,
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
        Command::Indexar { rutas } => index(&mut db, &http, &rutas).await,
        Command::Listar => list(&db).await,
        Command::Quitar { rutas } => remove(&db, &rutas).await,
        Command::Buscar { pregunta, k } => search(&db, &http, pregunta, k).await,
    }
}

async fn index(db: &mut Client, http: &reqwest::Client, paths: &[PathBuf]) -> Result<()> {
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
        let (text, hash) = match chunker::functions::read_md(&path) {
            Ok(read) => read,
            Err(e) => {
                eprintln!("error       {path}: {e}");
                failed += 1;
                continue;
            }
        };
        if db::document_hash(db, &path).await?.as_deref() == Some(hash.as_str()) {
            println!("sin cambios {path}");
            continue;
        }

        let chunks = chunker::functions::chunk_text(&text, 1024);
        let texts = chunks
            .iter()
            .map(|c| format!("{}\n{}", c.headings, c.text))
            .collect();
        let embeddings = ollama::ollamfn::embedding_sending(http, texts, MODEL_EMBEDDING)
            .await
            .with_context(|| format!("Ollama no generó los embeddings de {path}"))?;
        db::save_document(db, &path, &hash, &chunks, embeddings).await?;
        println!("guardado    {path} ({} fragmentos)", chunks.len());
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
        println!("{chunks:>5}  {path}");
    }
    Ok(())
}

async fn remove(db: &Client, paths: &[PathBuf]) -> Result<()> {
    for path in paths {
        let path = path.canonicalize().or_else(|_| std::path::absolute(path))?;
        let path = path.to_string_lossy();
        let removed = db::remove_documents(db, path.trim_end_matches('/')).await?;
        println!("{removed} archivo(s) quitados de {path}");
    }
    Ok(())
}

async fn search(db: &Client, http: &reqwest::Client, question: String, k: i64) -> Result<()> {
    let query = ollama::ollamfn::embedding_sending(http, vec![question], MODEL_EMBEDDING)
        .await
        .context("Ollama no generó el embedding de la pregunta")?
        .pop()
        .context("Ollama no devolvió ningún embedding")?;
    for hit in db::search(db, query, k).await? {
        let preview: String = hit.text.chars().take(80).collect();
        println!(
            "{:.3}  {}#{}\n       {}",
            hit.distance,
            hit.path,
            hit.headings,
            preview.replace('\n', " ")
        );
    }
    Ok(())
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
}
