use pgvector::Vector;
use tokio_postgres::{Client, NoTls};

use crate::chunker::functions::Chunk;

const SCHEMA: &str = "
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
    id   BIGSERIAL PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    headings    TEXT NOT NULL,
    text        TEXT NOT NULL,
    embedding   VECTOR(768) NOT NULL
);
";

pub struct Hit {
    pub path: String,
    pub headings: String,
    pub text: String,
    pub distance: f64,
}

pub async fn connect(url: &str) -> Result<Client, tokio_postgres::Error> {
    let (client, conn) = tokio_postgres::connect(url, NoTls).await?;
    tokio::spawn(async move {
        if let Err(e) = conn.await {
            eprintln!("postgres: {e}");
        }
    });
    client.batch_execute(SCHEMA).await?;
    Ok(client)
}

pub async fn save_document(
    client: &mut Client,
    path: &str,
    hash: &str,
    chunks: &[Chunk],
    embeddings: Vec<Vec<f32>>,
) -> Result<(), tokio_postgres::Error> {
    assert_eq!(chunks.len(), embeddings.len(), "un embedding por chunk");

    let tx = client.transaction().await?;
    let id: i64 = tx
        .query_one(
            "INSERT INTO documents (path, hash) VALUES ($1, $2)
             ON CONFLICT (path) DO UPDATE SET hash = EXCLUDED.hash
             RETURNING id",
            &[&path, &hash],
        )
        .await?
        .get(0);
    tx.execute("DELETE FROM chunks WHERE document_id = $1", &[&id])
        .await?;

    let insert = tx
        .prepare(
            "INSERT INTO chunks (document_id, headings, text, embedding) VALUES ($1, $2, $3, $4)",
        )
        .await?;
    for (chunk, embedding) in chunks.iter().zip(embeddings) {
        tx.execute(
            &insert,
            &[&id, &chunk.headings, &chunk.text, &Vector::from(embedding)],
        )
        .await?;
    }
    tx.commit().await
}

pub async fn search(
    client: &Client,
    embedding: Vec<f32>,
    k: i64,
) -> Result<Vec<Hit>, tokio_postgres::Error> {
    let rows = client
        .query(
            "SELECT d.path, c.headings, c.text, c.embedding <=> $1 AS distance
             FROM chunks c JOIN documents d ON d.id = c.document_id
             ORDER BY distance
             LIMIT $2",
            &[&Vector::from(embedding), &k],
        )
        .await?;
    Ok(rows
        .iter()
        .map(|r| Hit {
            path: r.get(0),
            headings: r.get(1),
            text: r.get(2),
            distance: r.get(3),
        })
        .collect())
}

pub async fn document_hash(
    client: &Client,
    path: &str,
) -> Result<Option<String>, tokio_postgres::Error> {
    let row = client
        .query_opt("SELECT hash FROM documents WHERE path = $1", &[&path])
        .await?;
    Ok(row.map(|r| r.get(0)))
}

pub async fn list_documents(client: &Client) -> Result<Vec<(String, i64)>, tokio_postgres::Error> {
    let rows = client
        .query(
            "SELECT d.path, count(c.id)
             FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
             GROUP BY d.id
             ORDER BY d.path",
            &[],
        )
        .await?;
    Ok(rows.iter().map(|r| (r.get(0), r.get(1))).collect())
}

pub async fn remove_documents(client: &Client, path: &str) -> Result<u64, tokio_postgres::Error> {
    client
        .execute(
            "DELETE FROM documents WHERE path = $1 OR starts_with(path, $1 || '/')",
            &[&path],
        )
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eje(i: usize) -> Vec<f32> {
        let mut v = vec![0.0; 768];
        v[i] = 1.0;
        v
    }

    #[tokio::test]
    #[ignore = "necesita Postgres: docker compose up -d"]
    async fn guarda_y_devuelve_el_chunk_mas_cercano() {
        dotenvy::dotenv().ok();
        let mut db = connect(&std::env::var("DATABASE_URL").unwrap())
            .await
            .unwrap();
        let path = "test/prueba.md";
        let chunks = [
            Chunk {
                headings: "T / A".into(),
                text: "a".into(),
            },
            Chunk {
                headings: "T / B".into(),
                text: "b".into(),
            },
        ];

        save_document(&mut db, path, "h1", &chunks, vec![eje(0), eje(1)])
            .await
            .unwrap();
        save_document(&mut db, path, "h2", &chunks, vec![eje(0), eje(1)])
            .await
            .unwrap();

        let total: i64 = db
            .query_one(
                "SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id WHERE d.path = $1",
                &[&path],
            )
            .await
            .unwrap()
            .get(0);
        let hits = search(&db, eje(1), 1).await.unwrap();
        db.execute("DELETE FROM documents WHERE path = $1", &[&path])
            .await
            .unwrap();

        assert_eq!(total, 2);
        assert_eq!(hits[0].headings, "T / B");
        assert!(hits[0].distance < 1e-6);
    }

    #[tokio::test]
    #[ignore = "necesita Postgres: docker compose up -d"]
    async fn quita_archivo_o_carpeta_sin_tocar_vecinos() {
        dotenvy::dotenv().ok();
        let mut db = connect(&std::env::var("DATABASE_URL").unwrap())
            .await
            .unwrap();
        for path in [
            "test-quitar/a.md",
            "test-quitar/sub/b.md",
            "test-quitar-no/c.md",
        ] {
            save_document(&mut db, path, "h", &[], vec![])
                .await
                .unwrap();
        }

        let carpeta = remove_documents(&db, "test-quitar").await.unwrap();
        let vecino = document_hash(&db, "test-quitar-no/c.md").await.unwrap();
        let archivo = remove_documents(&db, "test-quitar-no/c.md").await.unwrap();

        assert_eq!(carpeta, 2);
        assert_eq!(vecino.as_deref(), Some("h"));
        assert_eq!(archivo, 1);
    }
}
