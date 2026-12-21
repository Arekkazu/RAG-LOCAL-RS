use chunk::chunk;
use sha2::{Digest, Sha256};

#[derive(Debug)]
pub struct Chunk {
    pub headings: String,
    pub text: String,
}

/// Lee el archivo y devuelve su texto y el SHA-256 en hex, para saber si cambió antes de partirlo.
pub fn read_md(file_path: &str) -> std::io::Result<(String, String)> {
    let text = std::fs::read_to_string(file_path)?;
    let hash = Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok((text, hash))
}

pub fn chunk_text(text: &str, chunk_size: usize) -> Vec<Chunk> {
    let mut chunks = Vec::new();

    for (headings, body) in sections(text) {
        if body
            .lines()
            .all(|l| l.trim().is_empty() || heading(l).is_some())
        {
            continue;
        }

        if body.len() <= chunk_size {
            chunks.push(Chunk {
                headings,
                text: body,
            });
            continue;
        }

        let pieces = chunk(body.as_bytes())
            .size(chunk_size)
            .patterns(&["\n\n"])
            .delimiters(b"\n.?!");
        for piece in pieces {
            chunks.push(Chunk {
                headings: headings.clone(),
                text: String::from_utf8_lossy(piece).into_owned(),
            });
        }
    }

    chunks
}

fn sections(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut body = String::new();
    let mut in_code = false;

    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            in_code = !in_code;
        }

        let found = if in_code { None } else { heading(line) };
        if let Some((level, title)) = found {
            out.push((path(&stack), std::mem::take(&mut body)));
            stack.retain(|(l, _)| *l < level);
            stack.push((level, title.to_string()));
        }

        body.push_str(line);
        body.push('\n');
    }

    out.push((path(&stack), body));
    out
}

fn heading(line: &str) -> Option<(usize, &str)> {
    let level = line.bytes().take_while(|&b| b == b'#').count();
    let title = line[level..].strip_prefix(' ')?;
    (1..=6).contains(&level).then(|| (level, title.trim()))
}

fn path(stack: &[(usize, String)]) -> String {
    stack
        .iter()
        .map(|(_, t)| t.as_str())
        .collect::<Vec<_>>()
        .join(" / ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parte_por_encabezados() {
        let md =
            "# Doc\nintro\n## A\ntexto a\n```sh\n# no es título\n```\n## B\n### B1\ntexto b1\n";
        let chunks = chunk_text(md, 1000);
        let rutas: Vec<&str> = chunks.iter().map(|c| c.headings.as_str()).collect();

        assert_eq!(rutas, ["Doc", "Doc / A", "Doc / B / B1"]);
        assert!(chunks[1].text.contains("# no es título"));
        assert!(chunks[2].text.starts_with("### B1"));
    }

    #[test]
    fn subdivide_secciones_largas() {
        let md = format!("# Doc\n{}", "una oración.\n".repeat(100));
        let chunks = chunk_text(&md, 200);

        assert!(chunks.len() > 1);
        assert!(
            chunks
                .iter()
                .all(|c| c.headings == "Doc" && c.text.len() <= 200)
        );
    }
}
