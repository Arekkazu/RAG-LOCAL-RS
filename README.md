# rag-local

Este repo es mi intento de construir un **RAG** (*Retrieval-Augmented Generation*) en Rust que funcione completamente en mi máquina.

La idea es sencilla: tengo una carpeta con documentos en Markdown, quiero hacerle preguntas en lenguaje natural y que me responda usando lo que dicen esos documentos, indicando de qué archivo sacó cada cosa. Todo con modelos locales en [Ollama](https://ollama.com), sin mandar nada a internet.

> Está en una etapa muy temprana: ya parte los documentos en fragmentos, genera sus embeddings, los guarda en Postgres con pgvector y busca los más parecidos a una pregunta, pero todavía no responde. Es un proyecto para aprender.

## ¿Qué es un RAG?

Un modelo de lenguaje no conoce tus documentos. Un RAG lo resuelve en dos pasos:

1. **Buscar**: dada una pregunta, encontrar los fragmentos de tus documentos que más se relacionan con ella.
2. **Generar**: pasarle esos fragmentos al modelo junto con la pregunta y pedirle que responda solo con esa información.

Para que la búsqueda entienda el *significado* y no solo palabras exactas, cada fragmento se convierte en un **embedding** (un vector de números). Las preguntas también se convierten en vectores, y se buscan los fragmentos cuyos vectores se parecen más.

## Qué quiero que haga

- Leer una carpeta de archivos `.md`.
- Partir cada archivo en fragmentos, siguiendo sus encabezados (`#`, `##`, …).
- Generar un embedding por fragmento con Ollama y guardarlo en Postgres (pgvector).
- Al volver a indexar, procesar solo los archivos que cambiaron (comparando su hash).
- Responder preguntas citando la fuente, por ejemplo `pedidos/cancelacion.md#Reglas de negocio`.
- Si no encuentra nada relevante, decir que no lo sabe en vez de inventar.

Debería servir para cualquier documentación en Markdown: apuntes, una wiki, especificaciones, notas de Obsidian… No depende del tema, solo del texto.

## Cómo pienso hacerlo

### Indexar

```
carpeta .md → leer y calcular hash → comparar con lo ya indexado
            → partir en fragmentos → embeddings (Ollama) → guardar en Postgres
```

### Preguntar

```
pregunta → embedding → buscar fragmentos parecidos en Postgres
         → armar el prompt con esos fragmentos → respuesta del modelo (Ollama) + fuentes
```

La búsqueda va a combinar dos cosas:
- **Búsqueda por vectores** (`pgvector`, distancia coseno), para encontrar fragmentos con significado parecido.
- **Búsqueda por palabras** (full-text search de Postgres), para términos exactos como códigos o nombres que los embeddings a veces pierden.

Los resultados de ambas se mezclan con *Reciprocal Rank Fusion*, que básicamente premia lo que sale bien posicionado en las dos listas.

El diseño completo, con diagramas, está en [`arquitectura-rag.md`](arquitectura-rag.md) y en [`doc/diagramas-rag/`](doc/diagramas-rag/).

## Herramientas

- **Rust**, con `tokio` y `reqwest` para hablar con Ollama.
- **Ollama** con:
  - `nomic-embed-text-v2-moe` para los embeddings (multilingüe, va mejor con español);
  - un modelo de chat pequeño (Qwen, Gemma o Llama) para las respuestas.
- **Postgres + pgvector** en Docker (`tokio-postgres` + crate `pgvector`) para guardar los fragmentos con sus vectores.
- **clap** para la línea de comandos.

## Cómo correrlo

Necesitas Rust, Docker y Ollama corriendo:

```sh
ollama pull nomic-embed-text-v2-moe
ollama pull qwen2.5:7b    # o el modelo de chat que quieras
```

Si usas Nix, el `shell.nix` trae todo lo necesario:

```sh
nix-shell
# o, con direnv:
echo "use nix" > .envrc && direnv allow
```

Y para compilar:

```sh
cargo build
```

La base de datos corre en Docker. Las credenciales van en `.env` (no se sube al repo):

```sh
cp .env.example .env      # y cambia POSTGRES_PASSWORD
docker compose up -d      # Postgres + pgvector en localhost:5433
cargo test -- --include-ignored  # incluye la prueba contra Postgres
```

Las tablas se crean solas al conectar.

Con eso ya puedes elegir qué archivos entran y buscar en ellos:

```sh
cargo run -- indexar ./mis-documentos notas.md   # carpetas o archivos sueltos
cargo run -- listar                              # qué hay guardado
cargo run -- quitar ./mis-documentos/viejo.md    # lo saca de la base, no del disco
cargo run -- buscar "¿Qué pasa si un usuario cancela un pedido ya enviado?" -k 3
```

Al volver a indexar solo se procesan los archivos que cambiaron. Las carpetas ocultas se ignoran.

Falta `preguntar`, que usará esos fragmentos para que el modelo de chat responda.

## Pendientes

- [x] Diseño y diagramas
- [x] Entorno de desarrollo (`shell.nix`)
- [x] Leer la carpeta y detectar cambios por hash
- [x] Partir los documentos en fragmentos
- [x] Generar embeddings con Ollama
- [x] Guardar en Postgres (pgvector)
- [x] Búsqueda por vectores
- [ ] Búsqueda por palabras + fusión (RRF)
- [ ] Armar el prompt y responder con fuentes
- [x] Línea de comandos (`indexar`, `listar`, `quitar`, `buscar`)
- [ ] Probar con preguntas reales y ajustar

## Cosas que ya sé que van a costar

- `nomic-embed-text` v1.5 funcionaba mejor en inglés; por eso uso la v2-moe, que es multilingüe. Falta comprobar qué tal va con mis documentos.
- Un modelo local pequeño se equivoca más que uno grande en la nube.
- Las imágenes de los documentos no se van a tener en cuenta, solo el texto.
