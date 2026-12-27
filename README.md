# rag-local

Este repo es mi intento de construir un **RAG** (*Retrieval-Augmented Generation*) en Rust que funcione completamente en mi máquina.

La idea es sencilla: tengo una carpeta con documentos en Markdown, quiero hacerle preguntas en lenguaje natural y que me responda usando lo que dicen esos documentos, indicando de qué archivo sacó cada cosa. Todo con modelos locales en [Ollama](https://ollama.com), sin mandar nada a internet.

> Está en una etapa muy temprana: ya parte los documentos en fragmentos, genera sus embeddings, los guarda en Postgres con pgvector, busca los más parecidos a una pregunta y responde con un modelo local. Es un proyecto para aprender.

## ¿Qué es un RAG?

Un modelo de lenguaje no conoce tus documentos. Un RAG lo resuelve en dos pasos:

1. **Buscar**: dada una pregunta, encontrar los fragmentos de tus documentos que más se relacionan con ella.
2. **Generar**: pasarle esos fragmentos al modelo junto con la pregunta y pedirle que responda con esa información.

Para que la búsqueda entienda el *significado* y no solo palabras exactas, cada fragmento se convierte en un **embedding** (un vector de números). Las preguntas también se convierten en vectores, y se buscan los fragmentos cuyos vectores se parecen más.

## Qué quiero que haga

- Leer una carpeta de archivos `.md`.
- Partir cada archivo en fragmentos, siguiendo sus encabezados (`#`, `##`, …).
- Generar un embedding por fragmento con Ollama y guardarlo en Postgres (pgvector).
- Al volver a indexar, procesar solo los archivos que cambiaron (comparando su hash).
- Responder preguntas con lo que dicen los documentos y mostrar de qué archivos salió, por ejemplo `pedidos/cancelacion.md`.
- Si preguntas qué sabe, decir qué documentos tiene guardados.
- Si no encuentra nada relevante, responder con lo que sabe el modelo, avisando con "No está en tus documentos, pero…". Ese conocimiento general puede estar equivocado, sobre todo con un modelo pequeño.

Debería servir para cualquier documentación en Markdown: apuntes, una wiki, especificaciones, notas de Obsidian… No depende del tema, solo del texto.

## Cómo pienso hacerlo

### Indexar

```
carpeta .md → leer y calcular hash → comparar con lo ya indexado
            → partir en fragmentos → embeddings (Ollama) → guardar en Postgres
```

### Preguntar

```
mensaje → embedding → buscar fragmentos parecidos en Postgres
        → el modelo responde con esos fragmentos (Ollama) + fuentes
        → si le faltan datos, busca otra vez con su propia consulta
```

La primera búsqueda se hace siempre con el mensaje tal cual: si se la dejara al modelo, uno pequeño a veces contesta "no encontré" sin buscar, copiando respuestas anteriores de la conversación. Después el modelo tiene la herramienta `buscar_documentos` para buscar de nuevo, por ejemplo cuando la pregunta depende de la conversación, como "¿qué más?".

La búsqueda va a combinar dos cosas:
- **Búsqueda por vectores** (`pgvector`, distancia coseno), para encontrar fragmentos con significado parecido.
- **Búsqueda por palabras** (full-text search de Postgres), para términos exactos como códigos o nombres que los embeddings a veces pierden.

Los resultados de ambas se mezclan con *Reciprocal Rank Fusion*, que básicamente premia lo que sale bien posicionado en las dos listas.

El diseño completo, con diagramas, está en [`arquitectura-rag.md`](arquitectura-rag.md) y en [`doc/diagramas-rag/`](doc/diagramas-rag/).

## Herramientas

- **Rust**, con `tokio` y `reqwest` para hablar con Ollama.
- **Ollama** con:
  - `nomic-embed-text-v2-moe` para los embeddings (multilingüe, va mejor con español);
  - `qwen3.5:2b-q4_K_M` para las respuestas, con 64k de contexto (cabe casi entero en una gráfica de 4 GB); se puede usar otro con `--modelo`.
- **Postgres + pgvector** en Docker (`tokio-postgres` + crate `pgvector`) para guardar los fragmentos con sus vectores.
- **clap** para la línea de comandos y **ratatui** para el chat.

## Cómo correrlo

Necesitas Rust, Docker y Ollama corriendo:

```sh
ollama pull nomic-embed-text-v2-moe
ollama pull qwen3.5:2b-q4_K_M    # o el modelo de chat que quieras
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

Con eso ya puedes abrir el chat:

```sh
cargo run
```

- `Ctrl+R` (o escribir `/ruta`) abre la ventana para elegir la carpeta de tus documentos: escribes la ruta o la eliges con las flechas. Si no hay nada guardado, se abre sola.
- `Esc` cancela lo que esté en curso, las flechas desplazan la conversación y `Ctrl+C` sale.
- El modelo recuerda la conversación mientras el chat está abierto. Cuando busca, aparece `Buscando: …` con la consulta que escribió.
- Cada carpeta que eliges se suma a lo guardado; para sacar una está `quitar`.

También se puede usar todo con comandos sueltos:

```sh
cargo run -- indexar ./mis-documentos notas.md   # carpetas o archivos sueltos
cargo run -- listar                              # qué hay guardado
cargo run -- quitar ./mis-documentos/viejo.md    # lo saca de la base, no del disco
cargo run -- buscar "¿Qué pasa si un usuario cancela un pedido ya enviado?" -k 3
cargo run -- preguntar "¿Qué pasa si un usuario cancela un pedido ya enviado?"
cargo run -- preguntar "¿Cuándo se devuelve el dinero?" --modelo otro-modelo
```

Al volver a indexar solo se procesan los archivos que cambiaron. Las carpetas ocultas se ignoran.

`buscar` solo muestra los fragmentos parecidos. `preguntar` hace una sola pregunta, sin conversación: busca, responde y al final lista los archivos de donde salió la información. No pide citas por fragmento porque `qwen3.5:2b` pone números que no corresponden; `qwen3:4b-instruct` sí cita bien, pero con 64k va mucho más lento en una gráfica de 4 GB. Si ninguna búsqueda trae un fragmento lo bastante parecido, el modelo responde con lo que sabe y empieza con "No está en tus documentos, pero…".

## Pendientes

- [x] Diseño y diagramas
- [x] Entorno de desarrollo (`shell.nix`)
- [x] Leer la carpeta y detectar cambios por hash
- [x] Partir los documentos en fragmentos
- [x] Generar embeddings con Ollama
- [x] Guardar en Postgres (pgvector)
- [x] Búsqueda por vectores
- [ ] Búsqueda por palabras + fusión (RRF)
- [x] Armar el prompt y responder con fuentes
- [x] Línea de comandos (`indexar`, `listar`, `quitar`, `buscar`, `preguntar`)
- [x] Chat en la terminal con ventana para elegir la carpeta
- [ ] Probar con preguntas reales y ajustar

## Cosas que ya sé que van a costar

- `nomic-embed-text` v1.5 funcionaba mejor en inglés; por eso uso la v2-moe, que es multilingüe. Falta comprobar qué tal va con mis documentos.
- Un modelo local pequeño se equivoca más que uno grande en la nube. Con modelos de menos de 2B las respuestas salían falsas; `qwen3.5:2b` responde bien con los fragmentos, pero pone números de cita que no corresponden, por eso solo se listan los archivos.
- Las imágenes de los documentos no se van a tener en cuenta, solo el texto.
