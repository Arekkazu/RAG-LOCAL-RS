# rag-local

Este repo es mi intento de construir un **RAG** (*Retrieval-Augmented Generation*) en Rust que funcione completamente en mi máquina.

La idea es sencilla: tengo una carpeta con documentos en Markdown, quiero hacerle preguntas en lenguaje natural y que me responda usando lo que dicen esos documentos, indicando de qué archivo sacó cada cosa. Todo con modelos locales en [Ollama](https://ollama.com), sin mandar nada a internet.

> Está en una etapa muy temprana: ya parte los documentos en fragmentos y genera sus embeddings, pero todavía no guarda ni busca nada. Es un proyecto para aprender.

## ¿Qué es un RAG?

Un modelo de lenguaje no conoce tus documentos. Un RAG lo resuelve en dos pasos:

1. **Buscar**: dada una pregunta, encontrar los fragmentos de tus documentos que más se relacionan con ella.
2. **Generar**: pasarle esos fragmentos al modelo junto con la pregunta y pedirle que responda solo con esa información.

Para que la búsqueda entienda el *significado* y no solo palabras exactas, cada fragmento se convierte en un **embedding** (un vector de números). Las preguntas también se convierten en vectores, y se buscan los fragmentos cuyos vectores se parecen más.

## Qué quiero que haga

- Leer una carpeta de archivos `.md`.
- Partir cada archivo en fragmentos, siguiendo sus encabezados (`#`, `##`, …).
- Generar un embedding por fragmento con Ollama y guardarlo en SQLite.
- Al volver a indexar, procesar solo los archivos que cambiaron (comparando su hash).
- Responder preguntas citando la fuente, por ejemplo `pedidos/cancelacion.md#Reglas de negocio`.
- Si no encuentra nada relevante, decir que no lo sabe en vez de inventar.

Debería servir para cualquier documentación en Markdown: apuntes, una wiki, especificaciones, notas de Obsidian… No depende del tema, solo del texto.

## Cómo pienso hacerlo

### Indexar

```
carpeta .md → leer y calcular hash → comparar con lo ya indexado
            → partir en fragmentos → embeddings (Ollama) → guardar en SQLite
```

### Preguntar

```
pregunta → embedding → buscar fragmentos parecidos en SQLite
         → armar el prompt con esos fragmentos → respuesta del modelo (Ollama) + fuentes
```

La búsqueda va a combinar dos cosas:
- **Búsqueda por vectores** (`sqlite-vec`), para encontrar fragmentos con significado parecido.
- **Búsqueda por palabras** (FTS5 de SQLite), para términos exactos como códigos o nombres que los embeddings a veces pierden.

Los resultados de ambas se mezclan con *Reciprocal Rank Fusion*, que básicamente premia lo que sale bien posicionado en las dos listas.

El diseño completo, con diagramas, está en [`arquitectura-rag.md`](arquitectura-rag.md) y en [`doc/diagramas-rag/`](doc/diagramas-rag/).

## Herramientas

- **Rust**, con `tokio` y `reqwest` para hablar con Ollama.
- **Ollama** con:
  - `nomic-embed-text-v2-moe` para los embeddings (multilingüe, va mejor con español);
  - un modelo de chat pequeño (Qwen, Gemma o Llama) para las respuestas.
- **SQLite** (`rusqlite`), con `sqlite-vec` para los vectores y FTS5 para la búsqueda por palabras. Todo queda en un solo archivo `.db`.
- **clap** para la línea de comandos.

## Cómo correrlo

Necesitas Rust, un compilador de C (para SQLite) y Ollama corriendo:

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

La idea es que quede algo así (todavía no existe):

```sh
rag-local indexar ./mis-documentos
rag-local preguntar "¿Qué pasa si un usuario cancela un pedido ya enviado?"
```

## Pendientes

- [x] Diseño y diagramas
- [x] Entorno de desarrollo (`shell.nix`)
- [ ] Leer la carpeta y detectar cambios por hash
- [x] Partir los documentos en fragmentos
- [x] Generar embeddings con Ollama
- [ ] Guardar todo en SQLite
- [ ] Búsqueda (vectores + palabras)
- [ ] Armar el prompt y responder con fuentes
- [ ] Línea de comandos
- [ ] Probar con preguntas reales y ajustar

## Cosas que ya sé que van a costar

- `nomic-embed-text` v1.5 funcionaba mejor en inglés; por eso uso la v2-moe, que es multilingüe. Falta comprobar qué tal va con mis documentos.
- Un modelo local pequeño se equivoca más que uno grande en la nube.
- Las imágenes de los documentos no se van a tener en cuenta, solo el texto.
