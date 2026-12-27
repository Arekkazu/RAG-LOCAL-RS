use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Style, Stylize};
use ratatui::text::Line;
use ratatui::widgets::{Block, Clear, List, ListState, Paragraph, Wrap};
use ratatui::{DefaultTerminal, Frame};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio_postgres::Client;

const FRAGMENTS: i64 = 20;

enum Job {
    Index(PathBuf),
    Ask(String),
    Stop,
}

enum Update {
    Saved(Vec<(String, i64)>),
    Info(String),
    Text(String),
    Failed(String),
    Done,
}

#[derive(Clone, Copy, PartialEq)]
enum Who {
    User,
    Bot,
    Info,
    Error,
}

pub fn run(db: Client, http: reqwest::Client, model: String) -> Result<()> {
    let (jobs, pending) = unbounded_channel();
    let (sender, mut updates) = unbounded_channel();
    tokio::spawn(work(db, http, model.clone(), pending, sender));

    let mut terminal = ratatui::try_init().context("el chat necesita una terminal")?;
    let result = App::new(model, jobs).run(&mut terminal, &mut updates);
    ratatui::restore();
    result
}

async fn work(
    mut db: Client,
    http: reqwest::Client,
    model: String,
    mut jobs: UnboundedReceiver<Job>,
    updates: UnboundedSender<Update>,
) {
    let send = |update| {
        let _ = updates.send(update);
    };
    let mut history = Vec::new();
    loop {
        match crate::db::list_documents(&db).await {
            Ok(saved) => send(Update::Saved(saved)),
            Err(e) => send(Update::Failed(e.to_string())),
        }
        let Some(job) = jobs.recv().await else {
            return;
        };
        let done = async {
            match job {
                Job::Index(path) => {
                    crate::index(&mut db, &http, &[path], |line| send(Update::Info(line))).await
                }
                Job::Ask(question) => {
                    history.push(crate::ollama::ollamfn::Message::new("user", question));
                    let hits = crate::answer(
                        &db,
                        &http,
                        &mut history,
                        FRAGMENTS,
                        &model,
                        |query| send(Update::Info(format!("Buscando: {query}"))),
                        |text| send(Update::Text(text.to_string())),
                    )
                    .await?;
                    if !hits.is_empty() {
                        send(Update::Info(crate::sources(&hits)));
                    }
                    Ok(())
                }
                Job::Stop => Ok(()),
            }
        };
        let result = tokio::select! {
            result = done => result,
            _ = jobs.recv() => {
                send(Update::Info("Cancelado".to_string()));
                Ok(())
            }
        };
        if let Err(e) = result {
            send(Update::Failed(format!("{e:#}")));
        }
        send(Update::Done);
    }
}

#[derive(Default)]
struct Input {
    text: String,
    cursor: usize,
}

impl Input {
    fn key(&mut self, code: KeyCode) {
        let len = self.text.chars().count();
        match code {
            KeyCode::Char(c) => {
                self.text.insert(self.byte(), c);
                self.cursor += 1;
            }
            KeyCode::Backspace if self.cursor > 0 => {
                self.cursor -= 1;
                self.text.remove(self.byte());
            }
            KeyCode::Delete if self.cursor < len => {
                self.text.remove(self.byte());
            }
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => self.cursor = (self.cursor + 1).min(len),
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = len,
            _ => {}
        }
    }

    fn byte(&self) -> usize {
        self.text
            .char_indices()
            .nth(self.cursor)
            .map_or(self.text.len(), |(i, _)| i)
    }

    fn set(&mut self, text: String) {
        self.cursor = text.chars().count();
        self.text = text;
    }

    fn draw(&self, frame: &mut Frame, area: Rect, title: String, color: Color) {
        let before = Line::raw(&self.text[..self.byte()]).width() as u16;
        let hidden = (before + 3).saturating_sub(area.width);
        frame.render_widget(
            Paragraph::new(self.text.as_str())
                .scroll((0, hidden))
                .block(Block::bordered().title(title).border_style(color)),
            area,
        );
        frame.set_cursor_position((area.x + 1 + before - hidden, area.y + 1));
    }
}

#[derive(Default)]
struct Picker {
    input: Input,
    selected: usize,
}

impl Picker {
    fn target(&self) -> Option<String> {
        let typed = self.input.text.trim();
        if !typed.is_empty() && expand(typed).exists() {
            return Some(typed.to_string());
        }
        folders(typed).into_iter().nth(self.selected)
    }

    fn key(&mut self, code: KeyCode) {
        let options = folders(self.input.text.trim());
        match code {
            KeyCode::Up => self.selected = self.selected.saturating_sub(1),
            KeyCode::Down if self.selected + 1 < options.len() => self.selected += 1,
            KeyCode::Down => {}
            KeyCode::Tab => {
                if let Some(folder) = options.get(self.selected) {
                    self.input.set(format!("{folder}/"));
                    self.selected = 0;
                }
            }
            _ => {
                self.input.key(code);
                self.selected = 0;
            }
        }
    }

    fn draw(&self, frame: &mut Frame) {
        let full = frame.area();
        let width = full.width.saturating_sub(4).min(76);
        let height = full.height.saturating_sub(2).min(18);
        let area = full.centered(Constraint::Length(width), Constraint::Length(height));
        let block = Block::bordered()
            .title(" ¿Dónde están tus documentos? ")
            .border_style(Color::Cyan);
        let inside = block.inner(area);
        frame.render_widget(Clear, area);
        frame.render_widget(block, area);

        let [input, list, action, help] = Layout::vertical([
            Constraint::Length(3),
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .areas(inside);
        self.input
            .draw(frame, input, " Escribe la ruta ".into(), Color::Gray);
        frame.render_stateful_widget(
            List::new(folders(self.input.text.trim()))
                .highlight_symbol("❯ ")
                .highlight_style(Style::new().cyan().bold()),
            list,
            &mut ListState::default().with_selected(Some(self.selected)),
        );
        frame.render_widget(
            match self.target() {
                Some(target) => Line::from(format!("Enter: indexar {target}")).green(),
                None => Line::from("Esa ruta no existe").red(),
            },
            action,
        );
        frame.render_widget(
            Line::from("↑↓ elegir · Tab entrar en la carpeta · Esc cerrar").dark_gray(),
            help,
        );
    }
}

fn expand(typed: &str) -> PathBuf {
    match (typed.strip_prefix('~'), std::env::home_dir()) {
        (Some(rest), Some(home)) if rest.is_empty() || rest.starts_with('/') => {
            home.join(rest.trim_start_matches('/'))
        }
        _ => PathBuf::from(typed),
    }
}

fn folders(typed: &str) -> Vec<String> {
    let (parent, prefix) = typed.split_at(typed.rfind('/').map_or(0, |i| i + 1));
    let dir = if parent.is_empty() { "." } else { parent };
    let prefix = prefix.to_lowercase();
    let mut found: Vec<String> = std::fs::read_dir(expand(dir))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| !name.starts_with('.') && name.to_lowercase().starts_with(&prefix))
        .map(|name| format!("{parent}{name}"))
        .collect();
    found.sort();
    found
}

struct App {
    model: String,
    messages: Vec<(Who, String)>,
    input: Input,
    picker: Option<Picker>,
    saved: Vec<(String, i64)>,
    working: Option<(&'static str, Instant)>,
    scroll: usize,
    jobs: UnboundedSender<Job>,
}

impl App {
    fn new(model: String, jobs: UnboundedSender<Job>) -> Self {
        Self {
            model,
            messages: Vec::new(),
            input: Input::default(),
            picker: None,
            saved: Vec::new(),
            working: None,
            scroll: 0,
            jobs,
        }
    }

    fn run(
        mut self,
        terminal: &mut DefaultTerminal,
        updates: &mut UnboundedReceiver<Update>,
    ) -> Result<()> {
        loop {
            while let Ok(update) = updates.try_recv() {
                self.update(update);
            }
            terminal.draw(|frame| self.draw(frame))?;
            if event::poll(Duration::from_millis(50))?
                && let Event::Key(key) = event::read()?
                && key.kind == KeyEventKind::Press
                && self.key(key)
            {
                return Ok(());
            }
        }
    }

    fn update(&mut self, update: Update) {
        match update {
            Update::Saved(saved) => {
                if saved.is_empty() && self.messages.is_empty() {
                    self.picker = Some(Picker::default());
                }
                self.saved = saved;
            }
            Update::Text(text) => match self.messages.last_mut() {
                Some((Who::Bot, answer)) => answer.push_str(&text),
                _ => self.messages.push((Who::Bot, text)),
            },
            Update::Info(text) => self.messages.push((Who::Info, text)),
            Update::Failed(text) => self.messages.push((Who::Error, text)),
            Update::Done => self.working = None,
        }
    }

    fn key(&mut self, key: KeyEvent) -> bool {
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('c') => return true,
                KeyCode::Char('r') => self.picker = Some(Picker::default()),
                _ => {}
            }
            return false;
        }
        if let Some(picker) = &mut self.picker {
            match key.code {
                KeyCode::Esc => self.picker = None,
                KeyCode::Enter => {
                    if self.working.is_none()
                        && let Some(target) = picker.target()
                    {
                        self.picker = None;
                        self.start(
                            Who::Info,
                            format!("Indexando {target}"),
                            "Indexando",
                            Job::Index(expand(&target)),
                        );
                    }
                }
                code => picker.key(code),
            }
            return false;
        }
        match key.code {
            KeyCode::Up => self.scroll += 1,
            KeyCode::Down => self.scroll = self.scroll.saturating_sub(1),
            KeyCode::PageUp => self.scroll += 10,
            KeyCode::PageDown => self.scroll = self.scroll.saturating_sub(10),
            KeyCode::Enter => self.submit(),
            KeyCode::Esc if self.working.is_some() => {
                let _ = self.jobs.send(Job::Stop);
            }
            code => self.input.key(code),
        }
        false
    }

    fn submit(&mut self) {
        let text = self.input.text.trim().to_string();
        if text == "/ruta" {
            self.input = Input::default();
            self.picker = Some(Picker::default());
        } else if !text.is_empty() && self.working.is_none() {
            self.input = Input::default();
            self.start(Who::User, text.clone(), "Pensando", Job::Ask(text));
        }
    }

    fn start(&mut self, who: Who, text: String, label: &'static str, job: Job) {
        self.messages.push((who, text));
        self.scroll = 0;
        self.working = Some((label, Instant::now()));
        let _ = self.jobs.send(job);
    }

    fn draw(&mut self, frame: &mut Frame) {
        let [header, chat, input, help] = Layout::vertical([
            Constraint::Length(2),
            Constraint::Min(1),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .areas(frame.area());

        let fragments: i64 = self.saved.iter().map(|(_, chunks)| chunks).sum();
        frame.render_widget(
            Line::from(vec![
                " rag-local ".bold().cyan(),
                format!(
                    "· {} · {} archivos, {fragments} fragmentos",
                    self.model,
                    self.saved.len()
                )
                .dark_gray(),
            ]),
            header,
        );

        let area = chat.centered_horizontally(Constraint::Length(chat.width.saturating_sub(2)));
        let messages = Paragraph::new(self.lines()).wrap(Wrap { trim: false });
        let hidden = messages
            .line_count(area.width)
            .saturating_sub(area.height as usize);
        let scroll = self.scroll.min(hidden);
        let top = (hidden - scroll).min(u16::MAX as usize) as u16;
        frame.render_widget(messages.scroll((top, 0)), area);
        self.scroll = scroll;

        let (title, color) = match self.working {
            Some((label, since)) => (
                format!(" {label}… {} s · Esc cancelar ", since.elapsed().as_secs()),
                Color::Yellow,
            ),
            None => (" Pregunta ".to_string(), Color::Cyan),
        };
        self.input.draw(frame, input, title, color);
        frame.render_widget(
            Line::from(
                " Enter enviar · Ctrl+R o /ruta elegir carpeta · ↑↓ desplazar · Ctrl+C salir",
            )
            .dark_gray(),
            help,
        );

        if let Some(picker) = &self.picker {
            picker.draw(frame);
        }
    }

    fn lines(&self) -> Vec<Line<'_>> {
        if self.messages.is_empty() {
            let hint = if self.saved.is_empty() {
                "Todavía no hay documentos. Pulsa Ctrl+R para elegir la carpeta."
            } else {
                "Escribe una pregunta sobre tus documentos."
            };
            return vec![Line::from(hint).dark_gray()];
        }
        let mut lines = Vec::new();
        for (i, (who, text)) in self.messages.iter().enumerate() {
            if i > 0 && !(*who == Who::Info && self.messages[i - 1].0 == Who::Info) {
                lines.push(Line::default());
            }
            let style = match who {
                Who::User => {
                    lines.push(Line::from("Tú").bold().cyan());
                    Style::new()
                }
                Who::Bot => {
                    lines.push(Line::from("RAG").bold().green());
                    Style::new()
                }
                Who::Info => Style::new().dark_gray(),
                Who::Error => Style::new().red(),
            };
            lines.extend(text.lines().map(|line| Line::styled(line, style)));
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn press(app: &mut App, code: KeyCode) {
        app.key(KeyEvent::new(code, KeyModifiers::NONE));
    }

    fn write(app: &mut App, text: &str) {
        text.chars().for_each(|c| press(app, KeyCode::Char(c)));
    }

    fn screen(app: &mut App) -> String {
        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        terminal.draw(|frame| app.draw(frame)).unwrap();
        terminal.backend().to_string()
    }

    #[test]
    fn elige_la_carpeta_en_la_ventana() {
        let dir = std::env::temp_dir().join(format!("rag-local-tui-{}", std::process::id()));
        for folder in ["specs/viejas", "src", ".git"] {
            std::fs::create_dir_all(dir.join(folder)).unwrap();
        }
        let base = format!("{}/", dir.display());
        let (jobs, mut pending) = unbounded_channel();
        let mut app = App::new("modelo".into(), jobs);

        app.update(Update::Saved(vec![]));
        write(&mut app, &base);
        let options = folders(&base);
        write(&mut app, "sp");
        press(&mut app, KeyCode::Tab);
        let completed = app.picker.as_ref().unwrap().input.text.clone();
        let shown = screen(&mut app);
        press(&mut app, KeyCode::Enter);
        std::fs::remove_dir_all(&dir).unwrap();

        assert_eq!(options, [format!("{base}specs"), format!("{base}src")]);
        assert_eq!(completed, format!("{base}specs/"));
        assert!(shown.contains("viejas"));
        assert!(app.picker.is_none() && app.working.is_some());
        assert!(matches!(pending.try_recv(), Ok(Job::Index(p)) if p == dir.join("specs")));
    }

    #[test]
    fn conversa_y_no_envia_mientras_trabaja() {
        let (jobs, mut pending) = unbounded_channel();
        let mut app = App::new("modelo".into(), jobs);
        app.update(Update::Saved(vec![("a.md".into(), 3)]));

        write(&mut app, "¿Qé?");
        press(&mut app, KeyCode::Left);
        press(&mut app, KeyCode::Left);
        press(&mut app, KeyCode::Char('u'));
        press(&mut app, KeyCode::Enter);
        write(&mut app, "otra");
        press(&mut app, KeyCode::Enter);
        app.update(Update::Text("Hola ".into()));
        app.update(Update::Text("mundo".into()));

        assert!(matches!(pending.try_recv(), Ok(Job::Ask(q)) if q == "¿Qué?"));
        assert!(pending.try_recv().is_err());
        press(&mut app, KeyCode::Esc);
        assert!(matches!(pending.try_recv(), Ok(Job::Stop)));
        assert_eq!(app.input.text, "otra");
        let shown = screen(&mut app);
        assert!(shown.contains("Hola mundo") && shown.contains("1 archivos, 3 fragmentos"));

        app.update(Update::Done);
        press(&mut app, KeyCode::Esc);
        assert!(pending.try_recv().is_err());
        press(&mut app, KeyCode::Enter);
        assert!(matches!(pending.try_recv(), Ok(Job::Ask(q)) if q == "otra"));
    }

    #[test]
    fn muestra_lo_ultimo_y_deja_subir() {
        let (jobs, _pending) = unbounded_channel();
        let mut app = App::new("modelo".into(), jobs);
        for i in 0..60 {
            app.update(Update::Info(format!("línea-{i:02}")));
        }

        let end = screen(&mut app);
        app.scroll = usize::MAX;
        let start = screen(&mut app);

        assert!(end.contains("línea-59") && !end.contains("línea-00"));
        assert!(start.contains("línea-00") && !start.contains("línea-59"));
    }
}
