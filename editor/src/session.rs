//! A bounded mailbox keeps the GPU producer from queuing full model snapshots
//! while the editor is busy. Native builds poll on a dedicated thread, browsers
//! yield to the event loop between groups of dispatches.
use async_channel::{Receiver, Sender};
use tsnc::gpu::{Checkpoint, Options, Trainer};

pub struct Settings {
    pub options: Options,
    pub steps: u32,
    pub cadence: u32,
    pub preview: bool,
    pub mlp: bool,
    pub latents: bool,
}

impl Settings {
    fn chunk(&self, iteration: u32) -> u32 {
        let interval = self.cadence.max(1);
        (self.steps - iteration)
            .min(8)
            .min(interval - iteration % interval)
    }
}

#[derive(Clone, Copy)]
pub enum Command {
    Pause,
    Resume,
    Step,
    Checkpoint,
    Cancel,
}

pub enum Event {
    Progress(u32),
    Paused(bool),
    Snapshot(Checkpoint, bool),
    Finished(Result<(), String>),
}

pub struct Session {
    commands: Sender<Command>,
    pub events: Receiver<Event>,
}

impl Session {
    pub fn start(ctx: &egui::Context, images: &[crate::Image], settings: Settings) -> Self {
        let (commands, inbox) = async_channel::unbounded();
        let (outbox, events) = async_channel::bounded(2);
        let ctx = ctx.clone();
        let (width, height) = (images[0].width, images[0].height);
        let textures = images.len() as u32;
        let rgba: Vec<_> = images.iter().flat_map(|i| i.rgba.iter().copied()).collect();
        crate::spawn(async move {
            let run = async {
                let mut trainer =
                    Trainer::new(&rgba, width, height, textures, settings.options).await?;
                drop(rgba);
                let mut paused = false;
                let mut i = 0;
                while i < settings.steps {
                    let command = if paused {
                        Some(inbox.recv().await.map_err(|_| "Closed")?)
                    } else {
                        inbox.try_recv().ok()
                    };
                    let advance = match command {
                        Some(Command::Cancel) => return Err("Training cancelled".into()),
                        Some(Command::Pause | Command::Resume) => {
                            paused = matches!(command, Some(Command::Pause));
                            send(&ctx, &outbox, Event::Paused(paused)).await?;
                            continue;
                        }
                        Some(Command::Step) if paused => 1,
                        Some(Command::Checkpoint) => 0,
                        _ => settings.chunk(i),
                    };
                    if advance != 0 {
                        trainer.step(advance).await?;
                        i = trainer.iteration();
                    }
                    let force = paused || advance == 0 || i == settings.steps;
                    let preview = force || settings.preview;
                    if force
                        || (i.is_multiple_of(settings.cadence.max(1))
                            && (preview || settings.mlp || settings.latents))
                    {
                        let cp = trainer
                            .checkpoint_with_history(settings.mlp, settings.latents)
                            .await?;
                        send(&ctx, &outbox, Event::Snapshot(cp, preview)).await?;
                    } else {
                        send(&ctx, &outbox, Event::Progress(i)).await?;
                    }
                    #[cfg(target_arch = "wasm32")]
                    gloo_timers::future::TimeoutFuture::new(0).await;
                }
                Ok(())
            }
            .await;
            let _ = send(&ctx, &outbox, Event::Finished(run)).await;
        });
        Self { commands, events }
    }

    pub fn send(&self, command: Command) {
        let _ = self.commands.try_send(command);
    }
}

async fn send(ctx: &egui::Context, tx: &Sender<Event>, event: Event) -> Result<(), String> {
    tx.send(event).await.map_err(|_| "Editor closed")?;
    ctx.request_repaint();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chunks_hit_every_checkpoint_and_exact_end() {
        let s = Settings {
            options: Options::default(),
            steps: 27,
            cadence: 10,
            preview: false,
            mlp: true,
            latents: false,
        };
        let mut hits = vec![];
        let mut i = 0;
        while i < s.steps {
            i += s.chunk(i);
            hits.push(i);
        }
        assert_eq!(hits, [8, 10, 18, 20, 27]);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod integration {
    use super::*;
    use tsnc::{bundle::Bundle, decode::decode_mip};

    // The same entry point and message loop as Train on GPU in the editor.
    #[test]
    #[ignore = "requires a WebGPU-capable device or software Vulkan adapter"]
    fn gpu_editor_session() {
        let context = egui::Context::default();
        let images = crate::document::sample();
        let start = || {
            Session::start(
                &context,
                &images,
                Settings {
                    options: Options {
                        latents: 4,
                        downscale: [1, 2, 4, 8],
                        batch_size: 64,
                        ..Default::default()
                    },
                    steps: 5,
                    cadence: 3,
                    preview: false,
                    mlp: true,
                    latents: false,
                },
            )
        };
        let run = start();
        run.send(Command::Pause);
        let next = || run.events.recv_blocking().unwrap();
        assert!(matches!(next(), Event::Paused(true)));
        run.send(Command::Step);
        let Event::Snapshot(cp, true) = next() else {
            panic!("step must emit a preview")
        };
        assert_eq!(cp.iteration, 1);
        assert!(cp.latents.is_empty() && !cp.mlp.is_empty());
        run.send(Command::Checkpoint);
        let Event::Snapshot(same, true) = next() else {
            panic!("missing checkpoint")
        };
        assert_eq!(same.bundle, cp.bundle);
        assert_eq!(same.iteration, 1);
        run.send(Command::Resume);
        assert!(matches!(next(), Event::Paused(false)));
        let Event::Snapshot(history, false) = next() else {
            panic!("expected history only")
        };
        assert_eq!(history.iteration, 3);
        let Event::Snapshot(end, true) = next() else {
            panic!("expected final preview")
        };
        assert_eq!(end.iteration, 5);
        assert!(matches!(next(), Event::Finished(Ok(()))));
        let saved = end.bundle.to_bytes().unwrap();
        let reopened = Bundle::from_bytes(&saved).unwrap();
        assert_eq!(decode_mip(&reopened, 2, 3).unwrap().len(), 16 * 16 * 4);
        let cancelled = start();
        cancelled.send(Command::Cancel);
        assert!(
            matches!(cancelled.events.recv_blocking(),Ok(Event::Finished(Err(e))) if e.contains("cancelled"))
        );
    }
}
