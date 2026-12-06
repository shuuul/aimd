//! Local capability probe and model pre-download orchestration.

use serde::Serialize;

use crate::hf::{cached_snapshot, hub_cache_dir, resolve_checkpoint_with_progress};
use crate::models::{
    ALIGNER_MODEL, ASR_MODEL_ALIASES, ASR_PRECISIONS, ensure_native_asr, resolve_mlx_asr_model,
};
use crate::{LocalModality, Result, Runtime};

/// Machine-readable local capability and HF cache status (`aimd --status`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AimdStatus {
    pub version: String,
    pub native: bool,
    pub gpu_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_error: Option<String>,
    pub ffmpeg_available: bool,
    pub cache_dir: String,
    pub asr: AsrStatus,
}

impl AimdStatus {
    /// Serialize the status payload as single-line JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AsrStatus {
    pub default_model: String,
    pub default_precision: String,
    pub models: Vec<AsrModelStatus>,
    pub aligner: AlignerStatus,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AsrModelStatus {
    pub alias: String,
    pub precision: String,
    pub repo: String,
    pub cached: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AlignerStatus {
    pub repo: String,
    pub cached: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DownloadTargetStatus {
    pub repo: String,
    pub cached: bool,
}

/// Streaming progress event emitted by [`download_asr_models`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum DownloadEvent {
    Start {
        models: Vec<DownloadTargetStatus>,
    },
    FileStart {
        repo: String,
        file: String,
        file_index: usize,
        file_count: usize,
        file_bytes: u64,
        file_total: u64,
        bytes: u64,
        total: u64,
    },
    Progress {
        repo: String,
        file: String,
        file_index: usize,
        file_count: usize,
        file_bytes: u64,
        file_total: u64,
        bytes: u64,
        total: u64,
    },
    ModelDone {
        repo: String,
        cached: bool,
    },
    Done {
        models: Vec<DownloadTargetStatus>,
    },
}

impl DownloadEvent {
    /// Serialize the download event as single-line JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// Probe local GPU, ffmpeg, and Hugging Face ASR checkpoint cache state without
/// performing network requests or loading weights.
pub fn local_status(rt: &dyn Runtime) -> AimdStatus {
    let cache = hub_cache_dir(&|k| rt.env(k));
    let (gpu_available, gpu_error) = match rt.preflight_local(LocalModality::Asr) {
        Ok(()) => (true, None),
        Err(e) => (false, Some(e.message)),
    };
    let ffmpeg_available = rt.which("ffmpeg").is_some();
    let mut models = Vec::with_capacity(ASR_MODEL_ALIASES.len() * ASR_PRECISIONS.len());
    for alias in ASR_MODEL_ALIASES {
        for precision in ASR_PRECISIONS {
            let repo = resolve_mlx_asr_model(Some(alias), Some(precision))
                .expect("supported ASR alias and precision resolve");
            let cached = cached_snapshot(&cache, &repo).is_some();
            models.push(AsrModelStatus {
                alias: alias.to_string(),
                precision: precision.to_string(),
                repo,
                cached,
            });
        }
    }
    let aligner = AlignerStatus {
        repo: ALIGNER_MODEL.to_string(),
        cached: cached_snapshot(&cache, ALIGNER_MODEL).is_some(),
    };
    AimdStatus {
        version: env!("CARGO_PKG_VERSION").to_string(),
        native: cfg!(feature = "native"),
        gpu_available,
        gpu_error,
        ffmpeg_available,
        cache_dir: cache.to_string_lossy().into_owned(),
        asr: AsrStatus {
            default_model: ASR_MODEL_ALIASES[0].to_string(),
            default_precision: ASR_PRECISIONS[0].to_string(),
            models,
            aligner,
        },
    }
}

/// Download the resolved ASR checkpoint and the forced-aligner checkpoint into
/// the Hugging Face cache, reporting progress via `on_event`.
pub fn download_asr_models<F: FnMut(&DownloadEvent)>(
    rt: &dyn Runtime,
    model: Option<&str>,
    precision: Option<&str>,
    mut on_event: F,
) -> Result<()> {
    let asr_repo = resolve_mlx_asr_model(model, precision)?;
    ensure_native_asr(&asr_repo)?;
    let targets = [asr_repo, ALIGNER_MODEL.to_string()];
    let env = |k: &str| rt.env(k);
    let cache = hub_cache_dir(&env);
    let initial: Vec<DownloadTargetStatus> = targets
        .iter()
        .map(|repo| DownloadTargetStatus {
            repo: repo.clone(),
            cached: cached_snapshot(&cache, repo).is_some(),
        })
        .collect();
    on_event(&DownloadEvent::Start { models: initial });

    let mut finished = Vec::with_capacity(targets.len());
    for repo in &targets {
        let mut last_file: Option<(String, usize)> = None;
        resolve_checkpoint_with_progress(repo, &env, |p| {
            let key = (p.repo.clone(), p.file_index);
            if last_file.as_ref() != Some(&key) {
                last_file = Some(key);
                on_event(&DownloadEvent::FileStart {
                    repo: p.repo.clone(),
                    file: p.file.clone(),
                    file_index: p.file_index,
                    file_count: p.file_count,
                    file_bytes: p.file_bytes,
                    file_total: p.file_total,
                    bytes: p.bytes,
                    total: p.total,
                });
            } else {
                on_event(&DownloadEvent::Progress {
                    repo: p.repo.clone(),
                    file: p.file.clone(),
                    file_index: p.file_index,
                    file_count: p.file_count,
                    file_bytes: p.file_bytes,
                    file_total: p.file_total,
                    bytes: p.bytes,
                    total: p.total,
                });
            }
        })?;
        on_event(&DownloadEvent::ModelDone {
            repo: repo.clone(),
            cached: true,
        });
        finished.push(DownloadTargetStatus {
            repo: repo.clone(),
            cached: true,
        });
    }
    on_event(&DownloadEvent::Done { models: finished });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::tempdir::TempDir;
    use std::ffi::OsString;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    struct StatusFakeRuntime {
        cache: PathBuf,
        endpoint: Option<String>,
        has_ffmpeg: bool,
        gpu_err: Option<String>,
    }

    impl crate::System for StatusFakeRuntime {
        fn env_os(&self, key: &str) -> Option<OsString> {
            match key {
                "HF_HUB_CACHE" => Some(self.cache.as_os_str().to_owned()),
                "HF_ENDPOINT" => self.endpoint.as_ref().map(OsString::from),
                "HF_HUB_OFFLINE" | "HF_TOKEN" | "HF_HOME" => None,
                _ => None,
            }
        }
        fn which(&self, program: &str) -> Option<PathBuf> {
            (self.has_ffmpeg && program == "ffmpeg").then(|| PathBuf::from("/usr/bin/ffmpeg"))
        }
    }

    impl Runtime for StatusFakeRuntime {
        fn preflight_local(&self, _: LocalModality) -> Result<()> {
            match &self.gpu_err {
                Some(msg) => Err(crate::AimdError::backend_unavailable(msg.clone())),
                None => Ok(()),
            }
        }
        fn load_asr(&self, _: &str) -> Result<Arc<dyn crate::AsrModel>> {
            unreachable!()
        }
        fn load_ocr(&self, _: &str) -> Result<Arc<dyn crate::OcrModel>> {
            unreachable!()
        }
    }

    fn seed_cached(cache: &Path, repo: &str) {
        let root = cache.join(crate::hf::repo_folder(repo));
        let snap = root.join("snapshots/rev1");
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(root.join("refs")).unwrap();
        std::fs::write(root.join("refs/main"), "rev1\n").unwrap();
        std::fs::write(snap.join("config.json"), "{}").unwrap();
        std::fs::write(snap.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(snap.join("model.safetensors"), "weights").unwrap();
    }

    #[test]
    fn local_status_reports_capabilities_and_cache() {
        let dir = TempDir::new(None, "aimd-status-test-").unwrap();
        let cache = dir.path().to_path_buf();
        seed_cached(&cache, "mlx-community/Qwen3-ASR-0.6B-4bit");
        seed_cached(&cache, ALIGNER_MODEL);

        let rt = StatusFakeRuntime {
            cache: cache.clone(),
            endpoint: None,
            has_ffmpeg: true,
            gpu_err: Some("no Metal GPU".into()),
        };
        let status = local_status(&rt);
        assert_eq!(status.version, env!("CARGO_PKG_VERSION"));
        assert!(!status.gpu_available);
        assert_eq!(status.gpu_error.as_deref(), Some("no Metal GPU"));
        assert!(status.ffmpeg_available);
        assert_eq!(status.asr.default_model, "qwen3-asr-1.7b");
        assert_eq!(status.asr.default_precision, "4bit");
        assert_eq!(status.asr.models.len(), 6);
        assert!(
            status
                .asr
                .models
                .iter()
                .find(|m| m.alias == "qwen3-asr-0.6b" && m.precision == "4bit")
                .unwrap()
                .cached
        );
        assert!(
            !status
                .asr
                .models
                .iter()
                .find(|m| m.alias == "qwen3-asr-1.7b" && m.precision == "4bit")
                .unwrap()
                .cached
        );
        assert!(status.asr.aligner.cached);
    }

    #[test]
    fn download_asr_models_streams_progress_over_mock_hf() {
        let dir = TempDir::new(None, "aimd-dl-test-").unwrap();
        let cache = dir.path().to_path_buf();
        // Pre-cache aligner so only the selected ASR checkpoint downloads.
        seed_cached(&cache, ALIGNER_MODEL);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..4 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("");
                let (ct, body): (&str, Vec<u8>) = if path.contains("/api/models/") {
                    assert!(path.contains("blobs=true"), "unexpected api path: {path}");
                    (
                        "application/json",
                        serde_json::json!({
                            "sha": "rev42",
                            "siblings": [
                                {"rfilename": "config.json", "size": 2},
                                {"rfilename": "tokenizer.json", "size": 2},
                                {"rfilename": "model.safetensors", "size": 8}
                            ]
                        })
                        .to_string()
                        .into_bytes(),
                    )
                } else if path.ends_with("/config.json") || path.ends_with("/tokenizer.json") {
                    ("application/json", b"{}".to_vec())
                } else if path.ends_with("/model.safetensors") {
                    ("application/octet-stream", b"12345678".to_vec())
                } else {
                    panic!("unexpected request path: {path}");
                };
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                stream.write_all(hdr.as_bytes()).unwrap();
                stream.write_all(&body).unwrap();
            }
        });

        let rt = StatusFakeRuntime {
            cache: cache.clone(),
            endpoint: Some(format!("http://{addr}")),
            has_ffmpeg: true,
            gpu_err: None,
        };
        let mut events = Vec::new();
        download_asr_models(&rt, Some("qwen3-asr-0.6b"), Some("8bit"), |ev| {
            events.push(ev.clone());
        })
        .unwrap();
        server.join().unwrap();

        assert!(matches!(events.first(), Some(DownloadEvent::Start { .. })));
        assert!(matches!(events.last(), Some(DownloadEvent::Done { .. })));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, DownloadEvent::FileStart { file, total: 12, .. } if file == "model.safetensors"))
        );
        assert!(events.iter().any(|e| matches!(
            e,
            DownloadEvent::Progress {
                bytes: 12,
                total: 12,
                ..
            }
        )));
        assert!(
            local_status(&rt)
                .asr
                .models
                .iter()
                .find(|m| m.alias == "qwen3-asr-0.6b" && m.precision == "8bit")
                .unwrap()
                .cached
        );
    }
}
