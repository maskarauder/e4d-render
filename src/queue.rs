use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, Mutex};

use crate::config::RequestRenderOverrides;
use crate::discord::AttachmentFile;

#[derive(Debug, Clone)]
pub struct RenderJob {
    pub job_id: String,
    pub route_id: String,
    pub discord_webhook_url: String,
    pub thread_id: Option<String>,
    pub payload_json: Option<String>,
    pub screenshot: Option<AttachmentFile>,
    pub voice_audio: Option<AttachmentFile>,
    pub e4d_bytes: Vec<u8>,
    /// Original `.e4d` filename (used to look up `clip-links.json` Embertide share URLs).
    pub e4d_filename: Option<String>,
    pub overrides: RequestRenderOverrides,
}

impl RenderJob {
    pub fn generate_id() -> String {
        let mut bytes = [0u8; 9];
        rand::rngs::OsRng.fill_bytes(&mut bytes);
        URL_SAFE_NO_PAD.encode(bytes)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueueSnapshot {
    pub accepting: bool,
    pub queue_depth: usize,
    pub queue_capacity: usize,
    pub in_flight: usize,
    pub enqueued_total: u64,
    pub completed_total: u64,
    pub failed_total: u64,
    pub fallbacks_total: u64,
    pub passthroughs_total: u64,
}

#[derive(Debug)]
pub struct QueueMetrics {
    capacity: usize,
    accepting: AtomicBool,
    queue_depth: AtomicUsize,
    in_flight: AtomicUsize,
    enqueued_total: AtomicU64,
    completed_total: AtomicU64,
    failed_total: AtomicU64,
    fallbacks_total: AtomicU64,
    passthroughs_total: AtomicU64,
}

impl QueueMetrics {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            accepting: AtomicBool::new(true),
            queue_depth: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            enqueued_total: AtomicU64::new(0),
            completed_total: AtomicU64::new(0),
            failed_total: AtomicU64::new(0),
            fallbacks_total: AtomicU64::new(0),
            passthroughs_total: AtomicU64::new(0),
        }
    }

    pub fn set_accepting(&self, accepting: bool) {
        self.accepting.store(accepting, Ordering::SeqCst);
    }

    pub fn is_accepting(&self) -> bool {
        self.accepting.load(Ordering::SeqCst)
    }

    pub fn on_dequeued(&self) {
        self.queue_depth.fetch_sub(1, Ordering::SeqCst);
        self.in_flight.fetch_add(1, Ordering::SeqCst);
    }

    pub fn on_completed(&self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        self.completed_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn on_failed(&self, fallback_sent: bool) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        self.failed_total.fetch_add(1, Ordering::Relaxed);
        if fallback_sent {
            self.fallbacks_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn on_fallback_only(&self) {
        self.fallbacks_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn on_passthrough(&self) {
        self.passthroughs_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> QueueSnapshot {
        QueueSnapshot {
            accepting: self.is_accepting(),
            queue_depth: self.queue_depth.load(Ordering::Relaxed),
            queue_capacity: self.capacity,
            in_flight: self.in_flight.load(Ordering::Relaxed),
            enqueued_total: self.enqueued_total.load(Ordering::Relaxed),
            completed_total: self.completed_total.load(Ordering::Relaxed),
            failed_total: self.failed_total.load(Ordering::Relaxed),
            fallbacks_total: self.fallbacks_total.load(Ordering::Relaxed),
            passthroughs_total: self.passthroughs_total.load(Ordering::Relaxed),
        }
    }
}

/// Producer handle for the bounded in-process job queue.
/// Kept behind a clean enqueue/dequeue boundary so external brokers (Redis/NATS/SQS)
/// can be substituted for multi-node Embertide scaling without changing HTTP or worker logic.
#[derive(Clone)]
pub struct JobQueueSender {
    tx: mpsc::Sender<RenderJob>,
    metrics: Arc<QueueMetrics>,
}

/// Consumer handle shared by worker tasks (holds no sender so shutdown drains cleanly).
#[derive(Clone)]
pub struct JobQueueReceiver {
    rx: Arc<Mutex<mpsc::Receiver<RenderJob>>>,
    metrics: Arc<QueueMetrics>,
}

#[derive(Debug)]
pub enum EnqueueError {
    Full(Box<RenderJob>),
    Closed(Box<RenderJob>),
}

pub fn create_local_queue(capacity: usize) -> (JobQueueSender, JobQueueReceiver) {
    let cap = capacity.max(1);
    let (tx, rx) = mpsc::channel(cap);
    let metrics = Arc::new(QueueMetrics::new(cap));
    (
        JobQueueSender {
            tx,
            metrics: Arc::clone(&metrics),
        },
        JobQueueReceiver {
            rx: Arc::new(Mutex::new(rx)),
            metrics,
        },
    )
}

impl JobQueueSender {
    pub fn metrics(&self) -> &Arc<QueueMetrics> {
        &self.metrics
    }

    pub fn try_enqueue(&self, job: RenderJob) -> Result<(), EnqueueError> {
        if !self.metrics.is_accepting() {
            return Err(EnqueueError::Closed(Box::new(job)));
        }
        match self.tx.try_send(job) {
            Ok(()) => {
                self.metrics.queue_depth.fetch_add(1, Ordering::SeqCst);
                self.metrics.enqueued_total.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(job)) => Err(EnqueueError::Full(Box::new(job))),
            Err(mpsc::error::TrySendError::Closed(job)) => {
                Err(EnqueueError::Closed(Box::new(job)))
            }
        }
    }

    pub fn close(&self) {
        self.metrics.set_accepting(false);
    }
}

impl JobQueueReceiver {
    pub fn metrics(&self) -> &Arc<QueueMetrics> {
        &self.metrics
    }

    /// Pull the next available job. Returns `None` once all senders drop and buffered jobs drain.
    pub async fn next_job(&self) -> Option<RenderJob> {
        let job = {
            let mut rx = self.rx.lock().await;
            rx.recv().await
        };
        if job.is_some() {
            self.metrics.on_dequeued();
        }
        job
    }
}
